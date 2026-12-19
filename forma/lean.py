"""Lean 4 source export for Forma's exact ordered-polynomial theorem fragment.

Keep definedness obligations explicit. Reject recursive definitions until a
termination proof is available. Exporting source alone cannot prove a theorem.
"""

import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from .types import bind_args

LEAN_MAPPING_VERSION = "forma-lean4-2"
SUPPORTED_TYPES = {"Real": "ℝ", "Int": "ℤ", "Rat": "ℚ"}
TACTICS = {
    "ring": "ring",
    "order": "linarith",
    "squares": "positivity",
    "nonnegative": "first | positivity | nlinarith",
}


class LeanUnsupported(Exception):
    pass


def _ident(name):
    """Quote identifiers that collide with Lean syntax or generated binders."""
    if name in {
        "by",
        "lemma",
        "end",
        "open",
        "example",
        "match",
        "fun",
        "def",
        "let",
        "in",
        "theorem",
        "section",
        "variable",
        "namespace",
        "where",
        "from",
        "axiom",
        "import",
        "class",
        "instance",
        "private",
        "noncomputable",
        "_",
    }:
        return f"«{name}»"
    return name


def _tactic(hint, prop):
    if hint not in TACTICS:
        raise LeanUnsupported("unsupported proof hint")
    tactic = TACTICS[hint]
    if " ∧ " in prop:
        return f"repeat' first | ({tactic}) | constructor"
    return tactic


@dataclass(frozen=True)
class LeanArtifact:
    name: str
    status: str
    lean_source: str
    obligations: tuple
    mapping_version: str
    digest: str
    reason: str = ""


class _Translator:
    def __init__(self, theorem, context):
        self.node = theorem
        self.context = context
        self.sources = [theorem.text.strip()]
        self.obligations = []
        self.steps = 0

    def _const_fraction(self, n):
        if n.tag == "number":
            return Fraction(n.value)
        if n.tag == "unary" and n.value in ("+", "-"):
            inner = self._const_fraction(n.args[0])
            if inner is not None:
                return inner if n.value == "+" else -inner
        if n.tag == "binary" and n.value in ("+", "-", "*", "/"):
            a, b = self._const_fraction(n.args[0]), self._const_fraction(n.args[1])
            if a is not None and b is not None:
                if n.value == "+":
                    return a + b
                if n.value == "-":
                    return a - b
                if n.value == "*":
                    return a * b
                if b != 0:
                    return a / b
        return None

    def expr(self, n, variables, context, active=()):
        self.steps += 1
        if self.steps > 5000:
            raise LeanUnsupported("translation limit")
        op, args = n.value, n.args

        def rec(node):
            return self.expr(node, variables, context, active)

        if n.tag == "number":
            q = Fraction(op)
            if q.denominator == 1:
                return f"({q.numerator} : ℝ)"
            return f"(({q.numerator} : ℝ) / ({q.denominator} : ℝ))"
        if n.tag == "name" and op in variables:
            return variables[op]
        if n.tag == "unary" and op in ("+", "-"):
            inner = rec(args[0])
            return inner if op == "+" else f"(-({inner}))"
        if n.tag == "binary" and op in ("+", "-", "*", "/", "^"):
            left_s = rec(args[0])
            if op == "/":
                right_s = rec(args[1])
                const_den = self._const_fraction(args[1])
                if const_den is None or const_den == 0:
                    self.obligations.append((f"{args[1].text.strip()} != 0", f"({right_s}) ≠ 0"))
                return f"(({left_s}) / ({right_s}))"
            if op == "^":
                exp_q = self._const_fraction(args[1])
                if exp_q is None:
                    raise LeanUnsupported("nonconstant exponent")
                if exp_q.denominator != 1 or not -64 <= exp_q.numerator <= 64:
                    raise LeanUnsupported("only integer powers between -64 and 64")
                k = exp_q.numerator
                if k <= 0:
                    const_base = self._const_fraction(args[0])
                    if const_base is None or const_base == 0:
                        self.obligations.append((f"{args[0].text.strip()} != 0", f"({left_s}) ≠ 0"))
                    if k == 0:
                        return "(1 : ℝ)"
                    return f"((1 : ℝ) / (({left_s}) ^ {-k}))"
                return f"(({left_s}) ^ {k})"
            right_s = rec(args[1])
            return f"(({left_s}) {op} ({right_s}))"
        if n.tag == "call" and args[0].tag == "name":
            name = args[0].value
            if name in variables or name not in context:
                raise LeanUnsupported(f"no checked polynomial definition of {name}")
            fn = context[name]
            if not hasattr(fn, "node") or fn.node.tag != "def" or fn.node.args[0] is None:
                raise LeanUnsupported(f"unsupported function {name}")
            if id(fn) in active:
                self.obligations.append((f"termination of {name}", None))
                raise LeanUnsupported(f"recursive definition {name} requires termination proof")
            params, returned, body = fn.node.args
            if any(
                t and t.value not in SUPPORTED_TYPES
                for t in [returned, *(p.args[0] for p in params)]
            ):
                raise LeanUnsupported("only Real, Int or Rat polynomial definitions")
            pos = [rec(v) for v in args[1:] if v.tag != "option"]
            kw = {v.value: rec(v.args[0]) for v in args[1:] if v.tag == "option"}
            bound = bind_args([p.value for p in params], pos, kw, n.at)
            self.sources.append(fn.node.text.strip())
            return self.expr(body, bound, fn.env, (*active, id(fn)))
        raise LeanUnsupported("outside the exact polynomial fragment")

    def prop(self, n, variables):
        if n.tag == "binary" and n.value in ("and", "or"):
            conn = "∧" if n.value == "and" else "∨"
            return f"({self.prop(n.args[0], variables)} {conn} {self.prop(n.args[1], variables)})"
        if n.tag == "unary" and n.value == "not":
            return f"(¬ ({self.prop(n.args[0], variables)}))"
        if n.tag != "compare":
            raise LeanUnsupported("expected a polynomial comparison")
        values = [self.expr(v, variables, self.context) for v in n.args]
        rel_map = {"=": "=", "!=": "≠", "<": "<", "<=": "≤", ">": ">", ">=": "≥"}
        parts = []
        for op, x, y in zip(n.value.split(), values, values[1:]):
            if op not in rel_map:
                raise LeanUnsupported(f"unsupported relation {op}")
            parts.append(f"({x} {rel_map[op]} {y})")
        return " ∧ ".join(parts)

    def translate(self):
        params, given, goal, plan = self.node.args
        name = _ident(self.node.value)
        if any(not p.args[0] or p.args[0].value not in SUPPORTED_TYPES for p in params):
            raise LeanUnsupported("declare ordered scalar parameters")
        binders = []
        variables = {}
        for p in params:
            if p.value == "h_given" or p.value.startswith("h_def_"):
                raise LeanUnsupported("parameter conflicts with a generated hypothesis")
            lean_t = SUPPORTED_TYPES[p.args[0].value]
            var = _ident(p.value)
            binders.append(f"({var} : {lean_t})")
            variables[p.value] = var if lean_t == "ℝ" else f"({var} : ℝ)"

        given_prop = self.prop(given, variables) if given else None
        given_guards = len(self.obligations)
        goal_prop = self.prop(goal, variables)

        proof_lines = []
        if not plan:
            proof_lines.append("  exact ?_")
        else:
            for step in plan[:-1]:
                fact_node, hint = step.args
                fact_prop = self.prop(fact_node, variables)
                tactic = _tactic(hint.text, fact_prop)
                proof_lines.append(f"  have {_ident(step.value)} : {fact_prop} := by {tactic}")
            final_tactic = _tactic(plan[-1].text, goal_prop)
            proof_lines.append(f"  {final_tactic}")

        header_binders = " ".join(binders)
        hyp_parts = []
        if given_prop:
            hyp_parts.append(f"(h_given : {given_prop})")
        for idx, (_, lean_obl) in enumerate(self.obligations, 1):
            hyp_parts.append(f"(h_def_{idx} : {lean_obl})")

        lines = []
        for idx, (_, lean_obl) in enumerate(self.obligations, 1):
            # A partial hypothesis cannot justify its own definedness.
            ob_binders = header_binders
            if given_prop and idx > given_guards:
                ob_binders += f" (h_given : {given_prop})"
            lemma = _ident(f"{self.node.value}_obligation_{idx}")
            sig = f"lemma {lemma} {ob_binders} : {lean_obl} := by"
            lines.append("-- Open Forma definedness obligation")
            lines.append(sig)
            lines.append("  exact ?_")
            lines.append("")
        if not plan:
            self.obligations.append((goal.text.strip(), goal_prop))

        all_binders = " ".join(part for part in [header_binders, *hyp_parts] if part)
        sig = (
            f"theorem {name} {all_binders} : {goal_prop} := by"
            if all_binders
            else f"theorem {name} : {goal_prop} := by"
        )
        lines.append(sig)
        lines.extend(proof_lines)
        return "\n".join(lines)


def _lean_literal(q: Fraction, forma_type: str) -> str:
    lean_t = SUPPORTED_TYPES[forma_type]
    if forma_type == "Int":
        if q.denominator != 1:
            raise LeanUnsupported("non-integer witness for Int parameter")
        return f"({q.numerator} : {lean_t})"
    if q.denominator == 1:
        return f"({q.numerator} : {lean_t})"
    return f"(({q.numerator} : {lean_t}) / ({q.denominator} : {lean_t}))"


def _translate_refutation(tr: _Translator, counterexample: dict) -> str:
    from .proof import Kernel, Obligation, Unsupported

    # The Python export API can receive assignments from outside the CLI.
    # Check them against the same elaborated statement before emitting a refutation.
    kernel = Kernel(tr.node, tr.context)
    try:
        kernel.statement()
    except (Obligation, Unsupported) as exc:
        raise LeanUnsupported(str(exc)) from exc
    if not kernel.accepts_counterexample(counterexample):
        raise LeanUnsupported("counterexample does not refute this theorem")
    params, given, goal, _ = tr.node.args
    if any(not p.args[0] or p.args[0].value not in SUPPORTED_TYPES for p in params):
        raise LeanUnsupported("declare ordered scalar parameters")
    binders = []
    variables = {}
    witness_args = []
    param_names = {p.value for p in params}
    for p in params:
        forma_t = p.args[0].value
        lean_t = SUPPORTED_TYPES[forma_t]
        var = _ident(p.value)
        binders.append(f"({var} : {lean_t})")
        variables[p.value] = var if lean_t == "ℝ" else f"({var} : ℝ)"
        if p.value not in counterexample:
            raise LeanUnsupported(f"missing witness value for {p.value}")
        witness_args.append(_lean_literal(counterexample[p.value], forma_t))
    given_prop = tr.prop(given, variables) if given else None
    goal_prop = tr.prop(goal, variables)
    if tr.obligations:
        raise LeanUnsupported("cannot refute theorem with open definedness obligations")
    body_prop = f"({given_prop}) → ({goal_prop})" if given_prop else goal_prop
    stmt = f"∀ {' '.join(binders)}, {body_prop}" if binders else body_prop
    h_name = "h_thm"
    while h_name in param_names:
        h_name += "_"
    cex_name = "h_cex"
    while cex_name in param_names or cex_name == h_name:
        cex_name += "_"
    ref_name = _ident(f"{tr.node.value}_refuted")
    lines = [f"theorem {ref_name} : ¬ ({stmt}) := by", f"  intro {h_name}"]
    call_parts = list(witness_args)
    if given_prop:
        call_parts.append("(by norm_num)")
    if call_parts:
        lines.append(f"  have {cex_name} := {h_name} {' '.join(call_parts)}")
        lines.append(f"  norm_num at {cex_name}")
    else:
        lines.append(f"  norm_num at {h_name}")
    return "\n".join(lines)


def translate_theorem(theorem_node, context, counterexample=None):
    """Export a theorem and record obligations that still require proofs."""
    tr = _Translator(theorem_node, context)
    try:
        if counterexample is not None:
            lean_src = _translate_refutation(tr, counterexample)
            obligations = ()
            status = "refuted"
            reason = "refuted by checked counterexample"
        else:
            lean_src = tr.translate()
            obligations = tuple(txt for txt, _ in tr.obligations)
            status = "open_obligations" if obligations else "translated"
            reason = "contains explicit obligations" if obligations else ""
    except LeanUnsupported as exc:
        lean_src = ""
        obligations = tuple(txt for txt, _ in tr.obligations)
        status = "unsupported"
        reason = str(exc)
    payload = (
        LEAN_MAPPING_VERSION,
        tuple(tr.sources),
        lean_src,
        obligations,
        status,
    )
    return LeanArtifact(
        name=theorem_node.value,
        status=status,
        lean_source=lean_src,
        obligations=obligations,
        mapping_version=LEAN_MAPPING_VERSION,
        digest=sha256(repr(payload).encode()).hexdigest(),
        reason=reason,
    )


def translate_program(program, source_name="<input>", counterexamples=None):
    """Translate all theorems in a compiled Forma program to a Lean 4 module."""
    from .proof import Definition

    cex_map = counterexamples or {}
    context = {}
    artifacts = {}
    for n in program.nodes:
        if n.tag == "def" and n.args[0] is not None:
            fn = Definition(n, dict(context))
            fn.env[n.value] = fn
            context[n.value] = fn
        if n.tag == "theorem":
            artifacts[n.value] = translate_theorem(n, context, counterexample=cex_map.get(n.value))

    filename = " ".join(PureWindowsPath(str(source_name)).name.splitlines())
    blocks = [
        f"-- Generated by Forma ({LEAN_MAPPING_VERSION})",
        f"-- Source: {filename}",
        "import Mathlib.Tactic",
        "",
    ]
    for name, art in artifacts.items():
        loc = next(n.at for n in program.nodes if n.tag == "theorem" and n.value == name)
        blocks.append(
            f"-- theorem {name} [{art.status}] at {loc.line}:{loc.column} digest={art.digest}"
        )
        if art.lean_source:
            blocks.append(art.lean_source)
        else:
            blocks.append(f"-- Unsupported for Lean 4 translation: {art.reason}")
        blocks.append("")
    return "\n".join(blocks).rstrip() + "\n", artifacts


def check_with_lean(lean_source, timeout=30):
    """Probe compilation only. Lean's exit status cannot certify the trusted axioms."""
    binary = shutil.which("lean")
    if not binary:
        return {"available": False, "status": "unavailable", "stdout": "", "stderr": ""}
    with TemporaryDirectory() as folder:
        target = Path(folder, "FormaCheck.lean")
        target.write_text(lean_source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [binary, str(target)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            return {
                "available": True,
                "status": "open" if proc.returncode == 0 else "failed",
                "compiled": proc.returncode == 0,
                "reason": "axioms and open obligations unaudited"
                if proc.returncode == 0
                else "Lean rejected the module",
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        except subprocess.TimeoutExpired:
            return {"available": True, "status": "open", "stdout": "", "stderr": "timeout"}
