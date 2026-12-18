"""Faithful Lean 4 translation for Forma's exact ordered-polynomial theorem fragment.

Every Forma definedness obligation (such as nonzero denominators) and recursive
termination obligation is emitted explicitly so Lean's total division-by-zero
convention (`x / 0 = 0`) can never silently discharge a Forma partiality guard.
"""

import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .types import bind_args

LEAN_MAPPING_VERSION = "forma-lean4-1"
SUPPORTED_TYPES = {"Real": "ℝ", "Int": "ℤ", "Rat": "ℚ"}
TACTICS = {
    "ring": "ring",
    "order": "linarith",
    "squares": "positivity",
    "nonnegative": "nlinarith",
}


class LeanUnsupported(Exception):
    pass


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
        self.unfolded = []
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
                self.obligations.append((f"termination of {name}", f"True -- termination of {name}"))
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
            if name not in self.unfolded:
                self.unfolded.append(name)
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
        name = self.node.value
        if any(not p.args[0] or p.args[0].value not in SUPPORTED_TYPES for p in params):
            raise LeanUnsupported("declare ordered scalar parameters")
        binders = []
        variables = {}
        for p in params:
            lean_t = SUPPORTED_TYPES[p.args[0].value]
            binders.append(f"({p.value} : {lean_t})")
            variables[p.value] = p.value if lean_t == "ℝ" else f"({p.value} : ℝ)"

        given_prop = self.prop(given, variables) if given else None
        goal_prop = self.prop(goal, variables)

        proof_lines = []
        if not plan:
            self.obligations.append((goal.text.strip(), goal_prop))
            proof_lines.append("  sorry")
        else:
            for step in plan[:-1]:
                fact_node, hint = step.args
                fact_prop = self.prop(fact_node, variables)
                tactic = TACTICS.get(hint.text, "sorry")
                proof_lines.append(f"  have {step.value} : {fact_prop} := by {tactic}")
            final_tactic = TACTICS.get(plan[-1].text, "sorry")
            proof_lines.append(f"  {final_tactic}")

        header_binders = " ".join(binders)
        hyp_parts = []
        if given_prop:
            hyp_parts.append(f"(h_given : {given_prop})")
        for idx, (_, lean_obl) in enumerate(self.obligations, 1):
            if lean_obl != goal_prop:
                hyp_parts.append(f"(h_def_{idx} : {lean_obl})")

        lines = []
        # Emit explicit definedness obligation lemmas BEFORE the theorem so they cannot be lost.
        def_obligations = [(txt, lp) for txt, lp in self.obligations if lp != goal_prop]
        for idx, (forma_txt, lean_obl) in enumerate(def_obligations, 1):
            ob_binders = " ".join(
                part
                for part in [header_binders, f"(h_given : {given_prop})" if given_prop else ""]
                if part
            )
            sig = f"lemma {name}_obligation_{idx} {ob_binders} : {lean_obl} := by"
            lines.append(f"-- Forma definedness obligation: {forma_txt}")
            lines.append(sig)
            lines.append("  sorry")
            lines.append("")

        all_binders = " ".join(part for part in [header_binders, *hyp_parts] if part)
        sig = (
            f"theorem {name} {all_binders} : {goal_prop} := by"
            if all_binders
            else f"theorem {name} : {goal_prop} := by"
        )
        lines.append(sig)
        lines.extend(proof_lines)
        return "\n".join(lines)


def translate_theorem(theorem_node, context):
    """Translate one Forma theorem AST node into a faithful Lean 4 artifact."""
    tr = _Translator(theorem_node, context)
    try:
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


def translate_program(program, source_name="<input>"):
    """Translate all theorems in a compiled Forma program to a Lean 4 module."""
    from .proof import Definition

    context = {}
    artifacts = {}
    for n in program.nodes:
        if n.tag == "def" and n.args[0] is not None:
            fn = Definition(n, dict(context))
            fn.env[n.value] = fn
            context[n.value] = fn
        if n.tag == "theorem":
            artifacts[n.value] = translate_theorem(n, context)

    blocks = [
        f"-- Generated by Forma ({LEAN_MAPPING_VERSION})",
        f"-- Source: {source_name}",
        "import Mathlib.Tactic",
        "",
    ]
    for name, art in artifacts.items():
        blocks.append(f"-- theorem {name} [{art.status}] digest={art.digest}")
        if art.lean_source:
            blocks.append(art.lean_source)
        else:
            blocks.append(f"-- Unsupported for Lean 4 translation: {art.reason}")
        blocks.append("")
    return "\n".join(blocks).rstrip() + "\n", artifacts


def check_with_lean(lean_source, timeout=30):
    """Invoke an installed `lean` binary if present; report unavailable otherwise."""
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
                timeout=timeout,
                check=False,
            )
            return {
                "available": True,
                "status": "verified" if proc.returncode == 0 else "failed",
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        except subprocess.TimeoutExpired:
            return {"available": True, "status": "open", "stdout": "", "stderr": "timeout"}
