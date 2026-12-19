"""Small exact polynomial proof checker.

The input is located Forma syntax. No runtime evaluation, symbolic simplifier,
numerical result, or solver status is accepted as a proof. Monomials are sorted
tuples of parameter names. Their coefficients are exact fractions.
"""

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise, product
from math import ceil, floor

import sympy as sp

from . import linear
from .syntax import FormaError
from .types import bind_args
from .values import scalar

VERSION = "forma-polynomial-1"
REFUTATION_VERSION = "forma-counterexample-1"
MAPPING = "ordered-polynomial-2"
ORDERED_TYPES = ("Real", "Int", "Rat")
TRUSTED = ("ordered field laws", "exact rational arithmetic", "linear projection")
_REPORT_CACHE = {}
_CACHE_MAX = 512


class Unsupported(Exception):
    pass


class Obligation(Exception):
    pass


@dataclass(frozen=True)
class Polynomial:
    terms: tuple
    op: str = ""
    children: tuple = ()

    @staticmethod
    def atom(value, monomial=()):
        return Polynomial(((monomial, Fraction(value)),) if value else ())

    def constant(self):
        return dict(self.terms).get((), Fraction(0))

    def combine(self, other, op):
        if op == "*":
            if len(self.terms) * len(other.terms) > 20000:
                raise Unsupported("polynomial expansion limit")
            result = {}
            for a, x in self.terms:
                for b, y in other.terms:
                    key = tuple(sorted(a + b))
                    result[key] = result.get(key, 0) + x * y
        else:
            result = dict(self.terms)
            for b, y in other.terms:
                result[b] = result.get(b, 0) + (y if op == "+" else -y)
        return Polynomial(tuple(sorted((k, v) for k, v in result.items() if v)), op, (self, other))

    def power(self, n):
        if n.denominator != 1 or not 1 <= n <= 64:
            raise Unsupported("only positive integer powers up to 64")
        value = Polynomial.atom(1)
        for _ in range(int(n)):
            value = value.combine(self, "*")
        return Polynomial(value.terms, "even" if n % 2 == 0 else "odd", (self,))


@dataclass(frozen=True)
class Claim:
    diff: Polynomial
    relation: str


def order_consequence(claim, facts):
    """Relax each distinct monomial to a real variable, preserving repeated occurrences."""
    if claim.relation == "=":
        return order_consequence(Claim(claim.diff, ">="), facts) and order_consequence(
            Claim(Polynomial.atom(0).combine(claim.diff, "-"), ">="), facts
        )
    if claim.relation not in (">=", ">", "!="):
        return False
    keys = sorted({k for f in [*facts, claim] for k, _ in f.diff.terms if k})
    if len(keys) > 24:
        raise Unsupported("order elimination limit")

    def coefficients(p):
        amounts = dict(p.terms)
        return tuple(sp.Rational(amounts.get(k, 0)) for k in keys)

    rows, strict, neqs = [], [], []
    for fact in facts:
        row = (*linear.negate(coefficients(fact.diff)), sp.Rational(fact.diff.constant()))
        if fact.relation == ">":
            strict.append(row)
        elif fact.relation == "!=":
            neqs.append((row[:-1], row[-1]))
        else:
            rows.append(row)
            if fact.relation == "=":
                rows.append(linear.negate(row))
    try:
        if not linear.consistent(rows, strict, neqs):
            raise Unsupported("inconsistent hypotheses")
        # Refute the negated goal over the relaxed monomials, preserving strict bounds.
        opposite = (*coefficients(claim.diff), -sp.Rational(claim.diff.constant()))
        if claim.relation == ">=":
            strict.append(opposite)
        else:
            rows.append(opposite)
            if claim.relation == "!=":
                rows.append(linear.negate(opposite))
        return not linear.consistent(rows, strict, neqs)
    except linear.Capacity as exc:
        raise Unsupported("order elimination limit") from exc


def nonnegative(p, facts):
    if all(not k for k, _ in p.terms):
        return p.constant() >= 0
    if any(f.relation in (">=", ">", "=") and f.diff.terms == p.terms for f in facts):
        return True
    if p.op == "even":
        return True
    if p.op in ("*", "+"):
        return all(nonnegative(v, facts) for v in p.children)
    if p.op == "-" and not p.children[1].terms:
        return nonnegative(p.children[0], facts)
    return False


def is_sum_of_squares(p):
    if all(not k for k, _ in p.terms):
        return p.constant() >= 0
    if p.op == "even":
        return True
    if p.op in ("+", "*"):
        return all(is_sum_of_squares(v) for v in p.children)
    if p.op == "-" and not p.children[1].terms:
        return is_sum_of_squares(p.children[0])
    return False


def discharge(claim, hint, facts):
    p = claim.diff
    if hint == "ring":
        return claim.relation == "=" and not p.terms
    if hint == "order":
        return order_consequence(claim, facts)
    if hint == "squares":
        return (
            claim.relation == ">="
            and p.op == "-"
            and not p.children[1].terms
            and is_sum_of_squares(p.children[0])
        )
    if hint == "nonnegative":
        return claim.relation == ">=" and nonnegative(p, facts)
    return False


def eval_polynomial(p: Polynomial, assignment: dict) -> Fraction:
    total = Fraction(0)
    for monomial, coeff in p.terms:
        term = coeff
        for var in monomial:
            term *= assignment[var]
        total += term
    return total


def claim_holds(claim: Claim, assignment: dict) -> bool:
    val = eval_polynomial(claim.diff, assignment)
    if claim.relation == ">":
        return val > 0
    if claim.relation == ">=":
        return val >= 0
    if claim.relation == "=":
        return val == 0
    if claim.relation == "!=":
        return val != 0
    return False


def check_counterexample(param_types: dict, given_claims, target_claims, assignment: dict) -> bool:
    """Independently verify in pure Fraction arithmetic that assignment refutes the theorem."""
    if not isinstance(assignment, dict) or assignment.keys() != param_types.keys():
        return False
    for name, typ in param_types.items():
        val = assignment[name]
        if typ not in ORDERED_TYPES or not isinstance(val, Fraction):
            return False
        if typ == "Int" and val.denominator != 1:
            return False
    if any(c.relation not in ("=", "!=", ">", ">=") for c in (*given_claims, *target_claims)):
        return False
    if not all(claim_holds(h, assignment) for h in given_claims):
        return False
    return any(not claim_holds(c, assignment) for c in target_claims)


def _is_linear_claim(claim: Claim) -> bool:
    return all(len(mon) <= 1 for mon, _ in claim.diff.terms)


def _negate_claim(claim: Claim) -> Claim:
    if claim.relation == ">=":
        return Claim(Polynomial.atom(0).combine(claim.diff, "-"), ">")
    if claim.relation == ">":
        return Claim(Polynomial.atom(0).combine(claim.diff, "-"), ">=")
    if claim.relation == "=":
        return Claim(claim.diff, "!=")
    return Claim(claim.diff, "=")


def _claim_to_linear_rows(claim: Claim, names: list, rows: list, strict: list, neqs: list):
    amounts = dict(claim.diff.terms)
    coeffs = tuple(-sp.Rational(amounts.get((v,), 0)) for v in names)
    rhs = sp.Rational(claim.diff.constant())
    row = (*coeffs, rhs)
    if claim.relation == ">":
        strict.append(row)
    elif claim.relation == "!=":
        neqs.append((coeffs, rhs))
    else:
        rows.append(row)
        if claim.relation == "=":
            rows.append(linear.negate(row))


def _sp_to_fraction(val) -> Fraction | None:
    if isinstance(val, sp.Rational):
        return Fraction(int(val.p), int(val.q))
    return None


def _try_linear_witness(param_types: dict, given_claims, target_claim: Claim):
    names = list(param_types)
    all_claims = [*given_claims, _negate_claim(target_claim)]
    if not all(_is_linear_claim(c) for c in all_claims):
        return None
    rows, strict, neqs = [], [], []
    for c in all_claims:
        _claim_to_linear_rows(c, names, rows, strict, neqs)
    discrete = {i for i, n in enumerate(names) if param_types[n] == "Int"}
    try:
        pt = linear.witness(rows, strict, neqs)
    except linear.Capacity:
        return None
    if pt is None:
        return None
    if not discrete:
        cand = {n: _sp_to_fraction(v) for n, v in zip(names, pt)}
        if all(v is not None for v in cand.values()):
            return cand
        return None
    # Integer parameters: check rounded neighbors of the real witness first.
    coord_opts = []
    for i, (n, v) in enumerate(zip(names, pt)):
        q = _sp_to_fraction(v)
        if q is None:
            return None
        if i in discrete:
            f = floor(q)
            c_int = ceil(q)
            coord_opts.append(
                tuple(dict.fromkeys(Fraction(k) for k in (f, c_int, f - 1, c_int + 1)))
            )
        else:
            coord_opts.append((q,))
    if len(names) <= 4:
        for combo in product(*coord_opts):
            cand = dict(zip(names, combo))
            if check_counterexample(param_types, given_claims, [target_claim], cand):
                return cand
    # Tighten integer-only strict inequalities (a*n < b -> a*n <= b - 1) and run exact B&B.
    if len(discrete) == len(names) and not neqs:
        int_rows = list(rows)
        ok = True
        for srow in strict:
            if all(isinstance(q, sp.Rational) for q in srow):
                den = sp.ilcm(*(q.q for q in srow))
                scaled = tuple(q * den for q in srow)
                int_rows.append((*scaled[:-1], scaled[-1] - 1))
            else:
                ok = False
                break
        if ok:
            nodes = [0]

            def stop():
                nodes[0] += 1
                return nodes[0] > 256

            try:
                res = linear.minimize(int_rows, (sp.S.Zero,) * len(names), discrete, stop)
            except linear.Capacity:
                res = None
            if res and res.point is not None:
                cand = {n: _sp_to_fraction(v) for n, v in zip(names, res.point)}
                if all(v is not None for v in cand.values()):
                    return cand
    return None


def _univariate_candidates(poly: Polynomial, var: str, is_int: bool) -> list:
    out = []
    sym = sp.Symbol(var, real=True)
    expr = sp.S.Zero
    for mon, coeff in poly.terms:
        if len(mon) > 64 or any(v != var for v in mon):
            return out
        expr += sp.Rational(coeff.numerator, coeff.denominator) * sym ** len(mon)
    if expr == 0 or expr.is_number:
        return out
    try:
        p = sp.Poly(expr, sym, domain=sp.QQ)
        # Rational isolating intervals also cover radicals and RootOf objects.
        # The midpoint is a search hint only. Replay checks the exact candidate.
        intervals = p.intervals(eps=sp.Rational(1, 1024))
    except (sp.PolynomialError, ValueError, NotImplementedError):
        return out
    approx = []
    for (lo, hi), _multiplicity in intervals[:8]:
        approx.append((Fraction(lo) + Fraction(hi)) / 2)
    for q in approx:
        if is_int:
            out.extend(
                [
                    Fraction(floor(q)),
                    Fraction(ceil(q)),
                    Fraction(floor(q) - 1),
                    Fraction(ceil(q) + 1),
                ]
            )
        else:
            out.extend([q, q - 1, q + 1, q - Fraction(1, 2), q + Fraction(1, 2)])
    for a, b in pairwise(approx):
        mid = (a + b) / 2
        if is_int:
            out.extend([Fraction(floor(mid)), Fraction(ceil(mid))])
        else:
            out.append(mid)
    return out


def _substitute_poly(poly: Polynomial, fixed: dict) -> Polynomial:
    result = {}
    for mon, coeff in poly.terms:
        val = coeff
        rem = []
        for var in mon:
            if var in fixed:
                val *= fixed[var]
            else:
                rem.append(var)
        if val:
            key = tuple(rem)
            result[key] = result.get(key, Fraction(0)) + val
    return Polynomial(tuple(sorted((k, v) for k, v in result.items() if v)))


def find_counterexample(param_types: dict, given_claims, target_claims):
    """Search for an exact rational/integer counterexample and independently check it."""
    names = list(param_types)
    if not names:
        return {} if check_counterexample(param_types, given_claims, target_claims, {}) else None
    # 1. Exact linear witness search per target claim.
    for c in target_claims:
        cand = _try_linear_witness(param_types, given_claims, c)
        if cand is not None and check_counterexample(
            param_types, given_claims, target_claims, cand
        ):
            return cand
    # 2. Construct domain-respecting candidate values per variable from bounds, roots and defaults.
    per_var = {}
    base_ints = [Fraction(k) for k in (0, 1, -1, 2, -2, 3, -3, 5, -5, 10, -10)]
    base_rats = base_ints + [
        Fraction(1, 2),
        Fraction(-1, 2),
        Fraction(1, 3),
        Fraction(-1, 3),
        Fraction(2, 3),
        Fraction(3, 2),
        Fraction(-3, 2),
        Fraction(1, 4),
        Fraction(3, 4),
    ]
    for v in names:
        is_int = param_types[v] == "Int"
        vals = list(base_ints if is_int else base_rats)
        for cl in (*given_claims, *target_claims):
            vals.extend(_univariate_candidates(cl.diff, v, is_int))
        # Deduplicate while preserving order and cap per-variable grid size.
        dedup = list(dict.fromkeys(vals))
        limit = 32 if len(names) == 1 else 14 if len(names) == 2 else 7 if len(names) == 3 else 4
        per_var[v] = dedup[:limit]
    # 3. Direct bounded grid evaluation.
    checks = 0
    if len(names) <= 4:
        for combo in product(*(per_var[v] for v in names)):
            checks += 1
            if checks > 2000:
                break
            cand = dict(zip(names, combo))
            if check_counterexample(param_types, given_claims, target_claims, cand):
                return cand
    # 4. Partial-substitution linear witness (fix 1 nonlinear variable, solve remaining linearly).
    if 2 <= len(names) <= 5:
        for pivot in names:
            rem_types = {v: param_types[v] for v in names if v != pivot}
            for val in per_var[pivot][:10]:
                fixed = {pivot: val}
                sub_given = [
                    Claim(_substitute_poly(h.diff, fixed), h.relation) for h in given_claims
                ]
                for c in target_claims:
                    sub_c = Claim(_substitute_poly(c.diff, fixed), c.relation)
                    sub_cand = _try_linear_witness(rem_types, sub_given, sub_c)
                    if sub_cand is not None:
                        full = {**sub_cand, pivot: val}
                        if check_counterexample(param_types, given_claims, target_claims, full):
                            return full
    return None


class Kernel:
    def __init__(self, theorem, context, refute=False):
        self.node = theorem
        self.context = context
        self.refute = refute
        self.steps = 0
        self.sources = [theorem.text.strip()]
        self.facts = []
        self.hints = []
        self.counterexample = None

    def expression(self, n, variables, context, active=()):
        self.steps += 1
        if self.steps > 5000:
            raise Unsupported("translation limit")
        op, args = n.value, n.args

        def rec(node):
            return self.expression(node, variables, context, active)

        if n.tag == "number":
            return Polynomial.atom(Fraction(op))
        if n.tag == "name" and op in variables:
            return variables[op]
        if n.tag == "unary" and op in ("+", "-"):
            operand = rec(args[0])
            return operand if op == "+" else Polynomial.atom(-1).combine(operand, "*")
        if n.tag == "binary" and op in ("+", "-", "*", "/", "^"):
            left, right = map(rec, args)
            if op in ("+", "-", "*"):
                return left.combine(right, op)
            if op == "/":
                if any(k for k, _ in right.terms) or not right.constant():
                    raise Obligation(args[1].text.strip() + " != 0")
                return left.combine(Polynomial.atom(1 / right.constant()), "*")
            if any(k for k, _ in right.terms):
                raise Unsupported("nonconstant exponent")
            exp_val = right.constant()
            if exp_val <= 0:
                if any(k for k, _ in left.terms) or not left.constant():
                    raise Obligation(args[0].text.strip() + " != 0")
                if exp_val == 0:
                    return Polynomial.atom(1)
                if exp_val.denominator != 1 or exp_val < -64:
                    raise Unsupported("only integer powers up to 64")
                return Polynomial.atom(1 / left.constant()).power(-exp_val)
            return left.power(exp_val)
        if n.tag == "call" and args[0].tag == "name":
            name = args[0].value
            if name in variables or name not in context:
                raise Unsupported(f"no checked polynomial definition of {name}")
            fn = context[name]
            if not hasattr(fn, "node") or fn.node.tag != "def" or fn.node.args[0] is None:
                raise Unsupported(f"unsupported function {name}")
            if id(fn) in active:
                raise Obligation(f"termination of {name}")
            params, returned, body = fn.node.args
            if any(
                t and t.value not in ORDERED_TYPES for t in [returned, *(p.args[0] for p in params)]
            ):
                raise Unsupported("only real, int or rat polynomial definitions")
            pos = [rec(v) for v in args[1:] if v.tag != "option"]
            kw = {v.value: rec(v.args[0]) for v in args[1:] if v.tag == "option"}
            bound = bind_args([p.value for p in params], pos, kw, n.at)
            self.sources.append(fn.node.text.strip())
            return self.expression(body, bound, fn.env, (*active, id(fn)))
        raise Unsupported("outside the exact polynomial fragment")

    def claims(self, n, variables, negated=False):
        if n.tag == "binary" and n.value == ("or" if negated else "and"):
            return self.claims(n.args[0], variables, negated) + self.claims(
                n.args[1], variables, negated
            )
        if n.tag == "unary" and n.value == "not":
            return self.claims(n.args[0], variables, not negated)
        if n.tag != "compare":
            raise Unsupported("expected a polynomial comparison")
        if negated and len(n.args) != 2:
            raise Unsupported("a negated chain requires a disjunction")
        values = [self.expression(v, variables, self.context) for v in n.args]
        result = []
        for op, x, y in zip(n.value.split(), values, values[1:]):
            if negated:
                op = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "=": "!=", "!=": "="}[op]
            if op in ("<", "<="):
                x, y = y, x
                op = ">" if op == "<" else ">="
            if op not in (">", ">=", "=", "!="):
                raise Unsupported("unsupported relation")
            result.append(Claim(x.combine(y, "-"), op))
        return result

    def statement(self):
        """Elaborate the original hypotheses and conclusion without using proof steps."""
        params, given, goal, _ = self.node.args
        if any(not p.args[0] or p.args[0].value not in ORDERED_TYPES for p in params):
            raise Unsupported("declare ordered scalar parameters")
        self.param_types = {p.value: p.args[0].value for p in params}
        variables = {p.value: Polynomial.atom(1, (p.value,)) for p in params}
        self.given_claims = tuple(self.claims(given, variables)) if given else ()
        self.target_claims = tuple(self.claims(goal, variables))
        return variables

    def accepts_counterexample(self, assignment):
        return check_counterexample(
            self.param_types, self.given_claims, self.target_claims, assignment
        )

    def check(self):
        _, _, goal, plan = self.node.args
        variables = self.statement()
        self.facts.extend(self.given_claims)
        if not plan:
            return "open", [goal.text.strip()]
        for step in plan[:-1]:
            node, hint = step.args
            pending = self.claims(node, variables)
            if not all(discharge(claim, hint.text, self.facts) for claim in pending):
                return "failed", [step.value + " failed: " + node.text.strip(), goal.text.strip()]
            self.hints.append(hint.text)
            self.facts.extend(pending)
        hint = plan[-1].text
        if not all(discharge(c, hint, self.facts) for c in self.target_claims):
            return "failed", [goal.text.strip()]
        self.hints.append(hint)
        return "verified", []

    def report(self):
        _, given, goal, _ = self.node.args
        source_loc = str(self.node.at)
        try:
            status, goals = self.check()
            if self.refute and status in ("open", "failed"):
                cex = find_counterexample(self.param_types, self.given_claims, self.target_claims)
                if cex is not None and self.accepts_counterexample(cex):
                    self.counterexample = cex
                    status, goals = "refuted", []
        except Obligation as exc:
            status, goals = "open", [str(exc), goal.text.strip()]
        except Unsupported as exc:
            status, goals = "unsupported", [str(exc), goal.text.strip()]
        payload = (
            VERSION,
            MAPPING,
            TRUSTED,
            sp.__version__,
            tuple(self.sources),
            tuple(self.hints),
            status,
            tuple(goals),
        )
        if self.counterexample is not None:
            cex_key = tuple((k, str(self.counterexample[k])) for k in self.param_types)
            payload += (REFUTATION_VERSION, cex_key)
        digest = sha256(repr(payload).encode()).hexdigest()
        cache_key = (digest, source_loc)
        cached = _REPORT_CACHE.get(cache_key)
        if cached is not None:
            return deepcopy(cached)
        result = {
            "status": status,
            "statement": goal.text.strip(),
            "given": given.text.strip() if given else (),
            "goals": tuple(goals),
            "source": source_loc,
            "checker": VERSION,
            "mapping": MAPPING,
            "sympy": sp.__version__,
            "hints": tuple(self.hints),
            "trusted": TRUSTED,
            "digest": digest,
        }
        if self.counterexample is not None:
            result["counterexample"] = {
                k: scalar(sp.Rational(v.numerator, v.denominator))
                for k, v in self.counterexample.items()
            }
            result["evidence"] = "checked_counterexample"
            result["counterexampleChecker"] = REFUTATION_VERSION
        if len(_REPORT_CACHE) >= _CACHE_MAX:
            _REPORT_CACHE.clear()
        _REPORT_CACHE[cache_key] = result
        return deepcopy(result)


def verify(value, at, refute=False):
    if not hasattr(value, "node") or value.node.tag != "theorem":
        raise FormaError(at, "E_TYPE", "verify expects a theorem.")
    return Kernel(value.node, value.env, refute=refute).report()


@dataclass
class Definition:
    node: object
    env: dict


def verify_program(program, refute=False):
    """Collect definitions, never executing imports, initializers or other effects."""
    context, reports = {}, {}
    for n in program.nodes:
        if n.tag == "def" and n.args[0] is not None:
            fn = Definition(n, dict(context))
            fn.env[n.value] = fn
            context[n.value] = fn
        if n.tag == "theorem":
            reports[n.value] = Kernel(n, context, refute=refute).report()
    return reports
