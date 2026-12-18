"""Small exact polynomial proof checker.

The input is located Forma syntax. No runtime evaluation, symbolic simplifier,
numerical result, or solver status is accepted as a proof. Monomials are sorted
tuples of parameter names. Their coefficients are exact fractions.
"""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

import sympy as sp

from . import linear
from .syntax import FormaError
from .types import bind_args

VERSION = "forma-polynomial-1"
ORDERED_TYPES = ("Real", "Int", "Rat")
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
        if n.denominator != 1 or not 0 <= n <= 64:
            raise Unsupported("only positive integer powers up to 64")
        if n == 0:
            return Polynomial.atom(1)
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
    if claim.relation not in (">=", ">"):
        return False
    keys = sorted({k for f in [*facts, claim] for k, _ in f.diff.terms if k})
    if len(keys) > 24:
        raise Unsupported("order elimination limit")

    def coefficients(p):
        amounts = dict(p.terms)
        return tuple(sp.Rational(amounts.get(k, 0)) for k in keys)

    rows = []
    for fact in facts:
        if fact.relation in (">=", ">", "="):
            row = (*linear.negate(coefficients(fact.diff)), sp.Rational(fact.diff.constant()))
            rows.append(row)
            if fact.relation == "=":
                rows.append(linear.negate(row))
    try:
        result = linear.relaxation(rows, coefficients(claim.diff))
    except (linear.Infeasible, linear.Capacity) as exc:
        raise Unsupported("inconsistent hypotheses or order elimination limit") from exc
    if result.status != "optimal":
        return False
    lower = result.bound + sp.Rational(claim.diff.constant())
    return lower >= 0 if claim.relation == ">=" else lower > 0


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


class Kernel:
    def __init__(self, theorem, context):
        self.node = theorem
        self.context = context
        self.steps = 0
        self.sources = [theorem.text.strip()]
        self.facts = []
        self.hints = []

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
                t and t.value not in ORDERED_TYPES
                for t in [returned, *(p.args[0] for p in params)]
            ):
                raise Unsupported("only real, int or rat polynomial definitions")
            pos = [rec(v) for v in args[1:] if v.tag != "option"]
            kw = {v.value: rec(v.args[0]) for v in args[1:] if v.tag == "option"}
            bound = bind_args([p.value for p in params], pos, kw, n.at)
            self.sources.append(fn.node.text.strip())
            return self.expression(body, bound, fn.env, (*active, id(fn)))
        raise Unsupported("outside the exact polynomial fragment")

    def claims(self, n, variables):
        if n.tag == "binary" and n.value == "and":
            return self.claims(n.args[0], variables) + self.claims(n.args[1], variables)
        if n.tag == "unary" and n.value == "not":
            inner = n.args[0]
            if inner.tag == "binary" and inner.value == "or":
                neg_l = type(n)(n.at, "unary", "not", (inner.args[0],), n.text)
                neg_r = type(n)(n.at, "unary", "not", (inner.args[1],), n.text)
                return self.claims(neg_l, variables) + self.claims(neg_r, variables)
            if inner.tag == "compare" and len(inner.args) == 2:
                flip = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "=": "!=", "!=": "="}
                op = flip.get(inner.value.strip())
                if op is None:
                    raise Unsupported("unsupported relation")
                x = self.expression(inner.args[0], variables, self.context)
                y = self.expression(inner.args[1], variables, self.context)
                if op in ("<", "<="):
                    x, y = y, x
                    op = ">" if op == "<" else ">="
                return [Claim(x.combine(y, "-"), op)]
            raise Unsupported("unsupported negation")
        if n.tag != "compare":
            raise Unsupported("expected a polynomial comparison")
        values = [self.expression(v, variables, self.context) for v in n.args]
        result = []
        for op, x, y in zip(n.value.split(), values, values[1:]):
            if op in ("<", "<="):
                x, y = y, x
                op = ">" if op == "<" else ">="
            if op not in (">", ">=", "=", "!="):
                raise Unsupported("unsupported relation")
            result.append(Claim(x.combine(y, "-"), op))
        return result

    def check(self):
        params, given, goal, plan = self.node.args
        if any(not p.args[0] or p.args[0].value not in ("Real", "Int", "Rat") for p in params):
            raise Unsupported("declare ordered scalar parameters")
        variables = {p.value: Polynomial.atom(1, (p.value,)) for p in params}
        if given:
            self.facts.extend(self.claims(given, variables))
        target = self.claims(goal, variables)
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
        if not all(discharge(c, hint, self.facts) for c in target):
            return "failed", [goal.text.strip()]
        self.hints.append(hint)
        return "verified", []

    def report(self):
        _, given, goal, _ = self.node.args
        source_loc = str(self.node.at)
        try:
            status, goals = self.check()
        except Obligation as exc:
            status, goals = "open", [str(exc), goal.text.strip()]
        except Unsupported as exc:
            status, goals = "unsupported", [str(exc), goal.text.strip()]
        payload = (
            VERSION,
            sp.__version__,
            tuple(self.sources),
            tuple(self.hints),
            status,
            tuple(goals),
        )
        digest = sha256(repr(payload).encode()).hexdigest()
        cache_key = (digest, source_loc)
        cached = _REPORT_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
        result = {
            "status": status,
            "statement": goal.text.strip(),
            "given": given.text.strip() if given else (),
            "goals": tuple(goals),
            "source": source_loc,
            "checker": VERSION,
            "sympy": sp.__version__,
            "hints": tuple(self.hints),
            "trusted": ("ordered field laws", "exact rational arithmetic", "linear projection"),
            "digest": digest,
        }
        if len(_REPORT_CACHE) >= _CACHE_MAX:
            _REPORT_CACHE.clear()
        _REPORT_CACHE[cache_key] = result
        return dict(result)


def verify(value, at):
    if not hasattr(value, "node") or value.node.tag != "theorem":
        raise FormaError(at, "E_TYPE", "verify expects a theorem.")
    return Kernel(value.node, value.env).report()


@dataclass
class Definition:
    node: object
    env: dict


def verify_program(program):
    """Collect definitions, never executing imports, initializers or other effects."""
    context, reports = {}, {}
    for n in program.nodes:
        if n.tag == "def" and n.args[0] is not None:
            fn = Definition(n, dict(context))
            fn.env[n.value] = fn
            context[n.value] = fn
        if n.tag == "theorem":
            reports[n.value] = Kernel(n, context).report()
    return reports
