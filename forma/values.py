"""Runtime values. A scalar keeps its domain restrictions even after cancellation."""

from dataclasses import dataclass, field, replace

import sympy as sp
from sympy.printing.str import StrPrinter

from .syntax import FormaError
from .types import ANY, BOOL, INT, REAL, STR, UNIT, Type, array, common


class Printer(StrPrinter):
    def _print_Dummy(self, expr):
        return expr.name

    def _print_ImaginaryUnit(self, expr):
        return "im"

    def _print_Exp1(self, expr):
        return "e"

    def _print_Relational(self, expr):
        return f"{self._print(expr.lhs)} {'=' if expr.rel_op == '==' else expr.rel_op} {self._print(expr.rhs)}"

    def _print_Abs(self, expr):
        return f"abs({self._print(expr.args[0])})"


def fmt(expr):
    return Printer().doprint(expr).replace("**", "^").replace(" & ", " and ").replace(" | ", " or ")


@dataclass(frozen=True)
class Scalar:
    term: sp.Basic
    guards: tuple = ()
    domain: str = ""
    trace: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def approximate(self):
        return self.trace.get("kind") == "approximate" or self.term.has(sp.Float)


@dataclass(frozen=True)
class Interval:
    lo: sp.Expr
    hi: sp.Expr
    approximate: bool = False
    guards: tuple = ()


@dataclass(frozen=True)
class Collection:
    name: str
    items: tuple


@dataclass(frozen=True)
class Builtin:
    name: str


@dataclass
class Record:
    type: Type
    fields: dict


@dataclass
class Family:
    entries: dict


def scalar(term, *sources, guards=(), domain="", trace=None, at=None):
    conditions = []
    approx = False
    for arg in sources:
        if isinstance(arg, Scalar):
            conditions.extend(arg.guards)
            approx |= arg.approximate
    conditions.extend(guards)
    if any(p is sp.false or p is False for p in conditions):
        raise FormaError(at, "E_DOMAIN", "A required domain condition is false.")
    expr = sp.sympify(term, strict=True)
    if expr.has(sp.nan, sp.zoo):
        raise FormaError(at, "E_DOMAIN", "Undefined mathematical value.")
    metadata = dict(trace or {})
    if approx or expr.has(sp.Float):
        metadata.setdefault("kind", "approximate")
    valid = tuple(dict.fromkeys(p for p in conditions if p is not sp.true and p is not True))
    return Scalar(expr, valid, domain, metadata)


def symbol(name, domain):
    assumptions = {
        "Int": {"integer": True},
        "Binary": {"integer": True},
        "Rat": {"rational": True},
        "Real": {"real": True},
        "Complex": {"complex": True},
        "Imaginary": {"imaginary": True},
    }
    x = sp.Dummy(name, **assumptions.get(domain, {}))
    return scalar(
        x, domain=domain, guards=(sp.Or(sp.Eq(x, 0), sp.Eq(x, 1)),) if domain == "Binary" else ()
    )


def term(x, at):
    if isinstance(x, Scalar):
        return x.term
    if isinstance(x, (bool, int)):
        return sp.sympify(x)
    raise FormaError(at, "E_TYPE", f"Expected a scalar, got {typeof(x)}.")


def integer(x, at):
    t = term(x, at)
    if not t.is_Integer or (isinstance(x, Scalar) and x.approximate):
        raise FormaError(at, "E_TYPE", "A concrete exact integer is required.")
    return int(t)


def truth(x, at, allow_open=False):
    t = term(x, at)
    if t is sp.true or t is sp.false:
        return t is sp.true
    if isinstance(t, sp.logic.boolalg.Boolean) and not isinstance(t, sp.Symbol):
        if allow_open:
            return None
        raise FormaError(at, "E_UNDECIDED", "A symbolic condition cannot decide control flow.")
    raise FormaError(at, "E_TYPE", "Expected a truth value.")


def shape(v):
    return (len(v), *(shape(v[0]) if v else ())) if isinstance(v, tuple) else ()


def checked_array(items, at):
    a = tuple(items)
    if a and any(shape(i) != shape(a[0]) for i in a):
        raise FormaError(at, "E_SHAPE", "Use seq for unequal row lengths.")
    return a


def flatten(v):
    if isinstance(v, tuple):
        for x in v:
            yield from flatten(x)
    else:
        yield v


def map_values(fn, v):
    return tuple(map_values(fn, i) for i in v) if isinstance(v, tuple) else fn(v)


def optional_guard(x, p, at):
    if p is sp.true or p is True:
        return x
    if p is sp.false or p is False:
        raise FormaError(at, "E_DOMAIN", "A required domain condition is false.")
    if isinstance(x, Scalar):
        return scalar(x.term, x, guards=(p,), domain=x.domain, trace=x.trace, at=at)
    if isinstance(x, tuple):
        return map_values(lambda v: optional_guard(v, p, at), x)
    if isinstance(x, Interval):
        return replace(x, guards=tuple(dict.fromkeys((*x.guards, p))))
    if isinstance(x, Collection):
        return replace(x, items=tuple(optional_guard(v, p, at) for v in x.items))
    if isinstance(x, Record):
        return Record(x.type, {k: optional_guard(v, p, at) for k, v in x.fields.items()})
    if isinstance(x, Family):
        return Family({k: optional_guard(v, p, at) for k, v in x.entries.items()})
    if hasattr(x, "with_guard"):
        return x.with_guard(p)
    raise FormaError(at, "E_UNSUPPORTED", "Cannot attach a condition to this value.")


def _common_element_type(items):
    elem = ANY
    for item in items:
        t = typeof(item)
        if elem == ANY:
            elem = t
        else:
            try:
                elem = common(elem, t, None)
            except FormaError:
                return ANY
    return elem


def typeof(x):
    if isinstance(x, Scalar):
        t = x.term
        if x.domain:
            typ = Type(x.domain)
        elif t in (sp.true, sp.false):
            typ = BOOL
        elif isinstance(t, sp.logic.boolalg.Boolean) and not isinstance(t, sp.Symbol):
            typ = Type("Prop")
        elif t.is_integer:
            typ = INT
        elif t.is_rational:
            typ = Type("Rat")
        elif t.is_real:
            typ = REAL
        elif t.is_imaginary:
            typ = Type("Imaginary")
        elif t.is_complex:
            typ = Type("Complex")
        else:
            typ = ANY
        return Type("Approx", (typ,)) if x.approximate else typ
    if isinstance(x, tuple):
        return array(shape(x), _common_element_type(flatten(x)) if x else ANY)
    if isinstance(x, Record):
        return x.type
    if isinstance(x, Collection):
        elem = _common_element_type(x.items) if x.items else ANY
        return Type(x.name.title(), (elem,)) if elem != ANY else Type(x.name.title())
    return {bool: BOOL, str: STR, int: INT, type(None): UNIT, Interval: Type("Interval")}.get(
        type(x), ANY
    )


def show(x):
    if isinstance(x, Scalar):
        text = fmt(x.term)
        if x.term in (sp.true, sp.false):
            text = text.lower()
        if x.approximate:
            text = "≈ " + text
        if x.trace.get("kind") == "unresolved":
            text = "unresolved(" + text + ")"
        if x.trace.get("constant"):
            text += " + C"
        if x.guards:
            text += " where " + " and ".join(map(fmt, x.guards))
        return text
    if isinstance(x, (tuple, list)):
        return "[" + ", ".join(map(show, x)) + "]"
    if isinstance(x, Interval):
        text = f"interval({fmt(x.lo)}, {fmt(x.hi)})"
        if x.approximate:
            text = "≈ " + text
        if x.guards:
            text += " where " + " and ".join(map(fmt, x.guards))
        return text
    if isinstance(x, Collection):
        return x.name + "(" + ", ".join(map(show, x.items)) + ")"
    if isinstance(x, Record):
        return x.type.name + show(x.fields)
    if isinstance(x, Family):
        return show({show(k): v for k, v in x.entries.items()})
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}: {show(v)}" for k, v in x.items()) + "}"
    if isinstance(x, range):
        return show(tuple(x))
    if isinstance(x, bool):
        return str(x).lower()
    if x is None:
        return "unavailable"
    if isinstance(x, sp.Basic):
        return fmt(x)
    if isinstance(x, (str, int, float)):
        return str(x)
    return getattr(x, "label", f"<{type(x).__name__}>")


def _compound_leaves(x):
    if isinstance(x, (Scalar, Interval)):
        yield x
    elif isinstance(x, tuple):
        for item in x:
            yield from _compound_leaves(item)
    elif isinstance(x, Collection):
        for item in x.items:
            yield from _compound_leaves(item)
    elif isinstance(x, Record):
        for val in x.fields.values():
            yield from _compound_leaves(val)
    elif isinstance(x, Family):
        for val in x.entries.values():
            yield from _compound_leaves(val)


def info(x):
    if not isinstance(x, Scalar):
        if isinstance(x, dict) and "trace" in x:
            return x["trace"]
        if isinstance(x, (tuple, Interval, Collection, Record, Family)):
            leaves = list(_compound_leaves(x))
            guards = []
            precisions = []
            unresolved = False
            approx = False
            symbolic = False
            for leaf in leaves:
                guards.extend(leaf.guards)
                if isinstance(leaf, Interval):
                    approx |= leaf.approximate
                    symbolic |= bool(leaf.lo.free_symbols or leaf.hi.free_symbols)
                else:
                    if leaf.trace.get("kind") == "unresolved":
                        unresolved = True
                    approx |= leaf.approximate
                    symbolic |= bool(leaf.term.free_symbols)
                    p = leaf.trace.get("precision")
                    if p is not None:
                        precisions.append(p)
            kind = (
                "unresolved"
                if unresolved
                else "approximate"
                if approx
                else "symbolic"
                if symbolic
                else "exact"
            )
            return {
                "kind": kind,
                "conditions": scalar(sp.And(*dict.fromkeys(guards))),
                "precision": min(precisions) if precisions else None,
                "reproducibility": {"sympy": sp.__version__},
            }
        return {"kind": "unresolved" if x is None else "exact"}
    kind = "approximate" if x.approximate else "symbolic" if x.term.free_symbols else "exact"
    return {
        "kind": kind,
        "conditions": scalar(sp.And(*x.guards)),
        "mode": "auto",
        "method": None,
        "precision": None,
        "error": None,
        "reason": None,
        "reproducibility": {"sympy": sp.__version__},
        **x.trace,
    }


def _same_rationals(exact, approx):
    """Check whether output rounding preserved every certified coordinate exactly."""
    if isinstance(exact, Family):
        return _same_rationals(exact.entries, approx.entries)
    if isinstance(exact, dict):
        return all(_same_rationals(value, approx[key]) for key, value in exact.items())
    if isinstance(exact, tuple):
        return all(_same_rationals(a, b) for a, b in zip(exact, approx))
    return exact.term == sp.Rational(approx.term)


def rounded(x, digits, at):
    if isinstance(x, tuple):
        return tuple(rounded(i, digits, at) for i in x)
    if isinstance(x, Family):
        return Family({k: rounded(v, digits, at) for k, v in x.entries.items()})
    if isinstance(x, dict) and "point" in x and "trace" in x:
        trace = x["trace"]
        discrete = trace.get("discrete", ())
        point = x["point"]
        if point is not None:
            point = {k: v if k in discrete else rounded(v, digits, at) for k, v in point.items()}
            if x.get("evidence") == "checked_certificate" and not _same_rationals(
                x["point"], point
            ):
                # A rounded incumbent may violate even a simple equality such as 3*x=1.
                trace = dict(trace)
                trace.update(
                    exactCertificate=trace.pop("certificate"),
                    exactPoint=x["point"],
                    roundedCandidate=point,
                    kind="approximate",
                    mode="numeric",
                    precision=digits,
                )
                return {
                    **x,
                    "trace": trace,
                    "status": "unknown",
                    "hasPoint": False,
                    "point": None,
                    "objectives": {},
                    "bound": None,
                    "gap": None,
                    "evidence": "candidate",
                    "diagnostics": "unmet guarantee verified, rounded candidate requires a fresh feasibility check",
                }
        return {
            **x,
            "point": point,
            "objectives": rounded(x["objectives"], digits, at),
            "bound": rounded(x["bound"], digits, at),
            "trace": {**trace, "kind": "approximate", "mode": "numeric", "precision": digits},
        }
    if isinstance(x, dict):
        return (
            {
                k: rounded(v, digits, at)
                if k in ("value", "objectives", "values", "point", "bound")
                else v
                for k, v in x.items()
            }
            if "trace" in x or "coverage" in x
            else {k: rounded(v, digits, at) for k, v in x.items()}
        )
    if isinstance(x, Collection):
        return replace(x, items=rounded(x.items, digits, at))
    if isinstance(x, Record):
        return Record(x.type, {k: rounded(v, digits, at) for k, v in x.fields.items()})
    if isinstance(x, Interval):
        lo = x.lo if x.lo.free_symbols else x.lo.evalf(digits)
        hi = x.hi if x.hi.free_symbols else x.hi.evalf(digits)
        changed = not x.lo.free_symbols or not x.hi.free_symbols
        return replace(x, lo=lo, hi=hi, approximate=x.approximate or changed)
    if (
        not isinstance(x, Scalar)
        or x.term in (sp.true, sp.false)
        or x.term.free_symbols
        or x.trace.get("kind") == "unresolved"
    ):
        return x
    if x.approximate:
        return x
    trace = {
        "method": "evalf",
        **x.trace,
        "kind": "approximate",
        "mode": "numeric",
        "precision": digits,
    }
    if trace.get("evidence") == "checked_exact":
        # The substitution was checked for the source, before rounding.
        trace["sourceEvidence"] = trace.pop("evidence")
        trace.pop("guarantee", None)
        trace["method"] = "evalf"
    return scalar(x.term.evalf(digits), x, trace=trace, at=at)
