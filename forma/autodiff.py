"""Forward-mode automatic differentiation (Taylor jets) and finite differences for pure programs."""

import math
from dataclasses import dataclass, replace
from itertools import product
from math import prod

import mpmath as mp
import sympy as sp

from .library import EFFECTS, REDUCTIONS, SPECIAL
from .operators import binary, build, compare, index, iterate, tensor
from .syntax import FormaError
from .types import ANY, REAL, Type, bind_args
from .values import (
    Builtin,
    Collection,
    Interval,
    Record,
    Scalar,
    checked_array,
    flatten,
    fmt,
    info,
    integer,
    map_values,
    rounded,
    scalar,
    shape,
    symbol,
    term,
    truth,
    typeof,
)

AD_FUNCS = {
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "exp",
    "log",
    "abs",
    "sqrt",
    "floor",
    "ceil",
}


class _DegenerateBoundary(Exception):
    """Raised when a branch boundary hits a zero derivative jet that needs higher order."""


@dataclass(frozen=True)
class Jet:
    """Truncated univariate Taylor series sum_{k=0}^{n} coeffs[k] * t^k."""

    coeffs: tuple
    depends: bool = False
    approx: bool = False
    guards: tuple = ()

    @property
    def order(self) -> int:
        return len(self.coeffs) - 1

    @property
    def c0(self):
        return self.coeffs[0]

    @staticmethod
    def const(val, order: int, approx: bool = False, guards: tuple = ()) -> "Jet":
        return Jet((val, *(sp.S.Zero,) * order), False, approx, guards)

    @staticmethod
    def seed(val, tangent, order: int, approx: bool = False, guards: tuple = ()) -> "Jet":
        dep = not _is_zero(tangent)
        if order == 0:
            return Jet((val,), dep, approx, guards)
        return Jet((val, tangent, *(sp.S.Zero,) * (order - 1)), dep, approx, guards)


def _is_zero(expr) -> bool:
    if expr.is_zero is not None:
        return expr.is_zero
    return sp.simplify(expr).is_zero is True


def _same_expr(a, b) -> bool:
    if a == b:
        return True
    try:
        diff = sp.simplify(a - b)
        return diff == 0
    except (TypeError, ValueError):
        return False


def _sign_of(expr, at, assumptions=()):
    """Return +1, -1, or 0 for a real expression, or raise E_UNDECIDED if symbolic."""
    if expr.is_zero is True:
        return 0
    if (expr > 0) is sp.true:
        return 1
    if (expr < 0) is sp.true:
        return -1
    if isinstance(expr, sp.Basic) and not expr.free_symbols:
        val = sp.simplify(expr)
        if val == 0:
            return 0
        if (val > 0) is sp.true:
            return 1
        if (val < 0) is sp.true:
            return -1
    if assumptions and isinstance(expr, sp.Basic):
        from .runtime import _assumptions_contradictory

        full = sp.And(*assumptions)
        if sp.refine(expr > 0, full) is sp.true:
            return 1
        if sp.refine(expr < 0, full) is sp.true:
            return -1
        if sp.refine(sp.Eq(expr, 0), full) is sp.true:
            return 0
        if _assumptions_contradictory(sp.And(full, expr <= 0)):
            return 1
        if _assumptions_contradictory(sp.And(full, expr >= 0)):
            return -1
        if _assumptions_contradictory(sp.And(full, sp.Ne(expr, 0))):
            return 0
    raise FormaError(at, "E_UNDECIDED", "A symbolic condition cannot decide control flow.")


def _as_jet(val, order: int, at) -> Jet:
    if isinstance(val, Jet):
        return val
    if isinstance(val, Scalar):
        t = term(val, at)
        if val.domain in ("Complex", "Imaginary") or t.is_real is False:
            raise FormaError(at, "E_TYPE", "Automatic differentiation requires real scalars.")
        return Jet.const(t, order, val.approximate, val.guards)
    raise FormaError(at, "E_TYPE", "Expected a real scalar in differentiable expression.")


def _primal_scalar(val) -> object:
    if isinstance(val, Jet):
        tr = {"kind": "approximate"} if val.approx else {}
        return Scalar(val.c0, val.guards, "Real" if val.depends else "", tr)
    if isinstance(val, tuple):
        return tuple(_primal_scalar(v) for v in val)
    if isinstance(val, Record):
        return Record(val.typ, {k: _primal_scalar(v) for k, v in val.fields.items()})
    if isinstance(val, Collection):
        return Collection(val.name, tuple(_primal_scalar(v) for v in val.items))
    return val


def _has_jet(val) -> bool:
    if isinstance(val, Jet):
        return True
    if isinstance(val, tuple):
        return any(_has_jet(v) for v in val)
    if isinstance(val, Record):
        return any(_has_jet(v) for v in val.fields.values())
    if isinstance(val, Collection):
        return any(_has_jet(v) for v in val.items)
    return False


def _attach_guards(val, guards, approx: bool, at):
    if not guards and not approx:
        return val
    if isinstance(val, Jet):
        return replace(
            val,
            approx=val.approx or approx,
            guards=tuple(dict.fromkeys((*val.guards, *guards))),
        )
    if isinstance(val, Scalar):
        tr = {**val.trace, "kind": "approximate"} if (approx and not val.approximate) else val.trace
        return scalar(val.term, val, guards=guards, domain=val.domain, trace=tr, at=at)
    if isinstance(val, tuple):
        return tuple(_attach_guards(v, guards, approx, at) for v in val)
    if isinstance(val, Record):
        return Record(
            val.typ, {k: _attach_guards(v, guards, approx, at) for k, v in val.fields.items()}
        )
    if isinstance(val, Collection):
        return Collection(val.name, tuple(_attach_guards(v, guards, approx, at) for v in val.items))
    return val


def _map_jets(fn, val):
    if isinstance(val, Jet):
        return fn(val)
    if isinstance(val, tuple):
        return tuple(_map_jets(fn, v) for v in val)
    return val


def _round_ad(val, digits: int, at):
    if isinstance(val, Jet):
        coeffs = []
        for c in val.coeffs:
            if c.free_symbols:
                raise FormaError(at, "E_UNDECIDED", "Cannot approximate a symbolic value.")
            coeffs.append(sp.N(c, digits))
        return replace(val, coeffs=tuple(coeffs), approx=True)
    if isinstance(val, tuple):
        return tuple(_round_ad(v, digits, at) for v in val)
    if isinstance(val, Record):
        return Record(val.typ, {k: _round_ad(v, digits, at) for k, v in val.fields.items()})
    if isinstance(val, Collection):
        return Collection(val.name, tuple(_round_ad(v, digits, at) for v in val.items))
    return rounded(val, digits, at)


def _merge_meta(a: Jet, b: Jet):
    return (
        a.depends or b.depends,
        a.approx or b.approx,
        tuple(dict.fromkeys((*a.guards, *b.guards))),
    )


def _jet_add(a: Jet, b: Jet) -> Jet:
    dep, approx, guards = _merge_meta(a, b)
    return Jet(tuple(x + y for x, y in zip(a.coeffs, b.coeffs)), dep, approx, guards)


def _jet_sub(a: Jet, b: Jet) -> Jet:
    dep, approx, guards = _merge_meta(a, b)
    return Jet(tuple(x - y for x, y in zip(a.coeffs, b.coeffs)), dep, approx, guards)


def _jet_neg(a: Jet) -> Jet:
    return Jet(tuple(-x for x in a.coeffs), a.depends, a.approx, a.guards)


def _jet_mul(a: Jet, b: Jet) -> Jet:
    dep, approx, guards = _merge_meta(a, b)
    n = a.order
    out = []
    for k in range(n + 1):
        out.append(sum((a.coeffs[j] * b.coeffs[k - j] for j in range(k + 1)), sp.S.Zero))
    return Jet(tuple(out), dep, approx, guards)


def _jet_div(a: Jet, b: Jet, at) -> Jet:
    if _is_zero(b.c0):
        raise FormaError(at, "E_DOMAIN", "Division by zero during differentiation.")
    dep, approx, guards = _merge_meta(a, b)
    if b.c0.is_zero is None:
        guards = (*guards, sp.Ne(b.c0, 0))
    n = a.order
    c = [a.coeffs[0] / b.coeffs[0]]
    for k in range(1, n + 1):
        acc = a.coeffs[k] - sum((b.coeffs[j] * c[k - j] for j in range(1, k + 1)), sp.S.Zero)
        c.append(acc / b.coeffs[0])
    return Jet(tuple(c), dep, approx, guards)


def _jet_pow_int(a: Jet, exp_int: int, at) -> Jet:
    n = a.order
    if exp_int == 0:
        if _is_zero(a.c0):
            raise FormaError(at, "E_DOMAIN", "Zero to the zero power is undefined.")
        return Jet.const(sp.S.One, n, a.approx, (*a.guards, sp.Ne(a.c0, 0)))
    if exp_int < 0:
        return _jet_div(Jet.const(sp.S.One, n, a.approx), _jet_pow_int(a, -exp_int, at), at)
    res = Jet.const(sp.S.One, n, a.approx, a.guards)
    base = a
    k = exp_int
    while k > 0:
        if k & 1:
            res = _jet_mul(res, base)
        k >>= 1
        if k:
            base = _jet_mul(base, base)
    return res


def _jet_exp(a: Jet) -> Jet:
    n = a.order
    c = [sp.exp(a.coeffs[0])]
    for k in range(1, n + 1):
        acc = sum((j * a.coeffs[j] * c[k - j] for j in range(1, k + 1)), sp.S.Zero)
        c.append(acc / k)
    return Jet(tuple(c), a.depends, a.approx, a.guards)


def _jet_log(a: Jet, at, assumptions=()) -> Jet:
    if _sign_of(a.c0, at, assumptions) <= 0:
        raise FormaError(at, "E_DOMAIN", "Logarithm requires a strictly positive argument.")
    n = a.order
    c = [sp.log(a.coeffs[0])]
    for k in range(1, n + 1):
        acc = sum((j * c[j] * a.coeffs[k - j] for j in range(1, k)), sp.S.Zero)
        c.append((a.coeffs[k] - acc / k) / a.coeffs[0])
    return Jet(tuple(c), a.depends, a.approx, a.guards)


def _jet_sqrt(a: Jet, at, assumptions=()) -> Jet:
    sgn = _sign_of(a.c0, at, assumptions)
    if sgn < 0:
        raise FormaError(at, "E_DOMAIN", "Square root requires a nonnegative argument.")
    n = a.order
    if sgn == 0:
        if a.depends:
            raise FormaError(at, "E_DOMAIN", "Square root is not differentiable at zero.")
        return Jet.const(sp.S.Zero, n, a.approx, a.guards)
    c = [sp.sqrt(a.coeffs[0])]
    two_c0 = 2 * c[0]
    for k in range(1, n + 1):
        acc = sum((c[j] * c[k - j] for j in range(1, k)), sp.S.Zero)
        c.append((a.coeffs[k] - acc) / two_c0)
    return Jet(tuple(c), a.depends, a.approx, a.guards)


def _jet_sin_cos(a: Jet) -> tuple[Jet, Jet]:
    n = a.order
    s = [sp.sin(a.coeffs[0])]
    c = [sp.cos(a.coeffs[0])]
    for k in range(1, n + 1):
        s_acc = sum((j * a.coeffs[j] * c[k - j] for j in range(1, k + 1)), sp.S.Zero)
        c_acc = sum((j * a.coeffs[j] * s[k - j] for j in range(1, k + 1)), sp.S.Zero)
        s.append(s_acc / k)
        c.append(-c_acc / k)
    return (
        Jet(tuple(s), a.depends, a.approx, a.guards),
        Jet(tuple(c), a.depends, a.approx, a.guards),
    )


def _jet_sinh_cosh(a: Jet) -> tuple[Jet, Jet]:
    n = a.order
    s = [sp.sinh(a.coeffs[0])]
    c = [sp.cosh(a.coeffs[0])]
    for k in range(1, n + 1):
        s_acc = sum((j * a.coeffs[j] * c[k - j] for j in range(1, k + 1)), sp.S.Zero)
        c_acc = sum((j * a.coeffs[j] * s[k - j] for j in range(1, k + 1)), sp.S.Zero)
        s.append(s_acc / k)
        c.append(c_acc / k)
    return (
        Jet(tuple(s), a.depends, a.approx, a.guards),
        Jet(tuple(c), a.depends, a.approx, a.guards),
    )


def _jet_deriv(a: Jet) -> Jet:
    """Derivative jet a'(t) of order a.order - 1."""
    if a.order == 0:
        return Jet((), a.depends, a.approx, a.guards)
    return Jet(
        tuple((k + 1) * a.coeffs[k + 1] for k in range(a.order)), a.depends, a.approx, a.guards
    )


def _jet_integrate_from(c0, djet: Jet, depends: bool, approx: bool, guards: tuple) -> Jet:
    coeffs = [c0]
    for k, dk in enumerate(djet.coeffs, 1):
        coeffs.append(dk / k)
    return Jet(tuple(coeffs), depends, approx, guards)


def _jet_atan(a: Jet, at) -> Jet:
    if a.order == 0:
        return Jet((sp.atan(a.c0),), a.depends, a.approx, a.guards)
    a_sub = Jet(a.coeffs[:-1], a.depends, a.approx, a.guards)
    one = Jet.const(sp.S.One, a.order - 1, a.approx)
    denom = _jet_add(one, _jet_mul(a_sub, a_sub))
    d = _jet_div(_jet_deriv(a), denom, at)
    return _jet_integrate_from(sp.atan(a.c0), d, a.depends, a.approx, a.guards)


def _jet_asin(a: Jet, at, assumptions=()) -> Jet:
    lo = _sign_of(a.c0 + 1, at, assumptions)
    hi = _sign_of(1 - a.c0, at, assumptions)
    if lo < 0 or hi < 0:
        raise FormaError(at, "E_DOMAIN", "asin/acos requires an argument in [-1, 1].")
    if lo == 0 or hi == 0:
        if a.depends:
            raise FormaError(at, "E_DOMAIN", "asin/acos is not differentiable at ±1.")
        return Jet.const(sp.asin(a.c0), a.order, a.approx, a.guards)
    if a.order == 0:
        return Jet((sp.asin(a.c0),), a.depends, a.approx, a.guards)
    a_sub = Jet(a.coeffs[:-1], a.depends, a.approx, a.guards)
    one = Jet.const(sp.S.One, a.order - 1, a.approx)
    denom = _jet_sqrt(_jet_sub(one, _jet_mul(a_sub, a_sub)), at, assumptions)
    d = _jet_div(_jet_deriv(a), denom, at)
    return _jet_integrate_from(sp.asin(a.c0), d, a.depends, a.approx, a.guards)


def _jet_acos(a: Jet, at, assumptions=()) -> Jet:
    half_pi = Jet.const(sp.pi / 2, a.order, a.approx)
    return _jet_sub(half_pi, _jet_asin(a, at, assumptions))


def _jet_pow(a: Jet, b: Jet, at, assumptions=()) -> Jet:
    if b.approx or b.guards:
        a = replace(a, approx=a.approx or b.approx, guards=(*a.guards, *b.guards))
    if not b.depends and isinstance(b.c0, sp.Integer):
        return _jet_pow_int(a, int(b.c0), at)
    if not b.depends and isinstance(b.c0, sp.Rational) and b.c0.q == 2:
        return _jet_pow_int(_jet_sqrt(a, at, assumptions), int(b.c0.p), at)
    sgn = _sign_of(a.c0, at, assumptions)
    if sgn > 0:
        return _jet_exp(_jet_mul(b, _jet_log(a, at, assumptions)))
    if sgn < 0 and not b.depends and isinstance(b.c0, sp.Rational) and b.c0.q % 2:
        # Forma takes the real odd root on negative inputs.
        magnitude = _jet_exp(_jet_mul(b, _jet_log(_jet_neg(a), at, assumptions)))
        return _jet_neg(magnitude) if b.c0.p % 2 else magnitude
    if sgn == 0 and not a.depends and not b.depends and _sign_of(b.c0, at, assumptions) > 0:
        return Jet.const(sp.S.Zero, a.order, a.approx or b.approx, (*a.guards, *b.guards))
    raise FormaError(at, "E_DOMAIN", "Power is not real-differentiable at this point.")


def _jet_limit_sign(jet: Jet, side: int, at, assumptions=()):
    """Sign of jet(t) as t -> 0^side when jet.c0 == 0."""
    for k in range(1, len(jet.coeffs)):
        ck = jet.coeffs[k]
        if not _is_zero(ck):
            val = ck if (side > 0 or k % 2 == 0) else -ck
            return _sign_of(val, at, assumptions)
    raise _DegenerateBoundary()


class _ADCell:
    def __init__(self, value, typ):
        self.value = value
        self.typ = typ


def _ad_typeof(val):
    if isinstance(val, Jet):
        base = REAL if val.depends else typeof(Scalar(val.c0, val.guards, "", {}))
        return Type("Approx", (base,)) if val.approx else base
    if isinstance(val, tuple):
        return typeof(_primal_scalar(val))
    return typeof(val)


class _ADRunner:
    """Pure Forma AST evaluator propagating univariate Taylor jets with boundary tracking."""

    def __init__(self, engine, order: int, side: int = 0):
        self.engine = engine
        self.order = order
        self.side = side
        self.hit_boundary = False
        self.conditions = []

    def decide(self, test, at):
        if isinstance(test, Scalar) and (test.guards or test.approximate):
            self.conditions.append(test)
        choice = truth(test, at, True)
        if choice is not None:
            return choice
        if self.engine.assumptions and isinstance(test, Scalar):
            from .runtime import _assumptions_contradictory

            full = sp.And(*self.engine.assumptions)
            refined = sp.refine(test.term, full)
            if refined in (sp.true, sp.false):
                return refined is sp.true
            if _assumptions_contradictory(sp.And(full, sp.Not(test.term))):
                return True
            if _assumptions_contradictory(sp.And(full, test.term)):
                return False
        return truth(test, at)

    def _enforce(self, value, typ, at, env):
        from .runtime import enforce

        if isinstance(value, Jet):
            tr = {"kind": "approximate"} if value.approx else {}
            primal = Scalar(value.c0, value.guards, "Real" if value.depends else "", tr)
            enforce(primal, typ, at, env)
            return value
        if _has_jet(value):
            enforce(_primal_scalar(value), typ, at, env)
            return value
        return enforce(value, typ, at, env)

    def _compare_jet(self, op: str, lhs, rhs, at):
        if op == "in":
            if isinstance(rhs, Interval):
                tr = {"kind": "approximate"} if rhs.approximate else {}
                lo = Scalar(rhs.lo, rhs.guards, "", tr)
                hi = Scalar(rhs.hi, rhs.guards, "", tr)
                c_lo = self._compare_jet(">=", lhs, lo, at)
                c_hi = self._compare_jet("<=", lhs, hi, at)
                return scalar(sp.And(c_lo.term, c_hi.term), c_lo, c_hi, at=at)
            if isinstance(rhs, (tuple, Collection, range)):
                checks = [self._compare_jet("=", lhs, v, at) for v in iterate(rhs, at, False)]
                if not checks:
                    return scalar(sp.false)
                return scalar(sp.Or(*(c.term for c in checks)), *checks, at=at)
            raise FormaError(at, "E_TYPE", "Membership requires an interval or finite collection.")
        if op in ("=", "!=") and isinstance(lhs, tuple) and isinstance(rhs, tuple):
            if len(lhs) != len(rhs):
                return scalar(sp.false if op == "=" else sp.true)
            pairs = [self._compare_jet("=", x, y, at) for x, y in zip(lhs, rhs)]
            eq = sp.And(*(p.term for p in pairs))
            return scalar(eq if op == "=" else ~eq, *pairs, at=at)
        a = _as_jet(lhs, self.order, at)
        b = _as_jet(rhs, self.order, at)
        diff = _jet_sub(a, b)
        assumptions = self.engine.assumptions
        sgn = _sign_of(diff.c0, at, assumptions)
        if sgn == 0 and diff.depends:
            self.hit_boundary = True
            if self.side != 0:
                sgn = _jet_limit_sign(diff, self.side, at, assumptions)
        if op == "<":
            res = sgn < 0
        elif op == "<=":
            res = sgn <= 0
        elif op == ">":
            res = sgn > 0
        elif op == ">=":
            res = sgn >= 0
        elif op == "=":
            res = sgn == 0
        elif op == "!=":
            res = sgn != 0
        else:
            raise FormaError(at, "E_UNSUPPORTED", f"Unsupported comparison {op} in autodiff.")
        tr = {"kind": "approximate"} if diff.approx else {}
        return scalar(sp.true if res else sp.false, guards=diff.guards, trace=tr, at=at)

    def _binary(self, op: str, left, right, at):
        if op in ("and", "or"):
            return binary(op, left, right, at)
        if not (_has_jet(left) or _has_jet(right)):
            return binary(op, left, right, at)
        if op in (".*", ".^", "./"):
            base_op = op[1:]
            return self._elementwise(base_op, left, right, at)
        if isinstance(left, tuple) and isinstance(right, tuple):
            if op in ("+", "-"):
                if shape(left) != shape(right):
                    raise FormaError(at, "E_SHAPE", "Array shapes must match.")
                return tuple(self._binary(op, x, y, at) for x, y in zip(left, right))
            if op == "*":
                return self._matmul(left, right, at)
            raise FormaError(at, "E_TYPE", f"Unsupported array operator {op}.")
        if isinstance(left, tuple) or isinstance(right, tuple):
            if (
                op == "^"
                and isinstance(left, tuple)
                and len(shape(left)) == 2
                and shape(left)[0] == shape(left)[1]
            ):
                if _has_jet(right):
                    raise FormaError(at, "E_TYPE", "Matrix power requires an exact integer exponent.")
                return self._matrix_pow(left, integer(right, at), at)
            if op == "*":
                arr, sc = (left, right) if isinstance(left, tuple) else (right, left)
                return tuple(self._binary("*", x, sc, at) for x in arr)
            if op == "/" and isinstance(left, tuple):
                return tuple(self._binary("/", x, right, at) for x in left)
            raise FormaError(at, "E_TYPE", f"Unsupported operand types for {op}.")
        a = _as_jet(left, self.order, at)
        b = _as_jet(right, self.order, at)
        if op == "+":
            return _jet_add(a, b)
        if op == "-":
            return _jet_sub(a, b)
        if op == "*":
            return _jet_mul(a, b)
        if op == "/":
            return _jet_div(a, b, at)
        if op == "^":
            return _jet_pow(a, b, at, self.engine.assumptions)
        raise FormaError(at, "E_UNSUPPORTED", f"Unsupported operator {op} in autodiff.")

    def _matrix_inv(self, mat, at):
        """Exact Taylor jet of A(t)^(-1) via A_0 X_k = -sum_{j=1}^k A_j X_{k-j}."""
        size = len(mat)
        jets = tuple(tuple(_as_jet(c, self.order, at) for c in row) for row in mat)
        depends = any(c.depends for row in jets for c in row)
        approx = any(c.approx for row in jets for c in row)
        guards = tuple(dict.fromkeys(g for row in jets for c in row for g in c.guards))
        if size == 0:
            return ()
        a_mats = [
            sp.Matrix([[jets[i][j].coeffs[k] for j in range(size)] for i in range(size)])
            for k in range(self.order + 1)
        ]
        det0 = a_mats[0].det()
        if _is_zero(det0):
            raise FormaError(at, "E_DOMAIN", "A negative matrix power needs an inverse.")
        if det0.is_zero is None:
            guards = tuple(dict.fromkeys((*guards, sp.Ne(det0, 0))))
        try:
            x0 = a_mats[0].inv()
        except (ValueError, ZeroDivisionError) as exc:
            raise FormaError(at, "E_DOMAIN", "A negative matrix power needs an inverse.") from exc
        xs = [x0]
        for k in range(1, self.order + 1):
            self.engine.tick(at)
            acc = sp.zeros(size, size)
            for j in range(1, k + 1):
                acc += a_mats[j] * xs[k - j]
            xs.append(-x0 * acc)
        return tuple(
            tuple(
                Jet(tuple(xs[k][i, j] for k in range(self.order + 1)), depends, approx, guards)
                for j in range(size)
            )
            for i in range(size)
        )

    def _matrix_pow(self, mat, exp_int: int, at):
        size = len(mat)
        if exp_int == 0:
            jets = tuple(tuple(_as_jet(c, self.order, at) for c in row) for row in mat)
            approx = any(c.approx for row in jets for c in row)
            guards = tuple(dict.fromkeys(g for row in jets for c in row for g in c.guards))
            return tuple(
                tuple(
                    Jet.const(sp.S.One if i == j else sp.S.Zero, self.order, approx, guards)
                    for j in range(size)
                )
                for i in range(size)
            )
        if exp_int < 0:
            return self._matrix_pow(self._matrix_inv(mat, at), -exp_int, at)
        res = None
        base = mat
        k = exp_int
        while k > 0:
            self.engine.tick(at)
            if k & 1:
                res = base if res is None else self._matmul(res, base, at)
            k >>= 1
            if k:
                base = self._matmul(base, base, at)
        return res

    def _linear_solve(self, a, b, at):
        """Implicitly differentiate A(t) x(t) = b(t) via A_0 x_k = b_k - sum_{j=1}^k A_j x_{k-j}."""
        sa = shape(a)
        if len(sa) != 2:
            raise FormaError(at, "E_SHAPE", "Expected a matrix.")
        m, ncols = sa
        if shape(b) != (m,):
            raise FormaError(at, "E_SHAPE", "One right-hand side entry per equation is required.")
        if m != ncols:
            return {"status": "unresolved"}
        a_jets = tuple(tuple(_as_jet(c, self.order, at) for c in row) for row in a)
        b_jets = tuple(_as_jet(c, self.order, at) for c in b)
        a_mats = [
            sp.Matrix([[a_jets[i][j].coeffs[k] for j in range(m)] for i in range(m)])
            for k in range(self.order + 1)
        ]
        b_vecs = [
            sp.Matrix([b_jets[i].coeffs[k] for i in range(m)]) for k in range(self.order + 1)
        ]
        det0 = a_mats[0].det()
        if _is_zero(det0):
            if (
                not any(c.depends for row in a_jets for c in row)
                and not a_mats[0].free_symbols
                and not b_vecs[0].free_symbols
            ):
                vs = [sp.Dummy(f"t{i + 1}") for i in range(m)]
                if sp.linsolve((a_mats[0], b_vecs[0]), vs) is sp.EmptySet:
                    return {"status": "inconsistent"}
            return {"status": "unresolved"}
        try:
            a0_inv = a_mats[0].inv()
        except (ValueError, ZeroDivisionError):
            return {"status": "unresolved"}
        xs = [a0_inv * b_vecs[0]]
        for k in range(1, self.order + 1):
            self.engine.tick(at)
            rhs = b_vecs[k]
            for j in range(1, k + 1):
                rhs = rhs - a_mats[j] * xs[k - j]
            xs.append(a0_inv * rhs)
        depends = any(c.depends for row in a_jets for c in row) or any(c.depends for c in b_jets)
        approx = any(c.approx for row in a_jets for c in row) or any(c.approx for c in b_jets)
        guards = tuple(
            dict.fromkeys(
                [
                    *(g for row in a_jets for c in row for g in c.guards),
                    *(g for c in b_jets for g in c.guards),
                    *((sp.Ne(det0, 0),) if det0.is_zero is None else ()),
                ]
            )
        )
        sol = tuple(
            Jet(tuple(xs[k][i, 0] for k in range(self.order + 1)), depends, approx, guards)
            for i in range(m)
        )
        return {"status": "unique", "solution": sol}

    def _contract(self, a, b, ax_arg, ay_arg, at):
        if _has_jet(ax_arg) or _has_jet(ay_arg):
            raise FormaError(at, "E_TYPE", "Contraction axes must be exact integers.")
        xs, ys = shape(a), shape(b)

        def axes(dims, indices):
            result = [integer(i, at) - 1 for i in indices]
            if len(set(result)) != len(result) or any(i < 0 or i >= len(dims) for i in result):
                raise FormaError(at, "E_SHAPE", "Invalid contraction axes.")
            return result

        ax, ay = axes(xs, ax_arg), axes(ys, ay_arg)
        ext = [xs[i] for i in ax]
        if ext != [ys[i] for i in ay]:
            raise FormaError(at, "E_SHAPE", "Contraction extents differ.")
        remaining = [
            d for ds, axis in ((xs, ax), (ys, ay)) for i, d in enumerate(ds) if i not in axis
        ]

        def element(free):
            acc = Jet.const(sp.S.Zero, self.order)
            for keys in product(*(range(d) for d in ext)):
                self.engine.tick(at)
                it = iter(free)

                def get(v, dims, axis, it=it, keys=keys):
                    for i in range(len(dims)):
                        v = v[keys[axis.index(i)] if i in axis else next(it)]
                    return v

                term_val = self._binary("*", get(a, xs, ax), get(b, ys, ay), at)
                acc = self._binary("+", acc, term_val, at)
            return acc

        return build(remaining, element)

    def _elementwise(self, op: str, left, right, at):
        if isinstance(left, tuple) and isinstance(right, tuple):
            if shape(left) != shape(right):
                raise FormaError(at, "E_SHAPE", "Array shapes must match.")
            return tuple(self._elementwise(op, x, y, at) for x, y in zip(left, right))
        if isinstance(left, tuple):
            return tuple(self._elementwise(op, x, right, at) for x in left)
        if isinstance(right, tuple):
            return tuple(self._elementwise(op, left, y, at) for y in right)
        return self._binary(op, left, right, at)

    def _matmul(self, a, b, at):
        sa, sb = shape(a), shape(b)
        if len(sa) == 2 and len(sb) == 1:
            if sa[1] != sb[0]:
                raise FormaError(at, "E_SHAPE", "Matrix-vector dimensions do not match.")
            return tuple(self._dot(row, b, at) for row in a)
        if len(sa) == 2 and len(sb) == 2:
            if sa[1] != sb[0]:
                raise FormaError(at, "E_SHAPE", "Matrix dimensions do not match.")
            cols = tuple(tuple(b[i][j] for i in range(sb[0])) for j in range(sb[1]))
            return tuple(tuple(self._dot(row, col, at) for col in cols) for row in a)
        raise FormaError(at, "E_SHAPE", "Unsupported array multiplication shape.")

    def _dot(self, a, b, at):
        if not isinstance(a, tuple) or not isinstance(b, tuple) or len(a) != len(b):
            raise FormaError(at, "E_SHAPE", "dot expects equal-length vectors.")
        acc = Jet.const(sp.S.Zero, self.order)
        for x, y in zip(a, b):
            acc = self._binary("+", acc, self._binary("*", x, y, at), at)
        return acc

    def eval(self, n, env):
        self.engine.tick(n.at)
        at, k, a, name = n.at, n.tag, n.args, n.value
        if k == "number":
            return scalar(sp.Rational(name))
        if k == "string":
            return name
        if k in ("true", "false"):
            return scalar(k == "true")
        if k == "name":
            v = env[name]
            return (
                v.value
                if isinstance(v, _ADCell)
                else (v.value if hasattr(v, "typ") and hasattr(v, "value") else v)
            )
        if k == "symbol":
            for p in a:
                typ = self.engine.graph[id(p)].type
                env[p.value] = symbol(p.value, typ.name if typ != ANY else "")
            return None
        if k == "def" and a[0] is None or k == "var":
            value = self.eval(a[-1], env)
            typ = self.engine.graph[id(a[-1])].type
            if a[-2]:
                typ = self.engine.graph[id(n)].declared
                self._enforce(value, typ, at, env)
            if k == "var":
                cell_typ = _ad_typeof(value) if typ == ANY else typ
                env[name] = _ADCell(value, cell_typ)
            else:
                env[name] = value
            return None
        if k in ("def", "fn"):
            from .runtime import Closure

            fn = Closure(
                n,
                dict(env),
                self.engine.graph[id(n)].declared if name else self.engine.graph[id(n)].type,
            )
            if not name:
                return fn
            fn.env[name] = fn
            env[name] = fn
            return None
        if k == "proc":
            raise FormaError(at, "E_EFFECT", "Procedures cannot be differentiated.")
        if k == "block":
            local = dict(env)
            result = None
            for stmt in a:
                result = self.eval(stmt, local)
            return result
        if k == "update":
            cell = env[name]
            cell.value = self._enforce(self.eval(a[0], env), cell.typ, at, env)
            return None
        if k in ("for", "collect"):
            binder, body = a if k == "for" else a[::-1]
            values = iterate(self.eval(binder.args[0], env), at)
            results = (self.eval(body, {**env, binder.value: i}) for i in values)
            if k == "collect":
                return checked_array(results, at)
            for _ in results:
                pass
            return None
        if k == "while":
            while self.decide(self.eval(a[0], env), at):
                self.eval(a[1], env)
            return None
        if k == "if":
            test = self.eval(a[0], env)
            choice = self.decide(test, at)
            return self.eval(a[1] if choice else a[2], env)
        if k == "assuming":
            pred = self.eval(a[0], env)
            choice = truth(pred, at, True)
            if choice is None and self.engine.assumptions and isinstance(pred, Scalar):
                from .runtime import _assumptions_contradictory

                full = sp.And(*self.engine.assumptions)
                refined = sp.refine(pred.term, full)
                if refined in (sp.true, sp.false):
                    choice = refined is sp.true
                elif _assumptions_contradictory(sp.And(full, sp.Not(pred.term))):
                    choice = True
                elif _assumptions_contradictory(sp.And(full, pred.term)):
                    choice = False
            if choice is False:
                raise FormaError(at, "E_CONFLICT", "Assumption violated at evaluation point.")
            if choice is True:
                res = self.eval(a[1], env)
                if isinstance(pred, Scalar):
                    return _attach_guards(res, pred.guards, pred.approximate, at)
                return res
            from .runtime import _assumptions_contradictory

            p = sp.And(*pred.guards, term(pred, at))
            prev = self.engine.assumptions
            self.engine.assumptions = (*prev, p)
            try:
                if _assumptions_contradictory(sp.And(*self.engine.assumptions)):
                    raise FormaError(at, "E_CONFLICT", "Contradictory assumptions.")
                res = self.eval(a[1], env)
                return _attach_guards(res, (p,), pred.approximate, at)
            finally:
                self.engine.assumptions = prev
        if k == "unary":
            x = self.eval(a[0], env)
            if name == "not":
                return scalar(sp.Not(term(x, at)), x, at=at)
            if name == "+":
                return x
            return self._binary("*", scalar(-1), x, at)
        if k == "binary":
            x = self.eval(a[0], env)
            if name in ("and", "or"):
                test = truth(x, at, True)
                if test is (name == "or"):
                    return x
                y = self.eval(a[1], env)
                return binary(name, x, y, at)
            return self._binary(name, x, self.eval(a[1], env), at)
        if k == "compare":
            x = self.eval(a[0], env)
            tests = []
            for op, item in zip(name.split(), a[1:]):
                y = self.eval(item, env)
                if _has_jet(x) or _has_jet(y):
                    tests.append(self._compare_jet(op, x, y, at))
                else:
                    tests.append(compare(op, x, y, at))
                x = y
            if len(tests) == 1:
                return tests[0]
            return scalar(sp.And(*(t.term for t in tests)), *tests, at=at)
        if k == "array":
            return checked_array((self.eval(i, env) for i in a), at)
        if k == "index":
            target = self.eval(a[0], env)
            idxs = [self.eval(i, env) for i in a[1:]]
            if any(_has_jet(i) for i in idxs):
                raise FormaError(at, "E_TYPE", "Differentiated values cannot be used as indices.")
            return index(target, idxs, at)
        if k == "field":
            obj = self.eval(a[0], env)
            fields = obj.fields if isinstance(obj, Record) else obj
            if not isinstance(fields, dict) or name not in fields:
                raise FormaError(at, "E_FIELD", f"Field {name} is unavailable.")
            return fields[name]
        if k == "call":
            fn = self.eval(a[0], env)
            pos = [v for v in a[1:] if v.tag != "option"]
            kw = {v.value: v.args[0] for v in a[1:] if v.tag == "option"}
            if isinstance(fn, Builtin) and fn.name in SPECIAL:
                return self._special(fn.name, pos, kw, at, env)
            return self.apply(
                fn,
                [self.eval(v, env) for v in pos],
                {key: self.eval(v, env) for key, v in kw.items()},
                at,
            )
        raise FormaError(
            at, "E_UNSUPPORTED", f"Unsupported syntax {k} in automatic differentiation."
        )

    def _eval_sympy_jet(self, expr, mapping: dict, at) -> Jet:
        """Evaluate a SymPy expression with symbol -> Jet substitutions via Taylor jets."""
        if expr in mapping:
            return mapping[expr]
        if not isinstance(expr, sp.Basic) or not (expr.free_symbols & set(mapping)):
            return Jet.const(sp.sympify(expr), self.order)
        if isinstance(expr, sp.Add):
            acc = self._eval_sympy_jet(expr.args[0], mapping, at)
            for item in expr.args[1:]:
                acc = _jet_add(acc, self._eval_sympy_jet(item, mapping, at))
            return acc
        if isinstance(expr, sp.Mul):
            acc = self._eval_sympy_jet(expr.args[0], mapping, at)
            for item in expr.args[1:]:
                acc = _jet_mul(acc, self._eval_sympy_jet(item, mapping, at))
            return acc
        if isinstance(expr, sp.Pow):
            base = self._eval_sympy_jet(expr.base, mapping, at)
            exp = self._eval_sympy_jet(expr.exp, mapping, at)
            return _jet_pow(base, exp, at, self.engine.assumptions)
        sympy_unary = {
            sp.sin: "sin",
            sp.cos: "cos",
            sp.tan: "tan",
            sp.asin: "asin",
            sp.acos: "acos",
            sp.atan: "atan",
            sp.sinh: "sinh",
            sp.cosh: "cosh",
            sp.tanh: "tanh",
            sp.exp: "exp",
            sp.log: "log",
            sp.Abs: "abs",
            sp.floor: "floor",
            sp.ceiling: "ceil",
        }
        if expr.func in sympy_unary:
            arg = self._eval_sympy_jet(expr.args[0], mapping, at)
            return self._builtin(sympy_unary[expr.func], [arg], {}, at)
        if isinstance(expr, (sp.Max, sp.Min)):
            op = ">" if isinstance(expr, sp.Max) else "<"
            best = self._eval_sympy_jet(expr.args[0], mapping, at)
            for item in expr.args[1:]:
                cand = self._eval_sympy_jet(item, mapping, at)
                if self.decide(self._compare_jet(op, cand, best, at), at):
                    best = cand
            return best
        if isinstance(expr, sp.Piecewise):
            for val_expr, cond in expr.args:
                if cond is sp.true or cond is True:
                    return self._eval_sympy_jet(val_expr, mapping, at)
                decided = self._eval_sympy_bool_jet(cond, mapping, at, allow_symbolic=False)
                if decided is sp.true:
                    return self._eval_sympy_jet(val_expr, mapping, at)
            raise FormaError(at, "E_DOMAIN", "Piecewise expression is undefined at this point.")
        raise FormaError(
            at, "E_UNSUPPORTED", f"Unsupported symbolic form {expr.func.__name__} in autodiff."
        )

    def _eval_sympy_bool_jet(self, cond, mapping: dict, at, allow_symbolic: bool = True):
        if cond in (sp.true, True):
            return sp.true
        if cond in (sp.false, False):
            return sp.false
        if isinstance(cond, sp.And):
            parts = []
            for arg in cond.args:
                r = self._eval_sympy_bool_jet(arg, mapping, at, allow_symbolic)
                if r is sp.false:
                    return sp.false
                if r is not sp.true:
                    parts.append(r)
            return sp.And(*parts) if parts else sp.true
        if isinstance(cond, sp.Or):
            parts = []
            for arg in cond.args:
                r = self._eval_sympy_bool_jet(arg, mapping, at, allow_symbolic)
                if r is sp.true:
                    return sp.true
                if r is not sp.false:
                    parts.append(r)
            return sp.Or(*parts) if parts else sp.false
        if isinstance(cond, sp.Not):
            r = self._eval_sympy_bool_jet(cond.args[0], mapping, at, allow_symbolic)
            if r is sp.true:
                return sp.false
            if r is sp.false:
                return sp.true
            return sp.Not(r)
        rel_ops = {
            sp.Equality: "=",
            sp.Unequality: "!=",
            sp.LessThan: "<=",
            sp.GreaterThan: ">=",
            sp.StrictLessThan: "<",
            sp.StrictGreaterThan: ">",
        }
        if cond.func in rel_ops:
            lhs = self._eval_sympy_jet(cond.lhs, mapping, at)
            rhs = self._eval_sympy_jet(cond.rhs, mapping, at)
            try:
                res = self._compare_jet(rel_ops[cond.func], lhs, rhs, at)
                return res.term
            except FormaError as exc:
                if allow_symbolic and exc.code == "E_UNDECIDED":
                    primal = {k: v.c0 for k, v in mapping.items()}
                    return cond.subs(primal, simultaneous=True)
                raise
        primal = {k: v.c0 for k, v in mapping.items()}
        return cond.subs(primal, simultaneous=True)

    def _special(self, name, pos, kw, at, env):
        if name in ("typeOf", "check"):
            judgment = self.engine.graph[id(pos[0])]
            typ = judgment.type
            if name == "typeOf":
                return str(typ)
            return {"type": str(typ), "obligations": judgment.guards, "effects": judgment.effects}
        if name in ("exact", "numeric"):
            if self.engine.mode not in ("auto", name):
                raise FormaError(at, "E_MODE", "Cannot mix exact and numeric contexts.")
            old = self.engine.mode, self.engine.digits
            if "digits" in kw:
                d_val = self.eval(kw["digits"], env)
                if _has_jet(d_val):
                    raise FormaError(at, "E_TYPE", "digits must be an exact integer.")
                self.engine.digits = integer(d_val, at)
                if not 1 <= self.engine.digits <= 1000:
                    raise FormaError(at, "E_ARG", "Use 1 to 1000 significant digits.")
            self.engine.mode = name
            try:
                v = self.eval(pos[0], env)
                if name == "exact":
                    if any(
                        (isinstance(i, Jet) and i.approx) or (isinstance(i, Scalar) and i.approximate)
                        for i in flatten(v)
                    ):
                        raise FormaError(at, "E_INEXACT", "An approximation cannot be made exact.")
                    return v
                return _round_ad(v, self.engine.digits, at)
            finally:
                self.engine.mode, self.engine.digits = old
        if name == "subst":
            from .runtime import reduce_hyperbolic_logs

            value = self.eval(pos[0], env)
            pairs = {}
            sources = []
            for pair in pos[1:]:
                x, y = (self.eval(v, env) for v in pair.args)
                key = term(x, at)
                if not key.is_Symbol or key in pairs:
                    raise FormaError(at, "E_ARG", "Each replacement needs a distinct symbol.")
                if isinstance(x, Scalar) and x.domain:
                    self._enforce(y, Type(x.domain), at, env)
                pairs[key] = y
                sources.append(y)
            has_jet_rhs = any(_has_jet(v) for v in pairs.values())
            if not has_jet_rhs and not _has_jet(value):
                sym_pairs = {k: term(v, at) for k, v in pairs.items()}

                def substitute(v):
                    def sub(t):
                        return t.subs(sym_pairs, simultaneous=True)

                    conditions = [sub(p) for p in v.guards]
                    if sp.false in conditions:
                        raise FormaError(at, "E_DOMAIN", "Substitution violates a domain condition.")
                    result = reduce_hyperbolic_logs(sub(v.term))
                    return scalar(result, *sources, guards=conditions, trace=v.trace, at=at)

                return map_values(substitute, value)
            if _has_jet(value):
                if has_jet_rhs:
                    raise FormaError(
                        at, "E_UNSUPPORTED", "Nested jet substitution is unsupported in autodiff."
                    )
                sym_pairs = {k: term(v, at) for k, v in pairs.items()}
                src_approx = any(isinstance(v, Scalar) and v.approximate for v in sources)
                src_guards = tuple(g for v in sources if isinstance(v, Scalar) for g in v.guards)

                def sub_jet(j):
                    if not isinstance(j, Jet):
                        return j
                    conds = [p.subs(sym_pairs, simultaneous=True) for p in j.guards]
                    if sp.false in conds:
                        raise FormaError(at, "E_DOMAIN", "Substitution violates a domain condition.")
                    coeffs = tuple(c.subs(sym_pairs, simultaneous=True) for c in j.coeffs)
                    return replace(
                        j,
                        coeffs=coeffs,
                        approx=j.approx or src_approx,
                        guards=tuple(dict.fromkeys((*conds, *src_guards))),
                    )

                return _map_jets(sub_jet, value)
            jet_pairs = {k: _as_jet(v, self.order, at) for k, v in pairs.items()}
            src_approx = any(j.approx for j in jet_pairs.values())
            src_guards = tuple(dict.fromkeys(g for j in jet_pairs.values() for g in j.guards))

            def sub_scalar_to_jet(v):
                extra_guards = list(src_guards)
                for g in v.guards:
                    ev = self._eval_sympy_bool_jet(g, jet_pairs, at, allow_symbolic=True)
                    if ev is sp.false:
                        raise FormaError(at, "E_DOMAIN", "Substitution violates a domain condition.")
                    if ev is not sp.true:
                        extra_guards.append(ev)
                out = self._eval_sympy_jet(v.term, jet_pairs, at)
                return replace(
                    out,
                    approx=out.approx or v.approximate or src_approx,
                    guards=tuple(dict.fromkeys((*out.guards, *extra_guards))),
                )

            return map_values(sub_scalar_to_jet, value)
        if name in REDUCTIONS:
            idx, domain = pos[0].args
            items = iterate(self.eval(domain, env), at, False)
            values = [self.eval(pos[1], {**env, idx.value: i}) for i in items]
            if not values:
                if name == "mean":
                    raise FormaError(at, "E_DOMAIN", "The mean of an empty range is undefined.")
                return scalar(1 if name == "product" else 0)
            op = "*" if name == "product" else "+"
            acc = values[0]
            for v in values[1:]:
                acc = self._binary(op, acc, v, at)
            if name == "mean":
                acc = self._binary("/", acc, scalar(len(values)), at)
            return acc
        raise FormaError(at, "E_UNSUPPORTED", f"Special form {name} is unsupported in autodiff.")

    def apply(self, fn, pos, kw, at):
        from .runtime import Closure, Native

        if isinstance(fn, Builtin):
            if fn.name in EFFECTS:
                raise FormaError(at, "E_EFFECT", "Procedures and effects cannot be differentiated.")
            return self._builtin(fn.name, pos, kw, at)
        if isinstance(fn, Native):
            composed = getattr(fn, "composed", None)
            if composed is not None:
                outer, inner = composed
                return self.apply(outer, [self.apply(inner, pos, kw, at)], {}, at)
            raise FormaError(at, "E_UNSUPPORTED", "This native callable cannot be differentiated.")
        if not isinstance(fn, Closure) or fn.node.tag == "theorem":
            raise FormaError(at, "E_CALL", "Expected a differentiable function.")
        n = fn.node
        if n.tag == "proc":
            raise FormaError(at, "E_EFFECT", "A procedure cannot be differentiated.")
        if n.tag == "model":
            raise FormaError(at, "E_TYPE", "Expected a pure function, not a model.")
        params = dict(fn.typ.signature)
        fields = bind_args(list(params), pos, kw, at)
        local = {**fn.env, **fields}
        for key, t in params.items():
            self._enforce(fields[key], t, at, local)
        if n.tag == "record":
            inferred = tuple(_ad_typeof(fields[k]) for k, t in params.items() if t == ANY)
            return Record(Type(n.value, inferred), fields)
        result = self.eval(n.args[-1], local)
        if n.args[1]:
            self._enforce(result, fn.typ.args[-1], at, local)
        return result

    def _builtin(self, name, args, kw, at):
        from .runtime import Native

        if name == "compose":
            out = Native(lambda a: self.apply(args[0], [self.apply(args[1], [a], {}, at)], {}, at))
            out.composed = (args[0], args[1])
            return out
        if name == "map":
            return checked_array(
                (self.apply(args[0], [v], {}, at) for v in iterate(args[1], at)), at
            )
        if name == "range":
            if any(_has_jet(a) for a in (*args, *kw.values())):
                raise FormaError(at, "E_TYPE", "range requires exact integer bounds.")
            return self.engine.builtin(name, args, kw, at)
        if name == "dot":
            return self._dot(args[0], args[1], at)
        if name in ("transpose", "adjoint"):
            if not _has_jet(args[0]):
                return tensor(name, args, at)
            mat = args[0]
            if len(shape(mat)) != 2:
                raise FormaError(at, "E_SHAPE", f"{name} expects a matrix.")
            return tuple(tuple(row[j] for row in mat) for j in range(len(mat[0])))
        if name == "reshape":
            if any(_has_jet(a) for a in args[1:]):
                raise FormaError(at, "E_TYPE", "reshape dimensions must be exact integers.")
            if not _has_jet(args[0]):
                return tensor(name, args, at)
            dims = [integer(i, at) for i in flatten(tuple(args[1:]))]
            if not dims or min(dims) < 0 or prod(dims) != prod(shape(args[0])):
                raise FormaError(at, "E_SHAPE", "reshape must preserve the element count.")
            it = flatten(args[0])
            return build(dims, lambda _: next(it))
        if name == "contract":
            if not (_has_jet(args[0]) or _has_jet(args[1])):
                return tensor(name, args, at)
            return self._contract(args[0], args[1], args[2], args[3], at)
        if name == "linearSolve":
            if not (_has_jet(args[0]) or _has_jet(args[1])):
                return tensor(name, args, at)
            return self._linear_solve(args[0], args[1], at)
        if name in ("real", "conjugate"):
            if not _has_jet(args[0]):
                return self.engine.builtin(name, args, kw, at)
            return args[0]
        if name == "imag":
            if not _has_jet(args[0]):
                return self.engine.builtin(name, args, kw, at)
            return _map_jets(
                lambda j: Jet.const(sp.S.Zero, self.order, j.approx, j.guards), args[0]
            )
        if name in ("simplify", "expand", "factor"):
            if not _has_jet(args[0]):
                return self.engine.builtin(name, args, kw, at)
            rewrite_fn = {"simplify": sp.simplify, "expand": sp.expand, "factor": sp.factor}[name]

            def rewrite_jet(v):
                if isinstance(v, Jet):
                    coeffs = tuple(rewrite_fn(c) for c in v.coeffs)
                    if self.engine.assumptions:
                        full = sp.And(*self.engine.assumptions)
                        coeffs = tuple(sp.refine(c, full) for c in coeffs)
                    return replace(v, coeffs=coeffs)
                return self.engine.builtin(name, [v], {}, at)

            return _map_jets(rewrite_jet, args[0])
        if name == "conditions":
            guards = []
            for v in flatten(args[0]):
                if isinstance(v, (Jet, Scalar)):
                    guards.extend(v.guards)
            return scalar(sp.And(*guards))
        if name == "info":
            return info(_primal_scalar(args[0]))
        if name in ("seq", "set"):
            return Collection(name, tuple(dict.fromkeys(args)) if name == "set" else tuple(args))
        if name not in AD_FUNCS:
            if any(_has_jet(a) for a in (*args, *kw.values())):
                raise FormaError(
                    at, "E_UNSUPPORTED", f"{name} is not supported by automatic differentiation."
                )
            return self.engine.builtin(name, args, kw, at)
        x = args[0]
        if not isinstance(x, Jet):
            return self.engine.builtin(name, args, kw, at)
        assumptions = self.engine.assumptions
        if name == "abs":
            sgn = _sign_of(x.c0, at, assumptions)
            if sgn > 0:
                return x
            if sgn < 0:
                return _jet_neg(x)
            if not x.depends:
                return Jet.const(sp.S.Zero, self.order, x.approx, x.guards)
            self.hit_boundary = True
            if self.side == 0:
                return Jet.const(sp.S.Zero, self.order, x.approx, x.guards)
            lim_sgn = _jet_limit_sign(x, self.side, at, assumptions)
            return x if lim_sgn >= 0 else _jet_neg(x)
        if name in ("floor", "ceil"):
            if x.depends and x.c0.free_symbols and x.c0.is_integer is None:
                raise FormaError(at, "E_UNDECIDED", "Cannot exclude a step boundary.")
            if x.depends and _is_zero(x.c0 - sp.floor(x.c0)):
                self.hit_boundary = True
                if self.side == 0:
                    val = sp.floor(x.c0) if name == "floor" else sp.ceiling(x.c0)
                    return Jet.const(val, self.order, x.approx, x.guards)
                lim_sgn = _jet_limit_sign(x, self.side, at, assumptions)
                if name == "floor":
                    val = x.c0 if lim_sgn > 0 else x.c0 - 1
                else:
                    val = x.c0 + 1 if lim_sgn > 0 else x.c0
                return Jet.const(val, self.order, x.approx, x.guards)
            val = sp.floor(x.c0) if name == "floor" else sp.ceiling(x.c0)
            return Jet.const(val, self.order, x.approx, x.guards)
        if name == "exp":
            return _jet_exp(x)
        if name == "log":
            return _jet_log(x, at, assumptions)
        if name == "sqrt":
            return _jet_sqrt(x, at, assumptions)
        if name == "sin":
            return _jet_sin_cos(x)[0]
        if name == "cos":
            return _jet_sin_cos(x)[1]
        if name == "tan":
            s, c = _jet_sin_cos(x)
            return _jet_div(s, c, at)
        if name == "sinh":
            return _jet_sinh_cosh(x)[0]
        if name == "cosh":
            return _jet_sinh_cosh(x)[1]
        if name == "tanh":
            s, c = _jet_sinh_cosh(x)
            return _jet_div(s, c, at)
        if name == "atan":
            return _jet_atan(x, at)
        if name == "asin":
            return _jet_asin(x, at, assumptions)
        if name == "acos":
            return _jet_acos(x, at, assumptions)
        raise FormaError(
            at, "E_UNSUPPORTED", f"{name} is not supported by automatic differentiation."
        )


def is_callable_target(v) -> bool:
    from .runtime import Closure, Native

    if isinstance(v, (Builtin, Native)):
        return True
    if isinstance(v, Closure) and v.node.tag != "theorem":
        return True
    return bool(isinstance(v, tuple) and v and all(is_callable_target(item) for item in v))


def _call_with_point(runner, fn, point_vals, at):
    """Invoke fn with either unpacked scalar arguments or a single vector argument."""
    from .runtime import Closure

    if len(point_vals) == 1:
        if isinstance(fn, Closure) and fn.typ.signature and len(fn.typ.signature) == 1:
            _, ptyp = fn.typ.signature[0]
            if ptyp.dims or ptyp.name in ("Vec", "Array"):
                return runner.apply(fn, [tuple(point_vals)], {}, at)
        return runner.apply(fn, [point_vals[0]], {}, at)
    if isinstance(fn, Closure) and fn.typ.signature:
        if len(fn.typ.signature) == len(point_vals):
            return runner.apply(fn, list(point_vals), {}, at)
        if len(fn.typ.signature) == 1:
            return runner.apply(fn, [tuple(point_vals)], {}, at)
    return runner.apply(fn, [tuple(point_vals)], {}, at)


def _eval_directional_jet(engine, fn, point_scalars, direction, order, side, at):
    """Evaluate directional Taylor jet up to order, auto-escalating on degenerate boundaries."""
    for try_order in (order, order + 2, order + 4):
        runner = _ADRunner(engine, try_order, side=side)
        seeds = [
            Jet.seed(term(p, at), d, try_order, p.approximate, p.guards)
            for p, d in zip(point_scalars, direction)
        ]
        try:
            out = _call_with_point(runner, fn, seeds, at)
            sources = (*point_scalars, *runner.conditions)
            return _extract_jet_tree(out, order, at, sources), runner.hit_boundary
        except _DegenerateBoundary:
            continue
    raise FormaError(at, "E_DOMAIN", "Branch boundary could not be resolved unambiguously.")


def _extract_jet_tree(val, order, at, sources):
    if isinstance(val, tuple):
        return tuple(_extract_jet_tree(v, order, at, sources) for v in val)
    jet = _as_jet(val, order, at)
    guards = (*jet.guards, *(g for v in sources for g in v.guards))
    return replace(
        jet,
        approx=jet.approx or any(v.approximate for v in sources),
        guards=tuple(dict.fromkeys(guards)),
    )


def _directional_derivative(engine, fn, point_scalars, direction, order, side, convention, at):
    """Compute exact directional derivative of order n, validating branch continuity & kinks."""
    if order < 0:
        raise FormaError(at, "E_DOMAIN", "Derivative order must be nonnegative.")
    if order * order > engine.remaining:
        raise FormaError(at, "E_LIMIT", "Taylor coefficients exceed the evaluation budget.")
    if order == 0:
        runner = _ADRunner(engine, 0, side=0)
        seeds = [Jet.const(term(p, at), 0, p.approximate, p.guards) for p in point_scalars]
        raw = _call_with_point(runner, fn, seeds, at)
        tree = _extract_jet_tree(raw, 0, at, (*point_scalars, *runner.conditions))
        return _finalize_ad_tree(tree, 0, engine, {}, at)

    center, hit = _eval_directional_jet(engine, fn, point_scalars, direction, order, 0, at)
    if hit and order == 2 and len(point_scalars) > 1:
        raise FormaError(at, "E_DOMAIN", "Cannot justify mixed partials at a branch boundary.")
    if not hit and side == "both" and convention == "strict":
        return _finalize_ad_tree(center, order, engine, {}, at)

    if side == "left" or convention == "left":
        left, _ = _eval_directional_jet(engine, fn, point_scalars, direction, order, -1, at)
        _check_one_sided_continuity(center, left, order, at)
        meta = {"generalized": True, "side": "left"}
        return _finalize_ad_tree(left, order, engine, meta, at)

    if side == "right" or convention == "right":
        right, _ = _eval_directional_jet(engine, fn, point_scalars, direction, order, +1, at)
        _check_one_sided_continuity(center, right, order, at)
        meta = {"generalized": True, "side": "right"}
        return _finalize_ad_tree(right, order, engine, meta, at)

    # Strict two-sided check (or Clarke subdifferential at a first-order kink).
    left, _ = _eval_directional_jet(engine, fn, point_scalars, direction, order, -1, at)
    right, _ = _eval_directional_jet(engine, fn, point_scalars, direction, order, +1, at)
    return _reconcile_two_sided(center, left, right, order, convention, engine, at)


def _check_one_sided_continuity(center, side_tree, order, at):
    if isinstance(center, tuple):
        if not isinstance(side_tree, tuple) or len(center) != len(side_tree):
            raise FormaError(at, "E_SHAPE", "Branch output shapes differ across boundary.")
        for c, s in zip(center, side_tree):
            _check_one_sided_continuity(c, s, order, at)
        return
    if not _same_expr(center.coeffs[0], side_tree.coeffs[0]):
        raise FormaError(at, "E_DOMAIN", "Function has a jump discontinuity at this point.")


def _reconcile_two_sided(center, left, right, order, convention, engine, at):
    if isinstance(center, tuple):
        if (
            not isinstance(left, tuple)
            or not isinstance(right, tuple)
            or not (len(center) == len(left) == len(right))
        ):
            raise FormaError(at, "E_SHAPE", "Branch output shapes differ across boundary.")
        return tuple(
            _reconcile_two_sided(c, l, r, order, convention, engine, at)
            for c, l, r in zip(center, left, right)
        )
    # Check continuity (k = 0) and lower-order smoothness (1 <= k < order).
    if not _same_expr(center.coeffs[0], left.coeffs[0]) or not _same_expr(
        center.coeffs[0], right.coeffs[0]
    ):
        raise FormaError(at, "E_DOMAIN", "Function is discontinuous at this point.")
    for k in range(1, order):
        if not _same_expr(left.coeffs[k], right.coeffs[k]):
            raise FormaError(at, "E_DOMAIN", f"Lower-order derivative {k} does not exist at kink.")
    fact = math.factorial(order)
    d_left = sp.simplify(fact * left.coeffs[order])
    d_right = sp.simplify(fact * right.coeffs[order])
    approx = center.approx or left.approx or right.approx
    guards = tuple(dict.fromkeys((*center.guards, *left.guards, *right.guards)))
    if _same_expr(d_left, d_right):
        return _make_ad_scalar(
            d_right, replace(right, approx=approx, guards=guards), engine, {}, at
        )
    if convention == "clarke":
        if order != 1:
            raise FormaError(
                at, "E_UNSUPPORTED", "Clarke subdifferential applies only to first derivatives."
            )
        lo = sp.Min(d_left, d_right)
        hi = sp.Max(d_left, d_right)
        if (lo <= hi) is not sp.true:
            raise FormaError(
                at, "E_DOMAIN", "Cannot order one-sided derivatives for Clarke interval."
            )
        return Interval(lo, hi, approx, guards)
    raise FormaError(
        at,
        "E_DOMAIN",
        f"Derivative does not exist at kink (left: {fmt(d_left)}, right: {fmt(d_right)}).",
    )


def _finalize_ad_tree(tree, order, engine, meta, at):
    if isinstance(tree, tuple):
        return tuple(_finalize_ad_tree(v, order, engine, meta, at) for v in tree)
    fact = math.factorial(order)
    val = sp.simplify(fact * tree.coeffs[order])
    return _make_ad_scalar(val, tree, engine, meta, at)


def _make_ad_scalar(expr, jet: Jet, engine, meta: dict, at) -> Scalar:
    kind = "approximate" if jet.approx else ("symbolic" if expr.free_symbols else "exact")
    tr = {
        "method": "autodiff",
        "derivativeKind": "automatic",
        "mode": engine.mode,
        "kind": kind,
        **meta,
    }
    res = scalar(expr, guards=jet.guards, trace=tr, at=at)
    return res


def _fd_eval(engine, fn, point_vals, at):
    """Sample the actual function with the same argument packing as autodiff."""
    old = engine.pure
    engine.pure = True
    try:
        return _call_with_point(engine, fn, point_vals, at)
    finally:
        engine.pure = old


def _to_mp_tree(val, dps, at):
    if isinstance(val, tuple):
        return tuple(_to_mp_tree(v, dps, at) for v in val)
    t = term(val, at)
    if isinstance(val, Scalar) and val.guards:
        raise FormaError(at, "E_UNDECIDED", "A sample has unresolved domain conditions.")
    if t.free_symbols or t.is_real is not True or t.is_finite is not True:
        raise FormaError(at, "E_DOMAIN", "Finite difference requires concrete real outputs.")
    return mp.mpf(str(t.evalf(dps)))


def _mp_comb(fn_comb, *trees):
    if isinstance(trees[0], tuple):
        return tuple(_mp_comb(fn_comb, *(t[i] for t in trees)) for i in range(len(trees[0])))
    return fn_comb(*trees)


def _wrap_fd_tree(mp_tree, engine, h_term, scheme, order, at):
    if isinstance(mp_tree, tuple):
        return tuple(_wrap_fd_tree(v, engine, h_term, scheme, order, at) for v in mp_tree)
    if not mp.isfinite(mp_tree):
        raise FormaError(at, "E_DOMAIN", "Finite difference produced a nonfinite value.")
    digits = engine.digits
    err_order = "O(h^2)" if scheme == "central" else "O(h)"
    tr = {
        "method": "finite_difference",
        "derivativeKind": "sampled",
        "mode": engine.mode,
        "kind": "approximate",
        "precision": digits,
        "scheme": scheme,
        "step": fmt(h_term),
        "order": order,
        "reason": "requested",
        "error": {"kind": "estimate", "order": err_order, "step": fmt(h_term)},
    }
    return scalar(sp.Float(str(mp_tree), digits), trace=tr, at=at)


def _fd_stencil(order: int, scheme: str):
    """Exact rational finite-difference stencil nodes and weights for orders 1..6."""
    if scheme == "central":
        if order % 2 == 1:
            half = (order + 1) // 2
            nodes = [k for k in range(-half, half + 1) if k != 0]
        else:
            half = order // 2
            nodes = list(range(-half, half + 1))
    elif scheme == "forward":
        nodes = list(range(order + 1))
    else:
        nodes = list(range(-order, 1))
    weights = sp.finite_diff_weights(order, nodes, 0)[-1][-1]
    return nodes, weights


def _fd_directional(engine, fn, point_scalars, direction, order, h_term, scheme, at):
    if not 1 <= order <= 6:
        raise FormaError(at, "E_UNSUPPORTED", "Finite differences support orders 1 through 6.")
    digits = engine.digits
    dps = digits + 16 + 4 * order
    with mp.workdps(dps):
        h_mp = mp.mpf(str(h_term.evalf(dps)))

        # A central difference can miss an undefined center or a kink.
        center = _to_mp_tree(_fd_eval(engine, fn, point_scalars, at), dps, at)
        _check_sample_boundary(engine, fn, point_scalars, direction, order, at)

        def sample(mult):
            if mult == 0:
                return center
            shifted = [
                scalar(term(p, at) + mult * h_term * d, p, at=at)
                for p, d in zip(point_scalars, direction)
            ]
            out = _to_mp_tree(_fd_eval(engine, fn, shifted, at), dps, at)
            if shape(out) != shape(center):
                raise FormaError(at, "E_SHAPE", "Finite difference sample shapes differ.")
            return out

        nodes, weights = _fd_stencil(order, scheme)
        samples = [sample(k) for k in nodes]
        mp_weights = [mp.mpf(int(w.p)) / mp.mpf(int(w.q)) for w in weights]
        scale = h_mp**order

        def combine(*vals):
            return sum((w * v for w, v in zip(mp_weights, vals)), mp.mpf(0)) / scale

        est = _mp_comb(combine, *samples)
        return _wrap_fd_tree(est, engine, h_term, scheme, order, at)


def _check_sample_boundary(engine, fn, points, direction, order, at):
    """Reject known kinks while allowing sampling outside the jet evaluator's subset."""
    try:
        _, hit = _eval_directional_jet(engine, fn, points, direction, 0, 0, at)
    except FormaError as exc:
        if exc.code == "E_UNSUPPORTED":
            return
        raise
    if hit:
        _directional_derivative(engine, fn, points, direction, order, "both", "strict", at)


def _validate_target(fn, at):
    from .runtime import Closure, Native

    if isinstance(fn, tuple):
        for item in fn:
            _validate_target(item, at)
    elif isinstance(fn, Native) and fn.composed:
        _validate_target(fn.composed, at)
    elif isinstance(fn, Closure):
        if fn.node.tag == "proc":
            raise FormaError(at, "E_EFFECT", "A procedure cannot be differentiated.")
        if fn.node.tag not in ("def", "fn"):
            raise FormaError(at, "E_TYPE", "Expected a pure function.")
        for _, typ in fn.typ.signature:
            if typ.element.name in ("Binary", "Int", "Rat", "Complex", "Imaginary"):
                raise FormaError(at, "E_TYPE", "Differentiation requires a continuous real input.")


def _validate_real_point(pt, at) -> list[Scalar]:
    items = list(pt) if isinstance(pt, tuple) else [pt]
    if not items:
        raise FormaError(at, "E_ARG", "Expected at least one evaluation coordinate.")
    out = []
    for item in items:
        if not isinstance(item, Scalar):
            raise FormaError(at, "E_TYPE", "Evaluation point coordinates must be real scalars.")
        t = term(item, at)
        if t.is_Symbol and item.domain in ("Binary", "Int", "Rat"):
            raise FormaError(at, "E_TYPE", "Differentiation requires a continuous real input.")
        if item.domain in ("Complex", "Imaginary") or t.is_real is False:
            raise FormaError(at, "E_TYPE", "Automatic differentiation requires real coordinates.")
        out.append(item)
    return out


def _validate_options(engine, name, opts, at):
    allowed = (
        {"method", "side", "convention", "step", "scheme"}
        if name == "diff"
        else {"method", "step", "scheme"}
    )
    if opts.keys() - allowed:
        raise FormaError(at, "E_UNSUPPORTED", f"Unsupported options for {name}.")
    method = opts.get("method", "auto")
    if method not in ("auto", "autodiff", "finite_difference"):
        raise FormaError(at, "E_UNSUPPORTED", "Use method autodiff or finite_difference.")
    side = opts.get("side", "both")
    convention = opts.get("convention", "strict")
    if side not in ("both", "left", "right"):
        raise FormaError(at, "E_ARG", "Use side both, left or right.")
    if convention not in ("strict", "left", "right", "clarke"):
        raise FormaError(at, "E_UNSUPPORTED", "Use convention strict, left, right or clarke.")
    if side != "both" and convention != "strict":
        raise FormaError(at, "E_ARG", "Specify either side or convention, not both.")
    scheme = opts.get("scheme", "central")
    if scheme not in ("central", "forward", "backward"):
        raise FormaError(at, "E_UNSUPPORTED", "Use scheme central, forward or backward.")
    if method == "finite_difference":
        if engine.mode == "exact":
            raise FormaError(at, "E_MODE", "Finite difference conflicts with exact.")
        if side != "both" or convention != "strict":
            raise FormaError(
                at, "E_UNSUPPORTED", "side and convention apply to automatic differentiation."
            )
        if "step" not in opts:
            raise FormaError(at, "E_ARG", "Finite difference requires an explicit positive step.")
        h_term = term(opts["step"], at)
        if getattr(opts["step"], "guards", ()):
            raise FormaError(at, "E_UNDECIDED", "The step has unresolved domain conditions.")
        if h_term.free_symbols or (h_term > 0) is not sp.true or h_term.is_finite is not True:
            raise FormaError(at, "E_ARG", "Finite difference step must be a positive finite real.")
        return "finite_difference", side, convention, h_term, scheme
    if "step" in opts or "scheme" in opts:
        raise FormaError(
            at, "E_UNSUPPORTED", 'step and scheme require method: "finite_difference".'
        )
    return "autodiff", side, convention, None, scheme


def differentiate(engine, name, args, opts, at):
    """Differentiate a pure Forma callable (or vector of callables) at a real point."""
    fn, target, *more = args
    method, side, convention, h_term, scheme = _validate_options(engine, name, opts, at)
    _validate_target(fn, at)

    if name == "diff":
        if isinstance(fn, tuple):
            raise FormaError(
                at, "E_TYPE", "diff expects a scalar function; use jacobian for vectors."
            )
        order = integer(more[0], at) if more else 1
        if convention == "clarke" and order != 1:
            raise FormaError(at, "E_UNSUPPORTED", "Clarke intervals require first derivatives.")
        pts = _validate_real_point(target, at)
        if len(pts) != 1 or isinstance(target, tuple):
            raise FormaError(at, "E_ARG", "diff on a function expects a single real point.")
        if method == "finite_difference":
            result = _fd_directional(engine, fn, pts, [sp.S.One], order, h_term, scheme, at)
        else:
            result = _directional_derivative(
                engine, fn, pts, [sp.S.One], order, side, convention, at
            )
        if isinstance(result, tuple):
            raise FormaError(at, "E_TYPE", "Use jacobian for a vector-valued function.")
        return result

    if not isinstance(target, tuple):
        raise FormaError(at, "E_ARG", f"{name} expects a vector of evaluation coordinates.")
    pts = _validate_real_point(target, at)
    dim = len(pts)

    if name == "grad":
        if isinstance(fn, tuple):
            raise FormaError(at, "E_TYPE", "grad expects a scalar-valued function.")
        cols = []
        for j in range(dim):
            direction = [sp.S.One if k == j else sp.S.Zero for k in range(dim)]
            val = (
                _fd_directional(engine, fn, pts, direction, 1, h_term, scheme, at)
                if method == "finite_difference"
                else _directional_derivative(engine, fn, pts, direction, 1, "both", "strict", at)
            )
            if isinstance(val, tuple):
                raise FormaError(at, "E_TYPE", "grad expects a scalar-valued function.")
            cols.append(val)
        return tuple(cols)

    if name == "jacobian":
        if isinstance(fn, tuple):
            rows = []
            for comp in fn:
                row = []
                for j in range(dim):
                    direction = [sp.S.One if k == j else sp.S.Zero for k in range(dim)]
                    val = (
                        _fd_directional(engine, comp, pts, direction, 1, h_term, scheme, at)
                        if method == "finite_difference"
                        else _directional_derivative(
                            engine, comp, pts, direction, 1, "both", "strict", at
                        )
                    )
                    if isinstance(val, tuple):
                        raise FormaError(at, "E_TYPE", "Each jacobian component must be scalar.")
                    row.append(val)
                rows.append(tuple(row))
            return tuple(rows)
        cols = []
        for j in range(dim):
            direction = [sp.S.One if k == j else sp.S.Zero for k in range(dim)]
            col = (
                _fd_directional(engine, fn, pts, direction, 1, h_term, scheme, at)
                if method == "finite_difference"
                else _directional_derivative(engine, fn, pts, direction, 1, "both", "strict", at)
            )
            if not isinstance(col, tuple) or any(isinstance(item, tuple) for item in col):
                raise FormaError(at, "E_TYPE", "jacobian expects a vector-valued function.")
            cols.append(col)
        m = len(cols[0])
        return tuple(tuple(cols[j][i] for j in range(dim)) for i in range(m))

    # hessian
    if isinstance(fn, tuple):
        raise FormaError(at, "E_TYPE", "hessian expects a scalar-valued function.")
    if method == "finite_difference":
        if scheme != "central":
            raise FormaError(
                at, "E_UNSUPPORTED", "Finite-difference hessian only supports scheme central."
            )
        digits = engine.digits
        dps = digits + 16
        with mp.workdps(dps):
            h_mp = mp.mpf(str(h_term.evalf(dps)))
            h2 = h_mp * h_mp

            def eval_shift(deltas):
                shifted = [
                    scalar(term(pts[k], at) + deltas[k] * h_term, pts[k], at=at) for k in range(dim)
                ]
                out = _fd_eval(engine, fn, shifted, at)
                if isinstance(out, tuple):
                    raise FormaError(at, "E_TYPE", "hessian expects a scalar-valued function.")
                return _to_mp_tree(out, dps, at)

            f0 = eval_shift([0] * dim)
            mat = [[None] * dim for _ in range(dim)]
            for i in range(dim):
                ep = [1 if k == i else 0 for k in range(dim)]
                _check_sample_boundary(engine, fn, pts, list(map(sp.Integer, ep)), 2, at)
                em = [-1 if k == i else 0 for k in range(dim)]
                diag = (eval_shift(ep) - 2 * f0 + eval_shift(em)) / h2
                mat[i][i] = _wrap_fd_tree(diag, engine, h_term, "central", 2, at)
                for j in range(i + 1, dim):
                    pp = [(1 if k == i else 0) + (1 if k == j else 0) for k in range(dim)]
                    pm = [(1 if k == i else 0) - (1 if k == j else 0) for k in range(dim)]
                    mp_v = [-(1 if k == i else 0) + (1 if k == j else 0) for k in range(dim)]
                    mm = [-(1 if k == i else 0) - (1 if k == j else 0) for k in range(dim)]
                    mixed = (
                        eval_shift(pp) - eval_shift(pm) - eval_shift(mp_v) + eval_shift(mm)
                    ) / (4 * h2)
                    entry = _wrap_fd_tree(mixed, engine, h_term, "central", 2, at)
                    mat[i][j] = entry
                    mat[j][i] = entry
            return tuple(tuple(row) for row in mat)

    # Exact forward-mode Hessian via order-2 directional jets and polarization identity:
    # H_ii = D^2_{e_i} f, H_ij = (D^2_{e_i + e_j} f - D^2_{e_i - e_j} f) / 4.
    mat = [[None] * dim for _ in range(dim)]
    for i in range(dim):
        ei = [sp.S.One if k == i else sp.S.Zero for k in range(dim)]
        dii = _directional_derivative(engine, fn, pts, ei, 2, "both", "strict", at)
        if isinstance(dii, tuple):
            raise FormaError(at, "E_TYPE", "hessian expects a scalar-valued function.")
        mat[i][i] = dii
        for j in range(i + 1, dim):
            plus = [
                (sp.S.One if k == i else sp.S.Zero) + (sp.S.One if k == j else sp.S.Zero)
                for k in range(dim)
            ]
            minus = [
                (sp.S.One if k == i else sp.S.Zero) - (sp.S.One if k == j else sp.S.Zero)
                for k in range(dim)
            ]
            dp = _directional_derivative(engine, fn, pts, plus, 2, "both", "strict", at)
            dm = _directional_derivative(engine, fn, pts, minus, 2, "both", "strict", at)
            val = sp.simplify((dp.term - dm.term) / 4)
            approx = dp.approximate or dm.approximate
            guards = tuple(dict.fromkeys((*dp.guards, *dm.guards)))
            kind = "approximate" if approx else ("symbolic" if val.free_symbols else "exact")
            tr = {
                "method": "autodiff",
                "derivativeKind": "automatic",
                "mode": engine.mode,
                "kind": kind,
            }
            entry = scalar(val, guards=guards, trace=tr, at=at)
            mat[i][j] = entry
            mat[j][i] = entry
    return tuple(tuple(row) for row in mat)
