"""Forward-mode automatic differentiation (Taylor jets) and finite differences for pure programs."""

import math
from dataclasses import dataclass, replace

import mpmath as mp
import sympy as sp

from .library import EFFECTS, REDUCTIONS, SPECIAL
from .operators import binary, compare, index, iterate, tensor
from .syntax import FormaError
from .types import ANY, REAL, Type, bind_args
from .values import (
    Builtin,
    Collection,
    Interval,
    Record,
    Scalar,
    checked_array,
    fmt,
    integer,
    scalar,
    shape,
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


def _sign_of(expr, at):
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
    return val


def _has_jet(val) -> bool:
    if isinstance(val, Jet):
        return True
    if isinstance(val, tuple):
        return any(_has_jet(v) for v in val)
    return False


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


def _jet_log(a: Jet, at) -> Jet:
    if _sign_of(a.c0, at) <= 0:
        raise FormaError(at, "E_DOMAIN", "Logarithm requires a strictly positive argument.")
    n = a.order
    c = [sp.log(a.coeffs[0])]
    for k in range(1, n + 1):
        acc = sum((j * c[j] * a.coeffs[k - j] for j in range(1, k)), sp.S.Zero)
        c.append((a.coeffs[k] - acc / k) / a.coeffs[0])
    return Jet(tuple(c), a.depends, a.approx, a.guards)


def _jet_sqrt(a: Jet, at) -> Jet:
    sgn = _sign_of(a.c0, at)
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


def _jet_asin(a: Jet, at) -> Jet:
    lo = _sign_of(a.c0 + 1, at)
    hi = _sign_of(1 - a.c0, at)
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
    denom = _jet_sqrt(_jet_sub(one, _jet_mul(a_sub, a_sub)), at)
    d = _jet_div(_jet_deriv(a), denom, at)
    return _jet_integrate_from(sp.asin(a.c0), d, a.depends, a.approx, a.guards)


def _jet_acos(a: Jet, at) -> Jet:
    half_pi = Jet.const(sp.pi / 2, a.order, a.approx)
    return _jet_sub(half_pi, _jet_asin(a, at))


def _jet_pow(a: Jet, b: Jet, at) -> Jet:
    if b.approx or b.guards:
        a = replace(a, approx=a.approx or b.approx, guards=(*a.guards, *b.guards))
    if not b.depends and isinstance(b.c0, sp.Integer):
        return _jet_pow_int(a, int(b.c0), at)
    if not b.depends and isinstance(b.c0, sp.Rational) and b.c0.q == 2:
        return _jet_pow_int(_jet_sqrt(a, at), int(b.c0.p), at)
    sgn = _sign_of(a.c0, at)
    if sgn > 0:
        return _jet_exp(_jet_mul(b, _jet_log(a, at)))
    if sgn < 0 and not b.depends and isinstance(b.c0, sp.Rational) and b.c0.q % 2:
        # Forma takes the real odd root on negative inputs.
        magnitude = _jet_exp(_jet_mul(b, _jet_log(_jet_neg(a), at)))
        return _jet_neg(magnitude) if b.c0.p % 2 else magnitude
    if sgn == 0 and not a.depends and not b.depends and _sign_of(b.c0, at) > 0:
        return Jet.const(sp.S.Zero, a.order, a.approx or b.approx, (*a.guards, *b.guards))
    raise FormaError(at, "E_DOMAIN", "Power is not real-differentiable at this point.")


def _jet_limit_sign(jet: Jet, side: int, at):
    """Sign of jet(t) as t -> 0^side when jet.c0 == 0."""
    for k in range(1, len(jet.coeffs)):
        ck = jet.coeffs[k]
        if not _is_zero(ck):
            val = ck if (side > 0 or k % 2 == 0) else -ck
            return _sign_of(val, at)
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
        return truth(test, at)

    def _enforce(self, value, typ, at, env):
        from .runtime import enforce

        if isinstance(value, Jet):
            tr = {"kind": "approximate"} if value.approx else {}
            primal = Scalar(value.c0, value.guards, "Real" if value.depends else "", tr)
            enforce(primal, typ, at, env)
            return value
        if isinstance(value, tuple) and _has_jet(value):
            enforce(_primal_scalar(value), typ, at, env)
            return value
        return enforce(value, typ, at, env)

    def _compare_jet(self, op: str, lhs, rhs, at):
        a = _as_jet(lhs, self.order, at)
        b = _as_jet(rhs, self.order, at)
        diff = _jet_sub(a, b)
        sgn = _sign_of(diff.c0, at)
        if sgn == 0 and diff.depends:
            self.hit_boundary = True
            if self.side != 0:
                sgn = _jet_limit_sign(diff, self.side, at)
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
        return scalar(sp.true if res else sp.false, guards=diff.guards, at=at)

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
            return _jet_pow(a, b, at)
        raise FormaError(at, "E_UNSUPPORTED", f"Unsupported operator {op} in autodiff.")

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
            if not self.decide(pred, at):
                raise FormaError(at, "E_CONFLICT", "Assumption violated at evaluation point.")
            return self.eval(a[1], env)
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
                test = self.decide(x, at)
                if test is (name == "or"):
                    return x
                return self.eval(a[1], env)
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

    def _special(self, name, pos, kw, at, env):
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
        if name == "transpose":
            if not _has_jet(args[0]):
                return tensor(name, args, at)
            mat = args[0]
            if len(shape(mat)) != 2:
                raise FormaError(at, "E_SHAPE", "transpose expects a matrix.")
            return tuple(tuple(row[j] for row in mat) for j in range(len(mat[0])))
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
        if name == "abs":
            sgn = _sign_of(x.c0, at)
            if sgn > 0:
                return x
            if sgn < 0:
                return _jet_neg(x)
            if not x.depends:
                return Jet.const(sp.S.Zero, self.order, x.approx, x.guards)
            self.hit_boundary = True
            if self.side == 0:
                return Jet.const(sp.S.Zero, self.order, x.approx, x.guards)
            lim_sgn = _jet_limit_sign(x, self.side, at)
            return x if lim_sgn >= 0 else _jet_neg(x)
        if name in ("floor", "ceil"):
            if x.depends and x.c0.free_symbols and x.c0.is_integer is None:
                raise FormaError(at, "E_UNDECIDED", "Cannot exclude a step boundary.")
            if x.depends and _is_zero(x.c0 - sp.floor(x.c0)):
                self.hit_boundary = True
                if self.side == 0:
                    val = sp.floor(x.c0) if name == "floor" else sp.ceiling(x.c0)
                    return Jet.const(val, self.order, x.approx, x.guards)
                lim_sgn = _jet_limit_sign(x, self.side, at)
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
            return _jet_log(x, at)
        if name == "sqrt":
            return _jet_sqrt(x, at)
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
            return _jet_asin(x, at)
        if name == "acos":
            return _jet_acos(x, at)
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


def _fd_directional(engine, fn, point_scalars, direction, order, h_term, scheme, at):
    if order not in (1, 2):
        raise FormaError(at, "E_UNSUPPORTED", "Finite differences support orders 1 and 2.")
    digits = engine.digits
    dps = digits + 16
    with mp.workdps(dps):
        h_mp = mp.mpf(str(h_term.evalf(dps)))

        # A central first difference can miss an undefined center or a kink.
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

        if order == 1:
            if scheme == "central":
                fp, fm = sample(1), sample(-1)
                est = _mp_comb(lambda a, b: (a - b) / (2 * h_mp), fp, fm)
            elif scheme == "forward":
                fp, f0 = sample(1), sample(0)
                est = _mp_comb(lambda a, b: (a - b) / h_mp, fp, f0)
            else:
                f0, fm = sample(0), sample(-1)
                est = _mp_comb(lambda a, b: (a - b) / h_mp, f0, fm)
        else:
            if scheme == "central":
                fp, f0, fm = sample(1), sample(0), sample(-1)
                est = _mp_comb(lambda a, b, c: (a - 2 * b + c) / (h_mp * h_mp), fp, f0, fm)
            elif scheme == "forward":
                f2, f1, f0 = sample(2), sample(1), sample(0)
                est = _mp_comb(lambda a, b, c: (a - 2 * b + c) / (h_mp * h_mp), f2, f1, f0)
            else:
                f0, fm1, fm2 = sample(0), sample(-1), sample(-2)
                est = _mp_comb(lambda a, b, c: (a - 2 * b + c) / (h_mp * h_mp), f0, fm1, fm2)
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
