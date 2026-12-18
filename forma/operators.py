"""Guarded scalar operations and rectangular array algebra."""

from itertools import product
from math import prod

import sympy as sp

from .syntax import FormaError
from .values import (
    Collection,
    Family,
    Interval,
    Scalar,
    flatten,
    integer,
    map_values,
    scalar,
    shape,
    term,
)


def iterate(value, at, ordered=True):
    if isinstance(value, range):
        return (scalar(i) for i in value)
    if isinstance(value, Collection):
        if ordered and value.name == "set":
            raise FormaError(at, "E_TYPE", "An ordered iteration needs a sequence.")
        return iter(value.items)
    if isinstance(value, tuple):
        return iter(value)
    raise FormaError(at, "E_TYPE", "Expected a finite iterable.")


def index(base, indices, at):
    if isinstance(base, Family):
        try:
            return base.entries[tuple(indices)]
        except KeyError:
            raise FormaError(at, "E_INDEX", "No such index in this family.") from None
    if isinstance(base, Collection) and base.name == "seq":
        base = base.items
    elif len(shape(base)) != len(indices):
        raise FormaError(at, "E_INDEX", "Supply one integer index per axis.")
    for idx in indices:
        i = integer(idx, at)
        if not 1 <= i <= len(base):
            raise FormaError(at, "E_INDEX", f"Expected an index from 1 through {len(base)}.")
        base = base[i - 1]
    return base


def compare(op, x, y, at):
    if op == "in":
        if isinstance(y, Interval):
            a = term(x, at)
            return scalar(sp.And(a >= y.lo, a <= y.hi), x, at=at)
        if isinstance(y, range):
            return scalar(integer(x, at) in y)
        return scalar(sp.Or(*(compare("=", x, v, at).term for v in iterate(y, at, False))), x)
    if op in ("=", "!=") and not (isinstance(x, (Scalar, int)) and isinstance(y, (Scalar, int))):
        if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
            pairs = [compare("=", a, b, at) for a, b in zip(x, y)]
            eq = sp.And(*(p.term for p in pairs))
            return scalar(eq if op == "=" else ~eq, *pairs, at=at)
        if isinstance(x, Collection) and isinstance(y, Collection) and x.name == y.name == "set":
            return scalar((set(x.items) == set(y.items)) == (op == "="))
        return scalar((x == y) == (op == "="))
    a, b = term(x, at), term(y, at)
    if op in ("=", "!=") and any(isinstance(v, Scalar) and v.approximate for v in (x, y)):
        return scalar((sp.Eq if op == "=" else sp.Ne)(a, b, evaluate=False), x, y)
    rel = {"=": sp.Eq, "!=": sp.Ne, ">": sp.Gt, "<": sp.Lt, ">=": sp.Ge, "<=": sp.Le}
    try:
        return scalar(rel[op](a, b), x, y, at=at)
    except TypeError as exc:
        raise FormaError(at, "E_TYPE", "An ordered domain is required.") from exc


def binary(op, x, y, at):
    if op == "+" and hasattr(x, "add_layer"):
        return x.add_layer(y, at)
    if isinstance(x, tuple) or isinstance(y, tuple):
        return arrays(op, x, y, at)
    if op == "..":
        return range(integer(x, at), integer(y, at) + 1)
    a, b = term(x, at), term(y, at)
    guards = []
    domain = "Complex" if any(getattr(v, "domain", "") == "Complex" for v in (x, y)) else ""
    op = op.lstrip(".")
    if op == "+":
        c = a + b
    elif op == "-":
        c = a - b
    elif op == "*":
        c = a * b
    elif op == "/":
        guards.append(sp.Ne(b, 0))
        c = a / b
    elif op == "^":
        if b.is_nonpositive:
            guards.append(sp.Ne(a, 0))
        elif not b.is_positive:
            guards.append(sp.Or(sp.Ne(a, 0), b > 0))
        if b.is_integer or domain or a.is_real is False:
            c = a**b
        elif b.is_Rational and b.q % 2:
            c = sp.real_root(a, b.q) ** b.p
        else:
            guards.append(a >= 0)
            c = a**b
    elif op in ("and", "or"):
        c = (sp.And if op == "and" else sp.Or)(a, b)
    else:
        raise FormaError(at, "E_UNSUPPORTED", f"Unknown operator {op}.")
    return scalar(c, x, y, guards=guards, domain=domain, at=at)


def total(items, at):
    return fold("+", items, scalar(0), at)


def fold(op, items, empty, at):
    iterator = iter(items)
    acc = next(iterator, empty)
    for item in iterator:
        acc = binary(op, acc, item, at)
    return acc


def dot(x, y, at, conjugate=True):
    if len(shape(x)) != 1 or shape(x) != shape(y):
        raise FormaError(at, "E_SHAPE", "dot needs equal-length vectors.")
    return total(
        (
            binary("*", scalar(sp.conjugate(term(a, at)), a) if conjugate else a, b, at)
            for a, b in zip(x, y)
        ),
        at,
    )


def arrays(op, x, y, at):
    left, right = shape(x), shape(y)
    if left and right:
        if op == "*":
            if len(left) != 2 or len(right) not in (1, 2) or left[1] != right[0]:
                raise FormaError(at, "E_SHAPE", "Incompatible matrix product. Use dot for vectors.")
            if len(right) == 1:
                return tuple(dot(row, y, at, False) for row in x)
            return tuple(tuple(dot(row, col, at, False) for col in zip(*y)) for row in x)
        if left != right or op not in ("+", "-", ".*", "./", ".^"):
            raise FormaError(at, "E_SHAPE", "Elementwise operands need identical shapes.")
        return tuple(binary(op, a, b, at) for a, b in zip(x, y))
    if op == "^" and len(left) == 2 and left[0] == left[1]:
        n = integer(y, at)
        m = matrix(x, at)
        guards = [sp.Ne(m.det(), 0)] if n < 0 else []
        if sp.false in guards:
            raise FormaError(at, "E_DOMAIN", "A negative matrix power needs an inverse.")
        return tuple(
            tuple(scalar(v, *flatten(x), guards=guards, at=at) for v in row)
            for row in (m**n).tolist()
        )
    if op not in ("*", ".*", "./", ".^") and not (left and op == "/"):
        raise FormaError(
            at, "E_SHAPE", "Use explicit elementwise operators for scalar broadcasting."
        )
    if left:
        return map_values(lambda a: binary(op, a, y, at), x)
    return map_values(lambda b: binary(op, x, b, at), y)


def matrix(x, at):
    if len(shape(x)) != 2:
        raise FormaError(at, "E_SHAPE", "Expected a matrix.")
    return sp.Matrix([[term(v, at) for v in row] for row in x])


def build(dims, fn, prefix=()):
    if not dims:
        return fn(prefix)
    return tuple(build(dims[1:], fn, (*prefix, i)) for i in range(dims[0]))


def tensor(name, args, at):
    a = args[0]
    if name == "reshape":
        dims = [integer(i, at) for i in flatten(tuple(args[1:]))]
        if not dims or min(dims) < 0 or prod(dims) != prod(shape(a)):
            raise FormaError(at, "E_SHAPE", "reshape must preserve the element count.")
        it = flatten(a)
        return build(dims, lambda _: next(it))
    if name in ("transpose", "adjoint"):
        matrix(a, at)
        result = tuple(zip(*a))
        return (
            result
            if name == "transpose"
            else map_values(lambda v: scalar(sp.conjugate(v.term), v), result)
        )
    b = args[1]
    if name == "dot":
        return dot(a, b, at)
    if name == "linearSolve":
        m = matrix(a, at)
        if shape(b) != (m.rows,):
            raise FormaError(at, "E_SHAPE", "One right-hand side entry per equation is required.")
        if m.free_symbols or any(v.approximate or v.guards for v in flatten((a, b))):
            return {"status": "unresolved"}
        vs = [sp.Dummy(f"t{i + 1}") for i in range(m.cols)]
        sol = sp.linsolve((m, sp.Matrix([v.term for v in b])), vs)
        if sol is sp.EmptySet:
            return {"status": "inconsistent"}
        row = next(iter(sol))
        return {
            "status": "affine" if set(vs) & row.free_symbols else "unique",
            "solution": tuple(map(scalar, row)),
        }
    xs, ys = shape(a), shape(b)

    def axes(dims, indices):
        result = [integer(i, at) - 1 for i in indices]
        if len(set(result)) != len(result) or any(i < 0 or i >= len(dims) for i in result):
            raise FormaError(at, "E_SHAPE", "Invalid contraction axes.")
        return result

    ax, ay = axes(xs, args[2]), axes(ys, args[3])
    ext = [xs[i] for i in ax]
    if ext != [ys[i] for i in ay]:
        raise FormaError(at, "E_SHAPE", "Contraction extents differ.")
    remaining = [d for ds, axis in ((xs, ax), (ys, ay)) for i, d in enumerate(ds) if i not in axis]

    def element(free):
        def summand(keys):
            it = iter(free)

            def get(v, dims, axis):
                for i in range(len(dims)):
                    v = v[keys[axis.index(i)] if i in axis else next(it)]
                return v

            return binary("*", get(a, xs, ax), get(b, ys, ay), at)

        return total((summand(k) for k in product(*(range(d) for d in ext))), at)

    return build(remaining, element)
