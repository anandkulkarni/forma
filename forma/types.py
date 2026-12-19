"""Types, signature checks and shape rules for the Forma front end."""

from dataclasses import dataclass, field
from fractions import Fraction

from .syntax import FormaError

ORDERED = ("Binary", "Int", "Rat", "Real")
NUMBERS = (*ORDERED, "Imaginary", "Complex")
LOGICAL = ("Bool", "Prop")
PRIMITIVES = (*NUMBERS, *LOGICAL, "String", "Unit", "Interval")
ARRAY_RANK = {"Vec": 1, "Mat": 2, "Tensor": None}


@dataclass(frozen=True)
class SymDim:
    name: str
    key: tuple

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Type:
    name: str
    args: tuple = ()
    dims: tuple = ()
    fields: dict | None = field(default=None, compare=False, repr=False)
    signature: tuple | None = field(default=None, compare=False, repr=False)
    builtin: str = ""
    template: tuple | None = field(default=None, compare=False, repr=False)
    param_keys: tuple = field(default=(), compare=False, repr=False)

    def __str__(self):
        parts = (*self.dims, *self.args)
        return self.name + ("[" + ", ".join(map(str, parts)) + "]" if parts else "")

    @property
    def element(self):
        return self.args[0] if self.dims else self


ANY = Type("?")
UNIT = Type("Unit")
INT = Type("Int")
REAL = Type("Real")
BOOL = Type("Bool")
PROP = Type("Prop")
STR = Type("String")


def array(dims, item):
    if not dims:
        return item
    return Type({1: "Vec", 2: "Mat"}.get(len(dims), "Tensor"), (item,), tuple(dims))


def number_type(text):
    return INT if Fraction(text).denominator == 1 else Type("Rat")


def compatible_shape(a, b):
    return len(a) == len(b) and all(
        x == y or not isinstance(x, int) or not isinstance(y, int) for x, y in zip(a, b)
    )


def join_shape(a, b):
    return tuple(x if x == y else "?" for x, y in zip(a, b))


def unify_dim(a, b):
    if a == b:
        return a
    if isinstance(a, int):
        return a
    if isinstance(b, int):
        return b
    if a == "?":
        return b
    if b == "?":
        return a
    return "?"


def unify_shape(a, b):
    return tuple(unify_dim(x, y) for x, y in zip(a, b))


def substitute_dims(typ, mapping):
    if not mapping:
        return typ
    dims = tuple(mapping.get(d, d) for d in typ.dims)
    args = tuple(substitute_dims(a, mapping) for a in typ.args)
    fields = (
        {k: substitute_dims(v, mapping) for k, v in typ.fields.items()}
        if typ.fields is not None
        else None
    )
    sig = (
        tuple((k, substitute_dims(v, mapping)) for k, v in typ.signature)
        if typ.signature is not None
        else None
    )
    if dims == typ.dims and args == typ.args and fields == typ.fields and sig == typ.signature:
        return typ
    return Type(
        typ.name,
        args,
        dims,
        fields=fields,
        signature=sig,
        builtin=typ.builtin,
        template=typ.template,
        param_keys=typ.param_keys,
    )


def bind_shape_dims(actual, expected, mapping, at, param_syms=None):
    if actual == ANY or expected == ANY:
        return
    if actual.dims and expected.dims:
        if len(actual.dims) != len(expected.dims):
            raise FormaError(at, "E_SHAPE", f"Expected {expected}, got {actual}.")
        for a, e in zip(actual.dims, expected.dims):
            if isinstance(e, SymDim) and (param_syms is None or e in param_syms):
                resolved = mapping.get(e)
                if isinstance(resolved, int) and resolved < 0:
                    raise FormaError(at, "E_SHAPE", "Array dimensions must be nonnegative integers.")
                if resolved is None:
                    if a != "?":
                        mapping[e] = a
                elif isinstance(a, int) and isinstance(resolved, int):
                    if a != resolved:
                        raise FormaError(
                            at,
                            "E_SHAPE",
                            f"Expected {substitute_dims(expected, mapping)}, got {actual}.",
                        )
                elif isinstance(a, int) and not isinstance(resolved, int):
                    mapping[e] = a
        bind_shape_dims(actual.element, expected.element, mapping, at, param_syms)
    elif (
        actual.args
        and expected.args
        and actual.name == expected.name
        and len(actual.args) == len(expected.args)
    ):
        for a, e in zip(actual.args, expected.args):
            bind_shape_dims(a, e, mapping, at, param_syms)


def common(a, b, at):
    if a == b:
        return a
    if ANY in (a, b):
        return ANY
    if a.dims or b.dims:
        if not compatible_shape(a.dims, b.dims):
            raise FormaError(at, "E_SHAPE", f"Shapes {a.dims} and {b.dims} are incompatible.")
        return array(join_shape(a.dims, b.dims), common(a.element, b.element, at))
    if a.name in ORDERED and b.name in ORDERED:
        return Type(ORDERED[max(ORDERED.index(a.name), ORDERED.index(b.name))])
    if a.name in NUMBERS and b.name in NUMBERS:
        return Type("Complex")
    if a.name in LOGICAL and b.name in LOGICAL:
        return PROP
    if a.name == "Approx" or b.name == "Approx":
        return Type("Approx", (common(unlift(a), unlift(b), at),))
    if a.name == b.name:
        return Type(a.name)
    raise FormaError(at, "E_TYPE", f"Incompatible types {a} and {b}.")


def unlift(t):
    return t.args[0] if t.name == "Approx" else t


def expect(actual, expected, at):
    if ANY in (actual, expected) or actual == expected:
        return
    if actual.name == "Approx" and expected.name in ("Real", "Complex"):
        return expect(unlift(actual), expected, at)
    if actual.dims and expected.dims:
        if not compatible_shape(actual.dims, expected.dims):
            raise FormaError(at, "E_SHAPE", f"Expected {expected}, got {actual}.")
        return expect(actual.element, expected.element, at)
    if actual.name == expected.name and not expected.args:
        return
    if expected.name == "Binary" and actual == INT:
        return  # check the value at the boundary
    if common(actual, expected, at) != expected:
        raise FormaError(at, "E_TYPE", f"Expected {expected}, got {actual}.")


def arithmetic(op, a, b, at):
    if op == "..":
        expect(a, INT, at)
        expect(b, INT, at)
        return Type("Range")
    if op in ("and", "or"):
        expect(a, PROP, at)
        expect(b, PROP, at)
        return common(a, b, at)
    if op == "+" and a.name == "Figure" and b.name == "Layer":
        return a
    if "Trace" in (a.name, b.name):
        if op not in ("+", "-", "*", "/", "^") or (op == "^" and b.name == "Trace"):
            raise FormaError(at, "E_TYPE", "Expected trace arithmetic with a constant exponent.")
        for t in (a, b):
            if t != ANY and unlift(t).name not in (*ORDERED, "Trace"):
                raise FormaError(at, "E_TYPE", f"Expected a trace or real number, got {t}.")
        return Type("Trace")
    if ANY in (a, b):
        return ANY
    x, y = a.dims, b.dims
    dims = x or y
    if x and y:
        if op == "*":
            if len(x) != 2 or len(y) not in (1, 2):
                raise FormaError(
                    at, "E_SHAPE", "Expected a matrix product. Use dot for two vectors."
                )
            if not compatible_shape(x[1:], y[:1]):
                raise FormaError(at, "E_SHAPE", f"Inner dimensions {x[1]} and {y[0]} disagree.")
            dims = (x[0], *y[1:])
        elif op not in ("+", "-", ".*", "./", ".^") or not compatible_shape(x, y):
            raise FormaError(at, "E_SHAPE", f"Cannot apply {op} to {x} and {y}.")
        else:
            dims = unify_shape(x, y)
    elif x or y:
        if op == "^" and len(x) == 2 and compatible_shape(x[:1], x[1:]):
            expect(b, INT, at)
        elif op not in ("*", ".*", "./", ".^") and not (op == "/" and x):
            raise FormaError(at, "E_SHAPE", f"Cannot apply {op} to {x} and {y}.")
    a, b = a.element, b.element
    if ANY in (a, b):
        return array(dims, ANY)
    if any(unlift(t).name not in NUMBERS for t in (a, b)):
        raise FormaError(at, "E_TYPE", f"{op} requires numeric operands, got {a} and {b}.")
    t = common(a, b, at)
    if t.name == "Binary":
        t = INT
    if t.name == "Imaginary" and op not in ("+", "-"):
        t = REAL if op in ("*", "/") else Type("Complex")
    if op in ("/", "./") and t == INT:
        t = Type("Rat")
    return array(dims, t)


def bind_args(params, pos, kw, at):
    if len(pos) > len(params):
        raise FormaError(
            at, "E_ARG", f"Expected {len(params)} arguments, received {len(pos) + len(kw)}."
        )
    out = dict(zip(params, pos))
    for key, val in kw.items():
        if key not in params or key in out:
            raise FormaError(at, "E_ARG", f"Unknown or repeated argument {key}.")
        out[key] = val
    for key in params:
        if key not in out:
            raise FormaError(at, "E_ARG", f"Missing argument {key}.")
    return out
