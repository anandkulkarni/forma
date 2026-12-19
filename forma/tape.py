"""Small reverse-mode tape shared by scalar examples and batched tensor programs."""

import math
from dataclasses import dataclass

from .syntax import FormaError
from .values import scalar, term


@dataclass(eq=False, frozen=True)
class Trace:
    # Identity matters. Two independent parameters can have the same initial value.
    op: str
    parents: tuple = ()
    arg: object = None


def number(value, at):
    x = term(value, at)
    if getattr(value, "guards", ()) or not x.is_number or not x.is_real or not x.is_finite:
        raise FormaError(at, "E_TYPE", "Expected an unguarded, finite real number.")
    result = float(x)
    if not math.isfinite(result):
        raise FormaError(at, "E_DOMAIN", "Value outside floating-point range.")
    return result


def as_trace(value, at):
    return value if isinstance(value, Trace) else Trace("constant", arg=number(value, at))


def operation(op, x, y, at):
    a = as_trace(x, at)
    if op == "^":
        return Trace(op, (a,), number(y, at))
    if op not in ("+", "-", "*", "/"):
        raise FormaError(at, "E_TYPE", f"Unsupported trace operation {op}.")
    return Trace(op, (a, as_trace(y, at)))


def order(root):
    """Iterative postorder visits each node once, even in a deep, shared graph."""
    nodes, seen, pending = [], set(), [(root, False)]
    while pending:
        node, expanded = pending.pop()
        if expanded:
            nodes.append(node)
        elif node not in seen:
            seen.add(node)
            pending.append((node, True))
            pending.extend((parent, False) for parent in reversed(node.parents))
    return nodes


def forward(node, x, y=None):
    """Return a value and its local vector-Jacobian product."""
    if node.op == "+":
        return x + y, lambda g: (g, g)
    if node.op == "-":
        return x - y, lambda g: (g, -g)
    if node.op == "*":
        return x * y, lambda g: (g * y, g * x)
    if node.op == "/":
        return x / y, lambda g: (g / y, -g * x / (y * y))
    if node.op == "^":
        p = node.arg
        return x**p, lambda g: (g * p * x ** (p - 1) if p else g * 0,)
    if node.op == "relu":
        z = x.relu() if hasattr(x, "relu") else max(0.0, x)
        return z, lambda g: (g * (x > 0),)
    raise ValueError(f"Unexpected trace operation {node.op}")


def reverse(nodes, values, rules, seed):
    gradients = {nodes[-1]: seed}
    for node in reversed(nodes):
        if node not in rules or node not in gradients:
            continue
        for parent, g in zip(node.parents, rules[node](gradients.pop(node)), strict=True):
            if g is None or parent.op in ("constant", "input", "labels"):
                continue
            value = values[parent]
            if hasattr(value, "shape") and value.shape != g.shape:
                g = g.sum_to_size(value.shape)
            gradients[parent] = gradients[parent] + g if parent in gradients else g
    return gradients


def scalar_result(root, wrt, at):
    if not isinstance(root, Trace):
        raise FormaError(at, "E_TYPE", "Start the expression with tracked(value).")
    if wrt is not None and (not isinstance(wrt, Trace) or wrt.op != "tracked"):
        raise FormaError(at, "E_TYPE", "Differentiate with respect to a tracked scalar.")
    nodes = order(root)
    values, rules = {}, {}
    for node in nodes:
        if node.op in ("constant", "tracked"):
            values[node] = node.arg
        elif node.op in ("+", "-", "*", "/", "^", "relu"):
            values[node], rules[node] = forward(node, *(values[p] for p in node.parents))
        else:
            raise FormaError(at, "E_TYPE", "Scalar inspection needs a scalar trace.")
        if isinstance(values[node], complex) or not math.isfinite(values[node]):
            raise ValueError("Non-real or non-finite trace value")
    result = values[root] if wrt is None else reverse(nodes, values, rules, 1.0).get(wrt, 0.0)
    if not math.isfinite(result):
        raise ValueError("Non-finite derivative")
    return scalar(float(result))
