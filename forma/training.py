"""Deterministic mini-batch training for unconstrained real decisions."""

import math
import random

import sympy as sp

from .syntax import FormaError
from .values import integer, scalar, term


def train(search, goal):
    m, at, opts = search.model, search.at, search.options
    if opts.keys() - {
        "method",
        "backend",
        "steps",
        "seconds",
        "start",
        "rate",
        "batch",
        "seed",
        "atol",
        "rtol",
        "guarantee",
    }:
        return search.unsupported("incompatible training controls")
    if any(indexed for indexed, _ in m.groups.values()) or goal.has(sp.Abs, sp.Piecewise):
        return search.unsupported("training needs smooth objectives and scalar decisions")
    key = next(iter(m.objectives))
    sign = m.objectives[key][0]
    terms = [sign * f for f in m.losses[key]] if key in m.losses else [goal]
    count = len(terms)
    batch = integer(opts.get("batch", count), at)
    seed = integer(opts.get("seed", 0), at)
    rate = float(term(opts.get("rate", scalar(sp.Rational(1, 100))), at))
    atol, rtol = (
        float(term(opts.get(k, scalar(sp.Rational("1e-10"))), at)) for k in ("atol", "rtol")
    )
    if not 1 <= batch <= count or not math.isfinite(rate) or rate <= 0 or min(atol, rtol) < 0:
        raise FormaError(
            at, "E_ARG", "Check batch size, positive learning rate and nonnegative tolerances."
        )
    start = opts.get("start")
    if start is None:
        xs = [0.0] * len(m.vars)
    elif (
        isinstance(start, dict)
        and start.get("policy") == "point"
        and start["options"].keys() == m.groups.keys()
    ):
        xs = [float(term(start["options"][k], at)) for k in m.groups]
    else:
        raise FormaError(at, "E_ARG", "Supply a point with one starting value per decision.")
    if not all(map(math.isfinite, xs)):
        raise FormaError(at, "E_ARG", "A starting point must be finite.")
    gradients = [
        sp.lambdify(m.vars, [f.diff(x) for x in m.vars], "math", dummify=True) for f in terms
    ]
    rng = random.Random(seed)
    order = list(range(count))
    first = [0.0] * len(xs)
    second = first.copy()
    adam = search.method == "adam"
    search.trace.update(
        seed=seed,
        generator="Python MT19937",
        batch=batch,
        rate=rate,
        precision="binary64",
        atol=atol,
        rtol=rtol,
        stopping="full gradient infinity norm <= atol + rtol * max(1, norm(point))",
        permutations=[],
        derivative="symbolic",
    )
    if adam:
        search.trace.update(beta1=0.9, beta2=0.999, epsilon=1e-8)

    def gradient(indices):
        rows = [gradients[i](*xs) for i in indices]
        return [math.fsum(col) / len(rows) for col in zip(*rows)]

    def result(status, termination, reason=None):
        return search.report(status, tuple(sp.Float(v) for v in xs), termination, reason)

    while True:
        if batch < count:
            rng.shuffle(order)
            search.trace["permutations"].append(tuple(i + 1 for i in order))
        for j in range(0, count, batch):
            if search.stop():
                return result("feasible", "limit", "iteration or elapsed time limit")
            grad = gradient(order[j : j + batch])
            updated = []
            for i, g in enumerate(grad):
                if adam:
                    first[i] = 0.9 * first[i] + 0.1 * g
                    second[i] = 0.999 * second[i] + 0.001 * g * g
                    a, b = first[i] / (1 - 0.9**search.steps), second[i] / (1 - 0.999**search.steps)
                    g = a / (math.sqrt(b) + 1e-8)
                updated.append(xs[i] - rate * g)
            if not all(map(math.isfinite, updated)):
                return result("feasible", "failed", "nonfinite step")
            xs = updated
            norm = max(map(abs, gradient(range(count))))
            search.trace["gradientNorm"] = norm
            if norm <= atol + rtol * max(1, max(map(abs, xs))):
                return result("stationary", "completed")
