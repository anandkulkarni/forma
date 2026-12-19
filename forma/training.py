"""Deterministic gradient, Adam and BFGS methods for unconstrained real decisions."""

import math
import random

import sympy as sp
from sympy.core.function import AppliedUndef

from .syntax import FormaError
from .values import Family, integer, scalar, shape, term

NONSMOOTH = (sp.Abs, sp.Piecewise, sp.floor, sp.ceiling, sp.sign, sp.Max, sp.Min, sp.Mod)


def _is_smooth(expr):
    return not expr.has(*NONSMOOTH, AppliedUndef, sp.Derivative)


def _tolerances(opts, at):
    tolerances = tuple(
        float(term(opts.get(k, scalar(sp.Rational("1e-10"))), at)) for k in ("atol", "rtol")
    )
    if not all(math.isfinite(v) and v >= 0 for v in tolerances):
        raise FormaError(at, "E_ARG", "Use finite nonnegative tolerances.")
    return tolerances


def _symmetric_eigenvalues(mat):
    """Real eigenvalues of a small symmetric matrix via cyclic Jacobi rotations."""
    n = len(mat)
    if n == 0:
        return []
    if n == 1:
        return [float(mat[0][0])]
    a = [[0.5 * (float(mat[i][j]) + float(mat[j][i])) for j in range(n)] for i in range(n)]
    for _ in range(50 * n * n):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off, p, q = val, i, j
        diag_scale = max(1.0, *(abs(a[i][i]) for i in range(n)))
        if max_off <= 1e-14 * diag_scale:
            break
        apq = a[p][q]
        tau = (a[q][q] - a[p][p]) / (2.0 * apq)
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.hypot(1.0, tau))
        c = 1.0 / math.hypot(1.0, t)
        s = t * c
        app, aqq = a[p][p], a[q][q]
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = a[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
    return sorted(a[i][i] for i in range(n))


def _classify_curvature(eigs):
    min_eig, max_eig = eigs[0], eigs[-1]
    scale = max(1.0, abs(min_eig), abs(max_eig))
    tol = 1e-8 * scale
    if min_eig > tol:
        kind = "positive_definite"
    elif max_eig < -tol:
        kind = "negative_definite"
    elif min_eig < -tol and max_eig > tol:
        kind = "indefinite"
    elif min_eig >= -tol:
        kind = "positive_semidefinite"
    else:
        kind = "negative_semidefinite"
    # Only opposite signs witness both ascending and descending directions.
    saddle = kind == "indefinite"
    return kind, min_eig, max_eig, saddle


def _second_order_diagnostics(variables, goal, xs, trace):
    """Evaluate exact symbolic Hessian at a stationary iterate to detect saddles."""
    n = len(variables)
    if n == 0:
        return
    if n > 32:
        trace["secondOrder"] = "skipped_high_dimension"
        return
    try:
        grads = [goal.diff(v) for v in variables]
        upper = [grads[i].diff(variables[j]) for i in range(n) for j in range(i, n)]
        eval_h = sp.lambdify(variables, upper, "math", dummify=True)
        vals = [float(v) for v in eval_h(*xs)]
        if not all(map(math.isfinite, vals)):
            trace["secondOrder"] = "unavailable"
            return
    except (ArithmeticError, ValueError, TypeError, NameError):
        trace["secondOrder"] = "unavailable"
        return
    h = [[0.0] * n for _ in range(n)]
    idx = 0
    for i in range(n):
        for j in range(i, n):
            h[i][j] = h[j][i] = vals[idx]
            idx += 1
    eigs = _symmetric_eigenvalues(h)
    kind, min_eig, max_eig, saddle = _classify_curvature(eigs)
    trace.update(
        secondOrder=kind,
        hessianMinEigenvalue=min_eig,
        hessianMaxEigenvalue=max_eig,
        saddleDetected=saddle,
    )


def _evaluator(variables, goal):
    """Evaluate the original full loss and its gradient at a trial point."""
    evaluate = sp.lambdify(
        variables, [goal, *(goal.diff(x) for x in variables)], "math", dummify=True
    )

    def eval_fg(point):
        try:
            value, *grad = map(float, evaluate(*point))
        except (ArithmeticError, ValueError, TypeError, NameError):
            return None, None
        if not math.isfinite(value) or not all(map(math.isfinite, grad)):
            return None, None
        return value, grad

    return eval_fg


def _parse_start(m, start, at):
    if start is None:
        return [0.0] * len(m.vars)
    if not (
        isinstance(start, dict)
        and start.get("policy") == "point"
        and start["options"].keys() == m.groups.keys()
    ):
        raise FormaError(at, "E_ARG", "Supply a point with one starting value per decision.")
    by_var = {}
    for name, (indexed, entries) in m.groups.items():
        supplied = start["options"][name]
        if not indexed:
            if isinstance(supplied, (tuple, Family)):
                raise FormaError(at, "E_ARG", f"Expected a scalar starting value for {name}.")
            by_var[entries[()].term] = float(term(supplied, at))
            continue
        if isinstance(supplied, Family):
            if supplied.entries.keys() != entries.keys():
                raise FormaError(at, "E_ARG", f"Starting keys for {name} do not match.")
            for k, v in entries.items():
                by_var[v.term] = float(term(supplied.entries[k], at))
            continue
        if not isinstance(supplied, tuple):
            raise FormaError(at, "E_ARG", f"Supply an array starting value for indexed {name}.")
        dims = shape(supplied)
        expected_keys = _grid_keys(dims)
        if list(entries) != expected_keys:
            raise FormaError(
                at, "E_ARG", f"Starting shape {dims} for {name} does not match its index domain."
            )
        for k, v in entries.items():
            cur = supplied
            for idx in k:
                cur = cur[int(idx.term) - 1]
            by_var[v.term] = float(term(cur, at))
    xs = [by_var[v] for v in m.vars]
    if not all(map(math.isfinite, xs)):
        raise FormaError(at, "E_ARG", "A starting point must be finite.")
    return xs


def _grid_keys(dims, prefix=()):
    if not dims:
        return [prefix]
    out = []
    for i in range(1, dims[0] + 1):
        out.extend(_grid_keys(dims[1:], (*prefix, scalar(i))))
    return out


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
    if not _is_smooth(goal):
        return search.unsupported("training needs smooth objectives")
    key = next(iter(m.objectives))
    sign = m.objectives[key][0]
    if key in m.losses:
        loss_kind, raw_terms = m.losses[key]
        terms = [sign * f for f in raw_terms]
    else:
        loss_kind, terms = "mean", [goal]
    count = len(terms)
    batch = integer(opts.get("batch", count), at)
    seed = integer(opts.get("seed", 0), at)
    rate = float(term(opts.get("rate", scalar(sp.Rational(1, 100))), at))
    atol, rtol = _tolerances(opts, at)
    if not 1 <= batch <= count or not math.isfinite(rate) or rate <= 0:
        raise FormaError(
            at, "E_ARG", "Check batch size, positive learning rate and nonnegative tolerances."
        )
    xs = _parse_start(m, opts.get("start"), at)
    eval_fg = _evaluator(m.vars, goal)
    _, full_grad = eval_fg(xs)
    if full_grad is None:
        return search.unsupported("objective or gradient is not finite at the starting point")
    if batch < count:
        gradients = [
            sp.lambdify(m.vars, [f.diff(x) for x in m.vars], "math", dummify=True) for f in terms
        ]
    rng = random.Random(seed)
    order = list(range(count))
    first = [0.0] * len(xs)
    second = first.copy()
    adam = search.method == "adam"
    scale = float(count) if loss_kind == "sum" else 1.0
    search.trace.update(
        start=tuple(xs),
        seed=seed,
        generator="Python MT19937",
        batch=batch,
        lossKind=loss_kind,
        rate=rate,
        precision="binary64",
        atol=atol,
        rtol=rtol,
        stopping="full gradient infinity norm <= atol + rtol * max(1, infinity norm of point)",
        permutations=[],
        derivative="symbolic",
    )
    if adam:
        search.trace.update(beta1=0.9, beta2=0.999, epsilon=1e-8)

    def batch_gradient(indices):
        rows = [gradients[i](*xs) for i in indices]
        factor = scale / len(rows)
        return [math.fsum(col) * factor for col in zip(*rows)]

    def result(status, termination, reason=None):
        return search.report(status, tuple(sp.Float(v) for v in xs), termination, reason)

    j = count
    while True:
        norm = max(map(abs, full_grad))
        search.trace["gradientNorm"] = norm
        if norm <= atol + rtol * max(1, max(map(abs, xs))):
            _second_order_diagnostics(m.vars, goal, xs, search.trace)
            return result("stationary", "completed")
        if search.stop():
            return result("feasible", "limit", "iteration or elapsed time limit")
        grad = full_grad
        if batch < count:
            if j >= count:
                rng.shuffle(order)
                search.trace["permutations"].append(tuple(i + 1 for i in order))
                j = 0
            try:
                grad = batch_gradient(order[j : j + batch])
            except (ArithmeticError, ValueError, TypeError, NameError):
                return result("feasible", "failed", "invalid batch gradient")
            j += batch
        updated = []
        for i, g in enumerate(grad):
            if adam:
                first[i] = 0.9 * first[i] + 0.1 * g
                second[i] = 0.999 * second[i] + 0.001 * g * g
                if not math.isfinite(second[i]):
                    return result("feasible", "failed", "nonfinite Adam moment")
                a, b = first[i] / (1 - 0.9**search.steps), second[i] / (1 - 0.999**search.steps)
                g = a / (math.sqrt(b) + 1e-8)
            updated.append(xs[i] - rate * g)
        if not all(map(math.isfinite, updated)):
            return result("feasible", "failed", "nonfinite step")
        _, full_grad = eval_fg(updated)
        if full_grad is None:
            return result("feasible", "failed", "nonfinite objective or gradient at trial point")
        xs = updated


def bfgs(search, goal, fallback_reason=None):
    """Quasi-Newton BFGS with Armijo backtracking line search and symbolic gradients."""
    m, at, opts = search.model, search.at, search.options
    if opts.keys() - {
        "method",
        "backend",
        "steps",
        "seconds",
        "start",
        "atol",
        "rtol",
        "guarantee",
    }:
        return search.unsupported("incompatible BFGS controls")
    if not _is_smooth(goal):
        return search.unsupported("BFGS needs a smooth unconstrained objective")
    atol, rtol = _tolerances(opts, at)
    xs = _parse_start(m, opts.get("start"), at)
    n = len(xs)
    eval_fg = _evaluator(m.vars, goal)

    search.trace.update(
        method="bfgs",
        start=tuple(xs),
        kind="approximate",
        precision="binary64",
        atol=atol,
        rtol=rtol,
        derivative="symbolic",
        lineSearch="Armijo backtracking",
        stopping="full gradient infinity norm <= atol + rtol * max(1, infinity norm of point)",
    )
    if fallback_reason:
        search.trace["reason"] = fallback_reason

    f_cur, g_cur = eval_fg(xs)
    if f_cur is None:
        return search.unsupported("objective or gradient is not finite at the starting point")

    def result(status, termination, reason=None):
        return search.report(status, tuple(sp.Float(v) for v in xs), termination, reason)

    def identity():
        return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    inv_h = identity()
    c1 = 1e-4

    while True:
        norm = max(map(abs, g_cur))
        search.trace["gradientNorm"] = norm
        if norm <= atol + rtol * max(1.0, max(map(abs, xs))):
            _second_order_diagnostics(m.vars, goal, xs, search.trace)
            return result("stationary", "completed")
        if search.stop():
            return result("feasible", "limit", "iteration or elapsed time limit")

        direction = [-math.fsum(inv_h[i][j] * g_cur[j] for j in range(n)) for i in range(n)]
        slope = math.fsum(g_cur[i] * direction[i] for i in range(n))
        used_steepest = False
        if not math.isfinite(slope) or slope >= 0.0:
            inv_h = identity()
            direction = [-v for v in g_cur]
            slope = math.fsum(g_cur[i] * direction[i] for i in range(n))
            used_steepest = True

        # Armijo backtracking with one steepest-descent reset fallback.
        accepted = False
        for attempt in range(2):
            alpha = 1.0
            for _ in range(50):
                if search.timed_out():
                    return result("feasible", "limit", "elapsed time limit")
                cand = [xs[i] + alpha * direction[i] for i in range(n)]
                f_new, g_new = eval_fg(cand)
                if f_new is not None and f_new <= f_cur + c1 * alpha * slope:
                    accepted = True
                    break
                alpha *= 0.5
            if accepted or used_steepest or attempt == 1:
                break
            inv_h = identity()
            direction = [-v for v in g_cur]
            slope = math.fsum(g_cur[i] * direction[i] for i in range(n))
            used_steepest = True

        if not accepted:
            return result("feasible", "failed", "line search failed to find a descent step")

        s = [cand[i] - xs[i] for i in range(n)]
        y = [g_new[i] - g_cur[i] for i in range(n)]
        sy = math.fsum(a * b for a, b in zip(s, y))
        s_norm = math.sqrt(math.fsum(a * a for a in s))
        y_norm = math.sqrt(math.fsum(b * b for b in y))
        if sy > 1e-12 * s_norm * y_norm:
            rho = 1.0 / sy
            # H_new = (I - rho s y^T) H (I - rho y s^T) + rho s s^T
            hy = [math.fsum(inv_h[i][j] * y[j] for j in range(n)) for i in range(n)]
            yhy = math.fsum(y[i] * hy[i] for i in range(n))
            coef = rho * (1.0 + rho * yhy)
            next_h = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(n):
                    next_h[i][j] = (
                        inv_h[i][j] - rho * (s[i] * hy[j] + hy[i] * s[j]) + coef * s[i] * s[j]
                    )
            inv_h = next_h
        xs, f_cur, g_cur = cand, f_new, g_new
