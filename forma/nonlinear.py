"""Optional SciPy SLSQP adapter for smooth constrained nonlinear optimization."""

import math

import sympy as sp

from .syntax import FormaError
from .training import _is_smooth, _parse_start
from .values import scalar, term


def solve_slsqp(search, goal):
    m, opts, at = search.model, search.options, search.at
    if search.engine.mode == "exact":
        raise FormaError(at, "E_MODE", "SLSQP uses floating-point arithmetic.")
    if (
        not m.vars
        or search.discrete
        or len(m.objectives) != 1
        or "policy" in opts
        or opts.keys() - {"method", "backend", "steps", "seconds", "start", "atol", "rtol", "guarantee"}
    ):
        return search.unsupported("SLSQP requires one smooth continuous objective")
    if not _is_smooth(goal):
        return search.unsupported("SLSQP requires a smooth objective")
    eq_exprs, ineq_exprs = [], []
    for c in m.constraints:
        if c is sp.true:
            continue
        if c is sp.false:
            return search.report("infeasible")
        if not isinstance(c, (sp.Equality, sp.LessThan, sp.GreaterThan)):
            return search.unsupported("SLSQP requires closed equality or inequality constraints")
        if not _is_smooth(c.lhs) or not _is_smooth(c.rhs):
            return search.unsupported("SLSQP requires smooth constraints")
        if isinstance(c, sp.Equality):
            eq_exprs.append(c.lhs - c.rhs)
        elif isinstance(c, sp.GreaterThan):
            # SciPy SLSQP expects ineq(x) >= 0.
            ineq_exprs.append(c.lhs - c.rhs)
        else:
            ineq_exprs.append(c.rhs - c.lhs)
    try:
        import numpy as np
        import scipy
        from scipy.optimize import minimize
    except ImportError:
        return search.unsupported("install the solvers extra to use SciPy")

    atol = float(term(opts.get("atol", scalar(sp.Rational("1e-7"))), at))
    rtol = float(term(opts.get("rtol", scalar(sp.Rational("1e-9"))), at))
    if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) < 0:
        raise FormaError(at, "E_ARG", "Use finite nonnegative tolerances.")
    xs = _parse_start(m, opts.get("start"), at)

    f_raw = sp.lambdify(m.vars, goal, "math", dummify=True)
    g_raw = sp.lambdify(m.vars, [goal.diff(v) for v in m.vars], "math", dummify=True)

    def fun(x):
        return float(f_raw(*x))

    def jac(x):
        return np.array([float(v) for v in g_raw(*x)], dtype=float)

    constraints = []
    for kind, exprs in (("eq", eq_exprs), ("ineq", ineq_exprs)):
        for expr in exprs:
            cf = sp.lambdify(m.vars, expr, "math", dummify=True)
            cg = sp.lambdify(m.vars, [expr.diff(v) for v in m.vars], "math", dummify=True)
            constraints.append(
                {
                    "type": kind,
                    "fun": lambda x, _f=cf: float(_f(*x)),
                    "jac": lambda x, _g=cg: np.array([float(v) for v in _g(*x)], dtype=float),
                }
            )

    ftol = max(1e-12, min(atol, 1e-9)) if atol > 0 else 1e-12
    search.trace.update(
        backend="scipy",
        version=scipy.__version__,
        method="slsqp",
        kind="approximate",
        precision="binary64",
        derivative="symbolic",
        validationAtol=atol,
        validationRtol=rtol,
        validation="abs residual <= atol + rtol * max(abs(lhs), abs(rhs))",
        ftol=ftol,
        stopping="SciPy SLSQP KKT and objective-change convergence plus original-model validation",
    )

    try:
        res = minimize(
            fun,
            np.array(xs, dtype=float),
            method="SLSQP",
            jac=jac,
            constraints=constraints,
            options={"maxiter": search.limit, "ftol": ftol},
        )
    except (ValueError, OverflowError, ZeroDivisionError, FloatingPointError):
        return search.report(termination="failed", reason="nonfinite evaluation during SLSQP")

    search.steps = int(getattr(res, "nit", 0) or 0)
    search.trace["solverStatus"] = int(getattr(res, "status", -1))
    search.trace["solverMessage"] = str(getattr(res, "message", ""))
    if res.x is None or not all(math.isfinite(float(v)) for v in res.x):
        return search.report(termination="failed", reason="nonfinite SLSQP iterate")
    point = tuple(sp.Float(float(v)) for v in res.x)
    sub = m.validate(point, search.trace)
    if sub is None:
        return search.report(
            termination="limit" if res.status == 9 else "failed",
            reason="SLSQP iterate failed feasibility validation in the original model",
        )
    if res.success:
        return search.report("stationary", point, "completed")
    if res.status == 9:
        return search.report("feasible", point, "limit", "iteration limit")
    return search.report("feasible", point, "failed", str(res.message))
