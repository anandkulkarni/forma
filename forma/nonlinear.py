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
        or opts.keys()
        - {"method", "backend", "steps", "seconds", "start", "atol", "rtol", "guarantee"}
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
        from scipy.optimize import lsq_linear, minimize
    except ImportError:
        return search.unsupported("install the solvers extra to use SciPy")

    atol = float(term(opts.get("atol", scalar(sp.Rational("1e-7"))), at))
    rtol = float(term(opts.get("rtol", scalar(sp.Rational("1e-9"))), at))
    if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) < 0:
        raise FormaError(at, "E_ARG", "Use finite nonnegative tolerances.")
    xs = _parse_start(m, opts.get("start"), at)

    def check_time():
        if search.timed_out():
            raise TimeoutError

    def iteration(_x):
        search.steps += 1
        check_time()

    def compile_function(expr):
        val = sp.lambdify(m.vars, expr, "math", dummify=True)
        grad = sp.lambdify(m.vars, [expr.diff(v) for v in m.vars], "math", dummify=True)

        def fun(x):
            check_time()
            value = float(val(*x))
            if not math.isfinite(value):
                raise FloatingPointError
            return value

        def jac(x):
            check_time()
            g = np.asarray(grad(*x), dtype=float)
            if not np.isfinite(g).all():
                raise FloatingPointError
            return g

        return fun, jac

    fun, jac = compile_function(goal)

    constraints = []
    for kind, exprs in (("eq", eq_exprs), ("ineq", ineq_exprs)):
        for expr in exprs:
            cf, cg = compile_function(expr)
            constraints.append({"type": kind, "fun": cf, "jac": cg})

    # SLSQP's objective change can be much smaller than the first-order residual.
    ftol = 1e-12
    search.trace.update(
        backend="scipy",
        version=scipy.__version__,
        method="slsqp",
        kind="approximate",
        precision="binary64",
        derivative="symbolic",
        start=tuple(xs),
        validationAtol=atol,
        validationRtol=rtol,
        validation="abs residual <= atol + rtol * max(abs(lhs), abs(rhs))",
        ftol=ftol,
        stopping="SLSQP ftol followed by feasibility and first-order checks in the original model",
    )

    def stationary(x):
        # With inequalities h >= 0, stationarity requires grad(f) = J^T lambda.
        # Equality multipliers are free. Only active inequalities may carry weight.
        g = jac(x)
        columns, lower, slacks = [], [], []
        for c in constraints:
            equality = c["type"] == "eq"
            slack = c["fun"](x)
            if equality or abs(slack) <= atol + rtol * max(1.0, abs(slack)):
                columns.append(c["jac"](x))
                lower.append(-np.inf if equality else 0.0)
                slacks.append(0.0 if equality else slack)
        residual = g
        complementarity = 0.0
        if columns:
            matrix = np.column_stack(columns)
            fit = lsq_linear(matrix, g, bounds=(lower, np.inf), method="bvls")
            check_time()
            if not fit.success or not np.isfinite(fit.x).all():
                return False
            residual = g - matrix @ fit.x
            complementarity = float(np.linalg.norm(fit.x * slacks, ord=np.inf))
        error = float(np.linalg.norm(residual, ord=np.inf))
        threshold = atol + rtol * max(1.0, float(np.linalg.norm(g, ord=np.inf)))
        search.trace.update(
            stationarityResidual=error,
            complementarityResidual=complementarity,
            stationarityTolerance=threshold,
            stationarityTest="KKT infinity norms <= atol + rtol * max(1, gradient infinity norm)",
        )
        return error <= threshold and complementarity <= threshold

    try:
        check_time()
        res = minimize(
            fun,
            np.array(xs, dtype=float),
            method="SLSQP",
            jac=jac,
            constraints=constraints,
            callback=iteration,
            options={"maxiter": search.limit, "ftol": ftol},
        )
        search.steps = int(getattr(res, "nit", 0) or 0)
        check_time()
    except TimeoutError:
        return search.report(termination="limit", reason="elapsed time limit")
    except (ArithmeticError, ValueError, TypeError):
        return search.report(termination="failed", reason="nonfinite evaluation during SLSQP")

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
    try:
        fun(res.x)
        if res.success:
            if stationary(res.x):
                return search.report("stationary", point, "completed")
            return search.report("feasible", point, "completed", "stationarity not established")
    except TimeoutError:
        return search.report("feasible", point, "limit", "elapsed time limit")
    except (ArithmeticError, ValueError, TypeError, np.linalg.LinAlgError):
        return search.report(termination="failed", reason="failed SLSQP point evaluation")
    if res.status == 9:
        return search.report("feasible", point, "limit", "iteration limit")
    return search.report("feasible", point, "failed", str(res.message))
