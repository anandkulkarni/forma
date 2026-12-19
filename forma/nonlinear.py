"""Optional SciPy SLSQP adapter for smooth constrained nonlinear optimization."""

import math

import sympy as sp

from .syntax import FormaError
from .training import _classify_curvature, _is_smooth, _parse_start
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
            constraints.append({"type": kind, "fun": cf, "jac": cg, "expr": expr})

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

    def record_second_order(x, active_exprs, lambdas, matrix):
        n = len(m.vars)
        if n > 32:
            search.trace["secondOrder"] = "skipped_high_dimension"
            return
        try:
            check_time()
            # L(x) = f(x) - sum_k lambda_k c_k(x) matches grad(f) = J^T lambda.
            lagrangian = goal
            for lam, expr in zip(lambdas, active_exprs):
                if lam != 0.0:
                    lagrangian = lagrangian - sp.Float(lam) * expr
            grads = [lagrangian.diff(v) for v in m.vars]
            upper = [grads[i].diff(m.vars[j]) for i in range(n) for j in range(i, n)]
            eval_h = sp.lambdify(m.vars, upper, "math", dummify=True)
            vals = [float(v) for v in eval_h(*x)]
            check_time()
            if not all(map(math.isfinite, vals)):
                search.trace["secondOrder"] = "unavailable"
                return
            h_lag = np.zeros((n, n), dtype=float)
            idx = 0
            for i in range(n):
                for j in range(i, n):
                    h_lag[i, j] = h_lag[j, i] = vals[idx]
                    idx += 1
            if matrix is None:
                z_basis = np.eye(n, dtype=float)
            else:
                j_act = matrix.T
                _, svals, vt = np.linalg.svd(j_act, full_matrices=True)
                tol_s = 1e-8 * max(1.0, float(svals[0])) if svals.size else 1e-8
                rank = int(np.sum(svals > tol_s))
                z_basis = vt[rank:].T
            tangent_dim = int(z_basis.shape[1])
            search.trace["tangentSpaceDimension"] = tangent_dim
            if tangent_dim == 0:
                search.trace.update(secondOrder="vertex_determined", saddleDetected=False)
                return
            reduced = z_basis.T @ h_lag @ z_basis
            reduced = 0.5 * (reduced + reduced.T)
            eigs = [float(v) for v in np.linalg.eigvalsh(reduced)]
            kind, min_eig, max_eig, saddle = _classify_curvature(eigs)
            search.trace.update(
                secondOrder=kind,
                reducedHessianMinEigenvalue=min_eig,
                reducedHessianMaxEigenvalue=max_eig,
                saddleDetected=saddle,
            )
        except TimeoutError:
            raise
        except (ArithmeticError, ValueError, TypeError, NameError, np.linalg.LinAlgError):
            search.trace["secondOrder"] = "unavailable"

    def stationary(x):
        # With inequalities h >= 0, stationarity requires grad(f) = J^T lambda.
        # Equality multipliers are free. Only active inequalities may carry weight.
        g = jac(x)
        columns, lower, slacks, active_exprs = [], [], [], []
        for c in constraints:
            equality = c["type"] == "eq"
            slack = c["fun"](x)
            if equality or abs(slack) <= atol + rtol * max(1.0, abs(slack)):
                columns.append(c["jac"](x))
                lower.append(-np.inf if equality else 0.0)
                slacks.append(0.0 if equality else slack)
                active_exprs.append(c["expr"])
        residual = g
        complementarity = 0.0
        lambdas = ()
        matrix = None
        if columns:
            matrix = np.column_stack(columns)
            fit = lsq_linear(matrix, g, bounds=(lower, np.inf), method="bvls")
            check_time()
            if not fit.success or not np.isfinite(fit.x).all():
                return False
            lambdas = tuple(float(v) for v in fit.x)
            residual = g - matrix @ fit.x
            complementarity = float(np.linalg.norm(fit.x * slacks, ord=np.inf))
        error = float(np.linalg.norm(residual, ord=np.inf))
        threshold = atol + rtol * max(1.0, float(np.linalg.norm(g, ord=np.inf)))
        search.trace.update(
            stationarityResidual=error,
            complementarityResidual=complementarity,
            stationarityTolerance=threshold,
            stationarityTest="KKT infinity norms <= atol + rtol * max(1, gradient infinity norm)",
            activeConstraintCount=len(columns),
            lagrangeMultipliers=lambdas,
        )
        ok = error <= threshold and complementarity <= threshold
        if ok:
            record_second_order(x, active_exprs, lambdas, matrix)
        return ok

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
