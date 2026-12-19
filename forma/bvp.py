"""Second-order ODE boundary-value solver via centered finite differences and damped Newton."""

import math
from itertools import pairwise

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.polys.polyerrors import BasePolynomialError

from .runtime import Native
from .syntax import FormaError
from .values import scalar, term


def _tridiag_pivoted_solve(lower, diag, upper, rhs):
    """O(n) partial-pivoting Gaussian elimination for a tridiagonal linear system."""
    n = len(rhs)
    if n == 0:
        return []
    lo = list(lower)
    d = list(diag)
    up = list(upper)
    ex = [0.0] * n
    b = list(rhs)
    scale = max(1.0, *(abs(v) for v in (*lo, *d, *up)))
    sing_tol = 1e-13 * scale
    for i in range(n - 1):
        if abs(lo[i + 1]) > abs(d[i]):
            d[i], lo[i + 1] = lo[i + 1], d[i]
            up[i], d[i + 1] = d[i + 1], up[i]
            ex[i], up[i + 1] = up[i + 1], ex[i]
            b[i], b[i + 1] = b[i + 1], b[i]
        if not math.isfinite(d[i]) or abs(d[i]) <= sing_tol:
            return None
        factor = lo[i + 1] / d[i]
        d[i + 1] -= factor * up[i]
        up[i + 1] -= factor * ex[i]
        b[i + 1] -= factor * b[i]
    if not math.isfinite(d[n - 1]) or abs(d[n - 1]) <= sing_tol:
        return None
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        val = b[i]
        if i + 1 < n:
            val -= up[i] * x[i + 1]
        if i + 2 < n:
            val -= ex[i] * x[i + 2]
        x[i] = val / d[i]
        if not math.isfinite(x[i]):
            return None
    return x


def _solve_bvp_grid(n, a_f, b_f, k0, v0, k1, v1, f_eval, fy_eval, fyp_eval, engine, at):
    """Solve the 2nd-order centered finite-difference BVP on n+1 nodes via damped Newton."""
    h = (b_f - a_f) / n
    if not (h > 0 and 0 < h * h < math.inf and math.isfinite(1.0 / (h * h))):
        return None
    xs = [a_f + i * h for i in range(n)] + [b_f]
    if any(p >= q for p, q in pairwise(xs)):
        return None
    inv_h2 = 1.0 / (h * h)
    inv_2h = 1.0 / (2.0 * h)

    # Initial guess matching boundary values/slopes cleanly.
    if k0 == 0 and k1 == 0:
        u = [v0 + (v1 - v0) * (i / n) for i in range(n + 1)]
    elif k0 == 1 and k1 == 0:
        u = [v1 + v0 * (xi - b_f) for xi in xs]
    elif k0 == 0 and k1 == 1:
        u = [v0 + v1 * (xi - a_f) for xi in xs]
    else:
        u = [0.0] * (n + 1)

    def residual_vec(vec):
        res = [0.0] * (n + 1)
        try:
            if k0 == 0:
                res[0] = vec[0] - v0
            else:
                res[0] = 2.0 * inv_h2 * (vec[1] - vec[0] - h * v0) - float(
                    f_eval(xs[0], vec[0], v0)
                )
            for i in range(1, n):
                yp = (vec[i + 1] - vec[i - 1]) * inv_2h
                res[i] = (vec[i - 1] - 2.0 * vec[i] + vec[i + 1]) * inv_h2 - float(
                    f_eval(xs[i], vec[i], yp)
                )
            if k1 == 0:
                res[n] = vec[n] - v1
            else:
                res[n] = 2.0 * inv_h2 * (vec[n - 1] - vec[n] + h * v1) - float(
                    f_eval(xs[n], vec[n], v1)
                )
        except (ValueError, TypeError, ArithmeticError):
            return None
        if not all(math.isfinite(r) for r in res):
            return None
        return res

    def jacobian_tridiag(vec):
        lo = [0.0] * (n + 1)
        dg = [0.0] * (n + 1)
        up = [0.0] * (n + 1)
        try:
            if k0 == 0:
                dg[0] = 1.0
            else:
                dg[0] = -2.0 * inv_h2 - float(fy_eval(xs[0], vec[0], v0))
                up[0] = 2.0 * inv_h2
            for i in range(1, n):
                yp = (vec[i + 1] - vec[i - 1]) * inv_2h
                fy_v = float(fy_eval(xs[i], vec[i], yp))
                fyp_v = float(fyp_eval(xs[i], vec[i], yp))
                lo[i] = inv_h2 + fyp_v * inv_2h
                dg[i] = -2.0 * inv_h2 - fy_v
                up[i] = inv_h2 - fyp_v * inv_2h
            if k1 == 0:
                dg[n] = 1.0
            else:
                lo[n] = 2.0 * inv_h2
                dg[n] = -2.0 * inv_h2 - float(fy_eval(xs[n], vec[n], v1))
        except (ValueError, TypeError, ArithmeticError):
            return None
        if not all(math.isfinite(v) for v in (*lo, *dg, *up)):
            return None
        return lo, dg, up

    res = residual_vec(u)
    if res is None:
        return None
    norm0 = max(1.0, max(abs(r) for r in res))
    tol = 1e-11 * norm0
    iters = 0
    for it in range(1, 51):
        engine.tick(at)
        cur_norm = max(abs(r) for r in res)
        if cur_norm <= tol:
            break
        jac = jacobian_tridiag(u)
        if jac is None:
            return None
        lo, dg, up = jac
        step = _tridiag_pivoted_solve(lo, dg, up, [-r for r in res])
        if step is None:
            return None
        # Damped Newton backtracking line search.
        lam = 1.0
        accepted = False
        for _ in range(16):
            cand = [u[i] + lam * step[i] for i in range(n + 1)]
            cand_res = residual_vec(cand)
            if cand_res is not None:
                cand_norm = max(abs(r) for r in cand_res)
                if cand_norm < cur_norm or cand_norm <= tol:
                    u, res = cand, cand_res
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            return None
        iters = it
    final_norm = max(abs(r) for r in res)
    if not math.isfinite(final_norm) or final_norm > 1e-8 * norm0:
        return None
    # Compute O(h^2) nodal slopes for C^1 cubic Hermite interpolation.
    slopes = [0.0] * (n + 1)
    slopes[0] = v0 if k0 == 1 else (-3.0 * u[0] + 4.0 * u[1] - u[2]) * inv_2h
    for i in range(1, n):
        slopes[i] = (u[i + 1] - u[i - 1]) * inv_2h
    slopes[n] = v1 if k1 == 1 else (3.0 * u[n] - 4.0 * u[n - 1] + u[n - 2]) * inv_2h
    return xs, u, slopes, final_norm, iters


def solve_ode_bvp(problem, engine, rhs, coeff, x, parsed, at, reason):
    """Solve a concrete 2nd-order two-point BVP y'' = f(x, y, y') on [a, b]."""
    from .differential import unsupported

    domain = problem.domains[0][1]
    if domain.lo == domain.hi:
        return unsupported("BVP requires a nondegenerate interval")
    if domain.guards:
        return unsupported("BVP requires unconditional domain endpoints")
    # Check that leading coefficient does not vanish on [lo, hi].
    if coeff.is_zero is not False:
        if coeff.has(AppliedUndef, sp.Derivative) or coeff.free_symbols - {x}:
            return unsupported("cannot establish a nonzero leading coefficient")
        try:
            zeros = sp.solveset(coeff, x, domain=sp.Interval(domain.lo, domain.hi))
        except (NotImplementedError, ValueError, BasePolynomialError):
            return unsupported("cannot establish a nonzero leading coefficient")
        if zeros is not sp.EmptySet:
            return unsupported("singular leading coefficient on the requested interval")

    # Classify the two boundary conditions: one at domain.lo and one at domain.hi.
    if len(parsed) != 2:
        return unsupported("two-point BVP requires two boundary conditions")
    bc_lo = [item for item in parsed if sp.simplify(item[1] - domain.lo) == 0]
    bc_hi = [item for item in parsed if sp.simplify(item[1] - domain.hi) == 0]
    if len(bc_lo) != 1 or len(bc_hi) != 1:
        return unsupported("two-point BVP requires one condition at each endpoint")
    k0, _, val0 = bc_lo[0]
    k1, _, val1 = bc_hi[0]
    if k0 not in (0, 1) or k1 not in (0, 1):
        return unsupported("BVP supports Dirichlet y(a) and Neumann y'(a) boundary conditions")

    y0_sym = sp.Dummy("y0", real=True)
    y1_sym = sp.Dummy("y1", real=True)
    f_expr = rhs.xreplace({problem.applied.diff(x): y1_sym}).xreplace({problem.applied: y0_sym})
    if f_expr.has(AppliedUndef, sp.Derivative, sp.Subs):
        return unsupported("BVP requires an explicit second-order ODE y'' = f(x, y, y')")
    fy_expr = f_expr.diff(y0_sym)
    fyp_expr = f_expr.diff(y1_sym)

    try:
        a_f = float(domain.lo.evalf())
        b_f = float(domain.hi.evalf())
        v0_f = float(val0.evalf())
        v1_f = float(val1.evalf())
    except (ValueError, TypeError, ArithmeticError):
        return unsupported("BVP requires finite concrete boundary values")
    if not all(math.isfinite(v) for v in (a_f, b_f, v0_f, v1_f)):
        return unsupported("BVP requires finite concrete boundary values")

    f_eval = sp.lambdify((x, y0_sym, y1_sym), f_expr, "math", dummify=True)
    fy_eval = sp.lambdify((x, y0_sym, y1_sym), fy_expr, "math", dummify=True)
    fyp_eval = sp.lambdify((x, y0_sym, y1_sym), fyp_expr, "math", dummify=True)

    n_fine = 64
    fine = _solve_bvp_grid(
        n_fine, a_f, b_f, k0, v0_f, k1, v1_f, f_eval, fy_eval, fyp_eval, engine, at
    )
    if fine is None:
        return unsupported("BVP Newton solver failed to converge or encountered singular Jacobian")
    xs, u_fine, slopes, max_res, iters = fine

    # Coarse grid solve (n = 32) for Richardson O(h^2) error estimate and convergence verification.
    coarse = _solve_bvp_grid(
        n_fine // 2, a_f, b_f, k0, v0_f, k1, v1_f, f_eval, fy_eval, fyp_eval, engine, at
    )
    if coarse is None:
        return unsupported("BVP coarse-grid convergence check failed")
    _, u_coarse, _, _, _ = coarse
    err_est = max(abs(u_fine[2 * i] - u_coarse[i]) for i in range(n_fine // 2 + 1)) / 3.0
    scale_u = max(1.0, max(abs(v) for v in u_fine))
    if err_est > 0.05 * scale_u:
        # Try one grid refinement (n = 128) for steep boundary layers; reject resonant/divergent BVPs.
        refined = _solve_bvp_grid(
            n_fine * 2, a_f, b_f, k0, v0_f, k1, v1_f, f_eval, fy_eval, fyp_eval, engine, at
        )
        if refined is None:
            return unsupported("BVP finite-difference discretization did not converge")
        xs_r, u_r, slopes_r, max_res_r, iters_r = refined
        err_r = max(abs(u_r[2 * i] - u_fine[i]) for i in range(n_fine + 1)) / 3.0
        scale_r = max(1.0, max(abs(v) for v in u_r))
        if err_r > 0.05 * scale_r or err_r >= err_est:
            return unsupported("BVP finite-difference discretization did not converge")
        n_fine *= 2
        xs, u_fine, slopes, max_res, iters, err_est = (
            xs_r,
            u_r,
            slopes_r,
            max_res_r,
            iters_r,
            err_r,
        )
    err_info = {"kind": "estimate", "method": "richardson", "value": err_est}

    x_exact = [
        domain.lo + (domain.hi - domain.lo) * sp.Rational(i, n_fine) for i in range(n_fine + 1)
    ]
    digits = min(engine.digits, 16)
    bc_names = ("dirichlet" if k0 == 0 else "neumann", "dirichlet" if k1 == 0 else "neumann")
    trace = {
        "kind": "approximate",
        "method": "bvp_fd_newton",
        "backend": "forma",
        "reason": reason,
        "precision": digits,
        "requestedPrecision": engine.digits,
        "arithmetic": "binary64",
        "domain": domain,
        "boundaries": bc_names,
        "nodes": n_fine + 1,
        "newtonIterations": iters,
        "maxDiscreteResidual": max_res,
        "interpolant": "cubic_hermite",
        "error": err_info,
    }
    h = (b_f - a_f) / n_fine

    def at_point(arg_x):
        problem.check_domain((arg_x,), at)
        qx = term(arg_x, at)
        if qx.free_symbols:
            raise FormaError(at, "E_ARG", "Supply a numerical coordinate.")
        xi = next((i for i, v in enumerate(x_exact) if v == qx), None)
        if xi is not None:
            return scalar(
                sp.Float(u_fine[xi], digits),
                arg_x,
                guards=problem.guards,
                trace={**trace, "sample": "node"},
            )
        xf = float(qx.evalf())
        i0 = max(0, min(n_fine - 1, int((xf - a_f) / h)))
        while i0 + 1 < n_fine and xs[i0 + 1] < xf:
            i0 += 1
        while i0 > 0 and xs[i0] > xf:
            i0 -= 1
        span = xs[i0 + 1] - xs[i0]
        s = 0.0 if span == 0.0 else (xf - xs[i0]) / span
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        val = (
            h00 * u_fine[i0]
            + h10 * span * slopes[i0]
            + h01 * u_fine[i0 + 1]
            + h11 * span * slopes[i0 + 1]
        )
        return scalar(
            sp.Float(val, digits),
            arg_x,
            guards=problem.guards,
            trace={**trace, "sample": "interpolated"},
        )

    return {
        "solution": Native(at_point),
        "trace": trace,
        "termination": "completed",
        "status": "solved",
    }
