"""Exact and Crank-Nicolson solvers for forced reaction-advection-diffusion 1D PDEs."""

import math

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.polys.polyerrors import BasePolynomialError

from .runtime import Native
from .syntax import FormaError
from .values import scalar, term


def _tridiag_pivoted_solve(lower, diag, upper, rhs):
    """O(n) partial-pivoting elimination for a general tridiagonal system."""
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


def _split_separable_modes(expr, x, t, x0, x1, k0, k1):
    """Decompose expr(x, t) into [(phi(x), rate, h(t)), ...] over homogeneous eigenmodes."""
    from .differential import _bc_zero

    simplified = sp.simplify(expr)
    if simplified == 0:
        return []
    terms = sp.Add.make_args(sp.expand(simplified))
    grouped = []
    for piece in terms:
        if piece == 0:
            continue
        ht, phi = piece.as_independent(x, as_Add=False)
        if ht.has(x):
            return None
        rate = sp.simplify(phi.diff(x, 2) / phi)
        if (
            rate.has(x, t)
            or sp.simplify(phi.diff(x, 2) - rate * phi) != 0
            or not _bc_zero(phi, x, x0, k0)
            or not _bc_zero(phi, x, x1, k1)
        ):
            return None
        # Merge terms with identical spatial factor phi and eigenvalue rate.
        merged = False
        for idx, (g_phi, g_rate, g_ht) in enumerate(grouped):
            if sp.simplify(g_rate - rate) == 0 and sp.simplify(g_phi - phi) == 0:
                grouped[idx] = (g_phi, g_rate, sp.simplify(g_ht + ht))
                merged = True
                break
        if not merged:
            grouped.append((phi, rate, ht))
    return grouped


def _steady_particular(diffusivity, reaction, source, x, t, space, bc0, bc1):
    """Solve D*S''(x) + r*S(x) + f(x) = 0 with time-independent BCs when possible."""
    k0, v0 = bc0
    k1, v1 = bc1
    if (
        diffusivity.has(t)
        or reaction.has(t)
        or source.has(t)
        or v0.has(t)
        or v1.has(t)
        or diffusivity == 0
    ):
        return None
    if source == 0 and reaction == 0:
        from .differential import _steady_state

        return _steady_state(x, space.lo, space.hi, bc0, bc1, t)
    s_fn = sp.Function("_steady_s")(x)
    ode = diffusivity * s_fn.diff(x, 2) + reaction * s_fn + source
    ics = {
        (s_fn.subs(x, space.lo) if k0 == "dirichlet" else s_fn.diff(x).subs(x, space.lo)): v0,
        (s_fn.subs(x, space.hi) if k1 == "dirichlet" else s_fn.diff(x).subs(x, space.hi)): v1,
    }
    try:
        sol = sp.dsolve(ode, s_fn, ics=ics)
    except (NotImplementedError, ValueError, TypeError, BasePolynomialError):
        return None
    if not isinstance(sol, sp.Equality) or sol.lhs != s_fn:
        return None
    cand = sp.simplify(sol.rhs)
    if cand.has(sp.Integral, sp.Order, AppliedUndef):
        return None
    # Verify exact ODE and both BCs on cand.
    if sp.simplify(diffusivity * cand.diff(x, 2) + reaction * cand + source) != 0:
        return None
    b0_val = cand.subs(x, space.lo) if k0 == "dirichlet" else cand.diff(x).subs(x, space.lo)
    b1_val = cand.subs(x, space.hi) if k1 == "dirichlet" else cand.diff(x).subs(x, space.hi)
    if sp.simplify(b0_val - v0) != 0 or sp.simplify(b1_val - v1) != 0:
        return None
    return cand


def _solve_modal_ode(rate, diffusivity, reaction, h_t, a0, t, t0):
    """Solve a'(t) = (D(t)*rate + r(t))*a(t) + h(t), a(t0) = a0 by integrating factor."""
    lam_t = sp.simplify(diffusivity * rate + reaction)
    tau = sp.integrate(lam_t, (t, t0, t))
    if tau.has(sp.Integral):
        return None
    if h_t == 0:
        return sp.simplify(a0 * sp.exp(tau))
    s_dummy = sp.Dummy("tau_s", real=True)
    tau_s = tau.subs(t, s_dummy)
    integrand = sp.simplify(h_t.subs(t, s_dummy) * sp.exp(-tau_s))
    duhamel = sp.integrate(integrand, (s_dummy, t0, t))
    if duhamel.has(sp.Integral):
        return None
    return sp.simplify(sp.exp(tau) * (a0 + duhamel))


def _solve_parabolic_cn(
    problem,
    engine,
    diffusivity,
    advection,
    reaction,
    source,
    x,
    t,
    space,
    time,
    bc0,
    bc1,
    profile,
    options,
    at,
    reason,
):
    """Second-order Crank-Nicolson solver for u_t = D*u_xx + a*u_x + r*u + f(x, t)."""
    from .differential import _coefficient_bounds, _pde_mesh, unsupported

    bounds = _coefficient_bounds(diffusivity, problem.domains)
    if bounds is None:
        return unsupported(
            "Crank-Nicolson requires a finite nonnegative diffusivity on the domain"
        )
    nx = 48
    mesh = _pde_mesh(space, time, nx)
    if mesh is None:
        return unsupported("spatial grid cannot be represented cleanly in binary64")
    x_exact, xs, dx, t0_f, t1_f = mesh
    span_t = t1_f - t0_f
    if "step" in options:
        dt_val = options["step"]
        dt_f = float(dt_val.term.evalf())
        if not (math.isfinite(dt_f) and dt_f > 0):
            return unsupported("step size must be positive")
        nt = max(1, math.ceil(span_t / dt_f - 1e-12))
        if nt > 50000:
            return unsupported("requested step size requires too many Crank-Nicolson steps")
        ts = [t0_f + k * dt_f for k in range(nt)] + [t1_f]
        if ts[-1] <= ts[-2]:
            ts = ts[:-1]
            nt = len(ts) - 1
        t_exact = [time.lo + k * dt_val.term for k in range(nt)] + [time.hi]
    else:
        nt = 48
        dt_f = span_t / nt
        ts = [t0_f + k * dt_f for k in range(nt)] + [t1_f]
        t_exact = [time.lo + (time.hi - time.lo) * sp.Rational(k, nt) for k in range(nt + 1)]

    k0, v0_expr = bc0
    k1, v1_expr = bc1
    d_fn = sp.lambdify((x, t), diffusivity, "math", dummify=True)
    a_fn = sp.lambdify((x, t), advection, "math", dummify=True)
    r_fn = sp.lambdify((x, t), reaction, "math", dummify=True)
    f_fn = sp.lambdify((x, t), source, "math", dummify=True)
    init_fn = sp.lambdify(x, profile, "math", dummify=True)
    b0_fn = sp.lambdify(t, v0_expr, "math", dummify=True)
    b1_fn = sp.lambdify(t, v1_expr, "math", dummify=True)

    try:
        u = [float(init_fn(xi)) for xi in xs]
        if k0 == "dirichlet":
            u[0] = float(b0_fn(t0_f))
        if k1 == "dirichlet":
            u[nx] = float(b1_fn(t0_f))
    except (ValueError, TypeError, ArithmeticError):
        return unsupported("could not evaluate parabolic PDE initial or boundary data")
    if any(not math.isfinite(v) for v in u):
        return unsupported("non-finite initial data in parabolic PDE")

    frames = [u[:]]
    inv_dx2 = 1.0 / (dx * dx)
    inv_2dx = 1.0 / (2.0 * dx)

    for step_idx in range(nt):
        engine.tick(at)
        tc, tn = ts[step_idx], ts[step_idx + 1]
        dt = tn - tc
        tm = 0.5 * (tc + tn)
        half_dt = 0.5 * dt
        try:
            d_m = [float(d_fn(xi, tm)) for xi in xs]
            a_m = [float(a_fn(xi, tm)) for xi in xs]
            r_m = [float(r_fn(xi, tm)) for xi in xs]
            f_c = [float(f_fn(xi, tc)) for xi in xs]
            f_n = [float(f_fn(xi, tn)) for xi in xs]
            bc0_c, bc0_n = float(b0_fn(tc)), float(b0_fn(tn))
            bc1_c, bc1_n = float(b1_fn(tc)), float(b1_fn(tn))
        except (ValueError, TypeError, ArithmeticError):
            return unsupported("could not evaluate parabolic PDE coefficients")

        lo = [0.0] * (nx + 1)
        dg = [0.0] * (nx + 1)
        up = [0.0] * (nx + 1)
        rhs = [0.0] * (nx + 1)

        if k0 == "dirichlet":
            dg[0] = 1.0
            rhs[0] = bc0_n
        else:
            # Ghost point u[-1] = u[1] - 2*dx*q0, u_x(x0) = q0.
            c_lap = 2.0 * d_m[0] * inv_dx2
            dg[0] = 1.0 + half_dt * (c_lap - r_m[0])
            up[0] = -half_dt * c_lap
            lu_c = c_lap * (u[1] - u[0] - dx * bc0_c) + a_m[0] * bc0_c + r_m[0] * u[0]
            rhs[0] = (
                u[0]
                + half_dt * (lu_c - c_lap * dx * bc0_n + a_m[0] * bc0_n + f_c[0] + f_n[0])
            )

        for i in range(1, nx):
            c_sub = d_m[i] * inv_dx2 - a_m[i] * inv_2dx
            c_mid = -2.0 * d_m[i] * inv_dx2 + r_m[i]
            c_sup = d_m[i] * inv_dx2 + a_m[i] * inv_2dx
            lo[i] = -half_dt * c_sub
            dg[i] = 1.0 - half_dt * c_mid
            up[i] = -half_dt * c_sup
            rhs[i] = (
                u[i]
                + half_dt * (c_sub * u[i - 1] + c_mid * u[i] + c_sup * u[i + 1] + f_c[i] + f_n[i])
            )

        if k1 == "dirichlet":
            dg[nx] = 1.0
            rhs[nx] = bc1_n
        else:
            c_lap = 2.0 * d_m[nx] * inv_dx2
            lo[nx] = -half_dt * c_lap
            dg[nx] = 1.0 + half_dt * (c_lap - r_m[nx])
            lu_c = c_lap * (u[nx - 1] - u[nx] + dx * bc1_c) + a_m[nx] * bc1_c + r_m[nx] * u[nx]
            rhs[nx] = (
                u[nx]
                + half_dt * (lu_c + c_lap * dx * bc1_n + a_m[nx] * bc1_n + f_c[nx] + f_n[nx])
            )

        u_next = _tridiag_pivoted_solve(lo, dg, up, rhs)
        if u_next is None or any(not math.isfinite(v) for v in u_next):
            return unsupported("Crank-Nicolson tridiagonal step failed or became non-finite")
        u = u_next
        frames.append(u[:])

    digits = min(engine.digits, 16)
    trace = {
        "kind": "approximate",
        "method": "crank_nicolson",
        "backend": "forma",
        "reason": reason,
        "precision": digits,
        "requestedPrecision": engine.digits,
        "arithmetic": "binary64",
        "grid": nx + 1,
        "steps": nt,
        "boundaries": (k0, k1),
        "interpolant": "bilinear",
    }

    def at_point(arg_x, arg_t):
        problem.check_domain((arg_x, arg_t), at)
        qx, qt = term(arg_x, at), term(arg_t, at)
        if qx.free_symbols or qt.free_symbols:
            raise FormaError(at, "E_ARG", "Supply numerical coordinates.")
        xi = next((i for i, v in enumerate(x_exact) if v == qx), None)
        tk = next((k for k, v in enumerate(t_exact) if v == qt), None)
        if xi is not None and tk is not None:
            return scalar(
                sp.Float(frames[tk][xi], digits),
                arg_x,
                arg_t,
                guards=problem.guards,
                trace={**trace, "sample": "node"},
            )
        xf, tf = float(qx.evalf()), float(qt.evalf())
        i0 = max(0, min(nx - 1, int((xf - xs[0]) / dx)))
        while i0 + 1 < nx and xs[i0 + 1] < xf:
            i0 += 1
        while i0 > 0 and xs[i0] > xf:
            i0 -= 1
        k_lo, k_hi = 0, nt
        while k_lo + 1 < k_hi:
            mid = (k_lo + k_hi) // 2
            if ts[mid] <= tf:
                k_lo = mid
            else:
                k_hi = mid
        wx = 0.0 if xs[i0 + 1] == xs[i0] else (xf - xs[i0]) / (xs[i0 + 1] - xs[i0])
        wt = 0.0 if ts[k_lo + 1] == ts[k_lo] else (tf - ts[k_lo]) / (ts[k_lo + 1] - ts[k_lo])
        v00 = frames[k_lo][i0]
        v10 = frames[k_lo][i0 + 1]
        v01 = frames[k_lo + 1][i0]
        v11 = frames[k_lo + 1][i0 + 1]
        val = (
            (1.0 - wt) * ((1.0 - wx) * v00 + wx * v10)
            + wt * ((1.0 - wx) * v01 + wx * v11)
        )
        return scalar(
            sp.Float(val, digits),
            arg_x,
            arg_t,
            guards=problem.guards,
            trace={**trace, "sample": "interpolated"},
        )

    return {
        "termination": "completed",
        "status": "solved",
        "solution": Native(at_point),
        "trace": trace,
    }


def solve_parabolic_1d(problem, engine, eq, conditions, x, t, space, time, params, options, at):
    """Solve forced reaction-advection-diffusion 1D PDE: u_t = D*u_xx + a*u_x + r*u + f(x, t)."""
    from .differential import _eigenmodes, _extract_heat_conditions, unsupported

    method = options.get("method", "auto")
    backend = options.get("backend", "auto")
    u = problem.applied
    ut = u.diff(t)
    ux = u.diff(x)
    uxx = u.diff(x, 2)
    eq_exp = sp.expand(eq)
    coeff_ut = eq_exp.coeff(ut)
    if coeff_ut.is_zero is not False or coeff_ut.has(AppliedUndef, sp.Derivative):
        return unsupported("expected a 1D parabolic PDE")

    # Normalize: u_t - D*u_xx - a*u_x - r*u - f = 0.
    norm = sp.expand(eq_exp / coeff_ut)
    diffusivity = sp.simplify(-norm.coeff(uxx))
    advection = sp.simplify(-norm.coeff(ux))
    rem_no_derivs = sp.expand(norm - ut + diffusivity * uxx + advection * ux)
    reaction = sp.simplify(-rem_no_derivs.coeff(u))
    source = sp.simplify(-(rem_no_derivs + reaction * u))

    if any(
        term_e.has(AppliedUndef, sp.Derivative, sp.Subs)
        for term_e in (diffusivity, advection, reaction, source)
    ):
        return unsupported("expected a linear 1D reaction-advection-diffusion PDE")
    if sp.simplify(norm - (ut - diffusivity * uxx - advection * ux - reaction * u - source)) != 0:
        return unsupported("expected a linear 1D reaction-advection-diffusion PDE")

    extracted, error = _extract_heat_conditions(conditions, u, x, t, space, time)
    if error is not None:
        return unsupported(error)
    profile, bc0, bc1 = extracted
    k0, v0 = bc0
    k1, v1 = bc1
    p0 = profile if k0 == "dirichlet" else profile.diff(x)
    p1 = profile if k1 == "dirichlet" else profile.diff(x)
    c0 = sp.simplify(p0.subs(x, space.lo) - v0.subs(t, time.lo))
    c1 = sp.simplify(p1.subs(x, space.hi) - v1.subs(t, time.lo))
    if c0.is_zero is False or c1.is_zero is False:
        return unsupported("initial and boundary conditions are incompatible at a corner")

    inexact = (
        problem.equation.approximate
        or any(c.approximate for c in problem.data)
        or space.approximate
        or time.approximate
    )
    if method == "crank_nicolson" or inexact:
        if params or engine.mode == "exact" or backend == "sympy":
            return unsupported("numerical parabolic PDE requires concrete non-exact data")
        return _solve_parabolic_cn(
            problem,
            engine,
            diffusivity,
            advection,
            reaction,
            source,
            x,
            t,
            space,
            time,
            bc0,
            bc1,
            profile,
            options,
            at,
            reason="approximate inputs" if inexact else "requested",
        )

    # Attempt exact symbolic modal Duhamel / steady-shift solution when advection == 0.
    result = None
    if advection == 0 and not diffusivity.has(x) and not reaction.has(x) and c0 == 0 and c1 == 0:
        # Strategy A: time-independent steady particular solution + homogeneous transient.
        steady = _steady_particular(diffusivity, reaction, source, x, t, space, bc0, bc1)
        if steady is not None:
            modes = _eigenmodes(profile - steady, x, space.lo, space.hi, k0, k1)
            if modes is not None:
                pieces = []
                ok = True
                for phi, rate in modes:
                    amp = _solve_modal_ode(rate, diffusivity, reaction, sp.S.Zero, sp.S.One, t, time.lo)
                    if amp is None:
                        ok = False
                        break
                    pieces.append(phi * amp)
                if ok:
                    result = sp.simplify(steady + sum(pieces, sp.S.Zero))

        # Strategy B: homogeneous BCs (or linear steady shift) + modal Duhamel for separable f(x, t).
        if result is None:
            from .differential import _steady_state

            lin_steady = _steady_state(x, space.lo, space.hi, bc0, bc1, t)
            if lin_steady is not None:
                eff_source = sp.simplify(source + reaction * lin_steady)
                init_modes = _eigenmodes(profile - lin_steady, x, space.lo, space.hi, k0, k1)
                src_modes = _split_separable_modes(eff_source, x, t, space.lo, space.hi, k0, k1)
                if init_modes is not None and src_modes is not None:
                    # Combine initial and forcing modes sharing spatial eigenfunctions.
                    combined = []
                    for phi, rate in init_modes:
                        # Normalize by splitting numeric/parameter factor from x-factor?
                        coeff_i, base_phi = phi.as_independent(x, as_Add=False)
                        combined.append([base_phi, rate, coeff_i, sp.S.Zero])
                    for phi, rate, ht in src_modes:
                        matched = False
                        for entry in combined:
                            if sp.simplify(entry[1] - rate) == 0 and sp.simplify(entry[0] - phi) == 0:
                                entry[3] = sp.simplify(entry[3] + ht)
                                matched = True
                                break
                        if not matched:
                            combined.append([phi, rate, sp.S.Zero, ht])
                    total = lin_steady
                    ok = True
                    for base_phi, rate, a0, ht in combined:
                        amp = _solve_modal_ode(rate, diffusivity, reaction, ht, a0, t, time.lo)
                        if amp is None:
                            ok = False
                            break
                        total += base_phi * amp
                    if ok:
                        result = sp.simplify(total)

    if result is not None:
        if not problem._check_symbolic(result, (x, t), eq, conditions, params):
            result = None
        else:
            for v_sym, dom in problem.domains:
                try:
                    iv = sp.Interval(dom.lo, dom.hi)
                    if (
                        iv.is_subset(
                            sp.calculus.util.continuous_domain(result, v_sym.term, sp.S.Reals)
                        )
                        is not True
                    ):
                        result = None
                        break
                except NotImplementedError:
                    result = None
                    break

    if result is not None:
        def evaluate(*args):
            guards = problem.check_domain(args, at)
            expr = result.subs(dict(zip((x, t), [a.term for a in args])), simultaneous=True)
            return scalar(expr, *args, guards=(*guards, *problem.guards), at=at)

        return {
            "termination": "completed",
            "status": "solved",
            "solution": Native(evaluate),
            "expression": scalar(result, guards=problem.guards),
            "residual": scalar(0),
            "trace": {
                "method": "modal Duhamel / steady-state separation",
                "backend": "sympy",
                "sympy": sp.__version__,
                "kind": "symbolic" if params else "exact",
                "conditionsChecked": len(conditions),
            },
        }

    if engine.mode != "exact" and not params and backend == "auto":
        return _solve_parabolic_cn(
            problem,
            engine,
            diffusivity,
            advection,
            reaction,
            source,
            x,
            t,
            space,
            time,
            bc0,
            bc1,
            profile,
            options,
            at,
            reason="no exact modal parabolic solution",
        )
    return unsupported("no closed modal parabolic PDE solution")
