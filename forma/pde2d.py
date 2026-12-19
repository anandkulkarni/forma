"""Exact and numerical solvers for 2D time-dependent PDEs (heat and wave) on rectangles."""

import math
from itertools import pairwise

import sympy as sp
from sympy.core.function import AppliedUndef

from .runtime import Native
from .syntax import FormaError
from .values import scalar, term


def _match_pde2d_atom(cond, func, x, y, t):
    """Identify the single boundary or initial condition unknown atom in a 3-variable PDE."""
    matches = []
    subs_nodes = []
    for sub in cond.atoms(sp.Subs):
        if (
            len(sub.variables) == 1
            and isinstance(sub.expr, sp.Derivative)
            and sub.expr.derivative_count == 1
            and sub.expr.expr.func == func
            and len(sub.expr.expr.args) == 3
        ):
            v = sub.variables[0]
            a0, a1, a2 = sub.expr.expr.args
            pt = sub.point[0]
            if sub.expr.variables == (v,) and not pt.has(x, y, t, func):
                if a0 == v and a1 == y and a2 == t:
                    matches.append(("ux", pt, sub))
                    subs_nodes.append(sub)
                elif a0 == x and a1 == v and a2 == t:
                    matches.append(("uy", pt, sub))
                    subs_nodes.append(sub)
                elif a0 == x and a1 == y and a2 == v:
                    matches.append(("ut", pt, sub))
                    subs_nodes.append(sub)
    stripped = cond.xreplace(dict.fromkeys(subs_nodes, sp.S.Zero))
    for call in stripped.atoms(func):
        if len(call.args) == 3:
            a0, a1, a2 = call.args
            if a1 == y and a2 == t and not a0.has(x, y, t, func):
                matches.append(("u_x", a0, call))
            elif a0 == x and a2 == t and not a1.has(x, y, t, func):
                matches.append(("u_y", a1, call))
            elif a0 == x and a1 == y and not a2.has(x, y, t, func):
                matches.append(("u_t", a2, call))
            else:
                return None, "2D PDE conditions must specify a single face or initial slice"
    if len(matches) != 1:
        return None, "supply explicit initial and boundary conditions for 2D PDE"
    kind, pt, atom = matches[0]
    coeff = cond.coeff(atom)
    if coeff.is_zero is not False or coeff.has(func):
        return None, "2D PDE conditions must be explicit"
    val = sp.simplify(-(cond - coeff * atom) / coeff)
    if val.has(func) or sp.simplify(cond - coeff * (atom - val)) != 0:
        return None, "2D PDE boundary and initial values must be explicit"
    return (kind, pt, val), None


def _extract_pde2d_conditions(conditions, applied, x, y, t, xdom, ydom, tdom, need_velocity):
    """Parse initial condition(s) and four rectangle boundary conditions for u(x, y, t)."""
    expected = 6 if need_velocity else 5
    if len(conditions) != expected:
        msg = (
            "2D wave equation requires initial displacement, initial velocity, and four boundaries"
            if need_velocity
            else "2D heat equation requires an initial profile and four boundaries"
        )
        return None, msg
    func = applied.func
    profile = vel = left = right = bot = top = None
    for cond in conditions:
        parsed, err = _match_pde2d_atom(cond, func, x, y, t)
        if err is not None:
            return None, err
        kind, pt, val = parsed
        if kind == "u_t" and sp.simplify(pt - tdom.lo) == 0:
            if profile is not None:
                return None, "duplicate initial profile"
            profile = val
        elif need_velocity and kind == "ut" and sp.simplify(pt - tdom.lo) == 0:
            if vel is not None:
                return None, "duplicate initial velocity"
            vel = val
        elif kind in ("u_x", "ux") and sp.simplify(pt - xdom.lo) == 0:
            if left is not None:
                return None, "duplicate x-lower boundary condition"
            left = ("dirichlet" if kind == "u_x" else "neumann", val)
        elif kind in ("u_x", "ux") and sp.simplify(pt - xdom.hi) == 0:
            if right is not None:
                return None, "duplicate x-upper boundary condition"
            right = ("dirichlet" if kind == "u_x" else "neumann", val)
        elif kind in ("u_y", "uy") and sp.simplify(pt - ydom.lo) == 0:
            if bot is not None:
                return None, "duplicate y-lower boundary condition"
            bot = ("dirichlet" if kind == "u_y" else "neumann", val)
        elif kind in ("u_y", "uy") and sp.simplify(pt - ydom.hi) == 0:
            if top is not None:
                return None, "duplicate y-upper boundary condition"
            top = ("dirichlet" if kind == "u_y" else "neumann", val)
        else:
            return None, "2D PDE condition does not match a domain boundary or initial time"
    if any(v is None for v in (profile, left, right, bot, top)) or (need_velocity and vel is None):
        return None, "incomplete 2D PDE initial or boundary conditions"
    if (
        profile.has(t)
        or (vel is not None and vel.has(t))
        or left[1].has(x)
        or right[1].has(x)
        or bot[1].has(y)
        or top[1].has(y)
    ):
        return None, "invalid variable dependence in 2D PDE conditions"
    return (profile, vel, left, right, bot, top), None


def _bc_zero_axis(piece, var, pt, kind):
    val = piece.subs(var, pt) if kind == "dirichlet" else piece.diff(var).subs(var, pt)
    return sp.simplify(val) == 0


def _bilinear_steady(x, y, xdom, ydom, left, right, bot, top, t):
    """Construct a harmonic bilinear steady-state S(x, y) matching constant/affine BCs, if exact."""
    bcs = (left, right, bot, top)
    if any(val.has(t) for _, val in bcs):
        return None
    if all(sp.simplify(val) == 0 for _, val in bcs):
        return sp.S.Zero
    if all(k == "dirichlet" for k, _ in bcs):
        x0, x1 = xdom.lo, xdom.hi
        y0, y1 = ydom.lo, ydom.hi
        u00 = left[1].subs(y, y0)
        u01 = left[1].subs(y, y1)
        u10 = right[1].subs(y, y0)
        u11 = right[1].subs(y, y1)
        sx = (x - x0) / (x1 - x0)
        sy = (y - y0) / (y1 - y0)
        steady = sp.simplify(
            (1 - sx) * (1 - sy) * u00
            + sx * (1 - sy) * u10
            + (1 - sx) * sy * u01
            + sx * sy * u11
        )
        if (
            sp.simplify(steady.subs(x, x0) - left[1]) == 0
            and sp.simplify(steady.subs(x, x1) - right[1]) == 0
            and sp.simplify(steady.subs(y, y0) - bot[1]) == 0
            and sp.simplify(steady.subs(y, y1) - top[1]) == 0
        ):
            return steady
    return None


def _eigenmodes_2d(expr, x, y, xdom, ydom, kx0, kx1, ky0, ky1):
    """Decompose expr(x, y) into a finite sum of simultaneous 2D Laplacian eigenmodes."""
    simplified = sp.simplify(expr)
    if simplified == 0:
        return []

    def check_piece(piece):
        rx = sp.simplify(piece.diff(x, 2) / piece)
        ry = sp.simplify(piece.diff(y, 2) / piece)
        if (
            rx.has(x, y)
            or ry.has(x, y)
            or sp.simplify(piece.diff(x, 2) - rx * piece) != 0
            or sp.simplify(piece.diff(y, 2) - ry * piece) != 0
            or not _bc_zero_axis(piece, x, xdom.lo, kx0)
            or not _bc_zero_axis(piece, x, xdom.hi, kx1)
            or not _bc_zero_axis(piece, y, ydom.lo, ky0)
            or not _bc_zero_axis(piece, y, ydom.hi, ky1)
        ):
            return None
        return (piece, sp.simplify(rx + ry))

    whole = check_piece(simplified)
    if whole is not None:
        return [whole]
    terms = sp.Add.make_args(sp.expand(simplified))
    if len(terms) <= 1:
        return None
    modes = []
    for piece in terms:
        if piece == 0:
            continue
        checked = check_piece(piece)
        if checked is None:
            return None
        modes.append(checked)
    return modes


def _check_2d_compatibility(profile, vel, left, right, bot, top, x, y, t, xdom, ydom, tdom):
    """Verify edge-initial compatibility at t = t0 (and Dirichlet corner compatibility)."""
    t0 = tdom.lo
    checks = []
    for kind, val, var, pt in (
        (left[0], left[1], x, xdom.lo),
        (right[0], right[1], x, xdom.hi),
        (bot[0], bot[1], y, ydom.lo),
        (top[0], top[1], y, ydom.hi),
    ):
        p_edge = profile if kind == "dirichlet" else profile.diff(var)
        checks.append(sp.simplify(p_edge.subs(var, pt) - val.subs(t, t0)))
        if vel is not None:
            v_edge = vel if kind == "dirichlet" else vel.diff(var)
            checks.append(sp.simplify(v_edge.subs(var, pt) - val.diff(t).subs(t, t0)))
    if left[0] == "dirichlet" and bot[0] == "dirichlet":
        checks.append(sp.simplify(left[1].subs({y: ydom.lo, t: t0}) - bot[1].subs({x: xdom.lo, t: t0})))
    if right[0] == "dirichlet" and bot[0] == "dirichlet":
        checks.append(sp.simplify(right[1].subs({y: ydom.lo, t: t0}) - bot[1].subs({x: xdom.hi, t: t0})))
    if left[0] == "dirichlet" and top[0] == "dirichlet":
        checks.append(sp.simplify(left[1].subs({y: ydom.hi, t: t0}) - top[1].subs({x: xdom.lo, t: t0})))
    if right[0] == "dirichlet" and top[0] == "dirichlet":
        checks.append(sp.simplify(right[1].subs({y: ydom.hi, t: t0}) - top[1].subs({x: xdom.hi, t: t0})))
    return not any(chk.is_zero is False for chk in checks), all(chk == 0 for chk in checks)


def _mesh_axis(dom, n):
    lo, hi = float(dom.lo.evalf()), float(dom.hi.evalf())
    d = (hi - lo) / n
    if not (d > 0 and 0 < d * d < math.inf and math.isfinite(1.0 / (d * d))):
        return None
    pts = [lo + i * d for i in range(n)] + [hi]
    if any(a >= b for a, b in pairwise(pts)):
        return None
    exact = [dom.lo + (dom.hi - dom.lo) * sp.Rational(i, n) for i in range(n + 1)]
    return exact, pts, d


def _trilinear_evaluator(problem, x_exact, y_exact, t_exact, xs, ys, ts, frames, trace, digits, at):
    """Build a 3D evaluation Native over stored space-time frames (t, j, i)."""
    nx = len(xs) - 1
    ny = len(ys) - 1
    nt = len(ts) - 1
    dx = (xs[-1] - xs[0]) / nx
    dy = (ys[-1] - ys[0]) / ny

    def locate(grid, q, step_hint):
        n = len(grid) - 1
        idx = max(0, min(n - 1, int((q - grid[0]) / step_hint))) if step_hint > 0 else 0
        while idx + 1 < n and grid[idx + 1] < q:
            idx += 1
        while idx > 0 and grid[idx] > q:
            idx -= 1
        span = grid[idx + 1] - grid[idx]
        frac = 0.0 if span == 0.0 else (q - grid[idx]) / span
        return idx, max(0.0, min(1.0, frac))

    def at_point(arg_x, arg_y, arg_t):
        problem.check_domain((arg_x, arg_y, arg_t), at)
        qx, qy, qt = term(arg_x, at), term(arg_y, at), term(arg_t, at)
        if qx.free_symbols or qy.free_symbols or qt.free_symbols:
            raise FormaError(at, "E_ARG", "Supply numerical coordinates.")
        xi = next((i for i, v in enumerate(x_exact) if v == qx), None)
        yj = next((j for j, v in enumerate(y_exact) if v == qy), None)
        tk = next((k for k, v in enumerate(t_exact) if v == qt), None)
        if xi is not None and yj is not None and tk is not None:
            return scalar(
                sp.Float(frames[tk][yj][xi], digits),
                arg_x,
                arg_y,
                arg_t,
                guards=problem.guards,
                trace={**trace, "sample": "node"},
            )
        xf, yf, tf = float(qx.evalf()), float(qy.evalf()), float(qt.evalf())
        i0, wx = locate(xs, xf, dx)
        j0, wy = locate(ys, yf, dy)
        k0, wt = locate(ts, tf, (ts[-1] - ts[0]) / max(nt, 1))

        def bilinear(frame):
            v00 = frame[j0][i0]
            v10 = frame[j0][i0 + 1]
            v01 = frame[j0 + 1][i0]
            v11 = frame[j0 + 1][i0 + 1]
            return (
                (1.0 - wx) * (1.0 - wy) * v00
                + wx * (1.0 - wy) * v10
                + (1.0 - wx) * wy * v01
                + wx * wy * v11
            )

        val = (1.0 - wt) * bilinear(frames[k0]) + wt * bilinear(frames[k0 + 1])
        return scalar(
            sp.Float(val, digits),
            arg_x,
            arg_y,
            arg_t,
            guards=problem.guards,
            trace={**trace, "sample": "interpolated"},
        )

    return Native(at_point)


def _laplacian_1d_x(grid, j, i, nx, dx, left_kind, left_val, right_kind, right_val):
    inv_dx2 = 1.0 / (dx * dx)
    if i == 0:
        if left_kind == "neumann":
            return 2.0 * inv_dx2 * (grid[j][1] - grid[j][0] - dx * left_val)
        return 0.0
    if i == nx:
        if right_kind == "neumann":
            return 2.0 * inv_dx2 * (grid[j][nx - 1] - grid[j][nx] + dx * right_val)
        return 0.0
    return (grid[j][i - 1] - 2.0 * grid[j][i] + grid[j][i + 1]) * inv_dx2


def _laplacian_1d_y(grid, j, i, ny, dy, bot_kind, bot_val, top_kind, top_val):
    inv_dy2 = 1.0 / (dy * dy)
    if j == 0:
        if bot_kind == "neumann":
            return 2.0 * inv_dy2 * (grid[1][i] - grid[0][i] - dy * bot_val)
        return 0.0
    if j == ny:
        if top_kind == "neumann":
            return 2.0 * inv_dy2 * (grid[ny - 1][i] - grid[ny][i] + dy * top_val)
        return 0.0
    return (grid[j - 1][i] - 2.0 * grid[j][i] + grid[j + 1][i]) * inv_dy2


def _solve_heat_2d_adi(
    problem,
    engine,
    diffusivity,
    x,
    y,
    t,
    xdom,
    ydom,
    tdom,
    profile,
    left,
    right,
    bot,
    top,
    options,
    at,
    reason,
):
    """Solve 2D heat equation u_t = D*(u_xx + u_yy) via Peaceman-Rachford ADI Crank-Nicolson."""
    from .differential import _coefficient_bounds, _thomas_solve, unsupported

    bounds = _coefficient_bounds(diffusivity, problem.domains)
    if bounds is None:
        return unsupported("2D ADI requires a finite nonnegative diffusivity on the domain")
    nx = ny = 24
    mx = _mesh_axis(xdom, nx)
    my = _mesh_axis(ydom, ny)
    if mx is None or my is None:
        return unsupported("2D spatial grid cannot be represented cleanly in binary64")
    x_exact, xs, dx = mx
    y_exact, ys, dy = my
    t0_f, t1_f = float(tdom.lo.evalf()), float(tdom.hi.evalf())
    span_t = t1_f - t0_f
    if not (0 < span_t < math.inf):
        return unsupported("2D heat time span cannot be represented cleanly")

    if "step" in options:
        dt_val = options["step"]
        dt_f = float(dt_val.term.evalf())
        if not (math.isfinite(dt_f) and dt_f > 0):
            return unsupported("step size must be positive")
        nt = max(1, math.ceil(span_t / dt_f - 1e-12))
        if nt > 2000:
            return unsupported("requested step size requires too many 2D ADI time steps")
        ts = [t0_f + k * dt_f for k in range(nt)] + [t1_f]
        if ts[-1] <= ts[-2]:
            ts = ts[:-1]
            nt = len(ts) - 1
        t_exact = [tdom.lo + k * dt_val.term for k in range(nt)] + [tdom.hi]
    else:
        nt = 24
        dt_f = span_t / nt
        ts = [t0_f + k * dt_f for k in range(nt)] + [t1_f]
        t_exact = [tdom.lo + (tdom.hi - tdom.lo) * sp.Rational(k, nt) for k in range(nt + 1)]

    diff_fn = sp.lambdify((x, y, t), diffusivity, "math", dummify=True)
    init_fn = sp.lambdify((x, y), profile, "math", dummify=True)
    left_fn = sp.lambdify((y, t), left[1], "math", dummify=True)
    right_fn = sp.lambdify((y, t), right[1], "math", dummify=True)
    bot_fn = sp.lambdify((x, t), bot[1], "math", dummify=True)
    top_fn = sp.lambdify((x, t), top[1], "math", dummify=True)

    kl, kr, kb, kt = left[0], right[0], bot[0], top[0]
    try:
        u = [[float(init_fn(xs[i], ys[j])) for i in range(nx + 1)] for j in range(ny + 1)]
        if kl == "dirichlet":
            for j in range(ny + 1):
                u[j][0] = float(left_fn(ys[j], t0_f))
        if kr == "dirichlet":
            for j in range(ny + 1):
                u[j][nx] = float(right_fn(ys[j], t0_f))
        if kb == "dirichlet":
            for i in range(nx + 1):
                u[0][i] = float(bot_fn(xs[i], t0_f))
        if kt == "dirichlet":
            for i in range(nx + 1):
                u[ny][i] = float(top_fn(xs[i], t0_f))
    except (ValueError, TypeError, ArithmeticError):
        return unsupported("could not evaluate 2D heat initial or boundary data")
    if any(not math.isfinite(v) for row in u for v in row):
        return unsupported("non-finite initial data in 2D heat equation")

    frames = [[row[:] for row in u]]
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    for step_idx in range(nt):
        engine.tick(at)
        t_cur, t_nxt = ts[step_idx], ts[step_idx + 1]
        dt = t_nxt - t_cur
        t_mid = 0.5 * (t_cur + t_nxt)
        try:
            d_mid = [[float(diff_fn(xs[i], ys[j], t_mid)) for i in range(nx + 1)] for j in range(ny + 1)]
            l_cur = [float(left_fn(ys[j], t_cur)) for j in range(ny + 1)]
            l_mid = [float(left_fn(ys[j], t_mid)) for j in range(ny + 1)]
            l_nxt = [float(left_fn(ys[j], t_nxt)) for j in range(ny + 1)]
            r_cur = [float(right_fn(ys[j], t_cur)) for j in range(ny + 1)]
            r_mid = [float(right_fn(ys[j], t_mid)) for j in range(ny + 1)]
            r_nxt = [float(right_fn(ys[j], t_nxt)) for j in range(ny + 1)]
            b_cur = [float(bot_fn(xs[i], t_cur)) for i in range(nx + 1)]
            b_nxt = [float(bot_fn(xs[i], t_nxt)) for i in range(nx + 1)]
            tp_cur = [float(top_fn(xs[i], t_cur)) for i in range(nx + 1)]
            tp_nxt = [float(top_fn(xs[i], t_nxt)) for i in range(nx + 1)]
        except (ValueError, TypeError, ArithmeticError):
            return unsupported("could not evaluate 2D heat coefficients or boundaries")

        # Half-step 1: (I - (dt/2) D L_x) u* = (I + (dt/2) D L_y) u^n
        u_star = [[0.0] * (nx + 1) for _ in range(ny + 1)]
        j_start = 1 if kb == "dirichlet" else 0
        j_end = ny - 1 if kt == "dirichlet" else ny

        # Populate y-Dirichlet rows on u_star (exact midpoint boundary values for half-step 2).
        if kb == "dirichlet":
            for i in range(nx + 1):
                u_star[0][i] = 0.5 * (b_cur[i] + b_nxt[i])
        if kt == "dirichlet":
            for i in range(nx + 1):
                u_star[ny][i] = 0.5 * (tp_cur[i] + tp_nxt[i])

        for j in range(j_start, j_end + 1):
            lo = [0.0] * (nx + 1)
            dg = [0.0] * (nx + 1)
            up = [0.0] * (nx + 1)
            rhs = [0.0] * (nx + 1)
            for i in range(nx + 1):
                dij = d_mid[j][i]
                rx = 0.5 * dt * dij * inv_dx2
                if i == 0 and kl == "dirichlet":
                    dg[0] = 1.0
                    # Peaceman-Rachford O(dt^2) intermediate Dirichlet boundary value.
                    if 0 < j < ny:
                        ly_cur = (l_cur[j - 1] - 2.0 * l_cur[j] + l_cur[j + 1]) * inv_dy2
                        ly_nxt = (l_nxt[j - 1] - 2.0 * l_nxt[j] + l_nxt[j + 1]) * inv_dy2
                        rhs[0] = 0.5 * (l_cur[j] + l_nxt[j]) + 0.25 * dt * dij * (ly_cur - ly_nxt)
                    else:
                        rhs[0] = 0.5 * (l_cur[j] + l_nxt[j])
                elif i == nx and kr == "dirichlet":
                    dg[nx] = 1.0
                    if 0 < j < ny:
                        ly_cur = (r_cur[j - 1] - 2.0 * r_cur[j] + r_cur[j + 1]) * inv_dy2
                        ly_nxt = (r_nxt[j - 1] - 2.0 * r_nxt[j] + r_nxt[j + 1]) * inv_dy2
                        rhs[nx] = 0.5 * (r_cur[j] + r_nxt[j]) + 0.25 * dt * dij * (ly_cur - ly_nxt)
                    else:
                        rhs[nx] = 0.5 * (r_cur[j] + r_nxt[j])
                else:
                    ly_u = _laplacian_1d_y(u, j, i, ny, dy, kb, b_cur[i], kt, tp_cur[i])
                    if i == 0:
                        dg[0] = 1.0 + 2.0 * rx
                        up[0] = -2.0 * rx
                        rhs[0] = u[j][0] + 0.5 * dt * dij * ly_u - 2.0 * rx * dx * l_mid[j]
                    elif i == nx:
                        lo[nx] = -2.0 * rx
                        dg[nx] = 1.0 + 2.0 * rx
                        rhs[nx] = u[j][nx] + 0.5 * dt * dij * ly_u + 2.0 * rx * dx * r_mid[j]
                    else:
                        lo[i] = -rx
                        dg[i] = 1.0 + 2.0 * rx
                        up[i] = -rx
                        rhs[i] = u[j][i] + 0.5 * dt * dij * ly_u
            sol_row = _thomas_solve(lo, dg, up, rhs)
            if sol_row is None:
                return unsupported("2D ADI x-sweep tridiagonal solve failed")
            u_star[j] = sol_row

        # Half-step 2: (I - (dt/2) D L_y) u^{n+1} = (I + (dt/2) D L_x) u*
        u_next = [[0.0] * (nx + 1) for _ in range(ny + 1)]
        i_start = 1 if kl == "dirichlet" else 0
        i_end = nx - 1 if kr == "dirichlet" else nx
        if kl == "dirichlet":
            for j in range(ny + 1):
                u_next[j][0] = l_nxt[j]
        if kr == "dirichlet":
            for j in range(ny + 1):
                u_next[j][nx] = r_nxt[j]

        for i in range(i_start, i_end + 1):
            lo = [0.0] * (ny + 1)
            dg = [0.0] * (ny + 1)
            up = [0.0] * (ny + 1)
            rhs = [0.0] * (ny + 1)
            for j in range(ny + 1):
                dij = d_mid[j][i]
                ry = 0.5 * dt * dij * inv_dy2
                if j == 0 and kb == "dirichlet":
                    dg[0] = 1.0
                    rhs[0] = b_nxt[i]
                elif j == ny and kt == "dirichlet":
                    dg[ny] = 1.0
                    rhs[ny] = tp_nxt[i]
                else:
                    lx_star = _laplacian_1d_x(u_star, j, i, nx, dx, kl, l_mid[j], kr, r_mid[j])
                    if j == 0:
                        dg[0] = 1.0 + 2.0 * ry
                        up[0] = -2.0 * ry
                        rhs[0] = u_star[0][i] + 0.5 * dt * dij * lx_star - 2.0 * ry * dy * b_nxt[i]
                    elif j == ny:
                        lo[ny] = -2.0 * ry
                        dg[ny] = 1.0 + 2.0 * ry
                        rhs[ny] = u_star[ny][i] + 0.5 * dt * dij * lx_star + 2.0 * ry * dy * tp_nxt[i]
                    else:
                        lo[j] = -ry
                        dg[j] = 1.0 + 2.0 * ry
                        up[j] = -ry
                        rhs[j] = u_star[j][i] + 0.5 * dt * dij * lx_star
            sol_col = _thomas_solve(lo, dg, up, rhs)
            if sol_col is None:
                return unsupported("2D ADI y-sweep tridiagonal solve failed")
            for j in range(ny + 1):
                u_next[j][i] = sol_col[j]

        if any(not math.isfinite(v) for row in u_next for v in row):
            return unsupported("non-finite state encountered during 2D ADI time stepping")
        u = u_next
        frames.append([row[:] for row in u])

    digits = min(engine.digits, 16)
    trace = {
        "kind": "approximate",
        "method": "adi_crank_nicolson",
        "backend": "forma",
        "reason": reason,
        "precision": digits,
        "requestedPrecision": engine.digits,
        "arithmetic": "binary64",
        "grid": (nx + 1, ny + 1),
        "steps": nt,
        "boundaries": (kl, kr, kb, kt),
        "interpolant": "trilinear",
    }
    return {
        "solution": _trilinear_evaluator(
            problem, x_exact, y_exact, t_exact, xs, ys, ts, frames, trace, digits, at
        ),
        "trace": trace,
        "termination": "completed",
        "status": "solved",
    }


def _solve_wave_2d_leapfrog(
    problem,
    engine,
    c2,
    x,
    y,
    t,
    xdom,
    ydom,
    tdom,
    profile,
    vel,
    left,
    right,
    bot,
    top,
    options,
    at,
    reason,
):
    """Solve 2D wave equation u_tt = c^2*(u_xx + u_yy) via CFL-stable explicit leapfrog."""
    from .differential import _coefficient_bounds, unsupported

    bounds = _coefficient_bounds(c2, problem.domains)
    if bounds is None:
        return unsupported("2D leapfrog requires a finite nonnegative wave speed squared")
    c_max = math.sqrt(float(bounds.hi))
    nx = ny = 24
    mx = _mesh_axis(xdom, nx)
    my = _mesh_axis(ydom, ny)
    if mx is None or my is None:
        return unsupported("2D spatial grid cannot be represented cleanly in binary64")
    x_exact, xs, dx = mx
    y_exact, ys, dy = my
    t0_f, t1_f = float(tdom.lo.evalf()), float(tdom.hi.evalf())
    span_t = t1_f - t0_f
    if not (0 < span_t < math.inf):
        return unsupported("2D wave time span cannot be represented cleanly")

    inv_h = math.sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy))
    cfl_limit = (1.0 / (c_max * inv_h)) if c_max > 0 else span_t
    if "step" in options:
        dt_val = options["step"]
        dt_f = float(dt_val.term.evalf())
        if not (math.isfinite(dt_f) and dt_f > 0):
            return unsupported("step size must be positive")
        if c_max > 0 and dt_f > 0.95 * cfl_limit:
            return unsupported("step size exceeds 2D leapfrog CFL stability limit")
        nt = max(1, math.ceil(span_t / dt_f - 1e-12))
        if nt > 4000:
            return unsupported("requested step size requires too many 2D wave time steps")
        ts = [t0_f + k * dt_f for k in range(nt)] + [t1_f]
        if ts[-1] <= ts[-2]:
            ts = ts[:-1]
            nt = len(ts) - 1
        t_exact = [tdom.lo + k * dt_val.term for k in range(nt)] + [tdom.hi]
    else:
        dt_target = min(span_t / 24.0, 0.45 * cfl_limit) if c_max > 0 else span_t / 24.0
        nt = max(24, math.ceil(span_t / dt_target))
        if nt > 4000:
            return unsupported("2D wave CFL stability requires too many time steps")
        dt_f = span_t / nt
        ts = [t0_f + k * dt_f for k in range(nt)] + [t1_f]
        t_exact = [tdom.lo + (tdom.hi - tdom.lo) * sp.Rational(k, nt) for k in range(nt + 1)]

    c2_fn = sp.lambdify((x, y, t), c2, "math", dummify=True)
    init_fn = sp.lambdify((x, y), profile, "math", dummify=True)
    vel_fn = sp.lambdify((x, y), vel, "math", dummify=True)
    left_fn = sp.lambdify((y, t), left[1], "math", dummify=True)
    right_fn = sp.lambdify((y, t), right[1], "math", dummify=True)
    bot_fn = sp.lambdify((x, t), bot[1], "math", dummify=True)
    top_fn = sp.lambdify((x, t), top[1], "math", dummify=True)
    kl, kr, kb, kt = left[0], right[0], bot[0], top[0]

    def apply_dirichlet(grid, tv):
        if kl == "dirichlet":
            for j in range(ny + 1):
                grid[j][0] = float(left_fn(ys[j], tv))
        if kr == "dirichlet":
            for j in range(ny + 1):
                grid[j][nx] = float(right_fn(ys[j], tv))
        if kb == "dirichlet":
            for i in range(nx + 1):
                grid[0][i] = float(bot_fn(xs[i], tv))
        if kt == "dirichlet":
            for i in range(nx + 1):
                grid[ny][i] = float(top_fn(xs[i], tv))

    try:
        u_prev = [[float(init_fn(xs[i], ys[j])) for i in range(nx + 1)] for j in range(ny + 1)]
        v0 = [[float(vel_fn(xs[i], ys[j])) for i in range(nx + 1)] for j in range(ny + 1)]
        apply_dirichlet(u_prev, t0_f)
    except (ValueError, TypeError, ArithmeticError):
        return unsupported("could not evaluate 2D wave initial or boundary data")
    if any(not math.isfinite(v) for row in u_prev for v in row) or any(
        not math.isfinite(v) for row in v0 for v in row
    ):
        return unsupported("non-finite initial data in 2D wave equation")

    frames = [[row[:] for row in u_prev]]

    # Step 1: second-order Taylor startup u^1 = u^0 + dt*v^0 + (dt^2/2)*c^2*(u_xx + u_yy).
    dt0 = ts[1] - ts[0]
    try:
        l0 = [float(left_fn(ys[j], t0_f)) for j in range(ny + 1)]
        r0 = [float(right_fn(ys[j], t0_f)) for j in range(ny + 1)]
        b0 = [float(bot_fn(xs[i], t0_f)) for i in range(nx + 1)]
        tp0 = [float(top_fn(xs[i], t0_f)) for i in range(nx + 1)]
        u_cur = [[0.0] * (nx + 1) for _ in range(ny + 1)]
        for j in range(ny + 1):
            for i in range(nx + 1):
                if (i == 0 and kl == "dirichlet") or (i == nx and kr == "dirichlet"):
                    continue
                if (j == 0 and kb == "dirichlet") or (j == ny and kt == "dirichlet"):
                    continue
                lx = _laplacian_1d_x(u_prev, j, i, nx, dx, kl, l0[j], kr, r0[j])
                ly = _laplacian_1d_y(u_prev, j, i, ny, dy, kb, b0[i], kt, tp0[i])
                c2_val = float(c2_fn(xs[i], ys[j], t0_f))
                u_cur[j][i] = u_prev[j][i] + dt0 * v0[j][i] + 0.5 * dt0 * dt0 * c2_val * (lx + ly)
        apply_dirichlet(u_cur, ts[1])
    except (ValueError, TypeError, ArithmeticError):
        return unsupported("could not evaluate 2D wave startup step")
    if any(not math.isfinite(v) for row in u_cur for v in row):
        return unsupported("non-finite state encountered during 2D wave startup")
    frames.append([row[:] for row in u_cur])

    # Subsequent leapfrog steps (supports shortened final step cleanly).
    for step_idx in range(1, nt):
        engine.tick(at)
        t_cur = ts[step_idx]
        dt_prev = ts[step_idx] - ts[step_idx - 1]
        dt_next = ts[step_idx + 1] - ts[step_idx]
        ratio = dt_next / dt_prev
        acc_scale = 0.5 * dt_next * (dt_next + dt_prev)
        try:
            lc = [float(left_fn(ys[j], t_cur)) for j in range(ny + 1)]
            rc = [float(right_fn(ys[j], t_cur)) for j in range(ny + 1)]
            bc = [float(bot_fn(xs[i], t_cur)) for i in range(nx + 1)]
            tpc = [float(top_fn(xs[i], t_cur)) for i in range(nx + 1)]
            u_next = [[0.0] * (nx + 1) for _ in range(ny + 1)]
            for j in range(ny + 1):
                for i in range(nx + 1):
                    if (i == 0 and kl == "dirichlet") or (i == nx and kr == "dirichlet"):
                        continue
                    if (j == 0 and kb == "dirichlet") or (j == ny and kt == "dirichlet"):
                        continue
                    lx = _laplacian_1d_x(u_cur, j, i, nx, dx, kl, lc[j], kr, rc[j])
                    ly = _laplacian_1d_y(u_cur, j, i, ny, dy, kb, bc[i], kt, tpc[i])
                    c2_val = float(c2_fn(xs[i], ys[j], t_cur))
                    u_next[j][i] = (
                        (1.0 + ratio) * u_cur[j][i]
                        - ratio * u_prev[j][i]
                        + acc_scale * c2_val * (lx + ly)
                    )
            apply_dirichlet(u_next, ts[step_idx + 1])
        except (ValueError, TypeError, ArithmeticError):
            return unsupported("could not evaluate 2D wave leapfrog step")
        if any(not math.isfinite(v) for row in u_next for v in row):
            return unsupported("non-finite state encountered during 2D wave time stepping")
        u_prev, u_cur = u_cur, u_next
        frames.append([row[:] for row in u_cur])

    digits = min(engine.digits, 16)
    cfl_used = c_max * max(ts[k + 1] - ts[k] for k in range(nt)) * inv_h
    trace = {
        "kind": "approximate",
        "method": "leapfrog_2d",
        "backend": "forma",
        "reason": reason,
        "precision": digits,
        "requestedPrecision": engine.digits,
        "arithmetic": "binary64",
        "grid": (nx + 1, ny + 1),
        "steps": nt,
        "cfl": cfl_used,
        "boundaries": (kl, kr, kb, kt),
        "interpolant": "trilinear",
    }
    return {
        "solution": _trilinear_evaluator(
            problem, x_exact, y_exact, t_exact, xs, ys, ts, frames, trace, digits, at
        ),
        "trace": trace,
        "termination": "completed",
        "status": "solved",
    }


def _finalize_symbolic_2d(problem, result, route, variables, eq, conditions, params, at):
    from .differential import unsupported

    if not problem._check_symbolic(result, variables, eq, conditions, params):
        return unsupported("2D PDE candidate failed residual or boundary checks")
    for v, d in problem.domains:
        try:
            interval = sp.Interval(d.lo, d.hi)
            if (
                interval.is_subset(sp.calculus.util.continuous_domain(result, v.term, sp.S.Reals))
                is not True
            ):
                return unsupported("2D PDE candidate does not cover the domain")
        except NotImplementedError:
            return unsupported("could not establish 2D PDE solution domain")

    def evaluate(*args):
        guards = problem.check_domain(args, at)
        expr = result.subs(dict(zip(variables, [a.term for a in args])), simultaneous=True)
        return scalar(expr, *args, guards=(*guards, *problem.guards), at=at)

    trace = {
        "method": route,
        "backend": "sympy",
        "sympy": sp.__version__,
        "kind": "symbolic" if params else "exact",
        "conditionsChecked": len(conditions),
    }
    return {
        "termination": "completed",
        "status": "solved",
        "solution": Native(evaluate),
        "expression": scalar(result, guards=problem.guards),
        "residual": scalar(0),
        "trace": trace,
    }


def solve_pde_2d(problem, engine, eq, conditions, variables, params, options, at):
    """Solve 2D heat (u_t = D*(u_xx + u_yy)) or 2D wave (u_tt = c^2*(u_xx + u_yy)) on a rectangle."""
    from .differential import unsupported

    method = options.get("method", "auto")
    backend = options.get("backend", "auto")
    x, y, t = variables
    xdom, ydom, tdom = [d for _, d in problem.domains]
    if xdom.lo == xdom.hi or ydom.lo == ydom.hi or tdom.lo == tdom.hi:
        return unsupported("2D PDE requires nondegenerate intervals")
    if xdom.guards or ydom.guards or tdom.guards:
        return unsupported("2D PDE domains require unconditional endpoints")
    inexact = (
        problem.equation.approximate
        or any(c.approximate for c in problem.data)
        or xdom.approximate
        or ydom.approximate
        or tdom.approximate
    )
    if inexact and (engine.mode == "exact" or backend == "sympy" or params):
        return unsupported("approximate 2D PDE data require a concrete numerical problem")

    uxx = problem.applied.diff(x, 2)
    uyy = problem.applied.diff(y, 2)
    ut = problem.applied.diff(t)
    utt = problem.applied.diff(t, 2)
    lap = uxx + uyy
    eq_exp = sp.expand(eq)

    # Case 1: 2D Heat equation u_t = D * (u_xx + u_yy)
    if eq_exp.coeff(ut).is_zero is False and eq_exp.coeff(utt) == 0:
        if method == "leapfrog":
            return unsupported("method leapfrog applies to wave equations")
        coeff_ut = eq_exp.coeff(ut)
        diffusivity = sp.simplify(-eq_exp.coeff(uxx) / coeff_ut)
        if (
            diffusivity.has(AppliedUndef, sp.Derivative)
            or sp.simplify(eq - coeff_ut * (ut - diffusivity * lap)) != 0
        ):
            return unsupported("expected an isotropic 2D heat equation u_t = D*(u_xx + u_yy)")
        extracted, err = _extract_pde2d_conditions(
            conditions, problem.applied, x, y, t, xdom, ydom, tdom, need_velocity=False
        )
        if err is not None:
            return unsupported(err)
        profile, _, left, right, bot, top = extracted
        compat_ok, compat_exact = _check_2d_compatibility(
            profile, None, left, right, bot, top, x, y, t, xdom, ydom, tdom
        )
        if not compat_ok:
            return unsupported("2D heat initial and boundary conditions are incompatible at an edge or corner")
        if method == "crank_nicolson" or inexact:
            if params or engine.mode == "exact" or backend == "sympy":
                return unsupported("numerical 2D ADI heat solver needs concrete non-exact inputs")
            return _solve_heat_2d_adi(
                problem,
                engine,
                diffusivity,
                x,
                y,
                t,
                xdom,
                ydom,
                tdom,
                profile,
                left,
                right,
                bot,
                top,
                options,
                at,
                reason="approximate inputs" if inexact else "requested",
            )
        result = None
        if not diffusivity.has(x, y) and compat_exact:
            steady = _bilinear_steady(x, y, xdom, ydom, left, right, bot, top, t)
            if steady is not None:
                modes = _eigenmodes_2d(
                    profile - steady, x, y, xdom, ydom, left[0], right[0], bot[0], top[0]
                )
                if modes is not None:
                    tau = sp.integrate(diffusivity, (t, tdom.lo, t))
                    if not tau.has(sp.Integral):
                        result = sp.simplify(
                            steady + sum(piece * sp.exp(rate * tau) for piece, rate in modes)
                        )
        if result is not None:
            return _finalize_symbolic_2d(
                problem,
                result,
                "2D separation of variables",
                variables,
                eq,
                conditions,
                params,
                at,
            )
        if engine.mode != "exact" and not params and backend == "auto":
            return _solve_heat_2d_adi(
                problem,
                engine,
                diffusivity,
                x,
                y,
                t,
                xdom,
                ydom,
                tdom,
                profile,
                left,
                right,
                bot,
                top,
                options,
                at,
                reason="no exact 2D separation-of-variables solution",
            )
        return unsupported("no closed 2D separation-of-variables heat solution")

    # Case 2: 2D Wave equation u_tt = c^2 * (u_xx + u_yy)
    if eq_exp.coeff(utt).is_zero is False and eq_exp.coeff(ut) == 0:
        if method == "crank_nicolson":
            return unsupported("method crank_nicolson applies to heat equations")
        coeff_utt = eq_exp.coeff(utt)
        c2 = sp.simplify(-eq_exp.coeff(uxx) / coeff_utt)
        if (
            c2.has(AppliedUndef, sp.Derivative)
            or sp.simplify(eq - coeff_utt * (utt - c2 * lap)) != 0
        ):
            return unsupported("expected an isotropic 2D wave equation u_tt = c^2*(u_xx + u_yy)")
        if problem.guards:
            c2_ref = sp.refine(c2, sp.And(*problem.guards))
            c2_pos = sp.ask(sp.Q.positive(c2_ref), sp.And(*problem.guards)) is True or (
                c2_ref.is_positive is True
            )
        else:
            c2_pos = c2.is_positive is True
        extracted, err = _extract_pde2d_conditions(
            conditions, problem.applied, x, y, t, xdom, ydom, tdom, need_velocity=True
        )
        if err is not None:
            return unsupported(err)
        profile, vel, left, right, bot, top = extracted
        compat_ok, compat_exact = _check_2d_compatibility(
            profile, vel, left, right, bot, top, x, y, t, xdom, ydom, tdom
        )
        if not compat_ok:
            return unsupported("2D wave initial and boundary conditions are incompatible at an edge or corner")
        if method == "leapfrog" or inexact:
            if params or engine.mode == "exact" or backend == "sympy":
                return unsupported("numerical 2D leapfrog wave solver needs concrete non-exact inputs")
            return _solve_wave_2d_leapfrog(
                problem,
                engine,
                c2,
                x,
                y,
                t,
                xdom,
                ydom,
                tdom,
                profile,
                vel,
                left,
                right,
                bot,
                top,
                options,
                at,
                reason="approximate inputs" if inexact else "requested",
            )
        result = None
        if not c2.has(x, y, t) and compat_exact:
            steady = _bilinear_steady(x, y, xdom, ydom, left, right, bot, top, t)
            if steady is not None:
                disp_modes = _eigenmodes_2d(
                    profile - steady, x, y, xdom, ydom, left[0], right[0], bot[0], top[0]
                )
                vel_modes = _eigenmodes_2d(
                    vel, x, y, xdom, ydom, left[0], right[0], bot[0], top[0]
                )
                if disp_modes is not None and vel_modes is not None:
                    dt_sym = t - tdom.lo
                    c_sqrt = sp.sqrt(c2)
                    total = steady
                    ok = True
                    for piece, rate in disp_modes:
                        if rate == 0:
                            total += piece
                        elif c2_pos and rate.is_negative is True:
                            omega = sp.simplify(c_sqrt * sp.sqrt(-rate))
                            total += piece * sp.cos(omega * dt_sym)
                        else:
                            ok = False
                            break
                    if ok:
                        for piece, rate in vel_modes:
                            if rate == 0:
                                total += piece * dt_sym
                            elif c2_pos and rate.is_negative is True:
                                omega = sp.simplify(c_sqrt * sp.sqrt(-rate))
                                total += piece * sp.sin(omega * dt_sym) / omega
                            else:
                                ok = False
                                break
                    if ok:
                        result = sp.simplify(total)
        if result is not None:
            return _finalize_symbolic_2d(
                problem,
                result,
                "2D separation of variables",
                variables,
                eq,
                conditions,
                params,
                at,
            )
        if engine.mode != "exact" and not params and backend == "auto":
            return _solve_wave_2d_leapfrog(
                problem,
                engine,
                c2,
                x,
                y,
                t,
                xdom,
                ydom,
                tdom,
                profile,
                vel,
                left,
                right,
                bot,
                top,
                options,
                at,
                reason="no exact 2D separation-of-variables solution",
            )
        return unsupported("no closed 2D separation-of-variables wave solution")

    return unsupported("expected an isotropic 2D heat or 2D wave equation")
