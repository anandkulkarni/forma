"""Symbolic and finite-difference solvers for 2D elliptic (Laplace and Poisson) PDEs."""

import math
from itertools import pairwise

import sympy as sp

from .runtime import Native
from .syntax import FormaError
from .values import scalar, term

MAX_POLY_SOURCE_DEG = 4
MAX_POLY_BC_DEG = 6


def _poly_ansatz_solve(x, y, dx_dom, dy_dom, poly_source, left, right, bot, top):
    """Find an exact bivariate polynomial u(x, y) solving u_xx + u_yy = poly_source with BCs."""
    x0, x1 = dx_dom.lo, dx_dom.hi
    y0, y1 = dy_dom.lo, dy_dom.hi
    for expr, gens in (
        (poly_source, (x, y)),
        (left, (y,)),
        (right, (y,)),
        (bot, (x,)),
        (top, (x,)),
    ):
        if not expr.is_polynomial(*gens):
            return None
    src_deg = sp.Poly(poly_source, x, y).total_degree() if poly_source != 0 else 0
    bc_degs = [
        sp.Poly(e, v).total_degree() if e != 0 else 0
        for e, v in ((left, y), (right, y), (bot, x), (top, x))
    ]
    deg = max(2, src_deg + 2, *bc_degs)
    if src_deg > MAX_POLY_SOURCE_DEG or deg > MAX_POLY_BC_DEG:
        return None
    monoms = [(i, j) for d in range(deg + 1) for i in range(d + 1) for j in (d - i,)]
    coeffs = [sp.Dummy(f"c{k}") for k in range(len(monoms))]
    u = sum((c * x**i * y**j for c, (i, j) in zip(coeffs, monoms)), sp.S.Zero)
    eqs = []
    lap_diff = sp.Poly(sp.expand(u.diff(x, 2) + u.diff(y, 2) - poly_source), x, y)
    eqs.extend(lap_diff.coeffs())
    for edge_expr, var in (
        (u.subs(x, x0) - left, y),
        (u.subs(x, x1) - right, y),
        (u.subs(y, y0) - bot, x),
        (u.subs(y, y1) - top, x),
    ):
        p = sp.Poly(sp.expand(edge_expr), var)
        eqs.extend(p.coeffs())
    sol = sp.linsolve(eqs, coeffs)
    if sol is sp.EmptySet:
        return None
    row = next(iter(sol))
    subs = {c: (sp.S.Zero if val.free_symbols else val) for c, val in zip(coeffs, row)}
    candidate = sp.simplify(u.subs(subs))
    if sp.simplify(candidate.diff(x, 2) + candidate.diff(y, 2) - poly_source) != 0:
        return None
    for check in (
        candidate.subs(x, x0) - left,
        candidate.subs(x, x1) - right,
        candidate.subs(y, y0) - bot,
        candidate.subs(y, y1) - top,
    ):
        if sp.simplify(check) != 0:
            return None
    return candidate


def _poly_particular(x, y, poly_source):
    """Find a simple polynomial particular solution of u_xx + u_yy = poly_source."""
    if poly_source == 0:
        return sp.S.Zero
    if not poly_source.is_polynomial(x, y):
        return None
    src_deg = sp.Poly(poly_source, x, y).total_degree()
    if src_deg > MAX_POLY_SOURCE_DEG:
        return None
    if not poly_source.has(x, y):
        return poly_source * (x**2 + y**2) / 4
    deg = src_deg + 2
    monoms = [(i, j) for d in range(2, deg + 1) for i in range(d + 1) for j in (d - i,)]
    coeffs = [sp.Dummy(f"p{k}") for k in range(len(monoms))]
    u = sum((c * x**i * y**j for c, (i, j) in zip(coeffs, monoms)), sp.S.Zero)
    lap_diff = sp.Poly(sp.expand(u.diff(x, 2) + u.diff(y, 2) - poly_source), x, y)
    sol = sp.linsolve(lap_diff.coeffs(), coeffs)
    if sol is sp.EmptySet:
        return None
    row = next(iter(sol))
    free = set(coeffs) & row.free_symbols
    subs = {c: val.subs(dict.fromkeys(free, sp.S.Zero)) for c, val in zip(coeffs, row)}
    return sp.simplify(u.subs(subs))


def _decompose_2d_sine_source(source, x, y, dx_dom, dy_dom):
    """Split source into (u_sine_particular, remaining_source) using 2D Dirichlet sine modes."""
    from .differential import _eigenmodes

    if source == 0:
        return sp.S.Zero, sp.S.Zero
    u_sine = sp.S.Zero
    rem = sp.S.Zero
    for term_expr in sp.Add.make_args(sp.expand(source)):
        # Try factoring term_expr as f(x) * g(y) (constant-factor separable).
        x_factor, y_factor = term_expr.as_independent(y, as_Add=False)
        if y_factor.has(x):
            rem += term_expr
            continue
        x_modes = _eigenmodes(x_factor, x, dx_dom.lo, dx_dom.hi, "dirichlet", "dirichlet")
        y_modes = _eigenmodes(y_factor, y, dy_dom.lo, dy_dom.hi, "dirichlet", "dirichlet")
        if (
            x_modes is not None
            and y_modes is not None
            and all((rx < 0) is sp.true for _, rx in x_modes)
            and all((ry < 0) is sp.true for _, ry in y_modes)
        ):
            for px, rx in x_modes:
                for py, ry in y_modes:
                    u_sine += px * py / (rx + ry)
        else:
            rem += term_expr
    return sp.simplify(u_sine), sp.simplify(rem)


def solve_elliptic_symbolic(problem, x, y, dx_dom, dy_dom, source, left, right, bot, top):
    """Exact symbolic solver for 2D Laplace and Poisson equations on a rectangle."""
    x0, x1 = dx_dom.lo, dx_dom.hi
    y0, y1 = dy_dom.lo, dy_dom.hi
    corners = (
        sp.simplify(left.subs(y, y0) - bot.subs(x, x0)),
        sp.simplify(right.subs(y, y0) - bot.subs(x, x1)),
        sp.simplify(left.subs(y, y1) - top.subs(x, x0)),
        sp.simplify(right.subs(y, y1) - top.subs(x, x1)),
    )
    if any(c != 0 for c in corners):
        return None

    u_sine, poly_src = _decompose_2d_sine_source(source, x, y, dx_dom, dy_dom)
    if poly_src == 0:
        u_harm = problem._solve_laplace(x, y, dx_dom, dy_dom, left, right, bot, top)
        if u_harm is not None:
            return sp.simplify(u_harm + u_sine)
        u_poly = _poly_ansatz_solve(x, y, dx_dom, dy_dom, sp.S.Zero, left, right, bot, top)
        if u_poly is not None:
            return sp.simplify(u_poly + u_sine)
        return None

    u_poly = _poly_ansatz_solve(x, y, dx_dom, dy_dom, poly_src, left, right, bot, top)
    if u_poly is not None:
        return sp.simplify(u_poly + u_sine)

    u_part = _poly_particular(x, y, poly_src)
    if u_part is not None:
        u_rem = problem._solve_laplace(
            x,
            y,
            dx_dom,
            dy_dom,
            sp.simplify(left - u_part.subs(x, x0)),
            sp.simplify(right - u_part.subs(x, x1)),
            sp.simplify(bot - u_part.subs(y, y0)),
            sp.simplify(top - u_part.subs(y, y1)),
        )
        if u_rem is not None:
            return sp.simplify(u_part + u_rem + u_sine)
    return None


def _solve_5pt_scipy(nx, ny, hx, hy, grid, f_grid):
    try:
        import numpy as np
        from scipy.sparse import lil_matrix
        from scipy.sparse.linalg import spsolve
    except ImportError:
        return None
    ix, iy = nx - 1, ny - 1
    total = ix * iy
    inv_hx2 = 1.0 / (hx * hx)
    inv_hy2 = 1.0 / (hy * hy)
    center = -2.0 * (inv_hx2 + inv_hy2)
    A = lil_matrix((total, total), dtype=float)
    rhs = np.zeros(total, dtype=float)
    for j in range(1, ny):
        for i in range(1, nx):
            k = (j - 1) * ix + (i - 1)
            A[k, k] = center
            b_val = f_grid[j][i]
            if i == 1:
                b_val -= inv_hx2 * grid[j][0]
            else:
                A[k, k - 1] = inv_hx2
            if i == nx - 1:
                b_val -= inv_hx2 * grid[j][nx]
            else:
                A[k, k + 1] = inv_hx2
            if j == 1:
                b_val -= inv_hy2 * grid[0][i]
            else:
                A[k, k - ix] = inv_hy2
            if j == ny - 1:
                b_val -= inv_hy2 * grid[ny][i]
            else:
                A[k, k + ix] = inv_hy2
            rhs[k] = b_val
    sol = spsolve(A.tocsc(), rhs)
    if not all(math.isfinite(float(v)) for v in sol):
        return None
    for j in range(1, ny):
        for i in range(1, nx):
            grid[j][i] = float(sol[(j - 1) * ix + (i - 1)])
    return grid


def _solve_5pt_sor(nx, ny, hx, hy, grid, f_grid, engine, at):
    """Pure-Python Red-Black SOR fallback when SciPy is unavailable."""
    inv_hx2 = 1.0 / (hx * hx)
    inv_hy2 = 1.0 / (hy * hy)
    denom = 2.0 * (inv_hx2 + inv_hy2)
    omega = 2.0 / (1.0 + math.sin(math.pi / max(nx, ny)))
    for _ in range(2500):
        engine.tick(at)
        max_delta = 0.0
        for parity in (0, 1):
            for j in range(1, ny):
                for i in range(1, nx):
                    if (i + j) % 2 != parity:
                        continue
                    gs = (
                        inv_hx2 * (grid[j][i - 1] + grid[j][i + 1])
                        + inv_hy2 * (grid[j - 1][i] + grid[j + 1][i])
                        - f_grid[j][i]
                    ) / denom
                    upd = grid[j][i] + omega * (gs - grid[j][i])
                    if not math.isfinite(upd):
                        return None
                    max_delta = max(max_delta, abs(upd - grid[j][i]))
                    grid[j][i] = upd
        if max_delta < 1e-13:
            return grid
    return grid


def solve_elliptic_fd(problem, engine, x, y, dx_dom, dy_dom, source, extracted, at, reason):
    """Solve 2D Laplace/Poisson u_xx + u_yy = source on [x0, x1] x [y0, y1] via 5-point FD."""
    from .differential import unsupported

    if dx_dom.lo == dx_dom.hi or dy_dom.lo == dy_dom.hi:
        return unsupported("elliptic PDE mesh requires nondegenerate intervals")
    nx = ny = 32
    x0_f, x1_f = float(dx_dom.lo.evalf()), float(dx_dom.hi.evalf())
    y0_f, y1_f = float(dy_dom.lo.evalf()), float(dy_dom.hi.evalf())
    hx, hy = (x1_f - x0_f) / nx, (y1_f - y0_f) / ny
    if not (
        math.isfinite(hx)
        and math.isfinite(hy)
        and hx > 0
        and hy > 0
        and 0 < hx * hx < math.inf
        and 0 < hy * hy < math.inf
        and math.isfinite(1.0 / (hx * hx))
        and math.isfinite(1.0 / (hy * hy))
    ):
        return unsupported("mesh exceeds binary64 resolution")
    x_grid = [x0_f + i * hx for i in range(nx)] + [x1_f]
    y_grid = [y0_f + j * hy for j in range(ny)] + [y1_f]
    if any(a >= b for a, b in pairwise(x_grid)) or any(a >= b for a, b in pairwise(y_grid)):
        return unsupported("mesh exceeds binary64 resolution")
    x_exact = [dx_dom.lo + (dx_dom.hi - dx_dom.lo) * sp.Rational(i, nx) for i in range(nx + 1)]
    y_exact = [dy_dom.lo + (dy_dom.hi - dy_dom.lo) * sp.Rational(j, ny) for j in range(ny + 1)]

    left, right, bot, top = extracted
    f_left = sp.lambdify(y, left, "math", dummify=True)
    f_right = sp.lambdify(y, right, "math", dummify=True)
    f_bot = sp.lambdify(x, bot, "math", dummify=True)
    f_top = sp.lambdify(x, top, "math", dummify=True)
    f_src = sp.lambdify((x, y), source, "math", dummify=True)

    try:
        l_vals = [float(f_left(yj)) for yj in y_grid]
        r_vals = [float(f_right(yj)) for yj in y_grid]
        b_vals = [float(f_bot(xi)) for xi in x_grid]
        t_vals = [float(f_top(xi)) for xi in x_grid]
        f_grid = [[float(f_src(xi, yj)) for xi in x_grid] for yj in y_grid]
    except (ValueError, TypeError, ArithmeticError):
        return unsupported("nonfinite elliptic boundary or source data")
    if not (
        all(math.isfinite(v) for v in (*l_vals, *r_vals, *b_vals, *t_vals))
        and all(math.isfinite(v) for row in f_grid for v in row)
    ):
        return unsupported("nonfinite elliptic boundary or source data")
    if (
        abs(l_vals[0] - b_vals[0]) > 1e-9
        or abs(r_vals[0] - b_vals[-1]) > 1e-9
        or abs(l_vals[-1] - t_vals[0]) > 1e-9
        or abs(r_vals[-1] - t_vals[-1]) > 1e-9
    ):
        return unsupported("boundary conditions are incompatible at a corner")

    grid = [[0.0] * (nx + 1) for _ in range(ny + 1)]
    for i in range(nx + 1):
        grid[0][i] = b_vals[i]
        grid[ny][i] = t_vals[i]
    for j in range(ny + 1):
        grid[j][0] = l_vals[j]
        grid[j][nx] = r_vals[j]

    solved = _solve_5pt_scipy(nx, ny, hx, hy, grid, f_grid)
    if solved is None:
        solved = _solve_5pt_sor(nx, ny, hx, hy, grid, f_grid, engine, at)
    if solved is None:
        return unsupported("elliptic finite-difference solver failed to converge")

    inv_hx2 = 1.0 / (hx * hx)
    inv_hy2 = 1.0 / (hy * hy)
    max_res = 0.0
    max_f = 1.0
    for j in range(1, ny):
        for i in range(1, nx):
            lap = (
                inv_hx2 * (solved[j][i - 1] - 2.0 * solved[j][i] + solved[j][i + 1])
                + inv_hy2 * (solved[j - 1][i] - 2.0 * solved[j][i] + solved[j + 1][i])
            )
            max_res = max(max_res, abs(lap - f_grid[j][i]))
            max_f = max(max_f, abs(f_grid[j][i]))
    if not math.isfinite(max_res) or max_res > 1e-7 * max_f:
        return unsupported("elliptic finite-difference discrete residual exceeds tolerance")

    digits = min(engine.digits, 16)
    trace = {
        "kind": "approximate",
        "method": "finite_difference_2d",
        "backend": "forma",
        "reason": reason,
        "precision": digits,
        "requestedPrecision": engine.digits,
        "arithmetic": "binary64",
        "domain": (dx_dom, dy_dom),
        "nx": nx,
        "ny": ny,
        "dx": scalar((dx_dom.hi - dx_dom.lo) / nx),
        "dy": scalar((dy_dom.hi - dy_dom.lo) / ny),
        "nodes": (nx + 1) * (ny + 1),
        "maxDiscreteResidual": max_res,
        "interpolant": "bilinear",
        "error": None,
    }

    def at_point(arg_x, arg_y):
        problem.check_domain((arg_x, arg_y), at)
        qx, qy = term(arg_x, at), term(arg_y, at)
        if qx.free_symbols or qy.free_symbols:
            raise FormaError(at, "E_ARG", "Supply numerical coordinates.")
        xf, yf = float(qx.evalf()), float(qy.evalf())
        xi = next((i for i, v in enumerate(x_exact) if v == qx), None)
        yi = next((j for j, v in enumerate(y_exact) if v == qy), None)
        if xi is not None and yi is not None:
            return scalar(
                sp.Float(solved[yi][xi], digits),
                arg_x,
                arg_y,
                guards=problem.guards,
                trace={**trace, "sample": "node"},
            )
        i0 = max(0, min(nx - 1, int((xf - x0_f) / hx)))
        while i0 + 1 < nx and x_grid[i0 + 1] < xf:
            i0 += 1
        while i0 > 0 and x_grid[i0] > xf:
            i0 -= 1
        j0 = max(0, min(ny - 1, int((yf - y0_f) / hy)))
        while j0 + 1 < ny and y_grid[j0 + 1] < yf:
            j0 += 1
        while j0 > 0 and y_grid[j0] > yf:
            j0 -= 1
        tx = 0.0 if x_grid[i0 + 1] == x_grid[i0] else (xf - x_grid[i0]) / (x_grid[i0 + 1] - x_grid[i0])
        ty = 0.0 if y_grid[j0 + 1] == y_grid[j0] else (yf - y_grid[j0]) / (y_grid[j0 + 1] - y_grid[j0])
        val = (
            (1.0 - tx) * (1.0 - ty) * solved[j0][i0]
            + tx * (1.0 - ty) * solved[j0][i0 + 1]
            + (1.0 - tx) * ty * solved[j0 + 1][i0]
            + tx * ty * solved[j0 + 1][i0 + 1]
        )
        return scalar(
            sp.Float(val, digits),
            arg_x,
            arg_y,
            guards=problem.guards,
            trace={**trace, "sample": "interpolated"},
        )

    return {
        "solution": Native(at_point),
        "trace": trace,
        "termination": "completed",
        "status": "solved",
    }
