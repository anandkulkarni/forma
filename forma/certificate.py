"""Independent exact rational verifiers for optimization certificates.

SymPy extracts coefficients and proposes factorizations. Exact rational
checks establish feasibility and bounds independently of the solver status.
"""

from fractions import Fraction

import sympy as sp

from . import linear
from .values import scalar


def _to_fraction(val):
    if isinstance(val, Fraction):
        return val
    if type(val) is int:
        return Fraction(val)
    if isinstance(val, sp.Rational):
        return Fraction(int(val.p), int(val.q))
    raise TypeError("Certificates require exact rational data.")


def _to_scalar(q):
    return scalar(sp.Rational(q.numerator, q.denominator))


def verify_lp_optimal(rows, c, offset, point, multipliers):
    """Independently check LP primal feasibility, dual nonnegativity, and strong duality."""
    try:
        if any(len(r) != len(c) + 1 for r in rows):
            return None
        A = [[_to_fraction(v) for v in r[:-1]] for r in rows]
        b = [_to_fraction(r[-1]) for r in rows]
        c_f = [_to_fraction(v) for v in c]
        off_f = _to_fraction(offset)
        x_f = [_to_fraction(v) for v in point]
        y_f = [_to_fraction(v) for v in multipliers]
    except (TypeError, ValueError):
        return None
    if len(y_f) != len(A) or len(x_f) != len(c_f):
        return None
    # 1. Dual multipliers must be nonnegative.
    if any(yi < 0 for yi in y_f):
        return None
    # 2. Primal point must satisfy every linear inequality A x <= b exactly.
    for row, rhs in zip(A, b):
        if sum(a * x for a, x in zip(row, x_f)) > rhs:
            return None
    # 3. Dual combination must match -c identically: A^T y == -c.
    for j, cj in enumerate(c_f):
        if sum(y_f[i] * A[i][j] for i in range(len(A))) != -cj:
            return None
    # 4. Strong duality: c^T x + offset == -y^T b + offset.
    primal = sum(cj * xj for cj, xj in zip(c_f, x_f)) + off_f
    dual = -sum(yi * bi for yi, bi in zip(y_f, b)) + off_f
    if primal != dual:
        return None
    return {
        "kind": "lp_duality",
        "verified": True,
        "multipliers": tuple(_to_scalar(yi) for yi in y_f),
        "minimizedBound": _to_scalar(dual),
    }


def certify_lp_optimal(rows, c, offset, point):
    """Construct and independently verify an exact rational dual certificate for an LP optimum."""
    m = len(rows)
    n = len(c)
    active = [i for i, r in enumerate(rows) if sum(a * x for a, x in zip(r[:-1], point)) == r[-1]]
    if not active:
        zeros = [sp.S.Zero] * m
        return verify_lp_optimal(rows, c, offset, point, zeros)
    k = len(active)
    dual_rows = []
    # y_r >= 0  <=>  -y_r <= 0
    for idx in range(k):
        vec = tuple(-sp.S.One if t == idx else sp.S.Zero for t in range(k))
        dual_rows.append((*vec, sp.S.Zero))
    # sum_{r} A[active[r], j] * y_r == -c[j]
    for j in range(n):
        vec = tuple(rows[active[r]][j] for r in range(k))
        rhs = -c[j]
        dual_rows.append((*vec, rhs))
        dual_rows.append(linear.negate((*vec, rhs)))
    try:
        res = linear.relaxation(dual_rows, (sp.S.One,) * k)
    except (linear.Infeasible, linear.Capacity):
        return None
    if res.status != "optimal" or res.point is None:
        return None
    full_y = [sp.S.Zero] * m
    for idx, row_id in enumerate(active):
        full_y[row_id] = res.point[idx]
    return verify_lp_optimal(rows, c, offset, point, full_y)


def verify_lp_infeasible(rows, multipliers):
    """Independently check a Farkas infeasibility certificate: y >= 0, A^T y == 0, b^T y < 0."""
    try:
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            return None
        A = [[_to_fraction(v) for v in r[:-1]] for r in rows]
        b = [_to_fraction(r[-1]) for r in rows]
        y_f = [_to_fraction(v) for v in multipliers]
    except (TypeError, ValueError):
        return None
    if not A or len(y_f) != len(A):
        return None
    if any(yi < 0 for yi in y_f):
        return None
    n = len(A[0])
    for j in range(n):
        if sum(y_f[i] * A[i][j] for i in range(len(A))) != 0:
            return None
    rhs_comb = sum(yi * bi for yi, bi in zip(y_f, b))
    if not rhs_comb < 0:
        return None
    return {
        "kind": "farkas_infeasibility",
        "verified": True,
        "multipliers": tuple(_to_scalar(yi) for yi in y_f),
        "rhsCombination": _to_scalar(rhs_comb),
    }


def certify_lp_infeasible(rows):
    """Construct and independently verify a Farkas infeasibility certificate."""
    m = len(rows)
    if not m:
        return None
    n = len(rows[0]) - 1
    dual_rows = []
    # y_i >= 0
    for i in range(m):
        vec = tuple(-sp.S.One if t == i else sp.S.Zero for t in range(m))
        dual_rows.append((*vec, sp.S.Zero))
    # A^T y == 0
    for j in range(n):
        vec = tuple(rows[i][j] for i in range(m))
        dual_rows.append((*vec, sp.S.Zero))
        dual_rows.append(linear.negate((*vec, sp.S.Zero)))
    # b^T y <= -1
    b_vec = tuple(rows[i][-1] for i in range(m))
    dual_rows.append((*b_vec, -sp.S.One))
    try:
        res = linear.relaxation(dual_rows, (sp.S.One,) * m)
    except (linear.Infeasible, linear.Capacity):
        return None
    if res.status != "optimal" or res.point is None:
        return None
    return verify_lp_infeasible(rows, res.point)


def _exact_ldl_pivots(H):
    """Compute exact Fraction LDL^T diagonal pivots; return None if not strictly positive definite."""
    n = len(H)
    L = [[Fraction(0)] * n for _ in range(n)]
    D = [Fraction(0)] * n
    for i in range(n):
        for j in range(i):
            if H[i][j] != H[j][i]:
                return None
            acc = H[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))
            L[i][j] = acc / D[j]
        L[i][i] = Fraction(1)
        D[i] = H[i][i] - sum(L[i][k] * L[i][k] * D[k] for k in range(i))
        if D[i] <= 0:
            return None
    # Independently verify L D L^T == H entrywise.
    for i in range(n):
        for j in range(n):
            rebuilt = sum(L[i][k] * D[k] * L[j][k] for k in range(min(i, j) + 1))
            if rebuilt != H[i][j]:
                return None
    return D


def certify_pd_quadratic(goal, xs, point):
    """Independently certify global optimality of a rational PD quadratic via exact LDL^T."""
    try:
        poly = sp.Poly(goal, *xs)
    except sp.PolynomialError:
        return None
    if poly.total_degree() != 2 or len(point) != len(xs) or goal.has(sp.Float):
        return None
    n = len(xs)
    try:
        x_f = [_to_fraction(v) for v in point]
        H = [[_to_fraction(goal.diff(xs[i], xs[j])) for j in range(n)] for i in range(n)]
        zeros = dict.fromkeys(xs, sp.S.Zero)
        g = [_to_fraction(goal.diff(xs[i]).xreplace(zeros)) for i in range(n)]
        k = _to_fraction(goal.xreplace(zeros))
    except (TypeError, ValueError):
        return None
    # Verify exact quadratic identity: goal == 1/2 x^T H x + g^T x + k.
    quad = sp.Rational(k.numerator, k.denominator)
    for i in range(n):
        quad += sp.Rational(g[i].numerator, g[i].denominator) * xs[i]
        for j in range(n):
            quad += sp.Rational(H[i][j].numerator, H[i][j].denominator) * xs[i] * xs[j] / 2
    if sp.expand(goal - quad) != 0:
        return None
    # Verify exact gradient zero at x*: H x* + g == 0.
    for i in range(n):
        if sum(H[i][j] * x_f[j] for j in range(n)) + g[i] != 0:
            return None
    pivots = _exact_ldl_pivots(H)
    if pivots is None:
        return None
    val = (
        sum(H[i][j] * x_f[i] * x_f[j] for i in range(n) for j in range(n)) / 2
        + sum(g[i] * x_f[i] for i in range(n))
        + k
    )
    return {
        "kind": "pd_quadratic_ldl",
        "verified": True,
        "pivots": tuple(_to_scalar(d) for d in pivots),
        "minimizedBound": _to_scalar(val),
    }


def verify_convex_qp_kkt(goal, xs, rows, point, multipliers):
    """Independently check exact rational KKT optimality for a strictly convex QP."""
    try:
        poly = sp.Poly(goal, *xs)
    except sp.PolynomialError:
        return None
    if poly.total_degree() != 2 or len(point) != len(xs) or goal.has(sp.Float):
        return None
    n = len(xs)
    try:
        x_f = [_to_fraction(v) for v in point]
        H = [[_to_fraction(goal.diff(xs[i], xs[j])) for j in range(n)] for i in range(n)]
        zeros = dict.fromkeys(xs, sp.S.Zero)
        g = [_to_fraction(goal.diff(xs[i]).xreplace(zeros)) for i in range(n)]
        k = _to_fraction(goal.xreplace(zeros))
        A = [[_to_fraction(v) for v in r[:-1]] for r in rows]
        b = [_to_fraction(r[-1]) for r in rows]
        lam = [_to_fraction(v) for v in multipliers]
    except (TypeError, ValueError):
        return None
    if len(lam) != len(A):
        return None
    # 1. Exact quadratic identity: goal == 1/2 x^T H x + g^T x + k.
    quad = sp.Rational(k.numerator, k.denominator)
    for i in range(n):
        quad += sp.Rational(g[i].numerator, g[i].denominator) * xs[i]
        for j in range(n):
            quad += sp.Rational(H[i][j].numerator, H[i][j].denominator) * xs[i] * xs[j] / 2
    if sp.expand(goal - quad) != 0:
        return None
    # 2. Strict convexity: H = L D L^T with all D_i > 0.
    pivots = _exact_ldl_pivots(H)
    if pivots is None:
        return None
    # 3. Dual feasibility: lambda_i >= 0.
    if any(li < 0 for li in lam):
        return None
    # 4. Primal feasibility and complementary slackness: A x <= b and lam_i (A_i x - b_i) == 0.
    for row, rhs, li in zip(A, b, lam):
        slack = sum(a * x for a, x in zip(row, x_f)) - rhs
        if slack > 0:
            return None
        if li * slack != 0:
            return None
    # 5. KKT stationarity: H x* + g + A^T lambda == 0.
    for j in range(n):
        grad_j = sum(H[j][i] * x_f[i] for i in range(n)) + g[j]
        dual_j = sum(lam[i] * A[i][j] for i in range(len(A)))
        if grad_j + dual_j != 0:
            return None
    val = (
        sum(H[i][j] * x_f[i] * x_f[j] for i in range(n) for j in range(n)) / 2
        + sum(g[i] * x_f[i] for i in range(n))
        + k
    )
    return {
        "kind": "convex_qp_kkt",
        "verified": True,
        "pivots": tuple(_to_scalar(d) for d in pivots),
        "multipliers": tuple(_to_scalar(li) for li in lam),
        "minimizedBound": _to_scalar(val),
    }


def _poly_mul(p, q):
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def _poly_eval(p, x):
    acc = Fraction(0)
    for coeff in reversed(p):
        acc = acc * x + coeff
    return acc


def certify_univariate_interval(goal, x, lo, hi, best):
    """Independently certify g(x) >= g(best) on rational [lo, hi] via exact factor witness."""
    try:
        a = _to_fraction(lo)
        b = _to_fraction(hi)
        x_star = _to_fraction(best)
    except (TypeError, ValueError):
        return None
    if not (a <= x_star <= b):
        return None
    # Derive the coefficient target directly from the objective. Conversion
    # to QQ could otherwise rationalize an approximate input.
    try:
        poly = sp.Poly(goal, x)
        target = [_to_fraction(c) for c in reversed(poly.all_coeffs())]
    except (sp.PolynomialError, TypeError, ValueError):
        return None
    bound = _poly_eval(target, x_star)
    target[0] -= bound
    gap_expr = sp.expand(goal - sp.Rational(bound.numerator, bound.denominator))
    if all(c == 0 for c in target):
        return {
            "kind": "polynomial_factor_witness",
            "verified": True,
            "minimizedBound": _to_scalar(bound),
            "witness": scalar(sp.S.Zero),
        }
    lead, factors = sp.factor_list(gap_expr, x, domain=sp.QQ)
    try:
        lead_f = _to_fraction(lead)
    except (TypeError, ValueError):
        return None
    if lead_f == 0:
        return None
    normalized = []
    for fac, mult in factors:
        fac_poly = sp.Poly(fac, x, domain=sp.QQ)
        coeffs = [_to_fraction(c) for c in reversed(fac_poly.all_coeffs())]
        deg = len(coeffs) - 1
        if mult % 2 == 1:
            if deg == 1:
                va, vb = _poly_eval(coeffs, a), _poly_eval(coeffs, b)
                if va <= 0 and vb <= 0:
                    coeffs = [-c for c in coeffs]
                    lead_f = -lead_f
                elif not (va >= 0 and vb >= 0):
                    return None
            elif deg == 2:
                va, vb = _poly_eval(coeffs, a), _poly_eval(coeffs, b)
                if va <= 0 and vb <= 0:
                    coeffs = [-c for c in coeffs]
                    lead_f = -lead_f
                    va, vb = -va, -vb
                if va < 0 or vb < 0:
                    return None
                _c0, c1, c2 = coeffs
                if c2 > 0:
                    vertex = -c1 / (2 * c2)
                    if a <= vertex <= b and _poly_eval(coeffs, vertex) < 0:
                        return None
            else:
                return None
        normalized.append((coeffs, mult))
    if lead_f <= 0:
        return None
    rebuilt = [lead_f]
    for coeffs, mult in normalized:
        for _ in range(mult):
            rebuilt = _poly_mul(rebuilt, coeffs)
    # Trim trailing zeros and compare identically against target.
    while len(rebuilt) > 1 and rebuilt[-1] == 0:
        rebuilt.pop()
    while len(target) > 1 and target[-1] == 0:
        target.pop()
    if rebuilt != target:
        return None
    return {
        "kind": "polynomial_factor_witness",
        "verified": True,
        "minimizedBound": _to_scalar(bound),
        "witness": scalar(sp.factor(gap_expr)),
    }
