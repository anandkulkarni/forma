"""Exact mixed-integer convex quadratic programming via rational active-set branch and bound."""

import heapq
import math
from fractions import Fraction

import sympy as sp

from . import linear
from .certificate import (
    _exact_ldl_pivots,
    _to_fraction,
    certify_lp_infeasible,
    certify_lp_optimal,
    verify_convex_qp_kkt,
)
from .models import rows_for
from .values import scalar

MAX_MIQP_VARS = 8
MAX_MIQP_BASE_ROWS = 32
MAX_CERT_LEAVES = 64


def _frac_to_sp(f: Fraction):
    return sp.Rational(f.numerator, f.denominator)


def _solve_linear_frac(mat, rhs):
    """Exact Gauss-Jordan linear solve over Fraction; returns None if singular."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [[Fraction(mat[i][j]) for j in range(n)] + [Fraction(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        scale = aug[col][col]
        row = aug[col]
        for j in range(col, n + 1):
            row[j] /= scale
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                target = aug[r]
                for j in range(col, n + 1):
                    target[j] -= factor * row[j]
    return [aug[i][n] for i in range(n)]


def _quad_eval(H, g, k, x):
    n = len(x)
    quad = Fraction(0)
    for i in range(n):
        for j in range(n):
            quad += H[i][j] * x[i] * x[j]
    return quad / 2 + sum((g[i] * x[i] for i in range(n)), Fraction(0)) + k


def _sp_rows(frac_rows):
    return [tuple(_frac_to_sp(v) for v in row) for row in frac_rows]


def _solve_strict_qp(H, g, k, rows, stop):
    """Exact rational primal active-set solver for min 1/2 x^T H x + g^T x + k s.t. A x <= b."""
    p = len(g)
    m = len(rows)
    if p == 0:
        for row in rows:
            if row[-1] < 0:
                return ("infeasible", None, None, None)
        return ("optimal", k, (), (Fraction(0),) * m)

    # Fast unconstrained optimum check: H x* = -g.
    x_unc = _solve_linear_frac(H, [-gi for gi in g])
    if x_unc is None:
        return ("unsupported", None, None, None)
    if all(sum(row[j] * x_unc[j] for j in range(p)) <= row[-1] for row in rows):
        return ("optimal", _quad_eval(H, g, k, x_unc), tuple(x_unc), (Fraction(0),) * m)

    # Phase 1: exact rational feasible starting point via linear relaxation.
    sp_r = _sp_rows(rows)
    try:
        feas = linear.minimize(sp_r, (sp.S.Zero,) * p, (), stop)
    except linear.Infeasible:
        return ("infeasible", None, None, None)
    except linear.Capacity:
        return ("unsupported", None, None, None)
    if feas.status == "infeasible":
        return ("infeasible", None, None, None)
    if feas.status == "limit":
        return ("limit", None, None, None)
    if feas.status != "optimal" or feas.point is None:
        return ("unsupported", None, None, None)

    x = [_to_fraction(v) for v in feas.point]
    working = []
    seen_states = set()

    while True:
        if stop():
            return ("limit", None, None, None)
        w_len = len(working)
        size = p + w_len
        kkt = [[Fraction(0)] * size for _ in range(size)]
        for i in range(p):
            for j in range(p):
                kkt[i][j] = H[i][j]
        for idx, r_id in enumerate(working):
            row = rows[r_id]
            for j in range(p):
                kkt[j][p + idx] = row[j]
                kkt[p + idx][j] = row[j]
        grad = [sum(H[i][j] * x[j] for j in range(p)) + g[i] for i in range(p)]
        rhs = [-gi for gi in grad] + [Fraction(0)] * w_len
        sol = _solve_linear_frac(kkt, rhs)
        if sol is None:
            return ("unsupported", None, None, None)
        p_vec = sol[:p]
        lam_w = sol[p:]

        if all(pv == 0 for pv in p_vec):
            neg = [(lam_w[idx], working[idx], idx) for idx in range(w_len) if lam_w[idx] < 0]
            if not neg:
                full_lam = [Fraction(0)] * m
                for idx, r_id in enumerate(working):
                    full_lam[r_id] = lam_w[idx]
                return ("optimal", _quad_eval(H, g, k, x), tuple(x), tuple(full_lam))
            # Drop the most negative multiplier (tie-break smallest row index).
            neg.sort(key=lambda item: (item[0], item[1]))
            drop_idx = neg[0][2]
            working.pop(drop_idx)
            state = (tuple(x), tuple(sorted(working)))
            if state in seen_states:
                return ("unsupported", None, None, None)
            seen_states.add(state)
            continue

        alpha = Fraction(1)
        blocker = None
        working_set = set(working)
        for r_id, row in enumerate(rows):
            if r_id in working_set:
                continue
            denom = sum(row[j] * p_vec[j] for j in range(p))
            if denom > 0:
                slack = row[-1] - sum(row[j] * x[j] for j in range(p))
                ratio = slack / denom
                if ratio < alpha or (ratio == alpha and blocker is None and ratio < 1):
                    alpha = ratio
                    blocker = r_id
        x = [x[j] + alpha * p_vec[j] for j in range(p)]
        if blocker is not None:
            working.append(blocker)
            state = (tuple(x), tuple(sorted(working)))
            if alpha == 0 and state in seen_states:
                return ("unsupported", None, None, None)
            seen_states.add(state)


def _extract_quadratic(goal, xs):
    """Extract exact Fraction (H, g, k) such that goal == 1/2 x^T H x + g^T x + k."""
    if goal.has(sp.Float):
        return None
    try:
        poly = sp.Poly(goal, *xs)
    except sp.PolynomialError:
        return None
    if poly.total_degree() != 2:
        return None
    n = len(xs)
    zeros = dict.fromkeys(xs, sp.S.Zero)
    try:
        H = [[_to_fraction(goal.diff(xs[i], xs[j])) for j in range(n)] for i in range(n)]
        g = [_to_fraction(goal.diff(xs[i]).xreplace(zeros)) for i in range(n)]
        k = _to_fraction(goal.xreplace(zeros))
    except (TypeError, ValueError):
        return None
    # Confirm exact polynomial identity.
    rebuilt = _frac_to_sp(k)
    for i in range(n):
        rebuilt += _frac_to_sp(g[i]) * xs[i]
        for j in range(n):
            rebuilt += _frac_to_sp(H[i][j]) * xs[i] * xs[j] / 2
    if sp.expand(goal - rebuilt) != 0:
        return None
    return H, g, k


def _initial_discrete_bounds(base_rows, n, domains):
    lo = [None] * n
    hi = [None] * n
    for i, d in enumerate(domains):
        if d == "Binary":
            lo[i], hi[i] = 0, 1
    for row in base_rows:
        nz = [j for j in range(n) if row[j] != 0]
        if len(nz) != 1:
            continue
        j = nz[0]
        if domains[j] == "Real":
            continue
        coef, rhs = row[j], row[-1]
        if coef > 0:
            bound = math.floor(rhs / coef)
            hi[j] = bound if hi[j] is None else min(hi[j], bound)
        else:
            bound = math.ceil(rhs / coef)
            lo[j] = bound if lo[j] is None else max(lo[j], bound)
    return tuple(lo), tuple(hi)


def _node_rows(base_rows, lo, hi, n):
    """Combine base constraints with node bounds, dropping dominated single-variable rows."""
    rows = []
    for row in base_rows:
        nz = [j for j in range(n) if row[j] != 0]
        if len(nz) == 1:
            j = nz[0]
            if row[j] > 0 and hi[j] is not None and Fraction(hi[j]) <= row[-1] / row[j]:
                continue
            if row[j] < 0 and lo[j] is not None and Fraction(lo[j]) >= row[-1] / row[j]:
                continue
        rows.append(row)
    for j in range(n):
        if hi[j] is not None:
            rows.append(
                tuple(Fraction(1) if i == j else Fraction(0) for i in range(n)) + (Fraction(hi[j]),)
            )
        if lo[j] is not None:
            rows.append(
                tuple(Fraction(-1) if i == j else Fraction(0) for i in range(n))
                + (Fraction(-lo[j]),)
            )
    return list(dict.fromkeys(rows))


def _reduce_fixed(H, g, k, rows, quad_idx, lin_idx, fixed_vals):
    """Substitute fixed linear-only variables into the quadratic objective and constraints."""
    H_q = [[H[i][j] for j in quad_idx] for i in quad_idx]
    g_q = [g[i] for i in quad_idx]
    k_q = k + sum((g[j] * fixed_vals[j] for j in lin_idx), Fraction(0))
    red_rows = []
    for row in rows:
        rhs = row[-1] - sum((row[j] * fixed_vals[j] for j in lin_idx), Fraction(0))
        coeffs = tuple(row[i] for i in quad_idx)
        if all(c == 0 for c in coeffs):
            if rhs < 0:
                return None
            continue
        red_rows.append((*coeffs, rhs))
    return H_q, g_q, k_q, red_rows


def _reduce_fixed_rows(rows, n, fixed_map):
    """Eliminate variables fixed by equality bounds (including implied bounds) for Farkas checks."""
    fixed = dict(fixed_map)
    cur_rows = list(rows)
    while True:
        keep = [i for i in range(n) if i not in fixed]
        next_rows = []
        for row in cur_rows:
            rhs = row[-1] - sum((row[j] * val for j, val in fixed.items()), Fraction(0))
            coeffs = tuple(row[i] for i in keep)
            if all(c == 0 for c in coeffs):
                if rhs < 0:
                    return None
                continue
            next_rows.append((*coeffs, rhs))
        next_rows = list(dict.fromkeys(next_rows))
        # Detect any newly pinned single variable (a*x <= b and -a*x <= -b).
        m_vars = len(keep)
        lo_map, hi_map = {}, {}
        for row in next_rows:
            nz = [i for i in range(m_vars) if row[i] != 0]
            if len(nz) != 1:
                continue
            idx = nz[0]
            coef, rhs = row[idx], row[-1]
            bound = rhs / coef
            if coef > 0:
                hi_map[idx] = bound if idx not in hi_map else min(hi_map[idx], bound)
            else:
                lo_map[idx] = bound if idx not in lo_map else max(lo_map[idx], bound)
        added = False
        for idx in range(m_vars):
            if idx in lo_map and idx in hi_map:
                if lo_map[idx] > hi_map[idx]:
                    return None
                if lo_map[idx] == hi_map[idx]:
                    fixed[keep[idx]] = lo_map[idx]
                    added = True
        if not added:
            return next_rows


def _build_quad_expr(H, g, k, xs):
    expr = _frac_to_sp(k)
    n = len(xs)
    for i in range(n):
        expr += _frac_to_sp(g[i]) * xs[i]
        for j in range(n):
            expr += _frac_to_sp(H[i][j]) * xs[i] * xs[j] / 2
    return expr


def _covers_tree(leaves, base_rows, domains, splits, inferred):
    """Replay integer splits. Every nonempty child needs its own checked leaf."""
    n = len(domains)
    lo, hi = map(list, _initial_discrete_bounds(base_rows, n, domains))
    for j, sign, point in inferred:
        c = tuple(sp.Integer(sign if i == j else 0) for i in range(n))
        cert = certify_lp_optimal(_sp_rows(base_rows), c, sp.S.Zero, point)
        if cert is None or domains[j] == "Real":
            return False
        bound = math.ceil(_to_fraction(cert["minimizedBound"].term))
        if sign == 1:
            lo[j] = bound
        else:
            hi[j] = -bound
    pending = [(tuple(lo), tuple(hi))]
    remaining = dict(splits)
    expected = {}
    while pending:
        lo, hi = pending.pop()
        if any(l is not None and h is not None and l > h for l, h in zip(lo, hi)):
            continue
        branch = remaining.pop((lo, hi), None)
        if branch is None:
            rows = tuple(_node_rows(base_rows, lo, hi, n))
            expected[rows] = {j: l for j, l in enumerate(lo) if l is not None and l == hi[j]}
            continue
        j, mid = branch
        if domains[j] == "Real" or not isinstance(mid, int):
            return False
        if (lo[j] is not None and mid < lo[j]) or (hi[j] is not None and mid >= hi[j]):
            return False
        pending.append((lo, (*hi[:j], mid, *hi[j + 1 :])))
        pending.append(((*lo[:j], mid + 1, *lo[j + 1 :]), hi))
    for leaf in leaves:
        fixed = expected.pop(tuple(leaf[1]), None)
        if fixed is None:
            return False
        if leaf[0] != "lp_bound" and any(fixed.get(j) != v for j, v in leaf[-1].items()):
            return False
    return not remaining and not expected


def _verify_miqp_certificate(
    leaves,
    base_rows,
    H,
    g,
    k,
    xs,
    domains,
    best_point,
    best_val,
    quad_idx,
    lin_idx,
    q_min,
    splits,
    inferred,
):
    """Independently verify a complete exact rational MIQP branch-and-bound tree."""
    if len(leaves) > MAX_CERT_LEAVES or len(splits) >= MAX_CERT_LEAVES:
        return None
    if not _covers_tree(leaves, base_rows, domains, splits, inferred):
        return None
    if best_point is None and any(leaf[0] != "infeasible" for leaf in leaves):
        return None
    n = len(xs)
    H_qq = [[H[i][j] for j in quad_idx] for i in quad_idx]
    pivots = _exact_ldl_pivots(H_qq)
    if pivots is None:
        return None
    if best_point is not None:
        for i, d in enumerate(domains):
            if d == "Int" and best_point[i].denominator != 1:
                return None
            if d == "Binary" and best_point[i] not in (Fraction(0), Fraction(1)):
                return None
        for row in base_rows:
            if sum(row[j] * best_point[j] for j in range(n)) > row[-1]:
                return None
        if _quad_eval(H, g, k, best_point) != best_val:
            return None

    for leaf in leaves:
        kind = leaf[0]
        if kind == "infeasible":
            _, leaf_rows, fixed_map = leaf
            reduced_rows = _reduce_fixed_rows(leaf_rows, n, fixed_map)
            if reduced_rows is None:
                continue
            if certify_lp_infeasible(_sp_rows(reduced_rows)) is None:
                return None
        elif kind == "qp_bound":
            _, leaf_rows, x_rel, lam, fixed_map = leaf
            if fixed_map:
                reduced = _reduce_fixed(H, g, k, leaf_rows, quad_idx, lin_idx, fixed_map)
                if reduced is None:
                    return None
                H_q, g_q, k_q, red_rows = reduced
                q_vars = [xs[i] for i in quad_idx]
                q_expr = _build_quad_expr(H_q, g_q, k_q, q_vars)
                x_q = tuple(_frac_to_sp(x_rel[i]) for i in quad_idx)
                cert = verify_convex_qp_kkt(
                    q_expr, q_vars, _sp_rows(red_rows), x_q, tuple(_frac_to_sp(v) for v in lam)
                )
            else:
                q_expr = _build_quad_expr(H, g, k, xs)
                cert = verify_convex_qp_kkt(
                    q_expr,
                    xs,
                    _sp_rows(leaf_rows),
                    tuple(_frac_to_sp(v) for v in x_rel),
                    tuple(_frac_to_sp(v) for v in lam),
                )
            if cert is None:
                return None
            if best_val is not None and _to_fraction(cert["minimizedBound"].term) < best_val:
                return None
        elif kind == "lp_bound":
            _, leaf_rows, lp_point = leaf
            c_lin = tuple(_frac_to_sp(g[i]) if i in lin_idx else sp.S.Zero for i in range(n))
            cert = certify_lp_optimal(_sp_rows(leaf_rows), c_lin, _frac_to_sp(q_min), lp_point)
            if cert is None:
                return None
            if best_val is not None and _to_fraction(cert["minimizedBound"].term) < best_val:
                return None
        else:
            return None

    if best_point is None:
        return {
            "kind": "miqp_infeasible_tree",
            "verified": True,
            "leaves": len(leaves),
        }
    return {
        "kind": "miqp_branch_and_bound",
        "verified": True,
        "pivots": tuple(scalar(_frac_to_sp(d)) for d in pivots),
        "leaves": len(leaves),
        "minimizedBound": scalar(_frac_to_sp(best_val)),
    }


def solve_miqp(search, goal):
    """Solve a small exact mixed-integer convex QP via best-first branch and bound."""
    m = search.model
    if search.method not in ("auto", "exact", "qp"):
        return search.unsupported("unsupported mixed-integer objective method")
    xs = m.vars
    n = len(xs)
    if n > MAX_MIQP_VARS:
        return search.unsupported("mixed-integer quadratic solver supports up to 8 variables")
    extracted = _extract_quadratic(goal, xs)
    if extracted is None:
        return search.unsupported(
            "exact mixed-integer nonlinear solver requires a rational quadratic objective"
        )
    H, g, k = extracted
    lin_idx = [i for i in range(n) if all(H[i][j] == 0 for j in range(n))]
    quad_idx = [i for i in range(n) if i not in lin_idx]
    if not quad_idx or any(m.domains[i] == "Real" for i in lin_idx):
        return search.unsupported("exact MIQP requires strict convexity on continuous variables")
    H_qq = [[H[i][j] for j in quad_idx] for i in quad_idx]
    if _exact_ldl_pivots(H_qq) is None:
        return search.unsupported("exact MIQP requires a convex quadratic objective")
    try:
        sp_base = rows_for(m.constraints, xs)
    except linear.Infeasible:
        cert = None
        if search.options.get("guarantee") == "verified":
            cert = {"kind": "miqp_infeasible_tree", "verified": True, "leaves": 0}
        return search.report("infeasible", certificate=cert)
    except linear.Capacity:
        return search.unsupported("exact MIQP requires closed rational linear constraints")
    if len(sp_base) > MAX_MIQP_BASE_ROWS:
        return search.unsupported("exact MIQP exceeds constraint limit")
    base_rows = [tuple(_to_fraction(v) for v in row) for row in sp_base]
    lo0, hi0 = _initial_discrete_bounds(base_rows, n, m.domains)
    discrete_idx = [i for i, d in enumerate(m.domains) if d != "Real"]

    # For linear-only discrete variables, infer exact finite bounds if not explicit.
    lo_list, hi_list = list(lo0), list(hi0)
    inferred = []
    for j in lin_idx:
        if lo_list[j] is None:
            e_j = tuple(sp.S.One if i == j else sp.S.Zero for i in range(n))
            try:
                res = linear.minimize(sp_base, e_j, (), search.stop)
            except linear.Capacity:
                return search.unsupported("MIQP bound projection exceeds capacity")
            except linear.Infeasible:
                return search.report("infeasible")
            if res.status == "infeasible":
                return search.report("infeasible")
            if res.status != "optimal" or res.bound is None:
                return search.unsupported("unbounded linear-only integer variable in MIQP")
            lo_list[j] = math.ceil(_to_fraction(res.bound))
            inferred.append((j, 1, res.point))
        if hi_list[j] is None:
            neg_e_j = tuple(-sp.S.One if i == j else sp.S.Zero for i in range(n))
            try:
                res = linear.minimize(sp_base, neg_e_j, (), search.stop)
            except linear.Capacity:
                return search.unsupported("MIQP bound projection exceeds capacity")
            except linear.Infeasible:
                return search.report("infeasible")
            if res.status == "infeasible":
                return search.report("infeasible")
            if res.status != "optimal" or res.bound is None:
                return search.unsupported("unbounded linear-only integer variable in MIQP")
            hi_list[j] = math.floor(-_to_fraction(res.bound))
            inferred.append((j, -1, res.point))
    lo0, hi0 = tuple(lo_list), tuple(hi_list)

    # Constant lower bound on the strictly convex quadratic block: min_q (1/2 q^T H_qq q + g_q^T q) + k.
    g_q_full = [g[i] for i in quad_idx]
    q_unc = _solve_linear_frac(H_qq, [-gi for gi in g_q_full])
    if q_unc is None:
        return search.unsupported("exact MIQP requires a convex quadratic objective")
    q_min = _quad_eval(H_qq, g_q_full, k, q_unc)
    c_lin_sp = tuple(_frac_to_sp(g[i]) if i in lin_idx else sp.S.Zero for i in range(n))

    search.trace.update(
        method="exact_miqp_branch_and_bound",
        kind="exact",
        discreteVariables=len(discrete_idx),
    )

    verify_requested = search.options.get("guarantee") == "verified"
    leaves = []
    splits = {}
    heap = []
    counter = 0
    nodes_explored = 0
    best_val = None
    best_point = None
    hit_limit = False

    def evaluate_node(lo, hi):
        nonlocal counter, nodes_explored, best_val, best_point, hit_limit
        if any(lo[j] is not None and hi[j] is not None and lo[j] > hi[j] for j in range(n)):
            return
        if search.stop():
            hit_limit = True
            return
        nodes_explored += 1
        rows = _node_rows(base_rows, lo, hi, n)
        fixed_any = {j: Fraction(lo[j]) for j in range(n) if lo[j] is not None and lo[j] == hi[j]}
        unfixed_lin = [j for j in lin_idx if lo[j] < hi[j]]
        if unfixed_lin:
            try:
                lp = linear.minimize(_sp_rows(rows), c_lin_sp, (), search.stop)
            except linear.Infeasible:
                if verify_requested:
                    leaves.append(("infeasible", rows, fixed_any))
                return
            except linear.Capacity:
                hit_limit = True
                return
            if lp.status == "infeasible":
                if verify_requested:
                    leaves.append(("infeasible", rows, fixed_any))
                return
            if lp.status == "limit":
                hit_limit = True
                return
            if lp.status != "optimal" or lp.bound is None:
                hit_limit = True
                return
            lb = q_min + _to_fraction(lp.bound)
            if best_val is not None and lb >= best_val:
                if verify_requested:
                    leaves.append(("lp_bound", rows, lp.point))
                return
            counter += 1
            heapq.heappush(heap, (lb, counter, "lin", lo, hi, rows, lp.point, None))
            return

        if lin_idx:
            fixed_map = {j: Fraction(lo[j]) for j in lin_idx}
            reduced = _reduce_fixed(H, g, k, rows, quad_idx, lin_idx, fixed_map)
            if reduced is None:
                if verify_requested:
                    leaves.append(("infeasible", rows, fixed_map))
                return
            H_q, g_q, k_q, red_rows = reduced
            status, lb, x_q, lam = _solve_strict_qp(H_q, g_q, k_q, red_rows, search.stop)
            if status == "infeasible":
                if verify_requested:
                    leaves.append(("infeasible", rows, fixed_map))
                return
            if status != "optimal":
                hit_limit = True
                return
            x_full = [Fraction(0)] * n
            for j, val in fixed_map.items():
                x_full[j] = val
            for pos, i in enumerate(quad_idx):
                x_full[i] = x_q[pos]
            x_rel = tuple(x_full)
        else:
            fixed_map = {}
            status, lb, x_rel, lam = _solve_strict_qp(H, g, k, rows, search.stop)
            if status == "infeasible":
                if verify_requested:
                    leaves.append(("infeasible", rows, {}))
                return
            if status != "optimal":
                hit_limit = True
                return

        if best_val is not None and lb >= best_val:
            if verify_requested:
                leaves.append(("qp_bound", rows, x_rel, lam, fixed_map))
            return

        if all(x_rel[j].denominator == 1 for j in discrete_idx):
            best_val = lb
            best_point = x_rel
            if verify_requested:
                leaves.append(("qp_bound", rows, x_rel, lam, fixed_map))
            return

        counter += 1
        heapq.heappush(heap, (lb, counter, "qp", lo, hi, rows, (x_rel, lam, fixed_map), None))

    evaluate_node(lo0, hi0)

    while heap and not hit_limit:
        lb, _, kind, lo, hi, rows, payload, _ = heapq.heappop(heap)
        if best_val is not None and lb >= best_val:
            if verify_requested:
                if kind == "lin":
                    leaves.append(("lp_bound", rows, payload))
                else:
                    x_rel, lam, fixed_map = payload
                    leaves.append(("qp_bound", rows, x_rel, lam, fixed_map))
                for _, _, k2, _, _, r2, p2, _ in heap:
                    if k2 == "lin":
                        leaves.append(("lp_bound", r2, p2))
                    else:
                        xr2, l2, fm2 = p2
                        leaves.append(("qp_bound", r2, xr2, l2, fm2))
            heap.clear()
            break

        if kind == "lin":
            unfixed = [j for j in lin_idx if lo[j] < hi[j]]
            branch_j = min(unfixed, key=lambda j: (hi[j] - lo[j], j))
            mid = (lo[branch_j] + hi[branch_j]) // 2
            if verify_requested:
                splits[lo, hi] = branch_j, mid
            hi_l = list(hi)
            hi_l[branch_j] = mid
            lo_r = list(lo)
            lo_r[branch_j] = mid + 1
            evaluate_node(lo, tuple(hi_l))
            if not hit_limit:
                evaluate_node(tuple(lo_r), hi)
        else:
            x_rel, _, _ = payload
            frac_vars = [j for j in discrete_idx if x_rel[j].denominator != 1]
            branch_j = min(
                frac_vars,
                key=lambda j: (abs((x_rel[j] - math.floor(x_rel[j])) - Fraction(1, 2)), j),
            )
            fl = math.floor(x_rel[branch_j])
            if verify_requested:
                splits[lo, hi] = branch_j, fl
            hi_l = list(hi)
            hi_l[branch_j] = fl if hi_l[branch_j] is None else min(hi_l[branch_j], fl)
            lo_r = list(lo)
            lo_r[branch_j] = fl + 1 if lo_r[branch_j] is None else max(lo_r[branch_j], fl + 1)
            evaluate_node(lo, tuple(hi_l))
            if not hit_limit:
                evaluate_node(tuple(lo_r), hi)

    search.trace["nodes"] = nodes_explored
    if hit_limit:
        if best_point is None:
            return search.report("unknown", None, "limit", "branch-and-bound search limit")
        sp_point = tuple(_frac_to_sp(v) for v in best_point)
        # An interrupted child may be absent from the heap. Its bound is unknown.
        return search.report("feasible", sp_point, "limit", "branch-and-bound search limit")

    if best_point is None:
        cert = None
        if verify_requested:
            cert = _verify_miqp_certificate(
                leaves,
                base_rows,
                H,
                g,
                k,
                xs,
                m.domains,
                None,
                None,
                quad_idx,
                lin_idx,
                q_min,
                splits,
                inferred,
            )
        return search.report("infeasible", certificate=cert)

    sp_point = tuple(_frac_to_sp(v) for v in best_point)
    cert = None
    if verify_requested:
        cert = _verify_miqp_certificate(
            leaves,
            base_rows,
            H,
            g,
            k,
            xs,
            m.domains,
            best_point,
            best_val,
            quad_idx,
            lin_idx,
            q_min,
            splits,
            inferred,
        )
    return search.report("optimal", sp_point, "completed", certificate=cert)
