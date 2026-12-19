"""Exact univariate smooth optimization and constrained smooth auto-routing."""

import math
from fractions import Fraction

import sympy as sp

from . import linear
from .enclosure import IV, EnclosureUnsupported, eval_interval
from .training import _is_smooth
from .values import scalar


def _compare_exact_values(v1, v2):
    """Compare two exact real expressions; return -1, 0, 1, or None if undecided."""
    diff = sp.simplify(v1 - v2)
    if diff == 0:
        return 0
    if diff.is_positive is True:
        return 1
    if diff.is_negative is True:
        return -1
    try:
        iv = eval_interval(diff, None, IV(Fraction(0), Fraction(0)), 160)
    except (EnclosureUnsupported, ValueError, TypeError):
        return None
    if iv.strictly_positive():
        return 1
    if iv.strictly_negative():
        return -1
    return None


def solve_univariate_smooth(search, goal):
    """Exactly minimize a smooth univariate expression over a compact closed interval."""
    m = search.model
    if (
        len(m.vars) != 1
        or search.discrete
        or len(m.objectives) != 1
        or goal.has(sp.Float)
        or any(c.has(sp.Float) for c in m.constraints)
        or not _is_smooth(goal)
    ):
        return None
    if any(
        isinstance(c, (sp.StrictLessThan, sp.StrictGreaterThan, sp.Unequality))
        for c in m.constraints
    ):
        return None
    x = m.vars[0]
    domain = sp.S.Reals
    for g in m.constraints:
        try:
            domain = domain.intersect(g.as_set())
        except (NotImplementedError, ValueError, TypeError):
            return None
    if domain is sp.EmptySet:
        return search.report("infeasible")
    if (
        not isinstance(domain, sp.Interval)
        or not domain.is_closed
        or not (domain.start.is_finite and domain.end.is_finite)
    ):
        return None
    if search.stop():
        return search.report(termination="limit")

    # Verify both objective and its derivative are continuous across the compact interval.
    try:
        dgoal = sp.simplify(goal.diff(x))
        if (
            domain.is_subset(sp.calculus.util.continuous_domain(goal, x, sp.S.Reals)) is not True
            or domain.is_subset(sp.calculus.util.continuous_domain(dgoal, x, sp.S.Reals))
            is not True
        ):
            return None
    except (NotImplementedError, ValueError, TypeError):
        return None

    try:
        roots = sp.solveset(dgoal, x, domain=domain)
    except (NotImplementedError, ValueError, TypeError):
        return None
    if roots is not sp.EmptySet and not isinstance(roots, sp.FiniteSet):
        return None

    candidates = list(dict.fromkeys([domain.start, domain.end, *roots]))
    if any(c.free_symbols or c.is_real is False or c.is_finite is not True for c in candidates):
        return None

    best = candidates[0]
    best_val = sp.simplify(goal.subs(x, best))
    for cand in candidates[1:]:
        cand_val = sp.simplify(goal.subs(x, cand))
        cmp_res = _compare_exact_values(cand_val, best_val)
        if cmp_res is None:
            return None
        if cmp_res < 0:
            best = cand
            best_val = cand_val

    search.trace.update(
        method="exact univariate smooth stationary analysis",
        candidates=tuple(map(scalar, candidates)),
    )
    return search.report("optimal", (best,))


def _feasible_start_point(search, goal):
    """Compute a feasible interior/domain-valid start vector for smooth constrained SLSQP."""
    from .models import rows_for

    m = search.model
    n = len(m.vars)
    eval_fn = sp.lambdify(m.vars, goal, "math", dummify=True)

    def objective_finite(vec):
        try:
            val = float(eval_fn(*vec))
            return math.isfinite(val)
        except (ValueError, TypeError, ArithmeticError):
            return False

    try:
        rows = rows_for(m.constraints, m.vars)
    except linear.Infeasible:
        return "infeasible"
    except linear.Capacity:
        rows = None

    candidates = []
    if rows is not None:
        # Try coordinate-wise midpoint of affine bounds first (lands strictly interior for boxes!).
        mid_coords = []
        for i in range(n):
            try:
                lo, hi = linear.limits(rows, i, [])
            except linear.Infeasible:
                return "infeasible"
            except linear.Capacity:
                lo, hi = None, None
            if lo is not None and hi is not None:
                mid_coords.append((lo + hi) / 2)
            elif lo is not None:
                mid_coords.append(lo + 1)
            elif hi is not None:
                mid_coords.append(hi - 1)
            else:
                mid_coords.append(sp.S.Zero)
        if all(sum(a * x for a, x in zip(r[:-1], mid_coords)) <= r[-1] for r in rows):
            candidates.append(mid_coords)
        # Also query an exact feasible point from linear.minimize.
        try:
            res = linear.minimize(rows, (sp.S.Zero,) * n, (), search.stop)
            if res.status == "infeasible":
                return "infeasible"
            if res.point is not None:
                candidates.append(list(res.point))
                # Blend midpoint and vertex if both exist (nudges away from log(0) boundaries).
                if candidates and len(candidates) >= 2:
                    candidates.append(
                        [(a + b) / 2 for a, b in zip(candidates[0], candidates[1])]
                    )
        except (linear.Infeasible, linear.Capacity):
            pass

    candidates.append([sp.S.Zero] * n)
    candidates.append([sp.S.One] * n)

    for cand in candidates:
        floats = [float(v.evalf()) for v in cand]
        if objective_finite(floats):
            return cand
    return None


def solve_constrained_smooth(search, goal, fallback_reason):
    """Auto-route closed smooth constrained nonlinear models to SciPy SLSQP."""
    from .nonlinear import solve_slsqp

    m = search.model
    if (
        search.method != "auto"
        or search.engine.mode == "exact"
        or search.discrete
        or not m.constraints
        or len(m.objectives) != 1
        or "policy" in search.options
        or not _is_smooth(goal)
    ):
        return None
    for c in m.constraints:
        if c is sp.true:
            continue
        if c is sp.false:
            return search.report("infeasible")
        if not isinstance(c, (sp.Equality, sp.LessThan, sp.GreaterThan)):
            return None
        if not _is_smooth(c.lhs) or not _is_smooth(c.rhs):
            return None

    old_opts = search.options
    injected_start = False
    if "start" not in old_opts:
        start_vec = _feasible_start_point(search, goal)
        if start_vec == "infeasible":
            return search.report("infeasible")
        if start_vec is not None:
            start_rec = {
                "policy": "point",
                "args": (),
                "options": m.unpack(dict(zip(m.vars, start_vec))),
            }
            search.options = {**old_opts, "start": start_rec}
            injected_start = True

    try:
        res = solve_slsqp(search, goal)
    finally:
        if injected_start:
            search.options = old_opts

    if res["termination"] != "unsupported":
        res["trace"]["reason"] = fallback_reason
        return res
    return None
