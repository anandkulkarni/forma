"""Exact lexicographic optimization for mixed linear and strictly convex quadratic objectives."""

import sympy as sp

from . import linear
from .values import scalar


def is_lex_quadratic(search, goals):
    """Return True if goals form a multi-priority polynomial LP/QP problem."""
    m = search.model
    if (
        len(goals) <= 1
        or search.discrete
        or search.method not in ("auto", "exact", "qp")
        or search.options.get("backend", "auto") not in ("auto", "forma")
        or not m.vars
    ):
        return False
    has_quad = False
    for g in goals:
        if not g.is_polynomial(*m.vars):
            return False
        deg = sp.Poly(g, *m.vars).total_degree()
        if deg > 2:
            return False
        if deg == 2:
            has_quad = True
    return has_quad


def solve_lex_quadratic(search, goals):
    """Solve lexicographic priorities combining exact LP and strictly convex exact QP."""
    from .models import Model, Search, coefficients, rows_for

    m, opts = search.model, search.options
    exact_controls_ok = not (
        opts.keys() - {"method", "backend", "steps", "seconds", "policy", "guarantee"}
    )
    if not exact_controls_ok:
        return search.unsupported("incompatible controls for exact lexicographic LP/QP")
    if any(c.has(sp.Float) for c in [*goals, *m.constraints]):
        return search.unsupported("exact lexicographic LP/QP needs exact data")
    if any(c is sp.false for c in m.constraints):
        return search.report("infeasible")

    try:
        cur_rows = list(rows_for(m.constraints, m.vars))
    except linear.Infeasible:
        return search.report("infeasible")
    except linear.Capacity:
        return search.unsupported(
            "exact lexicographic LP/QP requires closed rational linear constraints"
        )

    cur_constraints = [c for c in m.constraints if c is not sp.true]
    search.trace.update(method="exact lexicographic LP/QP", priorities=[])
    incumbent = None
    locked_point = None

    def record(index, minimized, **details):
        name = opts["policy"]["args"][index]
        sign = m.objectives[name][0]
        value = scalar(sign * minimized)
        search.trace["priorities"].append(
            dict(
                index=index,
                objective=name,
                status="optimal",
                minimized=scalar(minimized),
                value=value,
                bound=value,
                boundDirection="lower" if sign == 1 else "upper",
                gap=scalar(0),
                degradationAllowance=scalar(0),
                conditional=False,
                **details,
            )
        )

    for index, goal in enumerate(goals):
        if locked_point is not None:
            record(index, sp.simplify(goal.xreplace(locked_point)), uniqueFromPrevious=True)
            continue
        # Only the LP and QP routines charge steps, against one shared limit.
        if search.exhausted():
            return search.report(
                "feasible" if incumbent else "unknown", incumbent, "limit", "search limit"
            )

        deg = sp.Poly(goal, *m.vars).total_degree()
        if deg <= 1:
            try:
                c, offset = coefficients(goal, m.vars)
                res = linear.minimize(cur_rows, c, (), search.stop)
            except linear.Infeasible:
                return search.report("infeasible")
            except linear.Capacity:
                return search.unsupported(
                    "requires a small rational linear model with closed constraints"
                )
            if res.status == "limit":
                pt = res.point or incumbent
                return search.report("feasible" if pt else "unknown", pt, "limit", "search limit")
            if res.status != "optimal":
                return search.report(res.status, incumbent)
            incumbent = res.point
            opt_val = sp.simplify(res.bound + offset)
            # Restrict subsequent priorities to the exact optimal linear face c^T x <= v*.
            cur_rows.append((*c, res.bound))
            lin_expr = sum(ci * vi for ci, vi in zip(c, m.vars))
            cur_constraints.append(sp.LessThan(lin_expr, res.bound, evaluate=False))
            record(index, opt_val)
            continue

        # Strictly convex quadratic priority: solve exact KKT QP over cur_constraints.
        sub_model = Model(
            m.label,
            m.vars,
            m.domains,
            m.groups,
            {"_lex_q": (1, goal)},
            cur_constraints,
            {},
        )
        sub_opts = {
            "method": "qp",
            "steps": scalar(search.limit - search.steps),
        }
        if "seconds" in opts:
            sub_opts["seconds"] = opts["seconds"]
        sub_search = Search(sub_model, search.engine, sub_opts, search.at)
        sub_search.started = search.started
        qp_res = sub_search.convex_qp(goal)
        search.steps += sub_search.steps
        if qp_res["status"] == "infeasible":
            return search.report("infeasible")
        if qp_res["termination"] == "limit":
            return search.report(
                "feasible" if incumbent else "unknown", incumbent, "limit", "search limit"
            )
        if qp_res["status"] != "optimal":
            return search.unsupported(
                qp_res["diagnostics"] or "exact lexicographic QP requires strictly convex quadratic"
            )
        # Invert Model.unpack for scalars, consecutive arrays and keyed families.
        # Strict convexity fixes every coordinate for all remaining priorities.
        locked_point = {}
        for name, (indexed, entries) in m.groups.items():
            value = qp_res["point"][name]
            if not indexed:
                locked_point[entries[()].term] = value.term
            elif isinstance(value, tuple):
                locked_point.update((v.term, x.term) for v, x in zip(entries.values(), value))
            else:
                locked_point.update((v.term, value.entries[k].term) for k, v in entries.items())
        incumbent = tuple(locked_point[v] for v in m.vars)
        record(index, sp.simplify(goal.xreplace(locked_point)), unique=True)

    return search.report("optimal", incumbent)
