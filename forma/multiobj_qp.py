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

    for index, goal in enumerate(goals):
        if search.stop():
            return search.report(
                "feasible" if incumbent else "unknown", incumbent, "limit", "search limit"
            )
        if locked_point is not None:
            sub_map = dict(zip(m.vars, locked_point))
            val = sp.simplify(goal.xreplace(sub_map))
            search.trace["priorities"].append(
                {
                    "index": index,
                    "status": "optimal",
                    "minimized": scalar(val),
                    "bound": scalar(val),
                    "gap": scalar(0),
                    "uniqueFromPrevious": True,
                }
            )
            continue

        deg = sp.Poly(goal, *m.vars).total_degree()
        if deg <= 1:
            c, offset = coefficients(goal, m.vars)
            try:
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
            search.trace["priorities"].append(
                {
                    "index": index,
                    "status": "optimal",
                    "minimized": scalar(opt_val),
                    "bound": scalar(opt_val),
                    "gap": scalar(0),
                }
            )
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
            "steps": scalar(max(1, search.limit - search.steps)),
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
        # Extract the exact rational minimizer vector in model variable order.
        pt_dict = qp_res["point"]
        vec = []
        for name, (indexed, entries) in m.groups.items():
            if not indexed:
                vec.append((entries[()].term, pt_dict[name].term))
            else:
                val_obj = pt_dict[name]
                if isinstance(val_obj, tuple):
                    for idx_i, (_, sym_s) in enumerate(entries.items()):
                        vec.append((sym_s.term, val_obj[idx_i].term))
                else:
                    for key_k, sym_s in entries.items():
                        vec.append((sym_s.term, val_obj.entries[key_k].term))
        by_sym = dict(vec)
        x_star = tuple(by_sym[v] for v in m.vars)
        incumbent = x_star
        # Strictly positive definite quadratic has a mathematically unique global minimizer.
        locked_point = x_star
        opt_val = sp.simplify(goal.xreplace(by_sym))
        search.trace["priorities"].append(
            {
                "index": index,
                "status": "optimal",
                "minimized": scalar(opt_val),
                "bound": scalar(opt_val),
                "gap": scalar(0),
                "unique": True,
            }
        )

    return search.report("optimal", incumbent)
