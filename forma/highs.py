"""Optional numerical adapter. Recheck rounded points against the Forma model."""

from math import isfinite

import sympy as sp

from . import linear
from .models import coefficients, rows_for
from .syntax import FormaError
from .values import scalar, term


def solve(search, goals):
    m, options, at = search.model, search.options, search.at
    if search.engine.mode == "exact":
        raise FormaError(at, "E_MODE", "HiGHS uses floating-point arithmetic.")
    if (
        search.method not in ("auto", "highs", "linear")
        or len(goals) != 1
        or "policy" in options
        or not m.vars
        or options.keys()
        - {"method", "backend", "steps", "seconds", "atol", "rtol", "gap", "guarantee"}
    ):
        return search.unsupported("HiGHS requires one linear objective or a feasibility problem")
    try:
        import scipy
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    except ImportError:
        return search.unsupported("install the solvers extra to use SciPy")
    try:
        rows = rows_for(m.constraints, m.vars)
        c, offset = coefficients(goals[0], m.vars)
    except linear.Capacity:
        return search.unsupported("requires rational linear expressions and closed constraints")
    except linear.Infeasible:
        return search.report("infeasible")
    atol, rtol, gap = (
        float(term(options.get(k, scalar(sp.Rational(default))), at))
        for k, default in (("atol", "1e-7"), ("rtol", "1e-9"), ("gap", "0"))
    )
    if any(not isfinite(t) or t < 0 for t in (atol, rtol, gap)):
        raise FormaError(at, "E_ARG", "Use finite nonnegative tolerances.")
    if "gap" in options and not search.discrete:
        return search.unsupported("gap applies to mixed-integer search")
    search.trace.update(
        backend="scipy",
        version=scipy.__version__,
        method="highs",
        kind="approximate",
        precision="binary64",
        validationAtol=atol,
        validationRtol=rtol,
        validation="abs residual <= atol + rtol * max(abs(lhs), abs(rhs))",
        requestedRelativeGap=gap,
        solverTolerances="HiGHS defaults",
    )
    controls = {"time_limit": search.seconds} if search.seconds else {}
    A = np.array([r[:-1] for r in rows], dtype=float) if rows else None
    b = np.array([r[-1] for r in rows], dtype=float) if rows else None
    cost = np.array(c, dtype=float)
    if search.discrete:
        result = milp(
            cost,
            integrality=[int(d != "Real") for d in m.domains],
            bounds=Bounds(-np.inf, np.inf),
            constraints=LinearConstraint(A, -np.inf, b) if rows else None,
            options={**controls, "mip_rel_gap": gap, "node_limit": search.limit},
        )
        search.steps = int(result.mip_node_count or 0)
    else:
        result = linprog(
            cost,
            A_ub=A,
            b_ub=b,
            bounds=(None, None),
            method="highs",
            options={**controls, "maxiter": search.limit},
        )
        search.steps = int(result.nit or 0)
    search.trace["solverStatus"] = int(result.status)
    if result.status in (2, 3):
        return search.report("infeasible" if result.status == 2 else "unbounded")
    if result.status not in (0, 1) or result.x is None:
        return search.report(
            termination="limit" if result.status == 1 else "failed", reason=result.message
        )
    point = []
    for value, d in zip(result.x, m.domains):
        if not isfinite(value):
            return search.report(termination="failed", reason="nonfinite iterate")
        if d == "Real":
            point.append(sp.Float(float(value)))
        elif abs(value - round(value)) > min(0.49, atol):
            return search.report(termination="failed", reason="integrality check failed")
        else:
            point.append(sp.Integer(round(value)))
    # Preserve exact discrete keys. Recompute original objectives after this conversion.
    optimal = result.status == 0 and m.objectives and (not search.discrete or result.mip_gap == 0)
    output = search.report(
        "optimal" if optimal else "feasible",
        tuple(point),
        "limit" if result.status == 1 else "completed",
    )
    if not output["hasPoint"] or not m.objectives:
        return output
    sign = next(iter(m.objectives.values()))[0]
    objective = next(iter(output["objectives"].values())).term
    dual = result.mip_dual_bound if search.discrete else result.fun if optimal else None
    if dual is not None and isfinite(dual):
        bound = float(sign) * (float(dual) + float(offset))
        absolute = sign * (float(objective) - bound)
        if absolute < -(atol + rtol * abs(float(objective))):
            return search.report(termination="failed", reason="inconsistent objective bound")
        output["bound"] = scalar(sp.Float(bound))
        output["gap"] = scalar(sp.Float(max(0, absolute) / max(1, abs(float(objective)))))
        output["trace"].update(
            boundDirection="lower" if sign == 1 else "upper",
            gapConvention="relative under solver tolerances",
        )
    return output
