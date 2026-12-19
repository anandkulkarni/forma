"""Optional numerical adapter. Recheck rounded points against the Forma model."""

from math import isfinite

import sympy as sp

from . import linear
from .models import coefficients, rows_for
from .syntax import FormaError
from .values import scalar, term


def _record_lp_duals(result, A_rows, b_rows, c, x_vals, trace):
    """Record continuous LP dual marginals and independent numerical KKT residuals."""
    ineqlin = getattr(result, "ineqlin", None)
    marginals = getattr(ineqlin, "marginals", None) if ineqlin is not None else None
    if marginals is None or not A_rows:
        return
    m_vals = [float(v) for v in marginals]
    if not all(map(isfinite, m_vals)):
        return
    # SciPy linprog reports marginals <= 0 for A_ub x <= b_ub minimization; u = -marginals >= 0.
    u = [-v for v in m_vals]
    n = len(c)
    c_f = [float(v) for v in c]
    x_f = [float(v) for v in x_vals]
    stationarity = max(
        (abs(sum(A_rows[i][j] * u[i] for i in range(len(A_rows))) + c_f[j]) for j in range(n)),
        default=0.0,
    )
    slacks = [
        b_rows[i] - sum(A_rows[i][j] * x_f[j] for j in range(n)) for i in range(len(A_rows))
    ]
    complementarity = max((abs(u[i] * slacks[i]) for i in range(len(A_rows))), default=0.0)
    primal_obj = sum(c_f[j] * x_f[j] for j in range(n))
    dual_obj = -sum(b_rows[i] * u[i] for i in range(len(A_rows)))
    duality_gap = abs(primal_obj - dual_obj)
    trace.update(
        dualMarginals=tuple(m_vals),
        dualStationarityResidual=float(stationarity),
        dualComplementarityResidual=float(complementarity),
        dualityGap=float(duality_gap),
    )


def _solve_step(A_rows, b_rows, cost, m, search, controls, gap):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp

    A = np.array(A_rows, dtype=float) if A_rows else None
    b = np.array(b_rows, dtype=float) if b_rows else None
    c = np.array(cost, dtype=float)
    if search.discrete:
        result = milp(
            c,
            integrality=[int(d != "Real") for d in m.domains],
            bounds=Bounds(-np.inf, np.inf),
            constraints=LinearConstraint(A, -np.inf, b) if A_rows else None,
            options={**controls, "mip_rel_gap": gap, "node_limit": search.limit - search.steps},
        )
        steps = int(result.mip_node_count or 0)
    else:
        result = linprog(
            c,
            A_ub=A,
            b_ub=b,
            bounds=(None, None),
            method="highs",
            options={**controls, "maxiter": search.limit - search.steps},
        )
        steps = int(result.nit or 0)
    return result, steps


def _extract_point(values, domains, atol):
    point = []
    for value, d in zip(values, domains):
        if not isfinite(value):
            return None, "nonfinite iterate"
        if d == "Real":
            point.append(sp.Float(float(value)))
        elif abs(value - round(value)) > min(0.49, atol):
            return None, "integrality check failed"
        else:
            point.append(sp.Integer(round(value)))
    return tuple(point), None


def solve(search, goals):
    m, options, at = search.model, search.options, search.at
    if search.engine.mode == "exact":
        raise FormaError(at, "E_MODE", "HiGHS uses floating-point arithmetic.")
    policy = options.get("policy")
    policy_kind = policy["policy"] if isinstance(policy, dict) else None
    if (
        search.method not in ("auto", "highs", "linear")
        or not goals
        or not m.vars
        or options.keys()
        - {"method", "backend", "steps", "seconds", "atol", "rtol", "gap", "guarantee", "policy"}
        or policy_kind not in (None, "lex", "weighted")
    ):
        return search.unsupported("HiGHS requires linear objectives or a feasibility problem")
    try:
        import scipy
    except ImportError:
        return search.unsupported("install the solvers extra to use SciPy")
    try:
        rows = rows_for(m.constraints, m.vars)
        goal_specs = [coefficients(goal, m.vars) for goal in goals]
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
    if policy_kind:
        search.trace["policy"] = policy_kind
    A_rows = [[float(v) for v in r[:-1]] for r in rows]
    b_rows = [float(r[-1]) for r in rows]

    def remaining_controls():
        if search.seconds is None:
            return {}
        left = search.time_left()
        if left <= 0:
            return None
        return {"time_limit": left}

    if policy_kind == "lex":
        order = policy["args"]
        priorities = []
        incumbent = None
        conditional = False
        termination = "completed"
        detail = None
        locks = []
        search.trace.update(priorities=priorities, conditional=False)
        for name, (c, offset) in zip(order, goal_specs):
            if search.steps >= search.limit:
                termination, detail = "limit", "step limit"
                break
            controls = remaining_controls()
            if controls is None:
                termination, detail = "limit", "elapsed time limit"
                break
            result, steps = _solve_step(A_rows, b_rows, c, m, search, controls, gap)
            search.steps += steps
            search.trace["solverStatus"] = int(result.status)
            if result.status == 2:
                if incumbent is None:
                    return search.report("infeasible")
                termination = "failed"
                detail = f"priority {name} infeasible under locking tolerance"
                break
            if result.status == 3:
                if conditional:
                    termination, detail = "failed", "unbounded under a conditional priority"
                    break
                return search.report("unbounded")
            if result.status not in (0, 1) or result.x is None:
                termination = "limit" if result.status == 1 else "failed"
                detail = result.message
                break
            point, error = _extract_point(result.x, m.domains, atol)
            if error is not None:
                termination, detail = "failed", error
                break
            sub = m.validate(point, search.trace)
            if sub is None:
                termination, detail = "failed", "point failed validation in the original model"
                break
            # Recheck locks after rounding integer decisions. No deliberate
            # degradation of an earlier objective is permitted.
            for prior, target in locks:
                value = prior.xreplace(sub)
                tolerance = atol + rtol * abs(float(target)) if value.has(sp.Float) else 0
                if value - target > tolerance:
                    termination, detail = "failed", "earlier priority degraded"
                    break
            if termination == "failed":
                break
            step_optimal = result.status == 0 and (not search.discrete or result.mip_gap == 0)
            sign, orig_expr = m.objectives[name]
            orig_val = orig_expr.xreplace(sub)
            achieved = sum(float(ci) * float(vi) for ci, vi in zip(c, point))
            dual = (
                result.mip_dual_bound if search.discrete else result.fun if step_optimal else None
            )
            orig_bound = None
            step_gap = None
            if dual is not None and isfinite(dual):
                orig_bound = float(sign) * (float(dual) + float(offset))
                absolute = sign * (float(orig_val) - orig_bound)
                if absolute < -(atol + rtol * abs(float(orig_val))):
                    termination, detail = "failed", "inconsistent objective bound"
                    break
                step_gap = max(0.0, absolute) / max(1.0, abs(float(orig_val)))
            incumbent = point
            priorities.append(
                {
                    "objective": name,
                    "status": "optimal" if step_optimal and not conditional else "feasible",
                    "value": scalar(orig_val),
                    "bound": scalar(sp.Float(orig_bound)) if orig_bound is not None else None,
                    "gap": scalar(sp.Float(step_gap)) if step_gap is not None else None,
                    "boundDirection": "lower" if sign == 1 else "upper",
                    "degradationAllowance": scalar(0),
                    "conditional": conditional,
                }
            )
            if not step_optimal:
                conditional = True
                search.trace["conditional"] = True
                if result.status == 1:
                    termination, detail = "limit", result.message
                    break
            A_rows.append([float(ci) for ci in c])
            b_rows.append(achieved)
            locks.append((sign * orig_expr, sign * orig_val))
        search.trace["priorities"] = tuple(priorities)
        search.trace["conditional"] = conditional
        if incumbent is None:
            return search.report("unknown", None, termination, detail)
        solved_all = (
            termination == "completed" and len(priorities) == len(order) and not conditional
        )
        output = search.report(
            "optimal" if solved_all else "feasible", incumbent, termination, detail
        )
        if output["hasPoint"] and len(order) == 1 and priorities:
            entry = priorities[0]
            output["bound"] = entry["bound"]
            output["gap"] = entry["gap"]
            if entry["bound"] is not None:
                output["trace"].update(
                    boundDirection=entry["boundDirection"],
                    gapConvention="relative under solver tolerances",
                )
        return output

    c, offset = goal_specs[0]
    controls = remaining_controls()
    if controls is None:
        return search.report(termination="limit", reason="elapsed time limit")
    result, steps = _solve_step(A_rows, b_rows, c, m, search, controls, gap)
    search.steps = steps
    search.trace["solverStatus"] = int(result.status)
    if result.status in (2, 3):
        cert = None
        if (
            result.status == 2
            and not search.discrete
            and options.get("guarantee") == "verified"
            and len(rows) <= 64
            and len(m.vars) <= 16
        ):
            from .certificate import certify_lp_infeasible

            cert = certify_lp_infeasible(rows)
        return search.report("infeasible" if result.status == 2 else "unbounded", certificate=cert)
    if result.status not in (0, 1) or result.x is None:
        return search.report(
            termination="limit" if result.status == 1 else "failed", reason=result.message
        )
    point, error = _extract_point(result.x, m.domains, atol)
    if error is not None:
        return search.report(termination="failed", reason=error)
    if not search.discrete and result.status == 0 and m.objectives:
        _record_lp_duals(result, A_rows, b_rows, c, result.x, search.trace)
    # Preserve exact discrete keys. Recompute original objectives after this conversion.
    optimal = result.status == 0 and m.objectives and (not search.discrete or result.mip_gap == 0)
    output = search.report(
        "optimal" if optimal else "feasible",
        point,
        "limit" if result.status == 1 else "completed",
    )
    if not output["hasPoint"] or not m.objectives:
        return output
    dual = result.mip_dual_bound if search.discrete else result.fun if optimal else None
    if policy_kind == "weighted":
        if dual is not None and isfinite(dual):
            objective = sum(float(ci) * float(vi) for ci, vi in zip(c, point)) + float(offset)
            bound = float(dual) + float(offset)
            absolute = objective - bound
            if absolute < -(atol + rtol * abs(objective)):
                return search.report(termination="failed", reason="inconsistent objective bound")
            output["bound"] = scalar(sp.Float(bound))
            output["gap"] = scalar(sp.Float(max(0, absolute) / max(1, abs(objective))))
            output["trace"].update(
                boundDirection="lower",
                gapConvention="relative under solver tolerances",
            )
        return output
    sign = next(iter(m.objectives.values()))[0]
    objective = next(iter(output["objectives"].values())).term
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
