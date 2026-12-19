"""Higher-order and mixed-order coupled ODE systems via companion state-space reduction."""

import math

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.polys.polyerrors import BasePolynomialError
from sympy.solvers.ode.systems import dsolve_system

from .runtime import Native
from .syntax import FormaError
from .values import scalar, term


def _parse_higher_order_conditions(conditions, unknowns, orders, x, domain):
    """Parse initial/boundary conditions for orders 0..o_j-1 across coupled unknowns."""
    funcs = {u.func: idx for idx, u in enumerate(unknowns)}
    parsed = []
    seen = set()
    for c in conditions:
        matches = []
        subs_nodes = []
        for sub in c.atoms(sp.Subs):
            if (
                len(sub.variables) == 1
                and isinstance(sub.expr, sp.Derivative)
                and sub.expr.expr.func in funcs
                and len(sub.expr.expr.args) == 1
            ):
                v = sub.variables[0]
                pt = sub.point[0]
                j = funcs[sub.expr.expr.func]
                k = sub.expr.derivative_count
                if (
                    sub.expr.expr.args[0] == v
                    and all(dv == v for dv in sub.expr.variables)
                    and not pt.has(x)
                    and not any(pt.has(fn) for fn in funcs)
                ):
                    matches.append((j, k, pt, sub))
                    subs_nodes.append(sub)
        stripped = c.xreplace(dict.fromkeys(subs_nodes, sp.S.Zero))
        for call in stripped.atoms(AppliedUndef):
            if call.func in funcs and len(call.args) == 1:
                pt = call.args[0]
                if pt.has(x) or any(pt.has(fn) for fn in funcs):
                    return None, "condition point must not depend on the independent variable or unknowns"
                matches.append((funcs[call.func], 0, pt, call))
        if len(matches) != 1:
            return None, "each condition must constrain one unknown or derivative at a point"
        j, k, pt, atom = matches[0]
        if k >= orders[j]:
            return None, "condition derivative order must be strictly less than equation order"
        if (pt >= domain.lo) is not sp.true or (pt <= domain.hi) is not sp.true:
            return None, "condition point is outside the interval"
        coeff = c.coeff(atom)
        if coeff.is_zero is not False or coeff.has(x) or any(coeff.has(fn) for fn in funcs):
            return None, "condition must be linear in the unknown value or derivative"
        val = sp.simplify(-(c - coeff * atom) / coeff)
        if (
            val.has(x)
            or any(val.has(fn) for fn in funcs)
            or sp.simplify(c - coeff * (atom - val)) != 0
        ):
            return None, "condition value is not fixed"
        key = (j, k, sp.simplify(pt))
        if key in seen:
            return None, "duplicate condition in ODE system"
        seen.add(key)
        parsed.append((j, k, pt, val))
    return parsed, None


def _matrix_exp_ivp(state_funcs, rhs_state, x, x0, init_vals):
    """Try exact matrix exponential Y(x) = exp(A*(x-x0))*Y0 for constant-coeff linear systems."""
    n = len(state_funcs)
    zeros = dict.fromkeys(state_funcs, sp.S.Zero)
    A = sp.Matrix([[sp.simplify(r.diff(s)) for s in state_funcs] for r in rhs_state])
    if any(entry.has(x, AppliedUndef, sp.Derivative) for entry in A):
        return None
    b = sp.Matrix([sp.simplify(r.xreplace(zeros)) for r in rhs_state])
    if any(entry.has(x, AppliedUndef, sp.Derivative) for entry in b):
        return None
    # Verify exact linearity r == A*Y + b.
    Y_vec = sp.Matrix(state_funcs)
    residual_vec = sp.Matrix(rhs_state) - (A * Y_vec + b)
    if any(sp.simplify(entry) != 0 for entry in residual_vec):
        return None
    Y0 = sp.Matrix(init_vals)
    try:
        expA = sp.simplify((A * (x - x0)).exp())
        if all(entry == 0 for entry in b):
            sol = expA * Y0
        else:
            detA = sp.simplify(A.det())
            if detA.is_zero is not False:
                return None
            shift = A.LUsolve(b)
            sol = expA * (Y0 + shift) - shift
        return [sp.simplify(sol[i]) for i in range(n)]
    except (NotImplementedError, ValueError, TypeError, BasePolynomialError):
        return None


def _rk4_companion(
    problem, engine, rhs_state, state_funcs, offsets, orders, x, init_vals, options, at, reason
):
    """Integrate the companion first-order system with RK4 and project onto primary unknowns."""
    from .differential import unsupported

    domain = problem.domains[0][1]
    m = len(offsets)
    n = len(state_funcs)
    step = term(options.get("step", scalar((domain.hi - domain.lo) / 100)), at)
    if step.free_symbols or step.is_positive is not True or step.is_finite is not True:
        raise FormaError(at, "E_ARG", "RK4 step must be positive.")
    state_syms = [sp.Dummy(f"s{k}", real=True) for k in range(n)]
    sub_map = dict(zip(state_funcs, state_syms))
    exprs = [r.xreplace(sub_map) for r in rhs_state]
    try:
        fn = sp.lambdify((x, *state_syms), exprs, "math", dummify=True)
        t_lo = float(domain.lo.evalf())
        t_hi = float(domain.hi.evalf())
        h_nom = float(step.evalf())
        y = [float(v.evalf()) for v in init_vals]
    except (ValueError, TypeError, ArithmeticError):
        return unsupported("RK4 requires concrete finite initial values and domain")
    if not (math.isfinite(t_lo) and math.isfinite(t_hi) and math.isfinite(h_nom) and h_nom > 0):
        return unsupported("RK4 requires finite domain and positive step")
    if any(not math.isfinite(v) for v in y):
        return unsupported("RK4 initial state is not finite")

    ts = [t_lo]
    t_exact = [domain.lo]
    ys = [[y[off] for off in offsets]]
    t_cur = t_lo
    t_ex = domain.lo
    steps = 0
    max_steps = 200000

    def eval_rhs(tv, sv):
        vals = [float(v) for v in fn(tv, *sv)]
        if any(not math.isfinite(v) for v in vals):
            return None
        return vals

    while t_cur < t_hi - 1e-15 * max(1.0, abs(t_hi)):
        engine.tick(at)
        steps += 1
        if steps > max_steps:
            return unsupported("RK4 exceeded maximum step count")
        rem = t_hi - t_cur
        if h_nom >= rem:
            h = rem
            t_next = t_hi
            t_ex_next = domain.hi
        else:
            h = h_nom
            t_next = t_cur + h
            t_ex_next = t_ex + step
            if t_next <= t_cur:
                return unsupported("RK4 step size is below binary64 resolution")
        try:
            k1 = eval_rhs(t_cur, y)
            if k1 is None:
                return unsupported("non-finite derivative encountered during RK4 integration")
            y2 = [y[i] + 0.5 * h * k1[i] for i in range(n)]
            k2 = eval_rhs(t_cur + 0.5 * h, y2)
            if k2 is None:
                return unsupported("non-finite derivative encountered during RK4 integration")
            y3 = [y[i] + 0.5 * h * k2[i] for i in range(n)]
            k3 = eval_rhs(t_cur + 0.5 * h, y3)
            if k3 is None:
                return unsupported("non-finite derivative encountered during RK4 integration")
            y4 = [y[i] + h * k3[i] for i in range(n)]
            k4 = eval_rhs(t_cur + h, y4)
            if k4 is None:
                return unsupported("non-finite derivative encountered during RK4 integration")
        except (ValueError, TypeError, ArithmeticError):
            return unsupported("non-finite state encountered during RK4 integration")
        y = [y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(n)]
        if any(not math.isfinite(v) for v in y):
            return unsupported("non-finite state encountered during RK4 integration")
        t_cur = t_next
        t_ex = t_ex_next
        ts.append(t_cur)
        t_exact.append(t_ex)
        ys.append([y[off] for off in offsets])

    digits = min(engine.digits, 16)
    trace = {
        "kind": "approximate",
        "method": "rk4",
        "backend": "forma",
        "reason": reason,
        "precision": digits,
        "requestedPrecision": engine.digits,
        "arithmetic": "binary64",
        "domain": domain,
        "step": scalar(step),
        "steps": steps,
        "systemSize": m,
        "orders": tuple(orders),
        "stateDimension": n,
        "interpolant": "linear",
    }

    def sample_at(arg):
        problem.check_domain((arg,), at)
        qt = term(arg, at)
        if qt.free_symbols:
            raise FormaError(at, "E_ARG", "Supply a numerical coordinate.")
        idx = next((i for i, v in enumerate(t_exact) if v == qt), None)
        if idx is not None:
            return ys[idx], "node"
        tf = float(qt.evalf())
        lo_i, hi_i = 0, len(ts) - 1
        while lo_i + 1 < hi_i:
            mid = (lo_i + hi_i) // 2
            if ts[mid] <= tf:
                lo_i = mid
            else:
                hi_i = mid
        span = ts[lo_i + 1] - ts[lo_i]
        w = 0.0 if span == 0.0 else (tf - ts[lo_i]) / span
        vals = [(1.0 - w) * ys[lo_i][j] + w * ys[lo_i + 1][j] for j in range(m)]
        return vals, "interpolated"

    def make_comp(comp_idx):
        def comp(arg):
            vals, kind = sample_at(arg)
            return scalar(
                sp.Float(vals[comp_idx], digits),
                arg,
                guards=problem.guards,
                trace={**trace, "sample": kind},
            )

        return Native(comp)

    def eval_all(arg):
        vals, kind = sample_at(arg)
        return tuple(
            scalar(
                sp.Float(vals[j], digits),
                arg,
                guards=problem.guards,
                trace={**trace, "sample": kind},
            )
            for j in range(m)
        )

    named = {label: make_comp(j) for j, label in enumerate(problem.names)}
    return {
        "termination": "completed",
        "status": "solved",
        "solution": Native(eval_all),
        "solutions": named,
        "trace": trace,
    }


def solve_higher_order_system(
    problem, engine, eqs, conditions, unknowns, x, params, options, at, method
):
    """Solve a coupled higher-order or mixed-order ODE system via companion reduction."""
    from .differential import unsupported

    domain = problem.domains[0][1]
    backend = options.get("backend", "auto")
    m = len(unknowns)
    funcs = {u.func: idx for idx, u in enumerate(unknowns)}

    # Determine highest derivative order per unknown.
    orders = [0] * m
    for eq in eqs:
        for d in eq.atoms(sp.Derivative):
            if d.expr.func not in funcs or not all(v == x for v in d.variables):
                return unsupported("ODE system derivatives must be in the independent variable")
            j = funcs[d.expr.func]
            orders[j] = max(orders[j], d.derivative_count)
    if any(o < 1 for o in orders):
        return unsupported("every unknown in an ODE system must have a derivative")
    total_order = sum(orders)
    if total_order > 12:
        return unsupported("coupled higher-order ODE system exceeds state dimension limit (12)")

    # Solve linearly for highest derivatives M * [u_j^(o_j)] = r.
    tops = [u.diff(x, o) for u, o in zip(unknowns, orders)]
    M = sp.Matrix([[eq.diff(top) for top in tops] for eq in eqs])
    if any(entry.has(*tops) for entry in M):
        return unsupported("ODE system must be linear in the highest derivatives")
    det = sp.simplify(M.det())
    if det.is_zero is not False:
        if det.has(AppliedUndef, sp.Derivative) or det.free_symbols - {x}:
            return unsupported("cannot establish an invertible highest-derivative matrix")
        try:
            zeros = sp.solveset(det, x, domain=sp.Interval(domain.lo, domain.hi))
        except (NotImplementedError, ValueError, BasePolynomialError):
            return unsupported("cannot establish an invertible highest-derivative matrix")
        if zeros is not sp.EmptySet:
            return unsupported("singular highest-derivative matrix on the requested interval")
    zeros_map = dict.fromkeys(tops, sp.S.Zero)
    neg_rest = sp.Matrix([-eq.xreplace(zeros_map) for eq in eqs])
    try:
        rhs_top = [sp.simplify(val) for val in M.LUsolve(neg_rest)]
    except ValueError:
        return unsupported("ODE system highest derivatives are not explicitly solvable")
    if any(r.has(*tops, sp.Subs) for r in rhs_top):
        return unsupported("ODE system highest derivatives are not explicitly solvable")

    if len(conditions) != total_order:
        return unsupported(
            f"supply {total_order} conditions for coupled ODE system of total order {total_order}"
        )
    parsed, err = _parse_higher_order_conditions(conditions, unknowns, orders, x, domain)
    if err is not None:
        return unsupported(err)

    # Build companion first-order system of dimension total_order.
    offsets = []
    state_funcs = []
    deriv_to_state = {}
    cursor = 0
    for j, (u, o) in enumerate(zip(unknowns, orders)):
        offsets.append(cursor)
        for k in range(o):
            s_fn = sp.Function(f"_st_{j}_{k}")(x)
            state_funcs.append(s_fn)
            key = u if k == 0 else u.diff(x, k)
            deriv_to_state[key] = s_fn
        cursor += o

    # Replace highest orders down to order 0 cleanly.
    repl_pairs = sorted(
        deriv_to_state.items(),
        key=lambda kv: kv[0].derivative_count if isinstance(kv[0], sp.Derivative) else 0,
        reverse=True,
    )

    def to_state(expr):
        out = expr
        for old, new in repl_pairs:
            out = out.xreplace({old: new})
        return out

    rhs_state = []
    for j, o in enumerate(orders):
        off = offsets[j]
        for k in range(o - 1):
            rhs_state.append(state_funcs[off + k + 1])
        rhs_state.append(sp.simplify(to_state(rhs_top[j])))

    # Check whether conditions form a complete IVP at domain.lo.
    ivp_map = {}
    for j, k, pt, val in parsed:
        if sp.simplify(pt - domain.lo) == 0:
            ivp_map[(j, k)] = val
    is_ivp = len(ivp_map) == total_order
    init_vals = (
        [ivp_map[(j, k)] for j, o in enumerate(orders) for k in range(o)] if is_ivp else None
    )
    inexact = (
        any(e.approximate for e in problem.equation)
        or any(c.approximate for c in problem.data)
        or domain.approximate
    )

    if method == "rk4":
        if not is_ivp:
            return unsupported("RK4 requires all initial conditions at the start of the interval")
        return _rk4_companion(
            problem,
            engine,
            rhs_state,
            state_funcs,
            offsets,
            orders,
            x,
            init_vals,
            options,
            at,
            reason="requested",
        )

    if inexact:
        if is_ivp and engine.mode != "exact" and not params and backend == "auto":
            return _rk4_companion(
                problem,
                engine,
                rhs_state,
                state_funcs,
                offsets,
                orders,
                x,
                init_vals,
                options,
                at,
                reason="approximate inputs",
            )
        return unsupported("approximate ODE system inputs require a concrete numerical IVP")

    # Try exact symbolic solution via dsolve_system, then exact matrix exponential for constant linear IVPs.
    results = None
    route = "dsolve_system"
    try:
        state_ders = [s.diff(x) for s in state_funcs]
        families = dsolve_system(
            [sp.Eq(d, r) for d, r in zip(state_ders, rhs_state)], state_funcs, x, doit=True
        )
        if len(families) == 1:
            by_lhs = {eq.lhs: eq.rhs for eq in families[0] if isinstance(eq, sp.Equality)}
            if set(by_lhs) == set(state_funcs):
                general = [by_lhs[s] for s in state_funcs]
                constants = set().union(*(r.free_symbols for r in general)) - {x} - params
                eq_ics = []
                for j, k, pt, val in parsed:
                    eq_ics.append(general[offsets[j] + k].subs(x, pt) - val)
                bindings = sp.solve(
                    eq_ics, sorted(constants, key=sp.default_sort_key), dict=True
                )
                if len(bindings) == 1 and bindings[0].keys() == constants:
                    cand = [sp.simplify(general[off].subs(bindings[0])) for off in offsets]
                    if not any(
                        r.has(sp.Integral, AppliedUndef) or (r.free_symbols - {x} - params)
                        for r in cand
                    ):
                        results = cand
    except (NotImplementedError, ValueError, TypeError, BasePolynomialError):
        pass

    if results is None and is_ivp:
        mat_sol = _matrix_exp_ivp(state_funcs, rhs_state, x, domain.lo, init_vals)
        if mat_sol is not None:
            cand = [sp.simplify(mat_sol[off]) for off in offsets]
            if not any(
                r.has(sp.Integral, AppliedUndef) or (r.free_symbols - {x} - params) for r in cand
            ):
                results = cand
                route = "matrix exponential"

    if results is None:
        if is_ivp and engine.mode != "exact" and not params and backend == "auto":
            return _rk4_companion(
                problem,
                engine,
                rhs_state,
                state_funcs,
                offsets,
                orders,
                x,
                init_vals,
                options,
                at,
                reason="no explicit symbolic solution",
            )
        return unsupported("no explicit symbolic solution for coupled higher-order ODE system")

    # Independently verify all original higher-order equations and derivative/value conditions.
    func_map = {u.func: res for u, res in zip(unknowns, results)}

    def substitute(expr):
        replaced = expr.replace(
            lambda node: node.func in func_map,
            lambda node: func_map[node.func].subs({x: node.args[0]}, simultaneous=True),
        )
        evaluated = replaced.doit()
        if problem.guards:
            evaluated = sp.refine(evaluated, sp.And(*problem.guards))
        return sp.simplify(evaluated)

    if any(substitute(e) != 0 for e in [*eqs, *conditions]):
        return unsupported("candidate failed higher-order ODE system residual or condition checks")

    interval = sp.Interval(domain.lo, domain.hi)
    for res in results:
        try:
            if (
                interval.is_subset(sp.calculus.util.continuous_domain(res, x, sp.S.Reals))
                is not True
            ):
                return unsupported("candidate does not cover the domain")
        except NotImplementedError:
            return unsupported("could not establish the solution domain")

    def make_component(res):
        def comp(arg):
            guards = problem.check_domain((arg,), at)
            expr = res.subs({x: arg.term}, simultaneous=True)
            return scalar(expr, arg, guards=(*guards, *problem.guards), at=at)

        return Native(comp)

    def eval_all(arg):
        guards = problem.check_domain((arg,), at)
        return tuple(
            scalar(
                res.subs({x: arg.term}, simultaneous=True),
                arg,
                guards=(*guards, *problem.guards),
                at=at,
            )
            for res in results
        )

    named = {label: make_component(res) for label, res in zip(problem.names, results)}
    return {
        "termination": "completed",
        "status": "solved",
        "solution": Native(eval_all),
        "solutions": named,
        "expression": tuple(scalar(res, guards=problem.guards) for res in results),
        "residual": tuple(scalar(0) for _ in range(m)),
        "trace": {
            "method": route,
            "backend": "sympy",
            "sympy": sp.__version__,
            "domain": domain,
            "kind": "symbolic" if params else "exact",
            "systemSize": m,
            "orders": tuple(orders),
            "stateDimension": total_order,
            "conditionsChecked": len(conditions),
        },
    }
