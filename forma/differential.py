"""Single-function and coupled-system differential equations with residual and data checks."""

import math
from dataclasses import dataclass, replace

import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef

from .calculus import residual, variable
from .runtime import Native
from .syntax import FormaError
from .values import scalar, term


def problem(engine, name, pos, at, env):
    eq = engine.eval(pos[0], env)
    fn = engine.eval(pos[1], env)
    bindings = pos[2].args if pos[2].tag == "array" else (pos[2],)
    domains = tuple(engine.domain(b, env) for b in bindings)
    data = engine.eval(pos[3], env)
    if not isinstance(data, tuple):
        raise FormaError(at, "E_TYPE", "Expected an unknown function and a vector of conditions.")
    for v, _ in domains:
        variable(v, at)
    dom_vars = tuple(v for v, _ in domains)
    if isinstance(fn, Native):
        applied = fn.fn(*dom_vars).term
        return Problem(name, eq, applied, domains, data, names=(fn.label,))
    if isinstance(fn, tuple) and fn and all(isinstance(f, Native) for f in fn):
        applied = tuple(f.fn(*dom_vars).term for f in fn)
        if len({a.func for a in applied}) != len(applied):
            raise FormaError(at, "E_ARG", "Unknown functions must be distinct.")
        return Problem(name, eq, applied, domains, data, names=tuple(f.label for f in fn))
    raise FormaError(at, "E_TYPE", "Expected an unknown function and a vector of conditions.")


def unsupported(reason):
    return {
        "termination": "unsupported",
        "status": "unknown",
        "diagnostics": reason,
        "trace": {"kind": "unresolved", "reason": reason},
    }


def _extract_ode_conditions(conditions, applied, x, domain, order):
    """Parse initial/boundary conditions y(t0) = v or y^(k)(t0) = v within [lo, hi]."""
    func = applied.func
    ics = {}
    parsed = []
    for c in conditions:
        atoms = []
        for sub in c.atoms(sp.Subs):
            if (
                len(sub.variables) == 1
                and isinstance(sub.expr, sp.Derivative)
                and sub.expr.expr.func == func
                and sub.expr.expr.args == sub.variables
                and all(v == sub.variables[0] for v in sub.expr.variables)
            ):
                k = sub.expr.derivative_count
                if 1 <= k < order:
                    canonical = applied.diff(x, k).subs(x, sub.point[0])
                    atoms.append((k, sub.point[0], sub, canonical))
        # Direct evaluations y(t0) outside Subs(Derivative(...))
        stripped = c.xreplace({a[2]: sp.S.Zero for a in atoms})
        for call in stripped.atoms(func):
            if len(call.args) == 1 and not call.args[0].has(x, func):
                atoms.append((0, call.args[0], call, call))
        if len(atoms) != 1:
            return None, "supply explicit initial or boundary values for each condition"
        k, point, atom, canonical = atoms[0]
        if point.has(x, func):
            return None, "condition point must not depend on the independent variable"
        in_lo = (point >= domain.lo) is sp.true
        in_hi = (point <= domain.hi) is sp.true
        if not (in_lo and in_hi):
            return None, "condition point is outside the interval"
        coeff = c.coeff(atom)
        if coeff == 0 or coeff.has(x, func):
            return None, "condition must be linear in the unknown value"
        val = sp.simplify(-(c - coeff * atom) / coeff)
        if val.has(func, x) or sp.simplify(c - coeff * (atom - val)) != 0:
            return None, "initial or boundary value is not fixed"
        if canonical in ics:
            return None, "duplicate differential equation condition"
        ics[canonical] = val
        parsed.append((k, point, val))
    return (ics, parsed), None


def _extract_pde_conditions(conditions, applied, x, t, space, time):
    """Parse Dirichlet boundaries u(x0, t) = g0, u(x1, t) = g1 and initial u(x, t0) = profile."""
    func = applied.func
    start = func(x, time.lo)
    b0 = func(space.lo, t)
    b1 = func(space.hi, t)
    targets = {start: None, b0: None, b1: None}
    for c in conditions:
        matched = [tgt for tgt in targets if c.has(tgt)]
        if len(matched) != 1:
            return None, "need an initial profile and both boundary conditions"
        tgt = matched[0]
        if targets[tgt] is not None:
            return None, "duplicate boundary or initial condition"
        coeff = c.coeff(tgt)
        if coeff == 0 or coeff.has(func):
            return None, "boundary and initial conditions must be explicit"
        val = sp.simplify(-(c - coeff * tgt) / coeff)
        if val.has(func) or sp.simplify(c - coeff * (tgt - val)) != 0:
            return None, "boundary and initial values must be explicit"
        targets[tgt] = val
    if any(v is None for v in targets.values()):
        return None, "need an initial profile and both boundary conditions"
    profile, g0, g1 = targets[start], targets[b0], targets[b1]
    if profile.has(t) or g0.has(x) or g1.has(x):
        return None, "invalid variable dependence in boundary or initial conditions"
    return (profile, g0, g1), None


def _eigenmodes(expr, x, x0, x1):
    """Decompose expr into a finite sum of homogeneous spatial eigenmodes on [x0, x1]."""
    simplified = sp.simplify(expr)
    if simplified == 0:
        return []
    # Try whole expression as a single eigenmode first.
    rate = sp.simplify(simplified.diff(x, 2) / simplified)
    if (
        not rate.has(x)
        and sp.simplify(simplified.diff(x, 2) - rate * simplified) == 0
        and sp.simplify(simplified.subs(x, x0)) == 0
        and sp.simplify(simplified.subs(x, x1)) == 0
    ):
        return [(simplified, rate)]
    # Otherwise try expanding into additive eigenmode terms.
    terms = sp.Add.make_args(sp.expand(expr))
    if len(terms) <= 1:
        return None
    modes = []
    for piece in terms:
        if piece == 0:
            continue
        r = sp.simplify(piece.diff(x, 2) / piece)
        if (
            r.has(x)
            or sp.simplify(piece.diff(x, 2) - r * piece) != 0
            or sp.simplify(piece.subs(x, x0)) != 0
            or sp.simplify(piece.subs(x, x1)) != 0
        ):
            return None
        modes.append((piece, r))
    return modes


def _thomas_solve(lower, diag, upper, rhs):
    """Solve a strictly diagonally dominant tridiagonal system in O(n)."""
    n = len(rhs)
    if n == 0:
        return []
    c_star = [0.0] * n
    d_star = [0.0] * n
    denom = diag[0]
    if denom == 0.0:
        return None
    c_star[0] = upper[0] / denom if n > 1 else 0.0
    d_star[0] = rhs[0] / denom
    for i in range(1, n):
        denom = diag[i] - lower[i] * c_star[i - 1]
        if denom == 0.0:
            return None
        c_star[i] = upper[i] / denom if i < n - 1 else 0.0
        d_star[i] = (rhs[i] - lower[i] * d_star[i - 1]) / denom
    out = [0.0] * n
    out[n - 1] = d_star[n - 1]
    for i in range(n - 2, -1, -1):
        out[i] = d_star[i] - c_star[i] * out[i + 1]
    return out


@dataclass(frozen=True)
class Problem:
    kind: str
    equation: object
    applied: object
    domains: tuple
    data: tuple
    guards: tuple = ()
    names: tuple = ()

    def with_guard(self, p):
        return replace(self, guards=(*self.guards, p))

    def solve(self, engine, options, at):
        method = options.get("method", "auto")
        backend = options.get("backend", "auto")
        if options.keys() - {"method", "step", "backend"}:
            return unsupported("incompatible differential equation options")
        if (
            method not in ("auto", "rk4", "crank_nicolson")
            or ("step" in options and method not in ("rk4", "crank_nicolson"))
            or (self.kind == "ode" and method == "crank_nicolson")
            or (self.kind == "pde" and method == "rk4")
        ):
            return unsupported("unsupported differential equation method")
        if backend not in ("auto", "sympy" if method == "auto" else "forma"):
            return unsupported("incompatible differential equation method and backend")
        if method != "auto" and engine.mode == "exact":
            raise FormaError(at, "E_MODE", "A numerical stepper conflicts with exact evaluation.")
        if isinstance(self.applied, tuple):
            return self._solve_system(engine, options, at, method)
        if (
            isinstance(self.equation, tuple)
            or self.equation.guards
            or any(c.guards for c in self.data)
        ):
            return unsupported("requires one equation and total expressions")
        variables = tuple(v.term for v, _ in self.domains)
        if len(set(variables)) != len(variables):
            raise FormaError(at, "E_ARG", "Independent variables must be distinct.")
        eq = residual(self.equation, at)
        conditions = [residual(c, at) for c in self.data]
        if eq.atoms(AppliedUndef) - {self.applied} or any(
            f.func != self.applied.func for c in conditions for f in c.atoms(AppliedUndef)
        ):
            return unsupported("requires one local unknown function")
        endpoints = [v for _, d in self.domains for v in (d.lo, d.hi)]
        params = set().union(*(e.free_symbols for e in [eq, *conditions, *endpoints])) - set(
            variables
        )
        if params and (method != "auto" or engine.mode == "numeric"):
            return unsupported("numerical solution needs concrete parameters")
        order = None
        if self.kind == "ode" and len(variables) == 1:
            (x,) = variables
            derivs = [
                d
                for d in eq.atoms(sp.Derivative)
                if d.expr == self.applied and all(v == x for v in d.variables)
            ]
            if not derivs or any(
                d.expr == self.applied and not all(v == x for v in d.variables)
                for d in eq.atoms(sp.Derivative)
            ):
                return unsupported("expected an ordinary differential equation in the unknown")
            order = max(d.derivative_count for d in derivs)
            if len(conditions) != order:
                if order == 1:
                    return unsupported("supply one initial condition for a first order equation")
                return unsupported(
                    f"supply {order} initial or boundary conditions for an order-{order} equation"
                )
            extracted, error = _extract_ode_conditions(
                conditions, self.applied, x, self.domains[0][1], order
            )
            if error is not None:
                return unsupported(error)
            ics, parsed = extracted
            top = self.applied.diff(x, order)
            coeff = eq.coeff(top)
            explicit = coeff.is_zero is False and not coeff.has(top)
            rhs = sp.simplify(-(eq - coeff * top) / coeff) if explicit else None
            if rhs is not None and rhs.has(top):
                explicit = False
            if order == 1 and (not explicit or rhs.has(sp.Derivative)):
                return unsupported("expected an explicit first order equation")
            if method == "rk4":
                if not explicit:
                    return unsupported("RK4 requires an explicit highest derivative")
                start = self.domains[0][1].lo
                by_order = {k: val for k, pt, val in parsed if sp.simplify(pt - start) == 0}
                if len(by_order) != order or set(by_order) != set(range(order)):
                    return unsupported(
                        "RK4 requires initial conditions for orders 0 through order-1 at the start"
                    )
                init_vals = [by_order[k] for k in range(order)]
                return self.rk4(engine, rhs, x, init_vals, options, at)
            try:
                solution = sp.dsolve(eq, self.applied, ics=ics)
            except (NotImplementedError, ValueError):
                return unsupported("no explicit symbolic solution")
            candidates = solution if isinstance(solution, list) else [solution]
            valid = []
            for item in candidates:
                if isinstance(item, sp.Equality) and item.lhs == self.applied:
                    valid.append(item.rhs)
            if not valid:
                return unsupported("no explicit symbolic solution")
            if len(valid) > 1:
                # Filter branches against all residual & condition checks; require unique branch.
                verified = [
                    cand
                    for cand in valid
                    if self._check_symbolic(cand, variables, eq, conditions, params)
                ]
                if len(verified) != 1:
                    return unsupported("no unique explicit symbolic solution")
                result = verified[0]
            else:
                result = valid[0]
            route = "dsolve"
        elif self.kind == "pde" and len(variables) == 2:
            x, t = variables
            ux, ut = self.applied.diff(x, 2), self.applied.diff(t)
            if eq.coeff(ut).is_zero is not False:
                return unsupported("expected a first time derivative")
            diffusivity = sp.simplify(-eq.coeff(ux) / eq.coeff(ut))
            if (
                diffusivity.has(AppliedUndef, sp.Derivative)
                or sp.simplify(eq - eq.coeff(ut) * (ut - diffusivity * ux)) != 0
            ):
                return unsupported("expected a 1D heat equation")
            space, time = [d for _, d in self.domains]
            if space.lo == space.hi:
                return unsupported("heat equation requires a positive spatial interval")
            extracted, error = _extract_pde_conditions(conditions, self.applied, x, t, space, time)
            if error is not None:
                return unsupported(error)
            profile, g0, g1 = extracted
            # Check exact/symbolic corner compatibility when possible.
            c0 = sp.simplify(profile.subs(x, space.lo) - g0.subs(t, time.lo))
            c1 = sp.simplify(profile.subs(x, space.hi) - g1.subs(t, time.lo))
            if c0.is_zero is False or c1.is_zero is False:
                return unsupported("initial and boundary conditions are incompatible at a corner")
            if method == "crank_nicolson":
                return self.crank_nicolson(
                    engine, diffusivity, x, t, g0, g1, profile, options, at, reason="requested"
                )
            # Symbolic separation of variables + steady-state shift + finite eigenmode superposition.
            result = None
            if not diffusivity.has(x) and not g0.has(t) and not g1.has(t) and c0 == 0 and c1 == 0:
                length = space.hi - space.lo
                steady = sp.simplify(g0 + (g1 - g0) * (x - space.lo) / length)
                modes = _eigenmodes(profile - steady, x, space.lo, space.hi)
                if modes is not None:
                    integral = sp.integrate(diffusivity, (t, time.lo, t))
                    if not integral.has(sp.Integral):
                        transient = sum(
                            (piece * sp.exp(sp.simplify(rate * integral)) for piece, rate in modes),
                            sp.S.Zero,
                        )
                        result = sp.simplify(steady + transient)
                        route = "separation of variables"
            if result is None:
                if engine.mode != "exact" and not params and backend == "auto":
                    return self.crank_nicolson(
                        engine,
                        diffusivity,
                        x,
                        t,
                        g0,
                        g1,
                        profile,
                        options,
                        at,
                        reason="no exact separation-of-variables solution",
                    )
                return unsupported("no closed separation-of-variables solution")
        else:
            return unsupported("unsupported differential equation class")
        if not self._check_symbolic(result, variables, eq, conditions, params):
            return unsupported("candidate failed the residual or boundary checks")
        for v, d in self.domains:
            try:
                interval = sp.Interval(d.lo, d.hi)
                if (
                    interval.is_subset(
                        sp.calculus.util.continuous_domain(result, v.term, sp.S.Reals)
                    )
                    is not True
                ):
                    return unsupported("candidate does not cover the domain")
            except NotImplementedError:
                return unsupported("could not establish the solution domain")

        def evaluate(*args):
            guards = self.check_domain(args, at)
            expr = result.subs(dict(zip(variables, [a.term for a in args])), simultaneous=True)
            return scalar(expr, *args, guards=(*guards, *self.guards), at=at)

        trace = {
            "method": route,
            "backend": "sympy",
            "sympy": sp.__version__,
            "kind": "symbolic" if params else "exact",
            "conditionsChecked": len(conditions),
        }
        if order is not None and order > 1:
            trace["order"] = order
        return {
            "termination": "completed",
            "status": "solved",
            "solution": Native(evaluate),
            "expression": scalar(result, guards=self.guards),
            "residual": scalar(0),
            "trace": trace,
        }

    def _check_symbolic(self, candidate, variables, eq, conditions, params):
        if candidate.has(sp.Integral) or candidate.free_symbols - set(variables) - params:
            return False

        def substitute(expr):
            replaced = expr.replace(
                lambda node: node.func == self.applied.func,
                lambda node: candidate.subs(dict(zip(variables, node.args)), simultaneous=True),
            )
            return sp.simplify(replaced.doit())

        return all(substitute(e) == 0 for e in [eq, *conditions])

    def check_domain(self, args, at):
        if len(args) != len(self.domains):
            raise FormaError(at, "E_ARG", "Supply one argument per independent variable.")
        guards = []
        for value, (_, domain) in zip(args, self.domains):
            t = term(value, at)
            ok = sp.And(t >= domain.lo, t <= domain.hi)
            if ok is sp.false:
                raise FormaError(at, "E_DOMAIN", "Outside the solution domain.")
            guards.append(ok)
        return guards

    def rk4(self, engine, rhs, x, init_vals, options, at):
        domain = self.domains[0][1]
        order = len(init_vals)
        step = term(options.get("step", scalar((domain.hi - domain.lo) / 100)), at)
        if step.free_symbols or step.is_positive is not True:
            raise FormaError(at, "E_ARG", "RK4 step must be positive.")
        state_syms = [sp.Dummy(f"y{k}", real=True) for k in range(order)]
        # Replace highest-order derivatives first so lower orders do not clash.
        subs_expr = rhs
        for k in range(order - 1, 0, -1):
            subs_expr = subs_expr.xreplace({self.applied.diff(x, k): state_syms[k]})
        subs_expr = subs_expr.xreplace({self.applied: state_syms[0]})
        if subs_expr.has(AppliedUndef, sp.Derivative, sp.Subs):
            return unsupported("RK4 needs an explicit first-order system")
        f_top = sp.lambdify((x, *state_syms), subs_expr, "mpmath", dummify=True)
        digits = engine.digits

        def deriv(z, y):
            return [*y[1:], f_top(z, *y)]

        with mp.workdps(digits + 8):

            def mpnum(val):
                return mp.mpf(str(val.evalf(digits + 8)))

            t = domain.lo
            state = [mpnum(v) for v in init_vals]
            nodes = {t: sp.Float(str(state[0]), digits)}
            while t < domain.hi:
                engine.tick(at)
                end = min(t + step, domain.hi)
                if end == t:
                    return unsupported("RK4 step is too small to advance time")
                h, z = mpnum(end - t), mpnum(t)
                k1 = deriv(z, state)
                k2 = deriv(z + h / 2, [y + h * a / 2 for y, a in zip(state, k1)])
                k3 = deriv(z + h / 2, [y + h * a / 2 for y, a in zip(state, k2)])
                k4 = deriv(z + h, [y + h * a for y, a in zip(state, k3)])
                state = [
                    y + h * (a + 2 * b + 2 * c + d) / 6
                    for y, a, b, c, d in zip(state, k1, k2, k3, k4)
                ]
                if not all(mp.isfinite(s) for s in state):
                    return unsupported("nonfinite RK4 iterate")
                t = end
                nodes[t] = sp.Float(str(state[0]), digits)
        trace = {
            "kind": "approximate",
            "method": "rk4",
            "backend": "forma",
            "mpmath": mp.__version__,
            "precision": digits,
            "step": scalar(step),
            "nodes": len(nodes),
            "interpolant": "linear",
            "domain": domain,
            "error": None,
        }
        if order > 1:
            trace["order"] = order

        def at_time(arg):
            self.check_domain((arg,), at)
            q = term(arg, at)
            if q.free_symbols:
                raise FormaError(at, "E_ARG", "Supply a numerical time.")
            if q in nodes:
                return scalar(nodes[q], arg, guards=self.guards, trace={**trace, "sample": "node"})
            a, b = max(z for z in nodes if z <= q), min(z for z in nodes if z >= q)
            v = nodes[a] if a == b else nodes[a] + (q - a) * (nodes[b] - nodes[a]) / (b - a)
            return scalar(v, arg, guards=self.guards, trace={**trace, "sample": "interpolated"})

        return {
            "solution": Native(at_time),
            "trace": trace,
            "termination": "completed",
            "status": "solved",
        }

    def crank_nicolson(self, engine, diffusivity, x, t, g0, g1, profile, options, at, reason):
        space, time = [d for _, d in self.domains]
        if space.lo == space.hi or time.lo == time.hi:
            return unsupported("PDE numerical mesh requires nondegenerate space and time intervals")
        dt_opt = term(options.get("step", scalar((time.hi - time.lo) / 100)), at)
        if dt_opt.free_symbols or dt_opt.is_positive is not True:
            raise FormaError(at, "E_ARG", "PDE time step must be positive.")
        nx = 64
        x_lo, x_hi = float(space.lo.evalf()), float(space.hi.evalf())
        t_lo = float(time.lo.evalf())
        dx = (x_hi - x_lo) / nx
        if not math.isfinite(dx) or dx <= 0 or not math.isfinite(t_lo):
            return unsupported("mesh endpoints exceed binary64 resolution")
        x_exact = [space.lo + (space.hi - space.lo) * sp.Rational(i, nx) for i in range(nx + 1)]
        x_grid = [x_lo + i * dx for i in range(nx + 1)]

        f_init = sp.lambdify(x, profile, "math", dummify=True)
        f_g0 = sp.lambdify(t, g0, "math", dummify=True)
        f_g1 = sp.lambdify(t, g1, "math", dummify=True)
        f_diff = sp.lambdify((x, t), diffusivity, "math", dummify=True)

        try:
            u = [float(f_init(xi)) for xi in x_grid]
            b0_start = float(f_g0(t_lo))
            b1_start = float(f_g1(t_lo))
        except (ValueError, TypeError, ArithmeticError):
            return unsupported("nonfinite initial or boundary data")
        if not (
            all(math.isfinite(v) for v in u) and math.isfinite(b0_start) and math.isfinite(b1_start)
        ):
            return unsupported("nonfinite initial or boundary data")
        if abs(u[0] - b0_start) > 1e-9 or abs(u[-1] - b1_start) > 1e-9:
            return unsupported("initial and boundary conditions are incompatible at a corner")
        u[0], u[-1] = b0_start, b1_start

        t_exact = [time.lo]
        t_grid = [t_lo]
        rows = [list(u)]
        cur_t = time.lo
        m = nx - 1
        while cur_t < time.hi:
            engine.tick(at)
            next_t = min(cur_t + dt_opt, time.hi)
            t0_f = float(cur_t.evalf())
            t1_f = float(next_t.evalf())
            ht = t1_f - t0_f
            if not math.isfinite(ht) or ht <= 0:
                return unsupported("time step exceeds binary64 resolution")
            t_mid = 0.5 * (t0_f + t1_f)
            try:
                b0_next = float(f_g0(t1_f))
                b1_next = float(f_g1(t1_f))
                rs = []
                for i in range(1, nx):
                    d_val = float(f_diff(x_grid[i], t_mid))
                    if not math.isfinite(d_val) or d_val < 0.0:
                        return unsupported(
                            "diffusivity must be finite and nonnegative on the domain"
                        )
                    rs.append(0.5 * d_val * ht / (dx * dx))
            except (ValueError, TypeError, ArithmeticError):
                return unsupported("nonfinite PDE coefficient or boundary")
            if not (math.isfinite(b0_next) and math.isfinite(b1_next)):
                return unsupported("nonfinite boundary value")
            lower = [-rs[i] if i > 0 else 0.0 for i in range(m)]
            diag = [1.0 + 2.0 * rs[i] for i in range(m)]
            upper = [-rs[i] if i < m - 1 else 0.0 for i in range(m)]
            rhs = [
                rs[i] * u[i] + (1.0 - 2.0 * rs[i]) * u[i + 1] + rs[i] * u[i + 2] for i in range(m)
            ]
            rhs[0] += rs[0] * b0_next
            rhs[m - 1] += rs[m - 1] * b1_next
            interior = _thomas_solve(lower, diag, upper, rhs)
            if interior is None or not all(math.isfinite(v) for v in interior):
                return unsupported("nonfinite Crank-Nicolson iterate")
            u = [b0_next, *interior, b1_next]
            cur_t = next_t
            t_exact.append(cur_t)
            t_grid.append(t1_f)
            rows.append(u)

        # The mesh uses Python floats even when the caller requests more digits.
        digits = min(engine.digits, 16)
        trace = {
            "kind": "approximate",
            "method": "crank_nicolson",
            "backend": "forma",
            "reason": reason,
            "precision": digits,
            "requestedPrecision": engine.digits,
            "arithmetic": "binary64",
            "domain": (space, time),
            "nx": nx,
            "nt": len(t_grid) - 1,
            "dx": scalar((space.hi - space.lo) / nx),
            "dt": scalar(dt_opt),
            "nodes": (nx + 1) * len(t_grid),
            "interpolant": "bilinear",
            "error": None,
        }

        def at_point(arg_x, arg_t):
            self.check_domain((arg_x, arg_t), at)
            qx, qt = term(arg_x, at), term(arg_t, at)
            if qx.free_symbols or qt.free_symbols:
                raise FormaError(at, "E_ARG", "Supply numerical coordinates.")
            xf, tf = float(qx.evalf()), float(qt.evalf())
            xi = next((i for i, v in enumerate(x_exact) if v == qx), None)
            ti = next((j for j, v in enumerate(t_exact) if v == qt), None)
            if xi is not None and ti is not None:
                return scalar(
                    sp.Float(rows[ti][xi], digits),
                    arg_x,
                    arg_t,
                    guards=self.guards,
                    trace={**trace, "sample": "node"},
                )
            # Bilinear interpolation over enclosing grid cell.
            i0 = max(0, min(nx - 1, int((xf - x_lo) / dx)))
            while i0 + 1 < nx and x_grid[i0 + 1] < xf:
                i0 += 1
            while i0 > 0 and x_grid[i0] > xf:
                i0 -= 1
            j0 = 0
            while j0 + 1 < len(t_grid) - 1 and t_grid[j0 + 1] <= tf:
                j0 += 1
            tx = (
                0.0
                if x_grid[i0 + 1] == x_grid[i0]
                else (xf - x_grid[i0]) / (x_grid[i0 + 1] - x_grid[i0])
            )
            tt = (
                0.0
                if t_grid[j0 + 1] == t_grid[j0]
                else (tf - t_grid[j0]) / (t_grid[j0 + 1] - t_grid[j0])
            )
            v00, v10 = rows[j0][i0], rows[j0][i0 + 1]
            v01, v11 = rows[j0 + 1][i0], rows[j0 + 1][i0 + 1]
            val = (
                (1.0 - tx) * (1.0 - tt) * v00
                + tx * (1.0 - tt) * v10
                + (1.0 - tx) * tt * v01
                + tx * tt * v11
            )
            return scalar(
                sp.Float(val, digits),
                arg_x,
                arg_t,
                guards=self.guards,
                trace={**trace, "sample": "interpolated"},
            )

        return {
            "solution": Native(at_point),
            "trace": trace,
            "termination": "completed",
            "status": "solved",
        }

    def _solve_system(self, engine, options, at, method):
        if self.kind != "ode" or len(self.domains) != 1:
            return unsupported("coupled systems are supported for 1D ODEs only")
        unknowns = self.applied
        m = len(unknowns)
        if not isinstance(self.equation, tuple) or len(self.equation) != m:
            return unsupported("supply one equation per unknown function in an ODE system")
        if any(e.guards for e in self.equation) or any(c.guards for c in self.data):
            return unsupported("ODE system requires total equations and conditions")
        (x,) = (self.domains[0][0].term,)
        domain = self.domains[0][1]
        eqs = [residual(e, at) for e in self.equation]
        conditions = [residual(c, at) for c in self.data]
        funcs = {u.func for u in unknowns}
        if any(eq.atoms(AppliedUndef) - set(unknowns) for eq in eqs) or any(
            f.func not in funcs for c in conditions for f in c.atoms(AppliedUndef)
        ):
            return unsupported("ODE system contains unrecognized unknown functions")
        endpoints = (domain.lo, domain.hi)
        params = set().union(*(e.free_symbols for e in [*eqs, *conditions, *endpoints])) - {x}
        if params and (method != "auto" or engine.mode == "numeric"):
            return unsupported("numerical solution needs concrete parameters")

        # Require explicit first-order system M * y' = r with invertible M.
        ders = [u.diff(x) for u in unknowns]
        der_set = set(ders)
        for eq in eqs:
            for d in eq.atoms(sp.Derivative):
                if d not in der_set:
                    return unsupported("ODE systems support explicit first-order equations only")
        M = sp.Matrix([[eq.diff(d) for d in ders] for eq in eqs])
        if any(entry.has(sp.Derivative) for entry in M):
            return unsupported("ODE system must be linear in the first derivatives")
        if sp.simplify(M.det()) == 0:
            return unsupported("ODE system derivatives are not explicitly solvable")
        zeros = dict.fromkeys(ders, sp.S.Zero)
        neg_rest = sp.Matrix([-eq.xreplace(zeros) for eq in eqs])
        try:
            rhs = [sp.simplify(val) for val in M.LUsolve(neg_rest)]
        except ValueError:
            return unsupported("ODE system derivatives are not explicitly solvable")
        if any(r.has(sp.Derivative) for r in rhs):
            return unsupported("ODE system derivatives are not explicitly solvable")

        # Parse one explicit initial/boundary condition per unknown inside [lo, hi].
        if len(conditions) != m:
            return unsupported(f"supply {m} conditions for an ODE system of size {m}")
        ics = {}
        ic_by_func = {}
        for c in conditions:
            if c.has(sp.Derivative, sp.Subs):
                return unsupported("ODE system conditions must specify unknown values directly")
            calls = [
                call
                for call in c.atoms(AppliedUndef)
                if call.func in funcs and len(call.args) == 1 and not call.args[0].has(x)
            ]
            if len(calls) != 1:
                return unsupported("each condition must constrain one unknown at a point")
            atom = calls[0]
            point = atom.args[0]
            if (point >= domain.lo) is not sp.true or (point <= domain.hi) is not sp.true:
                return unsupported("condition point is outside the interval")
            coeff = c.coeff(atom)
            if coeff == 0 or coeff.has(x) or any(coeff.has(fn) for fn in funcs):
                return unsupported("condition must be linear in the unknown value")
            val = sp.simplify(-(c - coeff * atom) / coeff)
            if val.has(x) or any(val.has(fn) for fn in funcs) or sp.simplify(c - coeff * (atom - val)) != 0:
                return unsupported("initial condition value is not fixed")
            if atom.func in ic_by_func:
                return unsupported("supply one condition per unknown function")
            ics[atom] = val
            ic_by_func[atom.func] = (point, val)

        if method == "rk4":
            if any(sp.simplify(ic_by_func[u.func][0] - domain.lo) != 0 for u in unknowns):
                return unsupported("RK4 requires all initial conditions at the start of the interval")
            init_vals = [ic_by_func[u.func][1] for u in unknowns]
            return self._rk4_system(engine, rhs, x, unknowns, init_vals, options, at)

        try:
            sols = sp.dsolve([sp.Eq(d, r) for d, r in zip(ders, rhs)], list(unknowns), ics=ics)
        except (NotImplementedError, ValueError, TypeError):
            return unsupported("no explicit symbolic solution for ODE system")
        if not isinstance(sols, list) or len(sols) != m:
            return unsupported("no explicit symbolic solution for ODE system")
        by_lhs = {}
        for item in sols:
            if isinstance(item, sp.Equality) and item.lhs in unknowns:
                by_lhs[item.lhs] = item.rhs
        if len(by_lhs) != m:
            return unsupported("no explicit symbolic solution for ODE system")
        results = [by_lhs[u] for u in unknowns]
        if any(
            res.has(sp.Integral) or (res.free_symbols - {x} - params) for res in results
        ):
            return unsupported("no closed solution for ODE system")

        # Independent substitution check against every original equation and condition.
        func_map = {u.func: res for u, res in zip(unknowns, results)}

        def substitute(expr):
            replaced = expr.replace(
                lambda node: node.func in func_map,
                lambda node: func_map[node.func].subs({x: node.args[0]}, simultaneous=True),
            )
            return sp.simplify(replaced.doit())

        if any(substitute(e) != 0 for e in [*eqs, *conditions]):
            return unsupported("candidate failed ODE system residual or condition checks")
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
                guards = self.check_domain((arg,), at)
                expr = res.subs({x: arg.term}, simultaneous=True)
                return scalar(expr, arg, guards=(*guards, *self.guards), at=at)

            return Native(comp)

        def eval_all(arg):
            guards = self.check_domain((arg,), at)
            return tuple(
                scalar(res.subs({x: arg.term}, simultaneous=True), arg, guards=(*guards, *self.guards), at=at)
                for res in results
            )

        named = {label: make_component(res) for label, res in zip(self.names, results)}
        return {
            "termination": "completed",
            "status": "solved",
            "solution": Native(eval_all),
            "solutions": named,
            "expression": tuple(scalar(res, guards=self.guards) for res in results),
            "residual": tuple(scalar(0) for _ in range(m)),
            "trace": {
                "method": "dsolve_system",
                "kind": "symbolic" if params else "exact",
                "systemSize": m,
                "conditionsChecked": len(conditions),
            },
        }

    def _rk4_system(self, engine, rhs, x, unknowns, init_vals, options, at):
        domain = self.domains[0][1]
        m = len(unknowns)
        step = term(options.get("step", scalar((domain.hi - domain.lo) / 100)), at)
        if step.is_positive is not True:
            raise FormaError(at, "E_ARG", "RK4 step must be positive.")
        state_syms = [sp.Dummy(f"s{k}", real=True) for k in range(m)]
        sub_map = dict(zip(unknowns, state_syms))
        compiled = [
            sp.lambdify((x, *state_syms), r.xreplace(sub_map), "mpmath", dummify=True)
            for r in rhs
        ]
        digits = engine.digits

        def deriv(z, state):
            return [fn(z, *state) for fn in compiled]

        with mp.workdps(digits + 8):

            def mpnum(val):
                return mp.mpf(str(val.evalf(digits + 8)))

            t = domain.lo
            state = [mpnum(v) for v in init_vals]
            nodes = {t: tuple(sp.Float(str(s), digits) for s in state)}
            while t < domain.hi:
                engine.tick(at)
                end = min(t + step, domain.hi)
                h, z = mpnum(end - t), mpnum(t)
                k1 = deriv(z, state)
                k2 = deriv(z + h / 2, [y + h * a / 2 for y, a in zip(state, k1)])
                k3 = deriv(z + h / 2, [y + h * a / 2 for y, a in zip(state, k2)])
                k4 = deriv(z + h, [y + h * a for y, a in zip(state, k3)])
                state = [
                    y + h * (a + 2 * b + 2 * c + d) / 6
                    for y, a, b, c, d in zip(state, k1, k2, k3, k4)
                ]
                if not all(mp.isfinite(s) for s in state):
                    return unsupported("nonfinite RK4 iterate")
                t = end
                nodes[t] = tuple(sp.Float(str(s), digits) for s in state)

        trace = {
            "kind": "approximate",
            "method": "rk4",
            "systemSize": m,
            "precision": digits,
            "step": scalar(step),
            "nodes": len(nodes),
            "interpolant": "linear",
            "error": None,
        }

        def sample_at(arg):
            self.check_domain((arg,), at)
            q = term(arg, at)
            if q.free_symbols:
                raise FormaError(at, "E_ARG", "Supply a numerical time.")
            if q in nodes:
                return tuple(
                    scalar(v, arg, guards=self.guards, trace={**trace, "sample": "node"})
                    for v in nodes[q]
                )
            a = max(z for z in nodes if z <= q)
            b = min(z for z in nodes if z >= q)
            if a == b:
                vals = nodes[a]
            else:
                vals = tuple(
                    va + (q - a) * (vb - va) / (b - a) for va, vb in zip(nodes[a], nodes[b])
                )
            return tuple(
                scalar(v, arg, guards=self.guards, trace={**trace, "sample": "interpolated"})
                for v in vals
            )

        def make_comp(idx):
            return Native(lambda arg: sample_at(arg)[idx])

        named = {label: make_comp(i) for i, label in enumerate(self.names)}
        return {
            "solution": Native(sample_at),
            "solutions": named,
            "trace": trace,
            "termination": "completed",
            "status": "solved",
        }
