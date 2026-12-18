"""Single-function differential equations with explicit residual and data checks."""

from dataclasses import dataclass, replace

import mpmath as mp
import sympy as sp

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
    if not isinstance(fn, Native) or not isinstance(data, tuple):
        raise FormaError(at, "E_TYPE", "Expected an unknown function and a vector of conditions.")
    for v, _ in domains:
        variable(v, at)
    applied = fn.fn(*(v for v, _ in domains)).term
    return Problem(name, eq, applied, domains, data)


def unsupported(reason):
    return {
        "termination": "unsupported",
        "status": "unknown",
        "diagnostics": reason,
        "trace": {"kind": "unresolved", "reason": reason},
    }


@dataclass(frozen=True)
class Problem:
    kind: str
    equation: object
    applied: object
    domains: tuple
    data: tuple
    guards: tuple = ()

    def with_guard(self, p):
        return replace(self, guards=(*self.guards, p))

    def solve(self, engine, options, at):
        method = options.get("method", "auto")
        if options.keys() - {"method", "step", "backend"} or options.get("backend", "auto") not in (
            "auto",
            "sympy",
        ):
            return unsupported("incompatible differential equation options")
        if method not in ("auto", "rk4") or "step" in options and method != "rk4":
            return unsupported("unsupported differential equation method")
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
        params = set().union(*(e.free_symbols for e in [eq, *conditions])) - set(variables)
        if params and (method == "rk4" or engine.mode == "numeric"):
            return unsupported("numerical solution needs concrete parameters")
        if self.kind == "ode" and len(variables) == 1:
            (x,) = variables
            der = self.applied.diff(x)
            coeff = eq.coeff(der)
            if coeff.is_zero is not False:
                return unsupported("expected an explicit first order equation")
            rhs = sp.simplify(-(eq - coeff * der) / coeff)
            if rhs.has(sp.Derivative) or len(conditions) != 1:
                return unsupported("supply one initial condition for a first order equation")
            start = self.domains[0][1].lo
            init = self.applied.func(start)
            c = conditions[0]
            if c.coeff(init) not in (1, -1):
                return unsupported("missing value at the start of the interval")
            value = sp.simplify(init - c / c.coeff(init))
            if value.has(self.applied.func) or value.has(x):
                return unsupported("initial value is not fixed")
            if method == "rk4":
                if engine.mode == "exact":
                    raise FormaError(at, "E_MODE", "RK4 is numerical.")
                return self.rk4(engine, rhs, x, value, options, at)
            solution = sp.dsolve(eq, self.applied, ics={init: value})
            if not isinstance(solution, sp.Equality) or solution.lhs != self.applied:
                return unsupported("no explicit symbolic solution")
            result = solution.rhs
            route = "dsolve"
        elif self.kind == "pde" and len(variables) == 2 and method == "auto":
            x, t = variables
            ux, ut = self.applied.diff(x, 2), self.applied.diff(t)
            if eq.coeff(ut).is_zero is not False:
                return unsupported("expected a first time derivative")
            diffusivity = -eq.coeff(ux) / eq.coeff(ut)
            if diffusivity.has(x) or sp.simplify(eq - eq.coeff(ut) * (ut - diffusivity * ux)) != 0:
                return unsupported("expected heat flow with time-dependent diffusivity")
            space, time = [d for _, d in self.domains]
            start = self.applied.func(x, time.lo)
            initial = next((c for c in conditions if c.coeff(start) in (1, -1)), None)
            boundaries = [self.applied.func(edge, t) for edge in (space.lo, space.hi)]
            if initial is None or not all(
                any(c == b or c == -b for c in conditions) for b in boundaries
            ):
                return unsupported("need an initial profile and both zero boundary values")
            profile = sp.simplify(start - initial / initial.coeff(start))
            if profile.has(t, self.applied.func) or profile == 0:
                return unsupported("expected a nonzero spatial eigenfunction")
            rate = sp.simplify(profile.diff(x, 2) / profile)
            if rate.has(x) or sp.simplify(profile.diff(x, 2) - rate * profile) != 0:
                return unsupported("profile is not a single spatial eigenmode")
            integral = sp.integrate(diffusivity, (t, time.lo, t))
            result = profile * sp.exp(sp.simplify(rate * integral))
            route = "separation of variables"
        else:
            return unsupported("unsupported differential equation class")
        if result.has(sp.Integral) or result.free_symbols - set(variables) - params:
            return unsupported("no closed solution")

        def substitute(expr):
            replaced = expr.replace(
                lambda node: node.func == self.applied.func,
                lambda node: result.subs(dict(zip(variables, node.args)), simultaneous=True),
            )
            return sp.simplify(replaced.doit())

        if any(substitute(e) != 0 for e in [eq, *conditions]):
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

        return {
            "termination": "completed",
            "status": "solved",
            "solution": Native(evaluate),
            "expression": scalar(result, guards=self.guards),
            "residual": scalar(0),
            "trace": {
                "method": route,
                "kind": "symbolic" if params else "exact",
                "conditionsChecked": len(conditions),
            },
        }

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

    def rk4(self, engine, rhs, x, value, options, at):
        domain = self.domains[0][1]
        step = term(options.get("step", scalar((domain.hi - domain.lo) / 100)), at)
        if step.is_positive is not True:
            raise FormaError(at, "E_ARG", "RK4 step must be positive.")
        y = sp.Dummy("y", real=True)
        f = sp.lambdify((x, y), rhs.xreplace({self.applied: y}), "mpmath", dummify=True)
        digits = engine.digits
        with mp.workdps(digits + 8):

            def mpnum(t):
                return mp.mpf(str(t.evalf(digits + 8)))

            t, v = domain.lo, mpnum(value)
            nodes = {t: sp.Float(str(v), digits)}
            while t < domain.hi:
                engine.tick(at)
                end = min(t + step, domain.hi)
                h, z = mpnum(end - t), mpnum(t)
                k1 = f(z, v)
                k2 = f(z + h / 2, v + h * k1 / 2)
                k3 = f(z + h / 2, v + h * k2 / 2)
                k4 = f(z + h, v + h * k3)
                v += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                if not mp.isfinite(v):
                    return unsupported("nonfinite RK4 iterate")
                t = end
                nodes[t] = sp.Float(str(v), digits)
        trace = {
            "kind": "approximate",
            "method": "rk4",
            "precision": digits,
            "step": scalar(step),
            "nodes": len(nodes),
            "interpolant": "linear",
            "error": None,
        }

        def at_time(arg):
            self.check_domain((arg,), at)
            q = term(arg, at)
            if q.free_symbols:
                raise FormaError(at, "E_ARG", "Supply a numerical time.")
            if q in nodes:
                return scalar(nodes[q], trace={**trace, "sample": "node"})
            a, b = max(z for z in nodes if z <= q), min(z for z in nodes if z >= q)
            v = nodes[a] if a == b else nodes[a] + (q - a) * (nodes[b] - nodes[a]) / (b - a)
            return scalar(v, trace={**trace, "sample": "interpolated"})

        return {
            "solution": Native(at_time),
            "trace": trace,
            "termination": "completed",
            "status": "solved",
        }
