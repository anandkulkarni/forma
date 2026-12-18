"""Finite optimization model construction, selection and evidence reports."""

from dataclasses import dataclass, field
from hashlib import sha256
from time import monotonic

import sympy as sp

from . import linear
from .operators import iterate
from .syntax import FormaError
from .values import Family, fmt, integer, scalar, show, term, truth


def expand(engine, indices, env, keys=()):
    if not indices:
        yield keys, env
        return
    head, *tail = indices
    for value in iterate(engine.eval(head.args[0], env), head.at, False):
        engine.tick(head.at)
        yield from expand(engine, tail, {**env, head.value: value}, (*keys, value))


def instantiate(engine, n, env):
    local = dict(env)
    problem = Model(n.value)
    for m in n.args[2].args:
        k, name = m.tag, m.value
        if k == "require":
            test = engine.eval(m.args[0], local)
            if any(t in test.term.free_symbols for t in problem.vars):
                raise FormaError(m.at, "E_INPUT", "A precondition may only use fixed data.")
            if not truth(test, m.at):
                raise FormaError(
                    m.at, "E_INPUT", f"Model precondition failed: {m.args[0].text.strip()}."
                )
            continue
        if k == "def":
            engine.eval(m, local)
            continue
        indices, expr = m.args
        entries = {}
        for keys, context in expand(engine, indices, local):
            if k == "decision":
                domain = expr.value if expr else "Real"
                label = name + (show(keys) if keys else "")
                var = sp.Dummy(label, real=True)
                problem.vars.append(var)
                problem.domains.append(domain)
                entries[keys] = scalar(var, domain=domain)
                if domain == "Binary":
                    problem.constraints.extend([var >= 0, var <= 1])
            else:
                value = engine.eval(expr, context)
                problem.constraints.extend(value.guards)
                if k == "constraint":
                    truth(value, m.at, True)
                    problem.constraints.extend(sp.And.make_args(value.term))
                else:
                    if value.term.is_real is False:
                        raise FormaError(m.at, "E_TYPE", "An objective must be real.")
                    problem.objectives[name] = (1 if k == "minimize" else -1, value.term)
                    if id(value) in engine.samples:
                        problem.losses[name] = [v.term for v in engine.samples[id(value)][1]]
        if k == "decision":
            local[name] = Family(entries) if indices else entries[()]
            problem.groups[name] = (bool(indices), entries)
    return problem


def coefficients(expr, xs):
    constant = expr.xreplace(dict.fromkeys(xs, sp.S.Zero))
    values = tuple(expr.diff(x) for x in xs)
    if not all(t.is_Rational for t in (*values, constant)):
        raise linear.Capacity()
    if sp.expand(expr - constant - sum(c * x for c, x in zip(values, xs))) != 0:
        raise linear.Capacity()
    return values, constant


def rows_for(constraints, xs):
    rows = []
    for condition in constraints:
        if condition is sp.true:
            continue
        if condition is sp.false:
            raise linear.Infeasible()
        if not isinstance(condition, (sp.Equality, sp.LessThan, sp.GreaterThan)):
            raise linear.Capacity()
        coeffs, k = coefficients(condition.lhs - condition.rhs, xs)
        row = (*coeffs, -k)
        if isinstance(condition, (sp.LessThan, sp.Equality)):
            rows.append(row)
        if isinstance(condition, (sp.GreaterThan, sp.Equality)):
            rows.append(linear.negate(row))
    return rows


def directions(objectives, policy, at):
    signed = {n: s * f for n, (s, f) in objectives.items()}
    if not policy:
        if len(signed) > 1:
            example = ", ".join(f'"{n}"' for n in signed)
            raise FormaError(at, "E_POLICY", f"Choose an objective policy such as lex({example}).")
        return list(signed.values()) or [sp.S.Zero]
    if not isinstance(policy, dict):
        raise FormaError(at, "E_POLICY", "Expected lex, weighted or pareto.")
    kind, order, weights = policy["policy"], policy["args"], policy["options"]
    if kind == "lex" and len(order) == len(signed) and set(order) == set(signed):
        return [signed[k] for k in order]
    if kind == "weighted" and weights.keys() == signed.keys():
        w = {k: term(v, at) for k, v in weights.items()}
        if all(t.is_nonnegative for t in w.values()) and any(t.is_positive for t in w.values()):
            return [sum(w[k] * f for k, f in signed.items())]
    if kind == "pareto":
        if integer(weights.get("limit", 20), at) < 1:
            raise FormaError(at, "E_POLICY", "The Pareto limit must be positive.")
        return None
    raise FormaError(
        at, "E_POLICY", "Use each objective once and nonnegative weights with a positive total."
    )


@dataclass
class Model:
    label: str
    vars: list = field(default_factory=list)
    domains: list = field(default_factory=list)
    groups: dict = field(default_factory=dict)
    objectives: dict = field(default_factory=dict)
    constraints: list = field(default_factory=list)
    losses: dict = field(default_factory=dict)

    def unpack(self, values):
        result = {}
        for name, (indexed, entries) in self.groups.items():
            pieces = {k: scalar(values[v.term]) for k, v in entries.items()}
            if not indexed:
                result[name] = pieces[()]
            elif list(pieces) == [(scalar(i + 1),) for i in range(len(entries))]:
                result[name] = tuple(pieces.values())
            else:
                result[name] = Family(pieces)
        return result

    def validate(self, point, trace):
        if len(point) != len(self.vars):
            return None
        sub = dict(zip(self.vars, point))
        for v, d in zip(point, self.domains):
            if v.is_finite is not True or v.is_real is not True:
                return None
            if d != "Real" and v.is_integer is not True or d == "Binary" and v not in (0, 1):
                return None
        for c in self.constraints:
            if c.xreplace(sub) is sp.true:
                continue
            if "validationAtol" not in trace or not isinstance(
                c, (sp.Equality, sp.LessThan, sp.GreaterThan)
            ):
                return None
            left, right = float(c.lhs.xreplace(sub)), float(c.rhs.xreplace(sub))
            residual = abs(left - right)
            if not residual <= trace["validationAtol"] + trace["validationRtol"] * max(
                abs(left), abs(right)
            ):
                return None
        return sub

    def solve(self, engine, options, at):
        request = Search(self, engine, options, at)
        return request.solve()


class Search:
    def __init__(self, model, engine, options, at):
        self.model, self.engine, self.options, self.at = model, engine, options, at
        self.method = options.get("method", "auto")
        self.limit = integer(
            options.get("steps", 2000 if self.method in ("adam", "gradient_descent") else 10000), at
        )
        self.seconds = float(term(options["seconds"], at)) if "seconds" in options else None
        if self.limit <= 0 or self.seconds is not None and self.seconds <= 0:
            raise FormaError(at, "E_ARG", "Solver limits must be positive.")
        self.started = monotonic()
        self.steps = 0
        problem = (
            tuple((x.name, d) for x, d in zip(model.vars, model.domains)),
            tuple(fmt(c) for c in model.constraints),
            tuple((k, s, fmt(f)) for k, (s, f) in model.objectives.items()),
        )
        self.trace = {
            "method": self.method,
            "backend": "forma",
            "sympy": sp.__version__,
            "digest": sha256(repr(problem).encode()).hexdigest(),
            "stepLimit": self.limit,
            "seconds": self.seconds,
            "mode": engine.mode,
            "options": options,
            "kind": "approximate" if self.method in ("adam", "gradient_descent") else "exact",
            "discrete": tuple(
                name
                for name, (_, entries) in model.groups.items()
                if entries and next(iter(entries.values())).domain != "Real"
            ),
        }
        self.discrete = [i for i, d in enumerate(model.domains) if d != "Real"]

    def stop(self):
        if (
            self.steps >= self.limit
            or self.seconds is not None
            and monotonic() - self.started >= self.seconds
        ):
            return True
        self.steps += 1
        return False

    def report(
        self,
        status="unknown",
        point=None,
        termination="completed",
        reason=None,
        certificate=None,
    ):
        m = self.model
        values, objectives, bound, gap = None, {}, None, None
        if point is not None:
            sub = m.validate(point, self.trace)
            if sub is None:
                return self.report(
                    termination="failed", reason="point failed validation in the original model"
                )
            values = m.unpack(sub)
            objectives = {k: scalar(f.xreplace(sub)) for k, (_, f) in m.objectives.items()}
            if status == "optimal" and len(objectives) == 1:
                bound = next(iter(objectives.values()))
                gap = scalar(0)
                sign = next(iter(m.objectives.values()))[0]
                self.trace["boundDirection"] = "lower" if sign == 1 else "upper"
        if certificate is not None and certificate.get("verified"):
            evidence = "checked_certificate"
            self.trace["certificate"] = certificate
        else:
            evidence = (
                "solver_report" if status in ("infeasible", "optimal", "unbounded") else "candidate"
            )
        guarantee = self.options.get("guarantee")
        unmet = (
            (
                guarantee == "global"
                and evidence not in ("solver_report", "checked_certificate", "checked_proof")
            )
            or (
                guarantee == "verified"
                and evidence not in ("checked_certificate", "checked_proof")
            )
            or (bool(guarantee) and guarantee not in ("global", "verified"))
        )
        if unmet:
            reason = f"unmet guarantee {guarantee}" + (f", {reason}" if reason else "")
        return {
            "status": status,
            "hasPoint": values is not None,
            "point": values,
            "objectives": objectives,
            "bound": bound,
            "gap": gap,
            "evidence": evidence,
            "termination": termination,
            "diagnostics": reason or (),
            "trace": {**self.trace, "steps": self.steps},
        }

    def unsupported(self, reason):
        return self.report(termination="unsupported", reason=reason)

    def solve(self):
        m, opts = self.model, self.options
        goals = directions(m.objectives, opts.get("policy"), self.at)
        backend = opts.get("backend", "auto")
        if (
            backend not in ("auto", "forma", "scipy")
            or self.method == "highs"
            and backend == "forma"
        ):
            return self.unsupported("unknown backend")
        if any(
            expr.free_symbols - set(m.vars)
            for expr in (*m.constraints, *(f for _, f in m.objectives.values()))
        ):
            return self.unsupported("unresolved model parameters")
        if backend == "scipy" or self.method == "highs":
            from .highs import solve

            return solve(self, goals or [])
        if goals is None:
            return self.pareto()
        if self.method in ("adam", "gradient_descent"):
            if self.engine.mode == "exact":
                raise FormaError(
                    self.at, "E_MODE", "An iterative numerical method conflicts with exact."
                )
            if self.discrete or m.constraints or len(m.objectives) != 1 or "policy" in opts:
                return self.unsupported(
                    "gradient methods require one unconstrained continuous objective"
                )
            from .training import train

            return train(self, goals[0])
        if self.method not in ("auto", "exact", "linear", "polynomial"):
            return self.unsupported("unknown method")
        if opts.keys() - {"method", "backend", "steps", "seconds", "policy", "guarantee"}:
            return self.unsupported("incompatible controls for exact optimization")
        if any(c.has(sp.Float) for c in [*goals, *m.constraints]):
            return self.unsupported("exact optimization needs exact data")
        if any(c is sp.false for c in m.constraints):
            return self.report("infeasible")
        if not m.vars:
            return self.report("optimal" if m.objectives else "feasible", ())
        nonlinear = any(
            not g.is_polynomial(*m.vars) or sp.Poly(g, *m.vars).total_degree() > 1 for g in goals
        )
        if nonlinear or self.method == "polynomial":
            if self.method == "linear" or len(goals) != 1 or self.discrete:
                return self.unsupported("unsupported objective class")
            return self.polynomial(goals[0])
        try:
            return self.linear(goals)
        except linear.Infeasible:
            return self.report("infeasible")
        except linear.Capacity:
            return self.unsupported(
                "requires a small rational linear model with closed constraints"
            )

    def linear(self, goals):
        m = self.model
        self.trace.update(
            method="branch and bound" if self.discrete else "Fourier-Motzkin", priorities=[]
        )
        rows = rows_for(m.constraints, m.vars)
        incumbent = None
        verify_requested = self.options.get("guarantee") == "verified"
        cert = None
        for goal in goals:
            c, offset = coefficients(goal, m.vars)
            result = linear.minimize(rows, c, self.discrete, self.stop)
            if result.status == "limit":
                point = result.point or incumbent
                return self.report(
                    "feasible" if point else "unknown", point, "limit", "search limit"
                )
            if result.status == "unsupported":
                return self.unsupported("unbounded integer relaxation")
            if result.status != "optimal":
                if (
                    verify_requested
                    and result.status == "infeasible"
                    and not self.discrete
                    and len(goals) == 1
                ):
                    from .certificate import certify_lp_infeasible

                    cert = certify_lp_infeasible(rows)
                return self.report(result.status, certificate=cert)
            incumbent = result.point
            if verify_requested and not self.discrete and len(goals) == 1 and m.objectives:
                from .certificate import certify_lp_optimal

                cert = certify_lp_optimal(rows, c, offset, incumbent)
            fixed = (*c, result.bound)
            rows.extend([fixed, linear.negate(fixed)])
            self.trace["priorities"].append(
                {"minimized": scalar(result.bound + offset), "gap": scalar(0)}
            )
        return self.report("optimal" if m.objectives else "feasible", incumbent, certificate=cert)

    def polynomial(self, goal):
        m = self.model
        if not goal.is_polynomial(*m.vars):
            return self.unsupported("objective is not polynomial")
        if self.stop():
            return self.report(termination="limit")
        verify_requested = self.options.get("guarantee") == "verified"
        if (
            not m.constraints
            and sp.Poly(goal, *m.vars).total_degree() == 2
            and sp.hessian(goal, m.vars).is_positive_definite
        ):
            sol = sp.linsolve([goal.diff(x) for x in m.vars], m.vars)
            point = tuple(next(iter(sol)))
            cert = None
            if verify_requested:
                from .certificate import certify_pd_quadratic

                cert = certify_pd_quadratic(goal, m.vars, point)
            self.trace.update(method="positive definite quadratic")
            return self.report("optimal", point, certificate=cert)
        if len(m.vars) == 1:
            x = m.vars[0]
            domain = sp.S.Reals
            for g in m.constraints:
                try:
                    domain = domain.intersect(g.as_set())
                except NotImplementedError:
                    return self.unsupported("unknown feasible domain")
            if domain is sp.EmptySet:
                return self.report("infeasible")
            if (
                not isinstance(domain, sp.Interval)
                or not domain.is_closed
                or not (domain.start.is_finite and domain.end.is_finite)
            ):
                return self.unsupported("requires a compact feasible interval")
            roots = sp.solveset(goal.diff(x), x, domain=domain)
            if roots is not sp.EmptySet and not isinstance(roots, sp.FiniteSet):
                return self.unsupported("stationary set is unresolved")
            candidates = list(dict.fromkeys([domain.start, domain.end, *roots]))
            best = min(candidates, key=lambda v: goal.subs(x, v))
            diff = sp.factor(goal - goal.subs(x, best))
            cert = None
            if verify_requested:
                from .certificate import certify_univariate_interval

                cert = certify_univariate_interval(goal, x, domain.start, domain.end, best)
            self.trace.update(
                method="endpoints and stationary points",
                candidates=tuple(map(scalar, candidates)),
                witness=scalar(diff),
            )
            return self.report("optimal", (best,), certificate=cert)
        return self.unsupported("no compatible polynomial method")

    def pareto(self):
        m = self.model
        keys = tuple(m.objectives)
        candidates = []
        limit = integer(self.options["policy"]["options"].get("limit", 20), self.at)
        for j in range(min(len(keys), limit)):
            policy = {"policy": "lex", "args": keys[j:] + keys[:j], "options": {}}
            result = m.solve(self.engine, {**self.options, "policy": policy}, self.at)
            if result["status"] != "optimal":
                return result
            if not any(r["objectives"] == result["objectives"] for r in candidates):
                candidates.append(result)
        return {
            "points": tuple(candidates),
            "coverage": "partial",
            "nondominance": "solver_report",
            "termination": "completed",
            "trace": {"method": "rotated lexicographic priorities"},
        }
