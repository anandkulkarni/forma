"""Finite optimization model construction, selection and evidence reports."""

from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import isfinite, lcm
from time import perf_counter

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
                for guard in value.guards:
                    problem.constraints.extend(sp.And.make_args(guard))
                if k == "constraint":
                    truth(value, m.at, True)
                    problem.constraints.extend(sp.And.make_args(value.term))
                else:
                    if value.term.is_real is False:
                        raise FormaError(m.at, "E_TYPE", "An objective must be real.")
                    problem.objectives[name] = (1 if k == "minimize" else -1, value.term)
                    if id(value) in engine.samples:
                        sample_kind, _, sample_values = engine.samples[id(value)]
                        problem.losses[name] = (sample_kind, [v.term for v in sample_values])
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


def split_linear_constraints(constraints, xs):
    """Split rational linear constraints into weak (<=), strict (<), and disequality (!=) forms."""
    weak_rows, strict_rows, neqs = [], [], []
    for condition in constraints:
        if condition is sp.true:
            continue
        if condition is sp.false:
            raise linear.Infeasible()
        if isinstance(condition, (sp.Equality, sp.LessThan, sp.GreaterThan)):
            coeffs, k = coefficients(condition.lhs - condition.rhs, xs)
            row = (*coeffs, -k)
            if isinstance(condition, (sp.LessThan, sp.Equality)):
                weak_rows.append(row)
            if isinstance(condition, (sp.GreaterThan, sp.Equality)):
                weak_rows.append(linear.negate(row))
        elif isinstance(condition, (sp.StrictLessThan, sp.StrictGreaterThan)):
            coeffs, k = coefficients(condition.lhs - condition.rhs, xs)
            row = (*coeffs, -k)
            if isinstance(condition, sp.StrictLessThan):
                strict_rows.append(row)
            else:
                strict_rows.append(linear.negate(row))
        elif isinstance(condition, sp.Unequality):
            coeffs, k = coefficients(condition.lhs - condition.rhs, xs)
            if not any(coeffs):
                if k == 0:
                    raise linear.Infeasible()
                continue
            neqs.append((coeffs, -k))
        else:
            raise linear.Capacity()
    return weak_rows, strict_rows, neqs


def tighten_discrete_constraints(weak_rows, strict_rows, neqs, discrete):
    """Reduce pure-integer strict inequalities and disequalities without approximation."""
    discrete_set = set(discrete)
    out_weak = list(weak_rows)
    rem_strict, rem_neqs, discrete_neqs = [], [], []
    for row in strict_rows:
        coeffs, rhs = row[:-1], row[-1]
        nz = [j for j, c in enumerate(coeffs) if c != 0]
        if not nz:
            if rhs <= 0:
                raise linear.Infeasible()
            continue
        if all(j in discrete_set for j in nz):
            scale = lcm(*(int(sp.Rational(coeffs[j]).q) for j in nz))
            scaled_rhs = sp.Rational(rhs) * scale
            out_weak.append((*(c * scale for c in coeffs), sp.ceiling(scaled_rhs) - 1))
        else:
            rem_strict.append(row)
    for coeffs, rhs in neqs:
        nz = [j for j, c in enumerate(coeffs) if c != 0]
        if not nz:
            if rhs == 0:
                raise linear.Infeasible()
            continue
        if all(j in discrete_set for j in nz):
            scale = lcm(*(int(sp.Rational(coeffs[j]).q) for j in nz))
            scaled_rhs = sp.Rational(rhs) * scale
            if scaled_rhs.q == 1:
                discrete_neqs.append((tuple(c * scale for c in coeffs), scaled_rhs))
        else:
            rem_neqs.append((coeffs, rhs))
    return out_weak, rem_strict, rem_neqs, tuple(discrete_neqs)


def directions(objectives, policy, at):
    signed = {n: s * f for n, (s, f) in objectives.items()}
    if not policy:
        if len(signed) > 1:
            example = ", ".join(f'"{n}"' for n in signed)
            raise FormaError(at, "E_POLICY", f"Choose an objective policy such as lex({example}).")
        return list(signed.values()) or [sp.S.Zero]
    if not isinstance(policy, dict) or "policy" not in policy:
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
            options.get(
                "steps",
                2000
                if self.method in ("adam", "gradient_descent")
                else 1000
                if self.method in ("bfgs", "slsqp")
                else 10000,
            ),
            at,
        )
        self.seconds = float(term(options["seconds"], at)) if "seconds" in options else None
        if (
            self.limit <= 0
            or self.seconds is not None
            and (self.seconds <= 0 or not isfinite(self.seconds))
        ):
            raise FormaError(at, "E_ARG", "Solver limits must be positive and finite.")
        self.started = perf_counter()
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
            "kind": "approximate"
            if self.method in ("adam", "gradient_descent", "bfgs", "slsqp")
            else "exact",
            "discrete": tuple(
                name
                for name, (_, entries) in model.groups.items()
                if entries and next(iter(entries.values())).domain != "Real"
            ),
        }
        self.discrete = [i for i, d in enumerate(model.domains) if d != "Real"]

    def time_left(self):
        return self.seconds - (perf_counter() - self.started) if self.seconds is not None else None

    def timed_out(self):
        return self.seconds is not None and self.time_left() <= 0

    def exhausted(self):
        return self.steps >= self.limit or self.timed_out()

    def stop(self):
        if self.exhausted():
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
        bound=None,
        bound_direction=None,
    ):
        m = self.model
        values, objectives, gap = None, {}, None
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
        if bound is not None and bound_direction is not None:
            self.trace["boundDirection"] = bound_direction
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
                guarantee == "verified" and evidence not in ("checked_certificate", "checked_proof")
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
        if self.method == "slsqp":
            if backend == "forma":
                return self.unsupported("SLSQP requires the SciPy backend")
            if goals is None:
                return self.unsupported("SLSQP requires one smooth continuous objective")
            from .nonlinear import solve_slsqp

            return solve_slsqp(self, goals[0])
        if self.method in ("adam", "gradient_descent", "bfgs"):
            if backend == "scipy":
                return self.unsupported("SciPy backend requires a compatible linear method")
            if self.engine.mode == "exact":
                raise FormaError(
                    self.at, "E_MODE", "An iterative numerical method conflicts with exact."
                )
            if (
                not m.vars
                or self.discrete
                or m.constraints
                or len(m.objectives) != 1
                or "policy" in opts
            ):
                return self.unsupported(
                    "gradient methods require one unconstrained continuous objective"
                )
            from .training import bfgs, train

            return bfgs(self, goals[0]) if self.method == "bfgs" else train(self, goals[0])
        if goals is None:
            return self.pareto()
        if len(goals) > 1:
            from .multiobj_qp import is_lex_quadratic, solve_lex_quadratic

            if is_lex_quadratic(self, goals):
                return solve_lex_quadratic(self, goals)
        if backend == "scipy" or self.method == "highs":
            from .highs import solve

            return solve(self, goals)
        if self.method not in ("auto", "exact", "linear", "polynomial", "qp"):
            return self.unsupported("unknown method")
        smooth_controls_ok = not (
            opts.keys()
            - {"method", "backend", "steps", "seconds", "start", "atol", "rtol", "guarantee"}
        )
        can_smooth_auto = (
            self.method == "auto"
            and self.engine.mode != "exact"
            and not self.discrete
            and not m.constraints
            and bool(m.vars)
            and len(m.objectives) == 1
            and "policy" not in opts
            and smooth_controls_ok
        )
        nonlinear = bool(m.vars) and any(
            not g.is_polynomial(*m.vars) or sp.Poly(g, *m.vars).total_degree() > 1 for g in goals
        )
        nonpolynomial = any(not g.is_polynomial(*m.vars) for g in goals)
        can_constrained_smooth_auto = (
            self.method == "auto"
            and self.engine.mode != "exact"
            and not self.discrete
            and bool(m.constraints)
            and bool(m.vars)
            and len(m.objectives) == 1
            and "policy" not in opts
            and smooth_controls_ok
            and nonpolynomial
        )
        exact_controls_ok = not (
            opts.keys() - {"method", "backend", "steps", "seconds", "policy", "guarantee"}
        )
        if not exact_controls_ok and not can_smooth_auto and not can_constrained_smooth_auto:
            return self.unsupported("incompatible controls for exact optimization")
        has_float = any(c.has(sp.Float) for c in [*goals, *m.constraints])
        if has_float and not can_smooth_auto and not can_constrained_smooth_auto:
            return self.unsupported("exact optimization needs exact data")
        if any(c is sp.false for c in m.constraints):
            return self.report("infeasible")
        if not m.vars:
            return self.report("optimal" if m.objectives else "feasible", ())
        if (not exact_controls_ok or has_float) and can_smooth_auto:
            from .training import bfgs

            return bfgs(self, goals[0], fallback_reason="numerical controls or approximate data")
        if (not exact_controls_ok or has_float) and can_constrained_smooth_auto:
            from .smooth_opt import solve_constrained_smooth

            res = solve_constrained_smooth(
                self, goals[0], fallback_reason="numerical controls or approximate data"
            )
            if res is not None:
                return res
            return self.unsupported("smooth constrained optimization failed")
        if nonlinear or self.method in ("polynomial", "qp"):
            if self.method == "linear" or len(goals) != 1:
                return self.unsupported("unsupported objective class")
            if self.discrete:
                from .miqp import solve_miqp

                return solve_miqp(self, goals[0])
            if self.method == "qp":
                return self.convex_qp(goals[0])
            result = self.polynomial(goals[0])
            if (
                result["termination"] == "unsupported"
                and self.method in ("auto", "exact")
                and len(m.vars) == 1
                and not has_float
            ):
                from .smooth_opt import solve_univariate_smooth

                exact_smooth = solve_univariate_smooth(self, goals[0])
                if exact_smooth is not None:
                    return exact_smooth
            if result["termination"] == "unsupported" and can_smooth_auto:
                from .training import bfgs

                smooth_result = bfgs(self, goals[0], fallback_reason="smooth nonlinear objective")
                if smooth_result["termination"] != "unsupported":
                    return smooth_result
            if result["termination"] == "unsupported" and can_constrained_smooth_auto:
                from .smooth_opt import solve_constrained_smooth

                constrained_res = solve_constrained_smooth(
                    self, goals[0], fallback_reason="smooth constrained nonlinear objective"
                )
                if constrained_res is not None:
                    return constrained_res
            return result
        try:
            return self.linear(goals)
        except linear.Infeasible:
            return self.report("infeasible")
        except linear.Capacity:
            return self.unsupported(
                "requires a small rational linear model with supported linear constraints"
            )

    def _report_bound(self, min_val, policy):
        m = self.model
        if policy.get("policy") == "weighted":
            return scalar(min_val), "lower"
        if policy.get("policy") == "lex" or len(m.objectives) != 1:
            return None, None
        sign = next(iter(m.objectives.values()))[0]
        return scalar(sign * min_val), "lower" if sign == 1 else "upper"

    def linear(self, goals):
        m = self.model
        self.trace.update(
            method="branch and bound" if self.discrete else "Fourier-Motzkin", priorities=[]
        )
        weak_rows, strict_rows, neqs = split_linear_constraints(m.constraints, m.vars)
        discrete_neqs = ()
        if self.discrete and (strict_rows or neqs):
            weak_rows, strict_rows, neqs, discrete_neqs = tighten_discrete_constraints(
                weak_rows, strict_rows, neqs, self.discrete
            )
            if strict_rows or neqs:
                raise linear.Capacity()
        has_open = bool(strict_rows or neqs)
        incumbent = None
        policy = self.options.get("policy", {})
        verify_requested = self.options.get("guarantee") == "verified"
        cert = None
        if has_open:
            if self.stop():
                return self.report(termination="limit")
            feas = linear.witness(weak_rows, strict_rows, neqs)
            if feas is None:
                if verify_requested and len(goals) == 1:
                    from .certificate import certify_lp_open_infeasible

                    cert = certify_lp_open_infeasible(weak_rows, strict_rows, neqs)
                return self.report("infeasible", certificate=cert)
            if not m.objectives:
                return self.report("feasible", feas)
            closed_rows = [*weak_rows, *strict_rows]
            for index, goal in enumerate(goals):
                c, offset = coefficients(goal, m.vars)
                result = linear.minimize(closed_rows, c, [], self.stop)
                if result.status == "limit":
                    point = incumbent
                    return self.report(
                        "feasible" if point else "unknown", point, "limit", "search limit"
                    )
                if result.status != "optimal":
                    return self.report(result.status)
                fixed = (*c, result.bound)
                face_weak = [*weak_rows, fixed, linear.negate(fixed)]
                attained = linear.witness(face_weak, strict_rows, neqs)
                if attained is None:
                    min_val = result.bound + offset
                    rep_bound, rep_dir = self._report_bound(min_val, policy)
                    if policy.get("policy") == "lex":
                        name = policy["args"][index]
                        sign = m.objectives[name][0]
                        value = scalar(sign * min_val)
                        self.trace["priorities"].append(
                            {
                                "objective": name,
                                "status": "unknown",
                                "reason": "unattained",
                                "bound": value,
                                "boundDirection": "lower" if sign == 1 else "upper",
                                "conditional": False,
                            }
                        )
                    return self.report(
                        "unknown",
                        termination="completed",
                        reason="unattained",
                        bound=rep_bound,
                        bound_direction=rep_dir,
                    )
                incumbent = attained
                if verify_requested and len(goals) == 1 and m.objectives:
                    from .certificate import certify_lp_optimal

                    cert = certify_lp_optimal(
                        closed_rows, c, offset, incumbent, strict_rows=strict_rows, neqs=neqs
                    )
                weak_rows = face_weak
                closed_rows.extend([fixed, linear.negate(fixed)])
                priority = {"minimized": scalar(result.bound + offset), "gap": scalar(0)}
                if policy.get("policy") == "lex":
                    name = policy["args"][index]
                    sign = m.objectives[name][0]
                    value = scalar(sign * (result.bound + offset))
                    priority.update(
                        objective=name,
                        status="optimal",
                        value=value,
                        bound=value,
                        boundDirection="lower" if sign == 1 else "upper",
                        degradationAllowance=scalar(0),
                        conditional=False,
                    )
                self.trace["priorities"].append(priority)
            report = self.report("optimal", incumbent, certificate=cert)
            if policy.get("policy") == "weighted" and report["hasPoint"]:
                report.update(bound=self.trace["priorities"][0]["minimized"], gap=scalar(0))
                report["trace"]["boundDirection"] = "lower"
            return report

        rows = weak_rows
        for index, goal in enumerate(goals):
            c, offset = coefficients(goal, m.vars)
            result = linear.minimize(rows, c, self.discrete, self.stop, discrete_neqs=discrete_neqs)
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
            priority = {"minimized": scalar(result.bound + offset), "gap": scalar(0)}
            if policy.get("policy") == "lex":
                name = policy["args"][index]
                sign = m.objectives[name][0]
                value = scalar(sign * (result.bound + offset))
                priority.update(
                    objective=name,
                    status="optimal",
                    value=value,
                    bound=value,
                    boundDirection="lower" if sign == 1 else "upper",
                    degradationAllowance=scalar(0),
                    conditional=False,
                )
            self.trace["priorities"].append(priority)
        report = self.report("optimal" if m.objectives else "feasible", incumbent, certificate=cert)
        if policy.get("policy") == "weighted" and report["hasPoint"]:
            report.update(bound=self.trace["priorities"][0]["minimized"], gap=scalar(0))
            report["trace"]["boundDirection"] = "lower"
        return report

    def polynomial(self, goal):
        m = self.model
        if not goal.is_polynomial(*m.vars):
            return self.unsupported("objective is not polynomial")
        verify_requested = self.options.get("guarantee") == "verified"
        if (
            not m.constraints
            and sp.Poly(goal, *m.vars).total_degree() == 2
            and sp.hessian(goal, m.vars).is_positive_definite
        ):
            if self.stop():
                return self.report(termination="limit")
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
            components = domain.args if isinstance(domain, sp.Union) else (domain,)
            bounded = bool(components) and all(
                isinstance(comp, sp.Interval) and comp.start.is_finite and comp.end.is_finite
                for comp in components
            )
            if not bounded:
                if self.method == "auto" and m.constraints and sp.Poly(goal, x).degree() == 2:
                    return self.convex_qp(goal)
                return self.unsupported("requires a compact feasible interval")
            if self.stop():
                return self.report(termination="limit")
            if goal.diff(x) == 0:
                comp = components[0]
                if not comp.left_open:
                    best = comp.start
                elif not comp.right_open:
                    best = comp.end
                else:
                    best = (comp.start + comp.end) / 2
                candidates = [best]
            else:
                candidates = []
                for comp in components:
                    closed_comp = sp.Interval(comp.start, comp.end)
                    roots = sp.solveset(goal.diff(x), x, domain=closed_comp)
                    if roots is not sp.EmptySet and not isinstance(roots, sp.FiniteSet):
                        return self.unsupported("stationary set is unresolved")
                    candidates.extend([comp.start, comp.end, *roots])
                candidates = list(dict.fromkeys(candidates))
                try:
                    scored = [(v, sp.simplify(goal.subs(x, v))) for v in candidates]
                    best_val = min(val for _, val in scored)
                except TypeError:
                    return self.unsupported("candidate objective values are not comparable")
                attained_pts = [
                    v
                    for v, val in scored
                    if sp.simplify(val - best_val) == 0 and domain.contains(v) is sp.true
                ]
                if not attained_pts:
                    rep_bound, rep_dir = self._report_bound(best_val, self.options.get("policy", {}))
                    self.trace.update(
                        method="endpoints and stationary points",
                        candidates=tuple(map(scalar, candidates)),
                    )
                    return self.report(
                        "unknown",
                        termination="completed",
                        reason="unattained",
                        bound=rep_bound,
                        bound_direction=rep_dir,
                    )
                best = attained_pts[0]
            diff = sp.factor(goal - goal.subs(x, best))
            cert = None
            if verify_requested:
                from .certificate import certify_univariate_interval

                # Independently recover both rational endpoints from the original
                # affine inequalities before certifying a bound on that interval.
                try:
                    w_rows, s_rows, n_rows = split_linear_constraints(m.constraints, m.vars)
                    endpoints = linear.limits([*w_rows, *s_rows], 0, [])
                except (linear.Capacity, linear.Infeasible):
                    endpoints = None
                    s_rows, n_rows = (), ()
                if (
                    endpoints is not None
                    and endpoints[0] is not None
                    and endpoints[1] is not None
                ):
                    cert = certify_univariate_interval(
                        goal, x, *endpoints, best, strict_rows=s_rows, neqs=n_rows
                    )
            self.trace.update(
                method="endpoints and stationary points",
                candidates=tuple(map(scalar, candidates)),
                witness=scalar(diff),
            )
            return self.report("optimal", (best,), certificate=cert)
        if m.constraints and len(m.vars) >= 2 and sp.Poly(goal, *m.vars).total_degree() == 2:
            return self.convex_qp(goal)
        return self.unsupported("no compatible polynomial method")

    def convex_qp(self, goal):
        """Exact active-set KKT solver for small strictly convex rational QPs."""
        m = self.model
        if not goal.is_polynomial(*m.vars) or sp.Poly(goal, *m.vars).total_degree() != 2:
            return self.unsupported("QP requires a quadratic objective")
        if not all(c.is_Rational for c in sp.Poly(goal, *m.vars).coeffs()):
            return self.unsupported("exact QP requires rational quadratic coefficients")
        n = len(m.vars)
        if n > 8:
            return self.unsupported("exact QP is limited to 8 continuous decisions")
        try:
            weak_rows, strict_rows, neqs = split_linear_constraints(m.constraints, m.vars)
        except linear.Infeasible:
            return self.report("infeasible")
        except linear.Capacity:
            return self.unsupported("exact QP requires rational linear constraints")
        rows = [*weak_rows, *strict_rows]
        if len(rows) > 12:
            return self.unsupported("exact QP is limited to 12 linear constraint rows")
        from .certificate import (
            _exact_ldl_pivots,
            _to_fraction,
            certify_lp_infeasible,
            certify_lp_open_infeasible,
            verify_convex_qp_kkt,
        )

        H_sp = sp.hessian(goal, m.vars)
        zeros = dict.fromkeys(m.vars, sp.S.Zero)
        g_sp = sp.Matrix([goal.diff(x).xreplace(zeros) for x in m.vars])
        H_f = [[_to_fraction(H_sp[i, j]) for j in range(n)] for i in range(n)]
        if _exact_ldl_pivots(H_f) is None:
            return self.unsupported("exact QP requires a strictly positive definite quadratic")
        verify_requested = self.options.get("guarantee") == "verified"
        self.trace.update(method="exact active-set KKT QP")
        has_open = bool(strict_rows or neqs)
        if has_open:
            if self.stop():
                return self.report(termination="limit")
            if linear.witness(weak_rows, strict_rows, neqs) is None:
                cert = (
                    certify_lp_open_infeasible(weak_rows, strict_rows, neqs)
                    if verify_requested
                    else None
                )
                return self.report("infeasible", certificate=cert)

        def feasible(pt):
            return all(sum(a * x for a, x in zip(r[:-1], pt)) <= r[-1] for r in rows)

        def in_open(pt):
            return all(sum(a * x for a, x in zip(r[:-1], pt)) < r[-1] for r in strict_rows) and all(
                sum(a * x for a, x in zip(cs, pt)) != rhs for cs, rhs in neqs
            )

        def finish_qp(x_cand, full_lam):
            if not has_open or in_open(x_cand):
                cert = (
                    verify_convex_qp_kkt(
                        goal, m.vars, rows, x_cand, full_lam, strict_rows=strict_rows, neqs=neqs
                    )
                    if verify_requested
                    else None
                )
                return self.report("optimal", x_cand, certificate=cert)
            val = goal.xreplace(dict(zip(m.vars, x_cand)))
            rep_bound, rep_dir = self._report_bound(val, self.options.get("policy", {}))
            return self.report(
                "unknown",
                termination="completed",
                reason="unattained",
                bound=rep_bound,
                bound_direction=rep_dir,
            )

        # r = 0: unconstrained global minimizer H x = -g.
        if self.stop():
            return self.report(termination="limit")
        x0 = tuple(H_sp.LUsolve(-g_sp))
        if feasible(x0):
            return finish_qp(x0, [sp.S.Zero] * len(rows))

        # Enumerate linearly independent active sets of size 1..min(n, len(rows)).
        num_rows = len(rows)
        for r in range(1, min(n, num_rows) + 1):
            for active in combinations(range(num_rows), r):
                if self.stop():
                    return self.report(termination="limit")
                A_act = sp.Matrix([list(rows[i][:-1]) for i in active])
                if A_act.rank() < r:
                    continue
                b_act = sp.Matrix([rows[i][-1] for i in active])
                kkt = sp.BlockMatrix([[H_sp, A_act.T], [A_act, sp.zeros(r, r)]]).as_explicit()
                rhs = sp.Matrix.vstack(-g_sp, b_act)
                try:
                    sol = kkt.LUsolve(rhs)
                except ValueError:
                    continue
                x_cand = tuple(sol[:n])
                lam_act = tuple(sol[n:])
                if all(li >= 0 for li in lam_act) and feasible(x_cand):
                    full_lam = [sp.S.Zero] * num_rows
                    for idx, li in zip(active, lam_act):
                        full_lam[idx] = li
                    return finish_qp(x_cand, full_lam)

        # No KKT solution exists iff the linear feasible set is empty.
        try:
            linear.relaxation(rows, (sp.S.Zero,) * n)
        except linear.Infeasible:
            cert = certify_lp_infeasible(rows) if verify_requested else None
            return self.report("infeasible", certificate=cert)
        except linear.Capacity:
            pass
        return self.unsupported("exact QP could not establish a KKT solution")

    def pareto(self):
        m = self.model
        keys = tuple(m.objectives)
        limit = integer(self.options["policy"]["options"].get("limit", 20), self.at)
        if not keys:
            sub_opts = {k: v for k, v in self.options.items() if k != "policy"}
            result = m.solve(self.engine, sub_opts, self.at)
            if not result["hasPoint"]:
                return result
            return {
                "points": (result,),
                "coverage": "partial",
                "nondominance": "solver_report"
                if result["status"] == "optimal"
                else "among_returned",
                "termination": result["termination"],
                "trace": {
                    "method": "feasibility",
                    "backend": result["trace"].get("backend", "forma"),
                    "limit": limit,
                    "evaluated": 1,
                },
            }

        atol = float(term(self.options.get("atol", scalar(sp.Rational("1e-7"))), self.at))
        rtol = float(term(self.options.get("rtol", scalar(sp.Rational("1e-9"))), self.at))

        def signed_vec(report):
            return tuple(m.objectives[k][0] * report["objectives"][k].term for k in keys)

        def is_approx(report):
            return any(v.approximate for v in report["objectives"].values())

        def tol_for(x, y):
            return atol + rtol * max(1.0, abs(float(x)), abs(float(y)))

        def same_vec(va, vb, approx):
            if not approx:
                return va == vb
            return all(abs(float(x) - float(y)) <= tol_for(x, y) for x, y in zip(va, vb))

        def dominates(va, vb, approx):
            if not approx:
                return all(x <= y for x, y in zip(va, vb)) and any(x < y for x, y in zip(va, vb))
            return all(float(x) <= float(y) + tol_for(x, y) for x, y in zip(va, vb)) and any(
                float(x) < float(y) - tol_for(x, y) for x, y in zip(va, vb)
            )

        def to_positive_rational(value):
            if value.is_Rational and value > 0:
                return value
            f = float(value)
            if f <= 0:
                return None
            q = Fraction(f).limit_denominator(10**6)
            return sp.Rational(q.numerator, q.denominator) if q > 0 else None

        pool = []
        evaluated = 0
        termination = "completed"
        diagnostics = ()

        def probe(model, policy):
            # All subproblems share the caller's time and step limits.
            nonlocal evaluated
            if self.exhausted():
                return self.report(termination="limit", reason="Pareto search limit")
            options = {**self.options, "policy": policy, "steps": scalar(self.limit - self.steps)}
            child = Search(model, self.engine, options, self.at)
            child.started = self.started
            result = child.solve()
            evaluated += 1
            self.steps += max(1, child.steps)
            return result

        def record(result, proven_global):
            v = signed_vec(result)
            approx = is_approx(result)
            for _, ev, e_approx, _ in pool:
                use_approx = approx or e_approx
                if same_vec(ev, v, use_approx) or dominates(ev, v, use_approx):
                    return False
            pool[:] = [entry for entry in pool if not dominates(v, entry[1], approx or entry[2])]
            pool.append((result, v, approx, proven_global and result["trace"]["kind"] == "exact"))
            return True

        # Phase 1: rotated lexicographic extremes.
        for j in range(min(len(keys), limit)):
            policy = {"policy": "lex", "args": keys[j:] + keys[:j], "options": {}}
            result = probe(m, policy)
            if result["status"] != "optimal":
                if result["hasPoint"]:
                    record(result, False)
                termination = result["termination"]
                diagnostics = result["diagnostics"] or result["status"]
                break
            record(result, True)

        method_label = "rotated lexicographic priorities"
        # Phase 2A: bi-objective dichotomic search for supported Pareto vertices.
        if len(keys) == 2 and len(pool) >= 2 and len(pool) < limit and termination == "completed":
            method_label = "dichotomic scalarization"
            pool.sort(key=lambda e: e[1][0])
            queue = deque([(pool[i][1], pool[i + 1][1]) for i in range(len(pool) - 1)])
            seen_chords = set()
            while queue and len(pool) < limit:
                va, vb = queue.popleft()
                key_pair = (va, vb)
                if key_pair in seen_chords:
                    continue
                seen_chords.add(key_pair)
                w0 = to_positive_rational(va[1] - vb[1])
                w1 = to_positive_rational(vb[0] - va[0])
                if w0 is None or w1 is None:
                    continue
                policy = {
                    "policy": "weighted",
                    "args": (),
                    "options": {keys[0]: scalar(w0), keys[1]: scalar(w1)},
                }
                result = probe(m, policy)
                if result["termination"] == "limit":
                    if result["hasPoint"]:
                        record(result, False)
                    termination = "limit"
                    break
                if result["status"] != "optimal":
                    continue
                vc = signed_vec(result)
                approx = is_approx(result) or any(e[2] for e in pool)
                chord = w0 * va[0] + w1 * va[1]
                val = w0 * vc[0] + w1 * vc[1]
                improved = (
                    float(val) < float(chord) - tol_for(val, chord) * (float(w0) + float(w1))
                    if approx
                    else val < chord
                )
                if improved and record(result, True) and len(pool) < limit:
                    queue.append((va, vc))
                    queue.append((vc, vb))

            # Phase 2B: epsilon-constraint probing for unsupported discrete Pareto points.
            if self.discrete and len(pool) < limit and termination == "completed":
                method_label = "dichotomic and epsilon-constraint search"
                pool.sort(key=lambda e: e[1][0])
                gaps = deque(
                    [
                        (pool[i][1], pool[i + 1][1][1], pool[i + 1][1], 0)
                        for i in range(len(pool) - 1)
                    ]
                )
                probes = 0
                max_probes = max(6, 4 * limit)
                s1, f1 = m.objectives[keys[1]]
                signed_f1 = s1 * f1
                lex_policy = {"policy": "lex", "args": keys, "options": {}}
                while gaps and len(pool) < limit and probes < max_probes:
                    va, lo_f1, vb, depth = gaps.popleft()
                    span = va[1] - lo_f1
                    if span <= 0 or (span.has(sp.Float) and float(span) <= tol_for(va[1], lo_f1)):
                        continue
                    mid_raw = (va[1] + lo_f1) / 2
                    if mid_raw.is_Rational:
                        mid = mid_raw
                    else:
                        q = Fraction(float(mid_raw)).limit_denominator(10**6)
                        mid = sp.Rational(q.numerator, q.denominator)
                    if not (lo_f1 < mid < va[1]):
                        continue
                    sub_model = Model(
                        m.label,
                        m.vars,
                        m.domains,
                        m.groups,
                        m.objectives,
                        [*m.constraints, signed_f1 <= mid],
                        m.losses,
                    )
                    probes += 1
                    result = probe(sub_model, lex_policy)
                    if result["termination"] == "limit":
                        if result["hasPoint"]:
                            record(result, False)
                        termination = "limit"
                        break
                    if result["status"] != "optimal":
                        continue
                    vc = signed_vec(result)
                    approx = is_approx(result) or any(e[2] for e in pool)
                    if record(result, True):
                        if len(pool) < limit:
                            gaps.append((va, vc[1], vc, 0))
                            gaps.append((vc, lo_f1, vb, 0))
                    elif same_vec(vc, vb, approx) and depth + 1 < 6:
                        gaps.append((va, mid, vb, depth + 1))

        # Phase 2C: positive simplex weights for >= 3 objectives.
        elif len(keys) >= 3 and len(pool) < limit and termination == "completed":
            method_label = "lexicographic and weighted scalarization"
            n = len(keys)
            weight_vectors = [(1,) * n]
            for i in range(n):
                weight_vectors.append(tuple(3 if j == i else 1 for j in range(n)))
            for i in range(n):
                for j in range(i + 1, n):
                    weight_vectors.append(tuple(2 if k in (i, j) else 1 for k in range(n)))
            for weights in weight_vectors:
                if len(pool) >= limit:
                    break
                policy = {
                    "policy": "weighted",
                    "args": (),
                    "options": {k: scalar(w) for k, w in zip(keys, weights)},
                }
                result = probe(m, policy)
                if result["termination"] == "limit":
                    if result["hasPoint"]:
                        record(result, False)
                    termination = "limit"
                    break
                if result["status"] == "optimal":
                    record(result, True)

        pool.sort(key=lambda e: e[1])
        pool = pool[:limit]
        if self.options.get("guarantee") == "verified":
            diagnostics = "unmet guarantee verified, Pareto coverage is partial"
        nondom = "solver_report" if pool and all(e[3] for e in pool) else "among_returned"
        backend = (
            pool[0][0]["trace"].get("backend", "forma")
            if pool
            else self.options.get("backend", "forma")
        )
        return {
            "points": tuple(e[0] for e in pool),
            "coverage": "partial",
            "nondominance": nondom,
            "termination": termination,
            "diagnostics": diagnostics,
            "trace": {
                "method": method_label,
                "backend": backend,
                "limit": limit,
                "evaluated": evaluated,
                "steps": self.steps,
            },
        }
