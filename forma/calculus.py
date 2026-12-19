"""Symbolic calculus, exact solution sets and bounded numerical fallback."""

from fractions import Fraction

import mpmath as mp
import sympy as sp

from .enclosure import (
    build_enclosure_report,
    build_quadrature_report,
    certify_root_bracket,
    interval_bisect_root,
    interval_integrate,
    prove_no_root,
)
from .syntax import FormaError
from .values import Collection, Interval, Scalar, fmt, integer, scalar, term


def variable(v, at):
    x = term(v, at)
    if not x.is_Symbol or v.domain not in ("", "Real"):
        raise FormaError(at, "E_TYPE", "Expected a continuous real symbol.")
    return x


def effort(expr):
    return 1 + int(sp.count_ops(expr))


def trace(engine, expr, method, **extra):
    budget = engine.session.budget
    return {
        "method": method,
        "mode": engine.mode,
        "budget": budget,
        "spent": min(effort(expr), budget),
        **extra,
    }


def _piecewise_derivative(expr, result, x, order):
    """Check the actual function value and both sides at each finite branch boundary."""
    candidates = set()
    for pw in expr.atoms(sp.Piecewise):
        if not pw.has(x):
            continue
        for _, cond in pw.args:
            for rel in cond.atoms(sp.core.relational.Relational):
                if x not in rel.free_symbols:
                    continue
                diff = rel.lhs - rel.rhs
                try:
                    sols = sp.solveset(diff, x, domain=sp.S.Reals)
                except (NotImplementedError, ValueError):
                    continue
                if isinstance(sols, sp.FiniteSet):
                    candidates.update(sols)
    guards = []
    if not candidates:
        return result, guards
    checks = [expr.diff(x, k) for k in range(order)] + [result]
    eps = sp.Dummy("eps", positive=True)
    for pt in sorted(candidates, key=sp.default_sort_key):
        kink = False
        for k, fn in enumerate(checks):
            try:
                left = sp.limit(fn.subs(x, pt - eps), eps, 0, dir="+")
                right = sp.limit(fn.subs(x, pt + eps), eps, 0, dir="+")
            except (NotImplementedError, ValueError, TypeError):
                kink = True
                break
            if (
                left.is_finite is False
                or sp.simplify(left - right) != 0
                or (k == 0 and sp.simplify(fn.subs(x, pt) - left) != 0)
            ):
                kink = True
                break
        if kink:
            guards.append(sp.Ne(x, pt))
        elif sp.simplify(result.subs(x, pt) - left) != 0:
            # A branch active only at one point contributes no slope.
            result = sp.Piecewise((left, sp.Eq(x, pt)), (result, True))
    return result, guards


def derivative(v, x, order, at):
    if order < 0:
        raise FormaError(at, "E_DOMAIN", "Derivative order must be nonnegative.")
    if isinstance(v, tuple):
        return tuple(derivative(item, x, order, at) for item in v)
    if order == 0:
        return v
    expr = term(v, at)
    guards = []
    for node in expr.atoms(sp.Abs):
        if node.has(x):
            guards.append(sp.Ne(node.args[0], 0))
    # Hold locally constant steps fixed, even for composed arguments. Otherwise
    # SymPy can leave an unevaluated Subs(Derivative(...)) in the result.
    steps = {}
    for node in expr.atoms(sp.floor, sp.ceiling):
        if node.has(x):
            arg = node.args[0]
            guards.append(sp.Ne(arg, sp.floor(arg)))
            steps[node] = sp.Dummy(integer=True)
    result = expr.xreplace(steps).diff(x, order).xreplace({v: k for k, v in steps.items()})
    if expr.has(sp.Piecewise):
        result, boundaries = _piecewise_derivative(expr, result, x, order)
        guards.extend(boundaries)
    den = result.as_numer_denom()[1]
    if den.has(x):
        guards.append(sp.Ne(den, 0))
    return scalar(result, v, guards=guards, at=at)


def _limit_side_guard_violated(guards, x, point, direction):
    """Return True if an x-dependent inequality guard is violated on the approached side."""
    for g in guards:
        if not isinstance(
            g, (sp.StrictGreaterThan, sp.GreaterThan, sp.StrictLessThan, sp.LessThan)
        ):
            continue
        if g.free_symbols != {x}:
            continue
        if isinstance(g, (sp.StrictGreaterThan, sp.GreaterThan)):
            diff = g.lhs - g.rhs
            strict = isinstance(g, sp.StrictGreaterThan)
        else:
            diff = g.rhs - g.lhs
            strict = isinstance(g, sp.StrictLessThan)
        try:
            s_lim = sp.limit(sp.sign(diff), x, point, dir=direction)
        except (NotImplementedError, ValueError, TypeError):
            continue
        if isinstance(s_lim, sp.AccumBounds):
            if (strict and s_lim.min <= 0) or (not strict and s_lim.min < 0):
                return True
        elif s_lim == -1 or (strict and s_lim == 0):
            return True
    return False


def _scalar_limit(v, x, point_val, point, dirs, at):
    if isinstance(v, tuple):
        return tuple(_scalar_limit(item, x, point_val, point, dirs, at) for item in v)
    expr = term(v, at)
    remaining = tuple(g for g in v.guards if x not in g.free_symbols)
    results = []
    for d in dirs:
        if not point.free_symbols and _limit_side_guard_violated(v.guards, x, point, d):
            raise FormaError(at, "E_DOMAIN", "Expression is undefined on the approached side.")
        try:
            res = sp.limit(expr, x, point, dir=d)
        except (NotImplementedError, ValueError, TypeError) as exc:
            raise FormaError(at, "E_UNSUPPORTED", "Could not evaluate limit symbolically.") from exc
        if isinstance(res, sp.AccumBounds) or res.has(sp.AccumBounds):
            raise FormaError(at, "E_DOMAIN", "Limit oscillates and does not exist.")
        if res in (sp.nan, sp.zoo) or res.has(sp.nan, sp.zoo):
            raise FormaError(at, "E_DOMAIN", "Limit does not exist.")
        if res.has(sp.Limit):
            raise FormaError(at, "E_UNSUPPORTED", "Could not evaluate limit symbolically.")
        results.append(res)
    if len(results) > 1 and results[0] != results[1]:
        both_finite = results[0].is_finite is not False and results[1].is_finite is not False
        if not both_finite or sp.simplify(results[0] - results[1]) != 0:
            raise FormaError(at, "E_DOMAIN", "One-sided limits disagree.")
    out_trace = {"kind": "approximate"} if v.approximate else None
    return scalar(results[0], point_val, guards=remaining, trace=out_trace, at=at)


def calculate(engine, name, args, opts, at):
    v, var, *more = args
    if name in ("diff", "grad", "hessian", "jacobian"):
        from .autodiff import differentiate, is_callable_target

        if is_callable_target(v):
            return differentiate(engine, name, args, opts, at)
        if opts:
            raise FormaError(
                at, "E_UNSUPPORTED", f"{name} options apply only to function differentiation."
            )
    if name in ("grad", "hessian", "jacobian"):
        if not isinstance(var, tuple):
            raise FormaError(at, "E_ARG", "Expected a vector of variables.")
        xs = [variable(w, at) for w in var]
        if len(set(xs)) != len(xs):
            raise FormaError(at, "E_ARG", "Derivative variables must be distinct.")
        if name in ("grad", "hessian") and not isinstance(v, Scalar):
            raise FormaError(at, "E_TYPE", f"{name} expects a scalar expression.")
        if name == "jacobian" and (
            not isinstance(v, tuple) or not all(isinstance(item, Scalar) for item in v)
        ):
            raise FormaError(at, "E_TYPE", "jacobian expects a vector of scalar expressions.")

        def row(f):
            return tuple(derivative(f, x, 1, at) for x in xs)

        if name == "grad":
            return row(v)
        return tuple(row(f) for f in (v if name == "jacobian" else row(v)))
    x = variable(var, at)
    if name == "diff":
        return derivative(v, x, integer(more[0], at) if more else 1, at)
    if name == "limit":
        point = term(more[0], at)
        side = opts.get("side", "both")
        if side not in ("left", "right", "both"):
            raise FormaError(at, "E_ARG", "Use left, right or both for side.")
        dirs = {"left": "-", "right": "+", "both": "-+"}[side]
        return _scalar_limit(v, x, more[0], point, dirs, at)
    expr = term(v, at)
    remaining = tuple(g for g in v.guards if x not in g.free_symbols)
    if not more:
        if opts:
            raise FormaError(at, "E_UNSUPPORTED", "Options apply only to definite integrals.")
        result = sp.log(sp.Abs(x)) if expr == 1 / x else sp.integrate(expr, x)
        return scalar(
            result,
            v,
            trace={
                "constant": True,
                "kind": "unresolved" if result.has(sp.Integral) else "symbolic",
            },
            at=at,
        )
    return _definite_integral(engine, v, x, expr, more, opts, remaining, at)


def _definite_integral(engine, v, x, expr, more, opts, remaining, at):
    allowed = {"method", "backend", "atol", "rtol", "steps", "guarantee"}
    if opts.keys() - allowed:
        raise FormaError(at, "E_UNSUPPORTED", "Unsupported definite integral options.")
    method = opts.get("method", "auto")
    backend = opts.get("backend", "auto")
    guarantee = opts.get("guarantee", "none")
    if (
        method not in ("auto", "tanh_sinh", "interval")
        or backend not in ("auto", "mpmath", "forma")
        or guarantee not in ("none", "verified")
    ):
        raise FormaError(at, "E_UNSUPPORTED", "Unsupported quadrature method, backend or guarantee.")
    if method == "interval" and backend == "mpmath":
        raise FormaError(at, "E_UNSUPPORTED", "method interval uses the forma backend.")
    if method == "tanh_sinh" and backend == "forma":
        raise FormaError(at, "E_UNSUPPORTED", "method tanh_sinh uses the mpmath backend.")
    has_controls = any(k in opts for k in ("atol", "rtol", "steps"))
    if has_controls and (method == "tanh_sinh" or backend == "mpmath"):
        raise FormaError(
            at, "E_UNSUPPORTED", "atol, rtol and steps controls apply only to method interval."
        )
    explicit_numeric = method != "auto" or backend != "auto" or has_controls
    if explicit_numeric and engine.mode == "exact":
        raise FormaError(at, "E_MODE", "A numerical quadrature method conflicts with exact.")
    if "steps" in opts and integer(opts["steps"], at) <= 0:
        raise FormaError(at, "E_ARG", "Quadrature step limit must be positive.")
    for key in ("atol", "rtol"):
        if key in opts:
            t = term(opts[key], at)
            if t.free_symbols or t.is_finite is not True or t.is_nonnegative is not True:
                raise FormaError(at, "E_ARG", "Quadrature tolerances must be finite and nonnegative.")

    verified = guarantee == "verified"
    unmet = {"guarantee": "verified", "evidence": "unmet"} if verified else {}
    a_sc, b_sc = more
    a, b = term(a_sc, at), term(b_sc, at)
    request = sp.Integral(expr, (x, a, b))
    closed = not request.free_symbols
    inexact = v.approximate or a_sc.approximate or b_sc.approximate
    cond_endpoints = bool(a_sc.guards or b_sc.guards)
    valid = None
    region = None
    try_exact = engine.mode != "numeric" and not explicit_numeric and not (verified and inexact)
    if (a <= b) is sp.true or (a > b) is sp.true:
        lo, hi = (a, b) if (a <= b) is sp.true else (b, a)
        region = sp.Interval(lo, hi)
        try:
            poles = sp.singularities(expr, x, domain=region)
            if isinstance(poles, sp.FiniteSet):
                for p in poles:
                    if (lo <= p) is sp.true and (p <= hi) is sp.true:
                        dirs = []
                        if p != hi:
                            dirs.append("+")
                        if p != lo:
                            dirs.append("-")
                        for d in dirs or ["+"]:
                            residue = sp.limit((x - p) * expr, x, p, dir=d)
                            if residue.is_zero is False or residue.is_infinite:
                                raise FormaError(
                                    at, "E_DIVERGENT", f"Ordinary integral diverges at {fmt(p)}."
                                )
            if closed and a.is_finite is not False and b.is_finite is not False:
                valid = continuous(expr, x, region, v.guards)
                # Never sample across a domain gap. For a possible improper
                # endpoint, try a finite symbolic integral before rounding.
                if not try_exact and not explicit_numeric and not verified and not valid and lo != hi:
                    try_exact = continuous(expr, x, sp.Interval.open(lo, hi), v.guards)
        except NotImplementedError:
            pass
    budget = engine.session.budget
    if try_exact and effort(expr) <= budget:
        result = request.doit()
        if result.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            raise FormaError(at, "E_DIVERGENT", "Ordinary integral diverges.")
        if result.is_real is False and v.domain != "Complex":
            raise FormaError(at, "E_DOMAIN", "Integral leaves the real domain.")
        if not result.has(sp.Integral):
            if not verified:
                return scalar(
                    result, *more, guards=remaining, trace=trace(engine, expr, "integrate"), at=at
                )
            # Independent Fundamental Theorem of Calculus check on [lo, hi].
            if (
                not inexact
                and not cond_endpoints
                and not remaining
                and closed
                and valid
                and region is not None
            ):
                anti = sp.integrate(expr, x)
                if (
                    not anti.has(sp.Integral)
                    and sp.simplify(anti.diff(x) - expr) == 0
                    and continuous(anti, x, region, v.guards)
                    and sp.simplify((anti.subs(x, b) - anti.subs(x, a)) - result) == 0
                ):
                    extra = {
                        **trace(engine, expr, "integrate"),
                        "guarantee": "verified",
                        "evidence": "checked_exact",
                    }
                    return scalar(result, *more, guards=remaining, trace=extra, at=at)
    reason = "requested" if explicit_numeric else (
        "exact budget exhausted" if effort(expr) > budget else "integral pending"
    )
    use_interval = method == "interval" or (
        method == "auto"
        and backend != "mpmath"
        and (backend == "forma" or verified or has_controls)
    )
    if verified and (method == "tanh_sinh" or backend == "mpmath"):
        return scalar(
            request,
            guards=remaining,
            trace=trace(
                engine,
                expr,
                "tanh_sinh",
                kind="unresolved",
                reason="tanh_sinh does not provide a certified enclosure",
                **unmet,
            ),
            at=at,
        )
    if engine.mode != "exact" and closed and valid:
        if use_interval:
            return _interval_quadrature(
                engine, x, expr, v, a_sc, b_sc, opts, remaining, at, reason, unmet
            )
        f = sp.lambdify(x, expr, "mpmath", dummify=True)
        digits = engine.digits
        with mp.workdps(digits + 12):
            val, err = mp.quad(
                f,
                [mp.mpf(str(a.evalf(digits + 12))), mp.mpf(str(b.evalf(digits + 12)))],
                error=True,
            )
            if not mp.isfinite(val):
                raise FormaError(at, "E_DOMAIN", "Quadrature gave no finite estimate.")
            return scalar(
                sp.Float(str(val), digits),
                trace=trace(
                    engine,
                    expr,
                    "tanh-sinh",
                    kind="approximate",
                    precision=digits,
                    reason=reason if engine.mode == "auto" and method == "auto" else "requested",
                    error={"kind": "estimate", "absolute": str(err)},
                ),
                at=at,
            )
    if verified and (inexact or cond_endpoints or remaining):
        reason = "verification requires exact unconditional inputs"
    elif engine.mode != "exact" and not valid and closed:
        reason = "continuity or domain not established"
    return scalar(
        request,
        guards=remaining,
        trace=trace(
            engine,
            expr,
            "interval" if use_interval else "integrate",
            kind="unresolved",
            reason=reason,
            **unmet,
        ),
        at=at,
    )


def _interval_quadrature(engine, x, expr, v, a_sc, b_sc, opts, remaining, at, reason, unmet):
    digits = engine.digits
    default_steps = 4 * digits + 128
    max_steps = integer(opts.get("steps", default_steps), at)
    has_tol = "atol" in opts or "rtol" in opts
    if has_tol:
        atol_q = _tol_fraction(term(opts.get("atol", scalar(0)), at), digits, at)
        rtol_q = _tol_fraction(term(opts.get("rtol", scalar(0)), at), digits, at)
    else:
        default_tol = Fraction(1, 10 ** (digits + 2))
        atol_q = default_tol
        rtol_q = default_tol
    a, b = term(a_sc, at), term(b_sc, at)
    request = sp.Integral(expr, (x, a, b))
    controls = {
        "backend": "forma",
        "atol": fmt(sp.Rational(atol_q.numerator, atol_q.denominator)),
        "rtol": fmt(sp.Rational(rtol_q.numerator, rtol_q.denominator)),
        "stepLimit": max_steps,
        "stopping": "certified enclosure half width <= atol + rtol * abs(midpoint)",
    }
    if v.approximate or a_sc.approximate or b_sc.approximate or a_sc.guards or b_sc.guards:
        return scalar(
            request,
            guards=remaining,
            trace=trace(
                engine,
                expr,
                "interval",
                kind="unresolved",
                reason="interval quadrature requires exact unconditional inputs",
                **controls,
                **unmet,
            ),
            at=at,
        )
    status, payload = interval_integrate(
        engine, expr, x, a, b, v.guards, atol_q, rtol_q, max_steps, digits, at
    )
    if status == "unresolved":
        ureason, enc_iv, subs = payload
        extra = {"subdivisions": subs}
        if enc_iv is not None:
            lo_sp = sp.Rational(enc_iv.lo.numerator, enc_iv.lo.denominator)
            hi_sp = sp.Rational(enc_iv.hi.numerator, enc_iv.hi.denominator)
            extra["enclosure"] = Interval(lo_sp, hi_sp)
        return scalar(
            request,
            guards=remaining,
            trace=trace(
                engine,
                expr,
                "interval",
                kind="unresolved",
                reason=ureason,
                **controls,
                **extra,
                **unmet,
            ),
            at=at,
        )
    lo_q, hi_q, subs, order, _ = payload
    mid_q = (lo_q + hi_q) / 2
    with mp.workdps(digits + 14):
        mid_mp = mp.mpf(mid_q.numerator) / mp.mpf(mid_q.denominator)
        value = sp.Float(str(mid_mp), digits)
    enclosure_iv, err_info = build_quadrature_report(lo_q, hi_q, value)
    extra = {"guarantee": "verified"} if opts.get("guarantee") == "verified" else {}
    record = trace(
        engine,
        expr,
        "interval",
        kind="approximate",
        precision=digits,
        reason=reason if engine.mode == "auto" and opts.get("method", "auto") == "auto" else "requested",
        **controls,
        subdivisions=subs,
        taylorOrder=order,
        enclosure=enclosure_iv,
        evidence="checked_enclosure",
        error=err_info,
        **extra,
    )
    return scalar(value, guards=remaining, trace=record, at=at)


def continuous(expr, x, region, guards):
    try:
        if region.is_subset(sp.calculus.util.continuous_domain(expr, x, sp.S.Reals)) is not True:
            return False
        for g in guards:
            if g is sp.true:
                continue
            if g.free_symbols != {x} or region.is_subset(g.as_set()) is not True:
                return False
        return True
    except (NotImplementedError, ValueError, TypeError):
        return False


def residual(v, at):
    expr = term(v, at)
    if isinstance(expr, sp.Equality):
        return expr.lhs - expr.rhs
    if expr in (sp.true, sp.false):
        return sp.S.Zero if expr is sp.true else sp.S.One
    if isinstance(expr, sp.Expr):
        return expr
    raise FormaError(at, "E_TYPE", "Expected an equation or a scalar residual.")


def report(values, coverage="complete", reason=None):
    return {
        "values": Collection("set", tuple(values)),
        "coverage": coverage,
        "trace": {
            "method": "solveset",
            "reason": reason,
            "kind": "exact" if coverage == "complete" else "unresolved",
        },
    }


def equations(engine, name, v, arg, options, at):
    explicit_numeric = False
    verified = options.get("guarantee") == "verified"
    unmet = {"guarantee": "verified", "evidence": "unmet"} if verified else {}
    if name == "solve":
        if options and any(
            k not in ("backend", "method") or o != "auto" for k, o in options.items()
        ):
            raise FormaError(at, "E_UNSUPPORTED", "Unsupported equation solver options.")
    else:
        allowed = {"method", "backend", "atol", "rtol", "steps", "guarantee"}
        if options.keys() - allowed:
            raise FormaError(at, "E_UNSUPPORTED", "Unsupported root solver options.")
        method = options.get("method", "auto")
        backend = options.get("backend", "auto")
        guarantee = options.get("guarantee", "none")
        if (
            method not in ("auto", "bisection", "brent", "interval")
            or backend not in ("auto", "mpmath", "forma")
            or guarantee not in ("none", "verified")
        ):
            raise FormaError(at, "E_UNSUPPORTED", "Unsupported root solver method or backend.")
        if method == "interval" and backend == "mpmath":
            raise FormaError(at, "E_UNSUPPORTED", "method interval uses the forma backend.")
        if method in ("bisection", "brent") and backend == "forma":
            raise FormaError(at, "E_UNSUPPORTED", f"method {method} uses the mpmath backend.")
        explicit_numeric = (
            method != "auto"
            or backend != "auto"
            or any(k in options for k in ("atol", "rtol", "steps"))
        )
        if explicit_numeric and engine.mode == "exact":
            raise FormaError(at, "E_MODE", "A numerical root method conflicts with exact.")
        if "steps" in options and integer(options["steps"], at) <= 0:
            raise FormaError(at, "E_ARG", "Root iteration limit must be positive.")
        for key in ("atol", "rtol"):
            if key in options:
                t = term(options[key], at)
                if t.free_symbols or t.is_finite is not True or t.is_nonnegative is not True:
                    raise FormaError(at, "E_ARG", "Root tolerances must be finite and nonnegative.")
    if isinstance(v, tuple):
        if name != "solve":
            raise FormaError(at, "E_ARG", "Supply equations and a vector of distinct variables.")
        from .systems import solve_system

        return solve_system(engine, v, arg, residual, effort, at)
    interval = None
    if isinstance(arg, tuple) and len(arg) == 2 and isinstance(arg[1], Interval):
        arg, interval = arg
    if not isinstance(arg, Scalar) or not arg.term.is_Symbol:
        raise FormaError(at, "E_ARG", "An equation needs an existing symbolic variable.")
    x = arg.term
    expr = residual(v, at)
    domains = {
        "Int": sp.S.Integers,
        "Real": sp.S.Reals,
        "Complex": sp.S.Complexes,
        "Binary": sp.FiniteSet(0, 1),
        "Rat": sp.S.Rationals,
    }
    domain = domains.get(arg.domain)
    if interval:
        if arg.domain in ("Complex", "Imaginary"):
            raise FormaError(at, "E_TYPE", "An interval requires an ordered domain.")
        region = sp.Interval(interval.lo, interval.hi)
        domain = (domain if domain is not None else sp.S.Reals).intersect(region)
    if domain is None:
        raise FormaError(at, "E_TYPE", "Declare the solution domain, e.g. symbol x: Real.")
    if expr.free_symbols - {x}:
        if name == "solve":
            return report([], "unknown", "unresolved parameters")
        return pending(engine, x, expr, v, "unresolved parameters", **unmet)
    if name == "root" and interval and interval.guards:
        return pending(engine, x, expr, v, "conditional interval endpoints", **unmet)
    # An approximate coefficient can disappear during symbolic simplification.
    # Its provenance still rules out an exact witness or nonexistence proof.
    inexact = v.approximate or bool(interval and interval.approximate)
    if name == "root" and inexact and verified:
        return pending(engine, x, expr, v, "verification requires exact inputs", **unmet)
    reason = "requested" if explicit_numeric else "exact budget exhausted"
    if name == "root" and inexact and not explicit_numeric:
        reason = "approximate inputs"
    if (
        not explicit_numeric
        and engine.session.budget >= effort(expr)
        and not (name == "root" and (engine.mode == "numeric" or inexact))
    ):
        solutions = sp.solveset(expr, x, domain=domain)
        if isinstance(solutions, sp.FiniteSet) or solutions is sp.EmptySet:
            values = []
            for t in sorted(solutions, key=sp.default_sort_key):
                conditions = [g.subs(x, t) for g in v.guards]
                if sp.false not in conditions and not t.has(sp.zoo, sp.nan):
                    values.append(
                        scalar(t, guards=conditions, trace=trace(engine, expr, "solveset"), at=at)
                    )
            if name == "solve":
                return report(values)
            if not values:
                raise FormaError(at, "E_NO_ROOT", "No admissible root in the requested domain.")
            if not verified:
                return values[0]
            for chosen_root in values:
                candidate = chosen_root.term
                if (
                    not chosen_root.guards
                    and not chosen_root.approximate
                    and not candidate.free_symbols
                    and domain.contains(candidate) is sp.true
                    and sp.simplify(expr.subs(x, candidate)) == 0
                ):
                    extra = {
                        **chosen_root.trace,
                        "guarantee": "verified",
                        "evidence": "checked_exact",
                    }
                    return scalar(chosen_root.term, chosen_root, trace=extra, at=at)
        if (
            name == "solve"
            and interval is not None
            and arg.domain in ("Int", "Binary")
        ):
            from .roots import solve_integer_interval

            int_res = solve_integer_interval(engine, expr, x, v, interval, arg.domain, at)
            if int_res is not None:
                return int_res
        if name == "solve" and not solutions.has(sp.ConditionSet) and not v.guards:
            return {"values": solutions, "coverage": "complete", "trace": {"method": "solveset"}}
        reason = "symbolic solution pending"
    if name == "solve":
        if interval is not None:
            if arg.domain in ("Int", "Binary"):
                from .roots import solve_integer_interval

                int_res = solve_integer_interval(engine, expr, x, v, interval, arg.domain, at)
                if int_res is not None:
                    return int_res
            elif arg.domain in ("Real", ""):
                from .roots import solve_interval_roots

                iv_res = solve_interval_roots(engine, expr, x, v, interval, at)
                if iv_res is not None:
                    return iv_res
        return report([], "unknown", reason)
    if (
        engine.mode == "exact"
        and interval
        and arg.domain in ("Real", "")
        and not interval.lo.free_symbols
        and not interval.hi.free_symbols
        and not inexact
        and engine.session.budget >= effort(expr)
        and continuous(expr, x, region, v.guards)
        and prove_no_root(engine, expr, x, interval, v.guards, at)
    ):
        raise FormaError(at, "E_NO_ROOT", "No admissible root in the requested domain.")
    if engine.mode == "exact" or not interval or arg.domain not in ("Real", ""):
        return pending(engine, x, expr, v, reason, **unmet)
    if interval.lo.free_symbols or interval.hi.free_symbols:
        return pending(engine, x, expr, v, "numerical root needs concrete endpoints", **unmet)
    if not continuous(expr, x, region, v.guards):
        return pending(engine, x, expr, v, "continuity or domain not established", **unmet)
    if options.get("method", "auto") == "interval" or (
        options.get("method", "auto") == "auto" and options.get("backend", "auto") == "forma"
    ):
        return interval_root(engine, x, expr, v, interval, options, at, reason)
    return bracket_root(engine, x, expr, v, interval, options, at, reason)


def pending(engine, x, expr, v, reason, method="root", **details):
    return scalar(
        sp.Function("root")(expr, x),
        guards=v.guards,
        trace=trace(engine, expr, method, kind="unresolved", reason=reason, **details),
    )


def _inside_interval(value, interval):
    # Check the stored value, which may have rounded across a boundary.
    stored = sp.Rational(value)
    return (interval.lo <= stored) is sp.true and (stored <= interval.hi) is sp.true


def _find_bracket(engine, fn, lo, hi, at):
    """Locate a sign-changing sub-bracket (or exact zero) on an already-verified continuous interval."""
    fa, fb = fn(lo), fn(hi)
    if not (mp.isfinite(fa) and mp.isfinite(fb)):
        return None
    if fa == 0:
        return (lo, lo, fa, fa)
    if fb == 0:
        return (hi, hi, fb, fb)
    if fa * fb < 0:
        return (lo, hi, fa, fb)
    if lo == hi:
        return None
    for slices in (32, 128):
        prev_x, prev_f = lo, fa
        for i in range(1, slices + 1):
            engine.tick(at)
            cur_x = lo + (hi - lo) * mp.mpf(i) / mp.mpf(slices)
            cur_f = fn(cur_x)
            if not mp.isfinite(cur_f):
                return None
            if cur_f == 0:
                return (cur_x, cur_x, cur_f, cur_f)
            if prev_f * cur_f < 0:
                return (prev_x, cur_x, prev_f, cur_f)
            prev_x, prev_f = cur_x, cur_f
    return None


def bracket_root(engine, x, expr, v, interval, options, at, reason):
    digits = engine.digits
    method = options.get("method", "auto")
    use_brent = method == "brent"
    chosen = "brent" if use_brent else "bisection"
    default_steps = 8 * digits + 256
    max_steps = integer(options.get("steps", default_steps), at)
    has_tol = "atol" in options or "rtol" in options
    fn = sp.lambdify(x, expr, "mpmath", dummify=True)
    with mp.workdps(digits + 14):
        if has_tol:
            atol_raw = term(options.get("atol", scalar(0)), at)
            rtol_raw = term(options.get("rtol", scalar(0)), at)
            atol = mp.mpf(str(atol_raw.evalf(digits + 14)))
            rtol = mp.mpf(str(rtol_raw.evalf(digits + 14)))
            if atol < 0 or rtol < 0 or not (mp.isfinite(atol) and mp.isfinite(rtol)):
                raise FormaError(at, "E_ARG", "Root tolerances must be finite and nonnegative.")
        else:
            default_tol = mp.power(10, -digits - 2)
            atol = default_tol
            rtol = default_tol

        lo, hi = [mp.mpf(str(t.evalf(digits + 14))) for t in (interval.lo, interval.hi)]
        controls = {
            "backend": "mpmath",
            "version": mp.__version__,
            "domain": interval,
            "atol": str(atol),
            "rtol": str(rtol),
            "stepLimit": max_steps,
            "stopping": "half width <= atol + rtol * abs(estimate) or zero sample",
        }

        guarantee = options.get("guarantee", "none")
        unmet = {"guarantee": "verified", "evidence": "unmet"} if guarantee == "verified" else {}

        def limited(left, right):
            return pending(
                engine,
                x,
                expr,
                v,
                "iteration limit",
                chosen,
                bracket=tuple(map(str, sorted((left, right)))),
                iterations=max_steps,
                **controls,
                **unmet,
            )

        found = _find_bracket(engine, fn, lo, hi, at)
        if found is None:
            if not v.approximate and prove_no_root(engine, expr, x, interval, v.guards, at):
                raise FormaError(at, "E_NO_ROOT", "No admissible root in the requested domain.")
            return pending(
                engine, x, expr, v, "no sign-changing bracket", chosen, **controls, **unmet
            )
        a, b, fa, fb = found
        iterations = 0
        if a == b:
            root_val = a
        elif use_brent:
            # Van Wijngaarden-Dekker-Brent maintaining a verified sign-changing bracket.
            c, fc = a, fa
            d = e = b - a
            root_val = None
            for step in range(max_steps + 1):
                iterations = step
                if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
                    c, fc = a, fa
                    d = e = b - a
                if abs(fc) < abs(fb):
                    a, b, c = b, c, b
                    fa, fb, fc = fb, fc, fb
                tol = atol + rtol * abs(b)
                xm = (c - b) / 2
                if fb == 0 or abs(xm) <= tol:
                    root_val = b
                    break
                if step == max_steps:
                    return limited(b, c)
                engine.tick(at)
                if abs(e) >= tol and abs(fa) > abs(fb):
                    s = fb / fa
                    if a == c:
                        p = 2 * xm * s
                        q = 1 - s
                    else:
                        q_ratio = fa / fc
                        r_ratio = fb / fc
                        p = s * (2 * xm * q_ratio * (q_ratio - r_ratio) - (b - a) * (r_ratio - 1))
                        q = (q_ratio - 1) * (r_ratio - 1) * (s - 1)
                    if p > 0:
                        q = -q
                    p = abs(p)
                    if 2 * p < min(3 * xm * q - abs(tol * q), abs(e * q)):
                        e = d
                        d = p / q
                    else:
                        d = xm
                        e = d
                else:
                    d = xm
                    e = d
                a, fa = b, fb
                b = b + d if abs(d) > tol else b + (tol if xm > 0 else -tol)
                fb = fn(b)
                if not mp.isfinite(fb):
                    return pending(engine, x, expr, v, "nonfinite sample", chosen, **unmet)
            a, b = (b, c) if b <= c else (c, b)
        else:
            root_val = None
            for step in range(1, max_steps + 1):
                engine.tick(at)
                iterations = step
                mid = (a + b) / 2
                if fa == 0 or fb == 0:
                    mid = a if fa == 0 else b
                    a = b = mid
                    root_val = mid
                    break
                fm = fn(mid)
                if not mp.isfinite(fm):
                    return pending(engine, x, expr, v, "nonfinite sample", chosen, **unmet)
                if fm == 0 or (b - a) / 2 <= atol + rtol * abs(mid):
                    root_val = mid
                    break
                if fa * fm < 0:
                    b, fb = mid, fm
                else:
                    a, fa = mid, fm
            if root_val is None:
                return limited(a, b)
        value = sp.Float(str(root_val), digits)
        if not _inside_interval(value, interval):
            return pending(
                engine,
                x,
                expr,
                v,
                "rounded estimate outside domain",
                chosen,
                bracket=(str(a), str(b)),
                iterations=iterations,
                **controls,
                **unmet,
            )
        residual_value = abs(fn(mp.mpf(value)))
        cert = (
            None
            if v.approximate
            else certify_root_bracket(
                expr,
                x,
                interval,
                a,
                b,
                value,
                residual_value,
                guards=v.guards,
                digits=digits,
            )
        )
        if guarantee == "verified" and cert is None:
            return pending(
                engine,
                x,
                expr,
                v,
                "enclosure certification unavailable",
                chosen,
                guarantee="verified",
                evidence="unmet",
                bracket=(str(a), str(b)),
                iterations=iterations,
                **controls,
            )
        extra = {}
        if cert is not None:
            enclosure_iv, err_info = cert
            extra["enclosure"] = enclosure_iv
            extra["evidence"] = "checked_enclosure"
            if guarantee == "verified":
                extra["guarantee"] = "verified"
        else:
            err_info = {"kind": "observed residual", "value": str(residual_value)}
        record = trace(
            engine,
            expr,
            chosen,
            kind="approximate",
            precision=digits,
            reason=reason if engine.mode == "auto" and method == "auto" else "requested",
            **controls,
            estimate=str(root_val),
            bracket=(str(a), str(b)),
            iterations=iterations,
            tolerance=str(atol),
            error=err_info,
            **extra,
        )
        return scalar(value, trace=record, at=at)


def _tol_fraction(raw, digits, at):
    if isinstance(raw, sp.Rational):
        return Fraction(int(raw.p), int(raw.q))
    r = sp.Rational(raw.evalf(digits + 14))
    if r < 0 or not r.is_finite:
        raise FormaError(at, "E_ARG", "Root tolerances must be finite and nonnegative.")
    return Fraction(int(r.p), int(r.q))


def interval_root(engine, x, expr, v, interval, options, at, reason):
    digits = engine.digits
    default_steps = 8 * digits + 256
    max_steps = integer(options.get("steps", default_steps), at)
    has_tol = "atol" in options or "rtol" in options
    if has_tol:
        atol_q = _tol_fraction(term(options.get("atol", scalar(0)), at), digits, at)
        rtol_q = _tol_fraction(term(options.get("rtol", scalar(0)), at), digits, at)
    else:
        default_tol = Fraction(1, 10 ** (digits + 2))
        atol_q = default_tol
        rtol_q = default_tol
    guarantee = options.get("guarantee", "none")
    unmet = {"guarantee": "verified", "evidence": "unmet"} if guarantee == "verified" else {}
    controls = {
        "backend": "forma",
        "domain": interval,
        "atol": fmt(sp.Rational(atol_q.numerator, atol_q.denominator)),
        "rtol": fmt(sp.Rational(rtol_q.numerator, rtol_q.denominator)),
        "stepLimit": max_steps,
        "stopping": "certified enclosure half width <= atol + rtol * abs(midpoint) or exact zero",
    }
    if v.approximate or interval.approximate:
        return pending(
            engine,
            x,
            expr,
            v,
            "interval method requires exact inputs",
            "interval",
            **controls,
            **unmet,
        )
    status, payload = interval_bisect_root(
        engine, expr, x, interval, v.guards, atol_q, rtol_q, max_steps, digits, at
    )
    if status == "no_root":
        raise FormaError(at, "E_NO_ROOT", "No admissible root in the requested domain.")
    if status == "unresolved":
        ureason, br, iters = payload
        extra = {"iterations": iters}
        if br is not None:
            lo_sp = sp.Rational(br[0].numerator, br[0].denominator)
            hi_sp = sp.Rational(br[1].numerator, br[1].denominator)
            extra["bracket"] = (fmt(lo_sp), fmt(hi_sp))
            extra["enclosure"] = Interval(lo_sp, hi_sp)
        return pending(engine, x, expr, v, ureason, "interval", **controls, **extra, **unmet)
    lo_q, hi_q, out_lo, out_hi, iters, used_bits = payload
    mid_q = (lo_q + hi_q) / 2
    fn = sp.lambdify(x, expr, "mpmath", dummify=True)
    with mp.workdps(digits + 14):
        mid_mp = mp.mpf(mid_q.numerator) / mp.mpf(mid_q.denominator)
        value = sp.Float(str(mid_mp), digits)
        if not _inside_interval(value, interval):
            return pending(
                engine,
                x,
                expr,
                v,
                "rounded estimate outside domain",
                "interval",
                bracket=(str(lo_q), str(hi_q)),
                iterations=iters,
                **controls,
                **unmet,
            )
        residual_value = abs(fn(mp.mpf(value)))
    enclosure_iv, err_info = build_enclosure_report(
        expr,
        x,
        lo_q,
        hi_q,
        out_lo,
        out_hi,
        value,
        str(residual_value),
        v.guards,
        used_bits,
    )
    extra = {"guarantee": "verified"} if guarantee == "verified" else {}
    record = trace(
        engine,
        expr,
        "interval",
        kind="approximate",
        precision=digits,
        reason=reason
        if engine.mode == "auto" and options.get("method", "auto") == "auto"
        else "requested",
        **controls,
        estimate=str(mid_mp),
        bracket=(fmt(enclosure_iv.lo), fmt(enclosure_iv.hi)),
        enclosure=enclosure_iv,
        iterations=iters,
        tolerance=controls["atol"],
        evidence="checked_enclosure",
        error=err_info,
        **extra,
    )
    return scalar(value, trace=record, at=at)
