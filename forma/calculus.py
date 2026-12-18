"""Symbolic calculus, exact solution sets and bounded numerical fallback."""

import mpmath as mp
import sympy as sp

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


def derivative(v, x, order, at):
    if order < 0:
        raise FormaError(at, "E_DOMAIN", "Derivative order must be nonnegative.")
    if order == 0:
        return v
    expr = term(v, at)
    guards = []
    for node in expr.atoms(sp.Abs):
        if node.has(x):
            guards.append(sp.Ne(node.args[0], 0))
    result = expr.diff(x, order)
    den = result.as_numer_denom()[1]
    if den.has(x):
        guards.append(sp.Ne(den, 0))
    return scalar(result, v, guards=guards, at=at)


def calculate(engine, name, args, opts, at):
    v, var, *more = args
    if name in ("grad", "hessian", "jacobian"):
        if not isinstance(var, tuple):
            raise FormaError(at, "E_ARG", "Expected a vector of variables.")
        xs = [variable(w, at) for w in var]
        if len(set(xs)) != len(xs):
            raise FormaError(at, "E_ARG", "Derivative variables must be distinct.")

        def row(f):
            return tuple(derivative(f, x, 1, at) for x in xs)

        if name == "grad":
            return row(v)
        return tuple(row(f) for f in (v if name == "jacobian" else row(v)))
    x = variable(var, at)
    if name == "diff":
        return derivative(v, x, integer(more[0], at) if more else 1, at)
    expr = term(v, at)
    remaining = tuple(g for g in v.guards if x not in g.free_symbols)
    if name == "limit":
        point = term(more[0], at)
        side = opts.get("side", "both")
        if side not in ("left", "right", "both"):
            raise FormaError(at, "E_ARG", "Use left, right or both for side.")
        dirs = {"left": "-", "right": "+", "both": "-+"}[side]
        results = [sp.limit(expr, x, point, dir=d) for d in dirs]
        if len(results) > 1 and results[0] != results[1]:
            raise FormaError(at, "E_DOMAIN", "One-sided limits disagree.")
        return scalar(results[0], more[0], guards=remaining, at=at)
    if not more:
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
    a, b = (term(z, at) for z in more)
    request = sp.Integral(expr, (x, a, b))
    closed = not request.free_symbols
    valid = None
    try_exact = engine.mode != "numeric"
    if (a <= b) is sp.true or (a > b) is sp.true:
        lo, hi = (a, b) if (a <= b) is sp.true else (b, a)
        region = sp.Interval(lo, hi)
        try:
            poles = sp.singularities(expr, x, domain=region)
            if isinstance(poles, sp.FiniteSet):
                for p in poles:
                    if (lo <= p) is sp.true and (p <= hi) is sp.true:
                        residue = sp.limit((x - p) * expr, x, p, dir="-" if p == hi else "+")
                        if residue.is_zero is False or residue.is_infinite:
                            raise FormaError(
                                at, "E_DIVERGENT", f"Ordinary integral diverges at {fmt(p)}."
                            )
            if closed:
                valid = continuous(expr, x, region, v.guards)
                # Never sample across a domain gap. For a possible improper
                # endpoint, try a finite symbolic integral before rounding.
                if not try_exact and not valid and lo != hi:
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
            return scalar(
                result, *more, guards=remaining, trace=trace(engine, expr, "integrate"), at=at
            )
    reason = "exact budget exhausted" if effort(expr) > budget else "integral pending"
    if engine.mode != "exact" and closed and valid:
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
                    reason=reason if engine.mode == "auto" else "requested",
                    error={"kind": "estimate", "absolute": str(err)},
                ),
                at=at,
            )
    return scalar(
        request,
        guards=remaining,
        trace=trace(engine, expr, "integrate", kind="unresolved", reason=reason),
        at=at,
    )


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
    if options and any(k not in ("backend", "method") or o != "auto" for k, o in options.items()):
        raise FormaError(at, "E_UNSUPPORTED", "Unsupported equation solver options.")
    if isinstance(v, tuple):
        if name != "solve" or not isinstance(arg, tuple) or not arg:
            raise FormaError(at, "E_ARG", "Supply equations and a vector of distinct variables.")
        xs = [term(i, at) for i in arg]
        if len(set(xs)) != len(xs) or not all(t.is_Symbol for t in xs):
            raise FormaError(at, "E_ARG", "System variables must be distinct symbols.")
        exprs = [residual(e, at) for e in v]
        if any(not e.is_polynomial(*xs) or sp.Poly(e, *xs).total_degree() > 1 for e in exprs):
            return report([], "unknown", "only linear systems are supported")
        if any(e.free_symbols - set(xs) for e in exprs):
            return report([], "unknown", "unresolved parameters")
        solutions = sp.linsolve(exprs, xs)
        rows = []
        for row in solutions:
            if row.free_symbols:
                return report([], "unknown", "parametric family")
            if any(
                (q.domain == "Real" and r.is_real is not True)
                or (q.domain == "Int" and r.is_integer is not True)
                for q, r in zip(arg, row)
            ):
                continue
            if all(g.subs(dict(zip(xs, row))) is sp.true for e in v for g in e.guards):
                rows.append(tuple(map(scalar, row)))
        return report(rows)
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
        return pending(engine, x, expr, v, "unresolved parameters")
    reason = "exact budget exhausted"
    if engine.session.budget >= effort(expr) and not (engine.mode == "numeric" and name == "root"):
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
            return values[0]
        if name == "solve" and not solutions.has(sp.ConditionSet) and not v.guards:
            return {"values": solutions, "coverage": "complete", "trace": {"method": "solveset"}}
        reason = "symbolic solution pending"
    if name == "solve":
        return report([], "unknown", reason)
    if engine.mode == "exact" or not interval or arg.domain not in ("Real", ""):
        return pending(engine, x, expr, v, reason)
    if not continuous(expr, x, region, v.guards):
        return pending(engine, x, expr, v, "continuity or domain not established")
    return bisect(engine, x, expr, v, interval, at, reason)


def pending(engine, x, expr, v, reason):
    return scalar(
        sp.Function("root")(expr, x),
        guards=v.guards,
        trace=trace(engine, expr, "root", kind="unresolved", reason=reason),
    )


def bisect(engine, x, expr, v, interval, at, reason):
    digits = engine.digits
    fn = sp.lambdify(x, expr, "mpmath", dummify=True)
    with mp.workdps(digits + 14):
        a, b = [mp.mpf(str(t.evalf(digits + 14))) for t in (interval.lo, interval.hi)]
        fa, fb = fn(a), fn(b)
        if not (mp.isfinite(fa) and mp.isfinite(fb)) or fa * fb > 0:
            return pending(engine, x, expr, v, "no sign-changing bracket")
        tol = mp.power(10, -digits - 2)
        for _ in range(8 * digits + 256):
            engine.tick(at)
            mid = (a + b) / 2
            if fa == 0 or fb == 0:
                mid = a if fa == 0 else b
                a = b = mid
                break
            fm = fn(mid)
            if not mp.isfinite(fm):
                return pending(engine, x, expr, v, "nonfinite sample")
            if fm == 0 or (b - a) / 2 <= tol * (1 + abs(mid)):
                break
            if fa * fm < 0:
                b, fb = mid, fm
            else:
                a, fa = mid, fm
        else:
            return pending(engine, x, expr, v, "iteration limit")
        value = sp.Float(str(mid), digits)
        residual_value = abs(fn(mp.mpf(str(value))))
        record = trace(
            engine,
            expr,
            "bisection",
            kind="approximate",
            precision=digits,
            reason=reason if engine.mode == "auto" else "requested",
            domain=interval,
            bracket=(str(a), str(b)),
            stopping="half width <= tolerance * (1 + abs(midpoint)) or zero sample",
            tolerance=str(tol),
            error={"kind": "observed residual", "value": str(residual_value)},
        )
        return scalar(value, trace=record, at=at)
