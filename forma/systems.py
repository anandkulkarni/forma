"""Exact symbolic solvers for linear, binary, polynomial, and rational equation systems."""

from itertools import product

import sympy as sp
from sympy.polys.polyerrors import UnsolvableFactorError

from .syntax import FormaError
from .values import Collection, scalar, term

MAX_POLY_VARS = 5
MAX_POLY_DEGREE = 6
MAX_BINARY_VARS = 12


def _report(values, coverage="complete", reason=None, method="solveset", **extra):
    trace = {
        "method": method,
        "reason": reason,
        "kind": "exact" if coverage == "complete" else "unresolved",
        **extra,
    }
    return {
        "values": Collection("set", tuple(values)),
        "coverage": coverage,
        "trace": trace,
    }


def _check_domain(domain, val):
    """Return True/False for exact membership, None if undecided, or 'needs_annotation'."""
    if val.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.CRootOf, sp.RootOf) or val.free_symbols:
        return None
    if domain == "Complex":
        return True
    if domain == "Real":
        if val.is_real is True:
            return True
        if val.is_real is False:
            return False
        im_part = sp.simplify(sp.im(val))
        if im_part == 0:
            return True
        if im_part.is_zero is False or (not im_part.free_symbols and im_part != 0):
            return False
        return None
    if domain == "Imaginary":
        if val.is_imaginary is True or val == 0:
            return True
        re_part = sp.simplify(sp.re(val))
        if re_part == 0:
            return True
        if re_part.is_zero is False or (not re_part.free_symbols and re_part != 0):
            return False
        return None
    if domain == "Int":
        if val.is_integer is True:
            return True
        if val.is_integer is False or val.is_real is False:
            return False
        return None
    if domain == "Rat":
        if val.is_rational is True:
            return True
        if val.is_rational is False or val.is_real is False:
            return False
        return None
    if domain == "Binary":
        if val in (sp.S.Zero, sp.S.One):
            return True
        if val.is_number:
            return False
        return None
    # Unannotated symbol: accept real values; require explicit domain if nonreal roots arise.
    real_ok = _check_domain("Real", val)
    if real_ok is True:
        return True
    if real_ok is False:
        return "needs_annotation"
    return None


def _verify_candidate(row, xs, arg, eq_scalars, raw_exprs, extra_guards, at):
    """Independently check domain membership, guards, and original equations for one candidate."""
    simp = []
    for val in row:
        if val.has(sp.CRootOf, sp.RootOf, sp.nan, sp.zoo, sp.oo, -sp.oo) or val.free_symbols:
            return ("unknown", None)
        simp.append(sp.simplify(val))
    for q, val in zip(arg, simp):
        ok = _check_domain(q.domain, val)
        if ok == "needs_annotation":
            raise FormaError(
                at,
                "E_TYPE",
                "Declare variable domains (e.g. Real or Complex) for systems with nonreal solutions.",
            )
        if ok is None:
            return ("unknown", None)
        if ok is False:
            return ("reject", None)
    subs = dict(zip(xs, simp))
    all_guards = (*extra_guards, *(g for e in eq_scalars for g in e.guards))
    for g in all_guards:
        ev = g.subs(subs)
        if ev is sp.false:
            return ("reject", None)
        if ev is not sp.true:
            ev = sp.simplify(ev)
            if ev is sp.false:
                return ("reject", None)
            if ev is not sp.true:
                return ("unknown", None)
    for expr in raw_exprs:
        try:
            res = sp.simplify(expr.subs(subs))
        except (ZeroDivisionError, ValueError, TypeError):
            return ("reject", None)
        if res.has(sp.nan, sp.zoo):
            return ("reject", None)
        if res != 0:
            return ("reject", None)
    return ("accept", tuple(simp))


def _wrap_rows(accepted, arg, at):
    unique = []
    seen = set()
    for row in sorted(accepted, key=sp.default_sort_key):
        if row not in seen:
            seen.add(row)
            unique.append(
                tuple(
                    scalar(
                        val,
                        domain="Complex" if q.domain == "Complex" else "",
                        at=at,
                    )
                    for q, val in zip(arg, row)
                )
            )
    return unique


def solve_system(engine, eq_scalars, arg, residual_fn, effort_fn, at):
    """Solve a finite system of equations in a vector of distinct symbolic variables."""
    if not isinstance(arg, tuple) or not arg:
        raise FormaError(at, "E_ARG", "Supply equations and a vector of distinct variables.")
    xs = [term(i, at) for i in arg]
    if len(set(xs)) != len(xs) or not all(t.is_Symbol for t in xs):
        raise FormaError(at, "E_ARG", "System variables must be distinct symbols.")
    if not eq_scalars:
        return _report([], "unknown", "empty equation system")
    exprs = [residual_fn(e, at) for e in eq_scalars]
    if any(e.approximate for e in eq_scalars):
        return _report([], "unknown", "approximate system coefficients")
    if any(e.free_symbols - set(xs) for e in exprs):
        return _report([], "unknown", "unresolved parameters")
    total_effort = 1 + sum(effort_fn(e) - 1 for e in exprs)
    if engine.session.budget < total_effort:
        return _report([], "unknown", "exact budget exhausted")

    # Route 1: Exhaustive finite enumeration when every unknown is Binary.
    if all(q.domain == "Binary" for q in arg) and len(xs) <= MAX_BINARY_VARS:
        accepted = []
        for bits in product((sp.S.Zero, sp.S.One), repeat=len(xs)):
            engine.tick(at)
            status, verified = _verify_candidate(bits, xs, arg, eq_scalars, exprs, (), at)
            if status == "unknown":
                return _report([], "unknown", "undecided binary guard", method="binary_enumeration")
            if status == "accept":
                accepted.append(verified)
        return _report(_wrap_rows(accepted, arg, at), "complete", method="binary_enumeration")

    # Route 2: Exact linear system via linsolve.
    if all(e.is_polynomial(*xs) and sp.Poly(e, *xs).total_degree() <= 1 for e in exprs):
        solutions = sp.linsolve(exprs, xs)
        accepted = []
        for row in solutions:
            if row.free_symbols:
                return _report([], "unknown", "parametric family", method="linsolve")
            status, verified = _verify_candidate(row, xs, arg, eq_scalars, exprs, (), at)
            if status == "unknown":
                return _report([], "unknown", "undecided linear domain or guard", method="linsolve")
            if status == "accept":
                accepted.append(verified)
        return _report(_wrap_rows(accepted, arg, at), "complete", method="linsolve")

    # Route 3: Exact rational / polynomial system via lex Gröbner basis.
    polys = []
    extra_guards = []
    for e in exprs:
        num, den = sp.fraction(sp.together(e))
        if not (num.is_polynomial(*xs) and den.is_polynomial(*xs)):
            return _report([], "unknown", "nonlinear transcendental system")
        polys.append(sp.expand(num))
        if den != 1 and den.free_symbols:
            extra_guards.append(sp.Ne(den, 0))
    if len(xs) > MAX_POLY_VARS:
        return _report([], "unknown", "polynomial system exceeds variable limit", method="groebner")
    max_deg = max(sp.Poly(p, *xs).total_degree() for p in polys)
    if max_deg > MAX_POLY_DEGREE:
        return _report([], "unknown", "polynomial system exceeds degree limit", method="groebner")
    try:
        basis = sp.groebner(polys, *xs, order="lex")
    except (sp.PolynomialError, NotImplementedError, ValueError):
        return _report([], "unknown", "Gröbner basis unavailable", method="groebner")
    if list(basis) == [sp.S.One]:
        return _report([], "complete", method="groebner", evidence="nullstellensatz")
    if basis.is_zero_dimensional is not True:
        return _report([], "unknown", "positive-dimensional algebraic system", method="groebner")
    try:
        # Otherwise factors without radical formulas can silently lose all their roots.
        raw_sols = sp.solve_poly_system(basis, *xs, strict=True)
    except (NotImplementedError, sp.PolynomialError, UnsolvableFactorError, ValueError):
        return _report([], "unknown", "unresolvable algebraic roots", method="groebner")
    if raw_sols is None:
        return _report([], "unknown", "unresolvable algebraic roots", method="groebner")
    accepted = []
    for row in raw_sols:
        engine.tick(at)
        status, verified = _verify_candidate(row, xs, arg, eq_scalars, exprs, extra_guards, at)
        if status == "unknown":
            return _report([], "unknown", "undecided algebraic root or guard", method="groebner")
        if status == "accept":
            accepted.append(verified)
    return _report(_wrap_rows(accepted, arg, at), "complete", method="groebner", dimension=0)
