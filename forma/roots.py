"""Certified multi-root isolation and integer enumeration for bounded solve()."""

from fractions import Fraction

import mpmath as mp
import sympy as sp

from .enclosure import (
    IV,
    EnclosureUnsupported,
    _domain_bounds,
    _to_sp_rational,
    build_enclosure_report,
    eval_interval,
    guards_hold,
)
from .values import Collection, Interval, fmt, scalar


def _guard_at_point(guards, x, pt):
    """Return True if all guards hold at exact pt, False if violated, None if undecided."""
    for g in guards:
        val = g.subs(x, pt)
        if val is sp.false:
            return False
        if val is sp.true:
            continue
        simp = sp.simplify(val)
        if simp is sp.false:
            return False
        if simp is sp.true:
            continue
        return None
    return True


def solve_integer_interval(engine, expr, x, v, interval, domain_name, at):
    """Exactly enumerate integer or binary roots on a bounded concrete interval."""
    if (
        v.approximate
        or interval.approximate
        or interval.guards
        or interval.lo.free_symbols
        or interval.hi.free_symbols
    ):
        return None
    try:
        lo_i = int(sp.ceiling(interval.lo))
        hi_i = int(sp.floor(interval.hi))
    except (TypeError, ValueError):
        return None
    if domain_name == "Binary":
        lo_i = max(lo_i, 0)
        hi_i = min(hi_i, 1)
    count = max(0, hi_i - lo_i + 1)
    if count > 10000:
        return None
    found = []
    for k in range(lo_i, hi_i + 1):
        engine.tick(at)
        pt = sp.Integer(k)
        ok = _guard_at_point(v.guards, x, pt)
        if ok is False:
            continue
        if ok is None:
            return None
        val = expr.subs(x, pt)
        if val.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            continue
        if val == 0:
            is_zero = True
        else:
            simp = sp.simplify(val)
            if simp == 0:
                is_zero = True
            elif simp.is_zero is False:
                is_zero = False
            else:
                try:
                    iv = eval_interval(simp, x, IV(Fraction(0), Fraction(0)), 128)
                    if not iv.contains_zero():
                        is_zero = False
                    else:
                        return None
                except EnclosureUnsupported:
                    return None
        if is_zero:
            found.append(
                scalar(
                    pt,
                    domain=domain_name,
                    trace={
                        "method": "integer_enumeration",
                        "backend": "forma",
                        "kind": "exact",
                        "evidence": "checked_exact",
                    },
                    at=at,
                )
            )
    return {
        "values": Collection("set", tuple(found)),
        "coverage": "complete",
        "trace": {
            "method": "integer_enumeration",
            "backend": "forma",
            "kind": "exact",
            "checkedIntegers": count,
            "evidence": "checked_exact",
        },
    }


def _refine_monotone_bracket(
    engine, expr, dexpr, x, lo: Fraction, hi: Fraction, tol: Fraction, bits: int, at
):
    """Refine a strictly monotone sign-changing bracket via safeguarded Interval Newton + bisection."""
    f_lo = eval_interval(expr, x, IV(lo, lo), bits)
    lo_neg = f_lo.strictly_negative()
    iters = 0
    max_iters = 256
    while hi - lo > tol and iters < max_iters:
        engine.tick(at)
        iters += 1
        mid = (lo + hi) / 2
        # Try safeguarded Interval Newton contraction around mid.
        try:
            f_mid = eval_interval(expr, x, IV(mid, mid), bits)
            df_iv = eval_interval(dexpr, x, IV(lo, hi), bits)
            if not df_iv.contains_zero():
                # Newton image: mid - f(mid) / df([lo, hi]).
                images = [mid - f / d for f in (f_mid.lo, f_mid.hi) for d in (df_iv.lo, df_iv.hi)]
                n_lo, n_hi = min(images), max(images)
                cand_lo = max(lo, n_lo)
                cand_hi = min(hi, n_hi)
                if cand_lo <= cand_hi and (cand_hi - cand_lo) < (hi - lo) * Fraction(3, 4):
                    # Verify tightened bracket still brackets the root cleanly.
                    c_lo_f = eval_interval(expr, x, IV(cand_lo, cand_lo), bits)
                    c_hi_f = eval_interval(expr, x, IV(cand_hi, cand_hi), bits)
                    if (c_lo_f.strictly_negative() and c_hi_f.strictly_positive()) or (
                        c_lo_f.strictly_positive() and c_hi_f.strictly_negative()
                    ):
                        lo, hi = cand_lo, cand_hi
                        lo_neg = c_lo_f.strictly_negative()
                        continue
        except (EnclosureUnsupported, ZeroDivisionError):
            pass
        # Fallback: exact rational bisection.
        f_mid = eval_interval(expr, x, IV(mid, mid), bits)
        if f_mid.contains_zero():
            if sp.simplify(expr.subs(x, _to_sp_rational(mid))) == 0:
                return mid, mid, iters
            # Increase working bits to resolve sign near root.
            bits = min(bits * 2, 1024)
            f_mid = eval_interval(expr, x, IV(mid, mid), bits)
            if f_mid.contains_zero():
                break
        mid_neg = f_mid.strictly_negative()
        if mid_neg == lo_neg:
            lo = mid
        else:
            hi = mid
    return lo, hi, iters


def solve_interval_roots(engine, expr, x, v, interval, at):
    """Isolate and certify all real roots of expr = 0 on a concrete exact interval."""
    from .calculus import continuous, report

    if (
        v.approximate
        or interval.approximate
        or interval.guards
        or interval.lo.free_symbols
        or interval.hi.free_symbols
        or expr.has(sp.Float)
    ):
        return None
    region = sp.Interval(interval.lo, interval.hi)
    if not continuous(expr, x, region, v.guards):
        return None
    digits = engine.digits
    bits = max(128, int(digits * 4) + 64)
    try:
        (out_lo, out_hi), (in_lo, in_hi) = _domain_bounds(interval, x, bits)
        # Ensure expression is interval-evaluable on the domain.
        eval_interval(expr, x, IV(out_lo, out_hi), bits)
    except EnclosureUnsupported:
        return None

    dexpr = sp.diff(expr, x)
    d2expr = sp.diff(dexpr, x)
    exact_cache = {}

    def is_exact_zero(q: Fraction) -> bool:
        if q in exact_cache:
            return exact_cache[q]
        try:
            iv = eval_interval(expr, x, IV(q, q), bits)
            if not iv.contains_zero():
                exact_cache[q] = False
                return False
        except EnclosureUnsupported:
            pass
        res = sp.simplify(expr.subs(x, _to_sp_rational(q))) == 0
        exact_cache[q] = res
        return res

    def is_exact_deriv_zero(q: Fraction) -> bool:
        try:
            iv = eval_interval(dexpr, x, IV(q, q), bits)
            if not iv.contains_zero():
                return False
        except EnclosureUnsupported:
            pass
        return sp.simplify(dexpr.subs(x, _to_sp_rational(q))) == 0

    exact_roots = set()
    bracketed = []
    unresolved = []

    def record_exact(pt):
        if in_lo <= pt <= in_hi:
            exact_roots.add(pt)
            return
        # A rational root inside an endpoint enclosure may still be in the domain.
        contains = region.contains(_to_sp_rational(pt))
        if contains is sp.true:
            exact_roots.add(pt)
        elif contains is not sp.false:
            unresolved.append((pt, pt))

    if out_lo == out_hi:
        if is_exact_zero(out_lo) and guards_hold(v.guards, x, IV(out_lo, out_lo), bits):
            exact_roots.add(out_lo)
        nodes = 1
    else:
        stack = [(out_lo, out_hi, 0)]
        nodes = 0
        max_nodes = 512
        max_depth = 36
        while stack:
            lo, hi, depth = stack.pop()
            engine.tick(at)
            nodes += 1
            iv = IV(lo, hi)
            try:
                f_iv = eval_interval(expr, x, iv, bits)
            except EnclosureUnsupported:
                if depth < max_depth and nodes < max_nodes:
                    mid = (lo + hi) / 2
                    stack.append((mid, hi, depth + 1))
                    stack.append((lo, mid, depth + 1))
                else:
                    unresolved.append((lo, hi))
                continue
            if not f_iv.contains_zero():
                continue
            if not guards_hold(v.guards, x, iv, bits):
                if depth < max_depth and nodes < max_nodes:
                    mid = (lo + hi) / 2
                    stack.append((mid, hi, depth + 1))
                    stack.append((lo, mid, depth + 1))
                else:
                    unresolved.append((lo, hi))
                continue
            try:
                df_iv = eval_interval(dexpr, x, iv, bits)
            except EnclosureUnsupported:
                df_iv = None

            if df_iv is not None and not df_iv.contains_zero():
                f_lo = eval_interval(expr, x, IV(lo, lo), bits)
                f_hi = eval_interval(expr, x, IV(hi, hi), bits)
                if f_lo.contains_zero() and is_exact_zero(lo):
                    record_exact(lo)
                    continue
                if f_hi.contains_zero() and is_exact_zero(hi):
                    record_exact(hi)
                    continue
                if (f_lo.strictly_positive() and f_hi.strictly_positive()) or (
                    f_lo.strictly_negative() and f_hi.strictly_negative()
                ):
                    continue
                if (f_lo.strictly_negative() and f_hi.strictly_positive()) or (
                    f_lo.strictly_positive() and f_hi.strictly_negative()
                ):
                    if in_lo <= lo and hi <= in_hi:
                        bracketed.append((lo, hi))
                        continue
                    # Straddles irrational endpoint sliver: bisect further.
                    if depth < max_depth and nodes < max_nodes:
                        mid = (lo + hi) / 2
                        stack.append((mid, hi, depth + 1))
                        stack.append((lo, mid, depth + 1))
                    else:
                        unresolved.append((lo, hi))
                    continue
                # Endpoint nearly zero (not exact rational): split asymmetrically to move off root.
                if depth < max_depth and nodes < max_nodes:
                    split = (
                        lo + (hi - lo) * Fraction(1, 3)
                        if f_lo.contains_zero()
                        else lo + (hi - lo) * Fraction(2, 3)
                    )
                    stack.append((split, hi, depth + 1))
                    stack.append((lo, split, depth + 1))
                else:
                    unresolved.append((lo, hi))
                continue

            # Not yet strictly monotone: check strict convexity/concavity with an exact tangent zero.
            try:
                d2_iv = eval_interval(d2expr, x, iv, bits)
            except EnclosureUnsupported:
                d2_iv = None
            if d2_iv is not None and not d2_iv.contains_zero():
                mid = (lo + hi) / 2
                tangent_pt = None
                for pt in (lo, mid, hi):
                    if is_exact_zero(pt) and is_exact_deriv_zero(pt):
                        tangent_pt = pt
                        break
                if tangent_pt is not None:
                    record_exact(tangent_pt)
                    continue

            if depth < max_depth and nodes < max_nodes:
                mid = (lo + hi) / 2
                stack.append((mid, hi, depth + 1))
                stack.append((lo, mid, depth + 1))
            else:
                unresolved.append((lo, hi))

    # Case 1: Certified empty set (valid even in exact mode!).
    if not unresolved and not exact_roots and not bracketed:
        return {
            "values": Collection("set", ()),
            "coverage": "complete",
            "trace": {
                "method": "interval_isolation",
                "backend": "forma",
                "kind": "exact",
                "evidence": "checked_nonexistence",
                "subdivisions": nodes,
            },
        }

    # Case 2: Only exact rational roots found (valid even in exact mode!).
    if not unresolved and not bracketed:
        vals = [
            scalar(
                _to_sp_rational(q),
                trace={
                    "method": "interval_isolation",
                    "backend": "forma",
                    "kind": "exact",
                    "evidence": "checked_exact",
                },
                at=at,
            )
            for q in sorted(exact_roots)
        ]
        return {
            "values": Collection("set", tuple(vals)),
            "coverage": "complete",
            "trace": {
                "method": "interval_isolation",
                "backend": "forma",
                "kind": "exact",
                "evidence": "checked_exact",
                "subdivisions": nodes,
            },
        }

    # Case 3: Irrational isolated roots require approximate enclosures; forbid in exact mode.
    if engine.mode == "exact":
        return report([], "unknown", "exact mode forbids approximate root enclosures")

    tol = Fraction(1, 10 ** (digits + 2))
    fn = sp.lambdify(x, expr, "mpmath", dummify=True)
    isolated_entries = []
    for q in exact_roots:
        isolated_entries.append(
            (
                q,
                scalar(
                    _to_sp_rational(q),
                    trace={
                        "method": "interval_isolation",
                        "backend": "forma",
                        "kind": "exact",
                        "evidence": "checked_exact",
                    },
                    at=at,
                ),
            )
        )

    for blo, bhi in sorted(bracketed):
        rlo, rhi, iters = _refine_monotone_bracket(engine, expr, dexpr, x, blo, bhi, tol, bits, at)
        if rlo == rhi:
            isolated_entries.append(
                (
                    rlo,
                    scalar(
                        _to_sp_rational(rlo),
                        trace={
                            "method": "interval_isolation",
                            "backend": "forma",
                            "kind": "exact",
                            "evidence": "checked_exact",
                        },
                        at=at,
                    ),
                )
            )
            continue
        mid_q = (rlo + rhi) / 2
        with mp.workdps(digits + 14):
            mid_mp = mp.mpf(mid_q.numerator) / mp.mpf(mid_q.denominator)
            value = sp.Float(str(mid_mp), digits)
            stored = Fraction(sp.Rational(value))
            if not in_lo <= stored <= in_hi or not guards_hold(
                v.guards, x, IV(stored, stored), bits
            ):
                unresolved.append((rlo, rhi))
                continue
            residual_val = abs(fn(mp.mpf(value)))
        enclosure_iv, err_info = build_enclosure_report(
            expr, x, rlo, rhi, out_lo, out_hi, value, str(residual_val), v.guards, bits
        )
        root_trace = {
            "method": "interval_isolation",
            "backend": "forma",
            "kind": "approximate",
            "precision": digits,
            "domain": interval,
            "bracket": (fmt(enclosure_iv.lo), fmt(enclosure_iv.hi)),
            "enclosure": enclosure_iv,
            "iterations": iters,
            "evidence": "checked_enclosure",
            "error": err_info,
        }
        isolated_entries.append((mid_q, scalar(value, trace=root_trace, at=at)))

    isolated_entries.sort(key=lambda pair: pair[0])
    values = tuple(val for _, val in isolated_entries)
    if not unresolved:
        coverage = "complete"
        kind = "approximate" if any(val.approximate for val in values) else "exact"
        evidence = "checked_enclosure"
    elif values:
        coverage = "partial"
        kind = "approximate"
        evidence = "partial_enclosure"
    else:
        coverage = "unknown"
        kind = "unresolved"
        evidence = None
    trace_info = {
        "method": "interval_isolation",
        "backend": "forma",
        "kind": kind,
        "subdivisions": nodes,
        "isolatedCount": len(values),
        "evidence": evidence,
    }
    if unresolved:
        trace_info["unresolvedIntervals"] = tuple(
            Interval(_to_sp_rational(a), _to_sp_rational(b)) for a, b in unresolved
        )
    return {
        "values": Collection("set", values),
        "coverage": coverage,
        "trace": trace_info,
    }
