"""Pure exact-rational outward-rounded interval arithmetic for certified enclosures."""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import sympy as sp

from .values import Interval, scalar


class EnclosureUnsupported(Exception):
    """Raised when an expression or domain cannot be rigorously enclosed."""


@dataclass(frozen=True)
class IV:
    """Closed interval [lo, hi] with exact rational endpoints."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError(f"Empty interval: [{self.lo}, {self.hi}]")

    def contains_zero(self):
        return self.lo <= 0 <= self.hi

    def strictly_positive(self):
        return self.lo > 0

    def strictly_negative(self):
        return self.hi < 0


def _floor_sig(q: Fraction, bits: int) -> Fraction:
    if q == 0:
        return Fraction(0)
    n, d = q.numerator, q.denominator
    if max(abs(n).bit_length(), d.bit_length()) <= bits + 8:
        return q
    exp = abs(n).bit_length() - d.bit_length()
    shift = bits - exp
    if shift >= 0:
        return Fraction((n << shift) // d, 1 << shift)
    scale = d << (-shift)
    return Fraction((n // scale) << (-shift), 1)


def _ceil_sig(q: Fraction, bits: int) -> Fraction:
    if q == 0:
        return Fraction(0)
    n, d = q.numerator, q.denominator
    if max(abs(n).bit_length(), d.bit_length()) <= bits + 8:
        return q
    exp = abs(n).bit_length() - d.bit_length()
    shift = bits - exp
    if shift >= 0:
        return Fraction(-((-n << shift) // d), 1 << shift)
    scale = d << (-shift)
    return Fraction((-((-n) // scale)) << (-shift), 1)


def _round_out(lo: Fraction, hi: Fraction, bits: int) -> IV:
    return IV(_floor_sig(lo, bits), _ceil_sig(hi, bits))


def _iv_add(a: IV, b: IV, bits: int) -> IV:
    return _round_out(a.lo + b.lo, a.hi + b.hi, bits)


def _iv_sub(a: IV, b: IV, bits: int) -> IV:
    return _round_out(a.lo - b.hi, a.hi - b.lo, bits)


def _iv_neg(a: IV) -> IV:
    return IV(-a.hi, -a.lo)


def _iv_mul(a: IV, b: IV, bits: int) -> IV:
    products = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    return _round_out(min(products), max(products), bits)


def _iv_inv(a: IV, bits: int) -> IV:
    if a.contains_zero():
        raise EnclosureUnsupported("division by interval containing zero")
    return _round_out(Fraction(1) / a.hi, Fraction(1) / a.lo, bits)


def _iv_div(a: IV, b: IV, bits: int) -> IV:
    return _iv_mul(a, _iv_inv(b, bits + 8), bits)


def _iv_abs(a: IV) -> IV:
    if a.lo >= 0:
        return a
    if a.hi <= 0:
        return IV(-a.hi, -a.lo)
    return IV(Fraction(0), max(-a.lo, a.hi))


def _pow_pos_int(x: IV, n: int, bits: int) -> IV:
    """Monotonic positive integer power on a nonnegative interval."""
    wbits = bits + max(8, n.bit_length() + 4)
    result = IV(Fraction(1), Fraction(1))
    base = x
    k = n
    while k > 0:
        if k & 1:
            result = _iv_mul(result, base, wbits)
        k >>= 1
        if k:
            base = _iv_mul(base, base, wbits)
    return _round_out(result.lo, result.hi, bits)


def _iv_pow_int(a: IV, n: int, bits: int) -> IV:
    if abs(n) > 4096:
        raise EnclosureUnsupported("integer exponent too large for interval enclosure")
    if n == 0:
        if a.contains_zero():
            raise EnclosureUnsupported("0^0 indeterminate")
        return IV(Fraction(1), Fraction(1))
    if n < 0:
        if a.contains_zero():
            raise EnclosureUnsupported("negative power on interval containing zero")
        return _iv_inv(_iv_pow_int(a, -n, bits + 8), bits)
    if n == 1:
        return a
    if n % 2 == 0:
        if a.lo >= 0:
            return _pow_pos_int(a, n, bits)
        if a.hi <= 0:
            return _pow_pos_int(IV(-a.hi, -a.lo), n, bits)
        top = max(-a.lo, a.hi)
        hi = _pow_pos_int(IV(top, top), n, bits).hi
        return IV(Fraction(0), hi)
    # Odd positive power: strictly increasing on R.
    lo_iv = (
        _pow_pos_int(IV(a.lo, a.lo), n, bits)
        if a.lo >= 0
        else _iv_neg(_pow_pos_int(IV(-a.lo, -a.lo), n, bits))
    )
    hi_iv = (
        _pow_pos_int(IV(a.hi, a.hi), n, bits)
        if a.hi >= 0
        else _iv_neg(_pow_pos_int(IV(-a.hi, -a.hi), n, bits))
    )
    return _round_out(lo_iv.lo, hi_iv.hi, bits)


def _sqrt_point(q: Fraction, bits: int) -> IV:
    if q < 0:
        raise EnclosureUnsupported("square root of negative value")
    if q == 0:
        return IV(Fraction(0), Fraction(0))
    n, d = q.numerator, q.denominator
    exp_q = n.bit_length() - d.bit_length()
    shift = bits - (exp_q // 2) + 2
    if shift >= 0:
        two_s = 2 * shift
        m_lo = (n << two_s) // d
        r_lo = math.isqrt(m_lo)
        lo = Fraction(r_lo, 1 << shift)
        m_hi = -((-n << two_s) // d)
        r_hi = math.isqrt(m_hi)
        if r_hi * r_hi < m_hi:
            r_hi += 1
        hi = Fraction(r_hi, 1 << shift)
        return IV(lo, hi)
    t = -shift
    scale = d << (2 * t)
    m_lo = n // scale
    r_lo = math.isqrt(m_lo)
    lo = Fraction(r_lo << t, 1)
    m_hi = -((-n) // scale)
    r_hi = math.isqrt(m_hi)
    if r_hi * r_hi < m_hi:
        r_hi += 1
    hi = Fraction(r_hi << t, 1)
    return IV(lo, hi)


def _iv_sqrt(a: IV, bits: int) -> IV:
    if a.lo < 0:
        raise EnclosureUnsupported("square root on interval containing negative values")
    if a.lo == a.hi:
        return _sqrt_point(a.lo, bits)
    return IV(_sqrt_point(a.lo, bits).lo, _sqrt_point(a.hi, bits).hi)


def _atan_point_reduced(u: Fraction, bits: int) -> IV:
    """Rigorous enclosure of atan(u) for |u| <= 1/4 via alternating Taylor series."""
    if u == 0:
        return IV(Fraction(0), Fraction(0))
    if abs(u) > Fraction(1, 4):
        raise ValueError("atan_point_reduced requires |u| <= 1/4")
    wbits = bits + 24
    u_iv = IV(u, u)
    u2_iv = _iv_mul(u_iv, u_iv, wbits)
    abs_u = abs(u)
    u2_hi = _ceil_sig(abs_u * abs_u, wbits)
    acc = u_iv
    term_iv = u_iv
    abs_pow_hi = _ceil_sig(abs_u, wbits)
    target = _ceil_sig(abs_u / (1 << (wbits - 8)), wbits)
    sign = 1
    k = 0
    while True:
        # Next omitted term bounds the alternating remainder: |R_k| <= |u|^(2k+3)/(2k+3).
        next_pow_hi = _ceil_sig(abs_pow_hi * u2_hi, wbits)
        rem = _ceil_sig(next_pow_hi / (2 * k + 3), wbits)
        if rem <= target or k > wbits:
            return _round_out(acc.lo - rem, acc.hi + rem, bits)
        k += 1
        sign = -sign
        term_iv = _iv_mul(term_iv, u2_iv, wbits)
        abs_pow_hi = next_pow_hi
        denom = 2 * k + 1
        scaled = _round_out(term_iv.lo / denom, term_iv.hi / denom, wbits)
        acc = _iv_add(acc, scaled if sign > 0 else _iv_neg(scaled), wbits)


@lru_cache(maxsize=64)
def pi_iv(bits: int) -> IV:
    """Rigorous rational enclosure of pi via Machin's identity."""
    wbits = bits + 24
    a = _atan_point_reduced(Fraction(1, 5), wbits)
    b = _atan_point_reduced(Fraction(1, 239), wbits)
    four_a = IV(a.lo * 16, a.hi * 16)
    four_b = IV(b.lo * 4, b.hi * 4)
    return _iv_sub(four_a, four_b, bits)


@lru_cache(maxsize=64)
def ln2_iv(bits: int) -> IV:
    """Rigorous rational enclosure of ln(2) = 2 * atanh(1/3)."""
    wbits = bits + 24
    y2 = Fraction(1, 9)
    acc = IV(Fraction(2, 3), Fraction(2, 3))
    term_iv = IV(Fraction(1, 3), Fraction(1, 3))
    target = Fraction(1, 1 << (wbits - 4))
    k = 0
    while True:
        next_pow_hi = _ceil_sig(term_iv.hi * y2, wbits)
        # Positive geometric tail: sum_{j>=k+1} 2*(1/3)^(2j+1)/(2j+1) < 9*(1/3)^(2k+3)/(4*(2k+3)).
        rem = _ceil_sig(Fraction(9, 4) * next_pow_hi / (2 * k + 3), wbits)
        if rem <= target or k > wbits:
            return _round_out(acc.lo, acc.hi + rem, bits)
        k += 1
        term_iv = _round_out(term_iv.lo * y2, term_iv.hi * y2, wbits)
        denom = 2 * k + 1
        scaled = _round_out(2 * term_iv.lo / denom, 2 * term_iv.hi / denom, wbits)
        acc = _iv_add(acc, scaled, wbits)


def _exp_nonneg_point(q: Fraction, bits: int) -> IV:
    """Rigorous enclosure of exp(q) for q >= 0."""
    if q == 0:
        return IV(Fraction(1), Fraction(1))
    if q > 10000:
        raise EnclosureUnsupported("exponential argument too large")
    m = 0
    if q > Fraction(1, 2):
        m = max(0, q.numerator.bit_length() - q.denominator.bit_length() + 1)
        while q > Fraction(1, 2) * (1 << m):
            m += 1
    wbits = bits + m + 32
    u = q / (1 << m)
    u_iv = IV(u, u)
    acc = IV(Fraction(1), Fraction(1))
    term_iv = IV(Fraction(1), Fraction(1))
    target = Fraction(1, 1 << (wbits - 4))
    k = 0
    while True:
        # Since 0 <= u <= 1/2, 0 <= R_k <= e^(1/2) * u^(k+1)/(k+1)! < 2 * term_hi * u / (k+1).
        rem = _ceil_sig(2 * term_iv.hi * u / (k + 1), wbits)
        if rem <= target or k > wbits:
            acc = _round_out(acc.lo, acc.hi + rem, wbits)
            break
        k += 1
        term_iv = _iv_mul(term_iv, u_iv, wbits)
        term_iv = _round_out(term_iv.lo / k, term_iv.hi / k, wbits)
        acc = _iv_add(acc, term_iv, wbits)
    for _ in range(m):
        acc = _iv_mul(acc, acc, wbits)
    return _round_out(max(Fraction(0), acc.lo), acc.hi, bits)


def _exp_point(q: Fraction, bits: int) -> IV:
    if q >= 0:
        return _exp_nonneg_point(q, bits)
    return _iv_inv(_exp_nonneg_point(-q, bits + 16), bits)


def _iv_exp(a: IV, bits: int) -> IV:
    if a.lo == a.hi:
        return _exp_point(a.lo, bits)
    return IV(_exp_point(a.lo, bits).lo, _exp_point(a.hi, bits).hi)


@lru_cache(maxsize=64)
def e_iv(bits: int) -> IV:
    return _exp_nonneg_point(Fraction(1), bits)


def _log_point(q: Fraction, bits: int) -> IV:
    """Rigorous enclosure of ln(q) for q > 0."""
    if q <= 0:
        raise EnclosureUnsupported("logarithm of nonpositive value")
    if q == 1:
        return IV(Fraction(0), Fraction(0))
    k = q.numerator.bit_length() - q.denominator.bit_length()
    m = q / (1 << k) if k >= 0 else q * (1 << (-k))
    while m > Fraction(4, 3):
        m /= 2
        k += 1
    while m < Fraction(2, 3):
        m *= 2
        k -= 1
    wbits = bits + max(24, abs(k).bit_length() + 16)
    y = (m - 1) / (m + 1)  # |y| <= 1/5
    if y == 0:
        ln_m = IV(Fraction(0), Fraction(0))
    else:
        y_iv = IV(y, y)
        y2_iv = _iv_mul(y_iv, y_iv, wbits)
        abs_y = abs(y)
        y2_hi = _ceil_sig(abs_y * abs_y, wbits)
        acc = IV(2 * y, 2 * y)
        term_iv = y_iv
        abs_pow_hi = _ceil_sig(abs_y, wbits)
        target = _ceil_sig(abs_y / (1 << (wbits - 8)), wbits)
        j = 0
        while True:
            next_pow_hi = _ceil_sig(abs_pow_hi * y2_hi, wbits)
            # |R_j| <= 2*|y|^(2j+3) / ((2j+3)*(1 - y^2)) <= (25/12)*|y|^(2j+3)/(2j+3).
            rem = _ceil_sig(Fraction(25, 12) * next_pow_hi / (2 * j + 3), wbits)
            if rem <= target or j > wbits:
                ln_m = _round_out(acc.lo - rem, acc.hi + rem, wbits)
                break
            j += 1
            term_iv = _iv_mul(term_iv, y2_iv, wbits)
            abs_pow_hi = next_pow_hi
            denom = 2 * j + 1
            scaled = _round_out(2 * term_iv.lo / denom, 2 * term_iv.hi / denom, wbits)
            acc = _iv_add(acc, scaled, wbits)
    if k == 0:
        return _round_out(ln_m.lo, ln_m.hi, bits)
    shift = _iv_mul(IV(Fraction(k), Fraction(k)), ln2_iv(wbits), wbits)
    return _iv_add(ln_m, shift, bits)


def _iv_log(a: IV, bits: int) -> IV:
    if a.lo <= 0:
        raise EnclosureUnsupported("logarithm on nonpositive interval")
    if a.lo == a.hi:
        return _log_point(a.lo, bits)
    return IV(_log_point(a.lo, bits).lo, _log_point(a.hi, bits).hi)


def _sin_reduced_point(t: Fraction, bits: int) -> IV:
    """Rigorous enclosure of sin(t) for |t| <= 1."""
    if t == 0:
        return IV(Fraction(0), Fraction(0))
    wbits = bits + 24
    t_iv = IV(t, t)
    t2_iv = _iv_mul(t_iv, t_iv, wbits)
    abs_t = abs(t)
    t2_hi = _ceil_sig(abs_t * abs_t, wbits)
    acc = t_iv
    term_iv = t_iv
    abs_term_hi = _ceil_sig(abs_t, wbits)
    target = _ceil_sig(abs_t / (1 << (wbits - 8)), wbits)
    sign = 1
    j = 0
    while True:
        denom = (2 * j + 2) * (2 * j + 3)
        next_abs_hi = _ceil_sig(abs_term_hi * t2_hi / denom, wbits)
        if next_abs_hi <= target or j > wbits:
            return _round_out(
                max(Fraction(-1), acc.lo - next_abs_hi),
                min(Fraction(1), acc.hi + next_abs_hi),
                bits,
            )
        j += 1
        sign = -sign
        term_iv = _iv_mul(term_iv, t2_iv, wbits)
        term_iv = _round_out(term_iv.lo / denom, term_iv.hi / denom, wbits)
        abs_term_hi = next_abs_hi
        acc = _iv_add(acc, term_iv if sign > 0 else _iv_neg(term_iv), wbits)


def _cos_reduced_point(t: Fraction, bits: int) -> IV:
    """Rigorous enclosure of cos(t) for |t| <= 1."""
    if t == 0:
        return IV(Fraction(1), Fraction(1))
    wbits = bits + 24
    t_iv = IV(t, t)
    t2_iv = _iv_mul(t_iv, t_iv, wbits)
    abs_t = abs(t)
    t2_hi = _ceil_sig(abs_t * abs_t, wbits)
    acc = IV(Fraction(1), Fraction(1))
    term_iv = IV(Fraction(1), Fraction(1))
    abs_term_hi = Fraction(1)
    target = Fraction(1, 1 << (wbits - 4))
    sign = 1
    j = 0
    while True:
        denom = (2 * j + 1) * (2 * j + 2)
        next_abs_hi = _ceil_sig(abs_term_hi * t2_hi / denom, wbits)
        if next_abs_hi <= target or j > wbits:
            return _round_out(
                max(Fraction(-1), acc.lo - next_abs_hi),
                min(Fraction(1), acc.hi + next_abs_hi),
                bits,
            )
        j += 1
        sign = -sign
        term_iv = _iv_mul(term_iv, t2_iv, wbits)
        term_iv = _round_out(term_iv.lo / denom, term_iv.hi / denom, wbits)
        abs_term_hi = next_abs_hi
        acc = _iv_add(acc, term_iv if sign > 0 else _iv_neg(term_iv), wbits)


def _sin_cos_point(q: Fraction, bits: int) -> tuple[IV, IV]:
    if abs(q) > 10**9:
        raise EnclosureUnsupported("trigonometric argument magnitude too large")
    mag_bits = max(0, abs(q).numerator.bit_length() - abs(q).denominator.bit_length())
    wbits = bits + mag_bits + 32
    pi_enc = pi_iv(wbits)
    pi2 = IV(pi_enc.lo / 2, pi_enc.hi / 2)
    pi2_mid = (pi2.lo + pi2.hi) / 2
    k = round(q / pi2_mid)
    r = _iv_sub(IV(q, q), _iv_mul(IV(Fraction(k), Fraction(k)), pi2, wbits), wbits)
    if r.lo < -1 or r.hi > 1:
        raise EnclosureUnsupported("trigonometric range reduction failed")
    # On [-1, 1], sin is strictly increasing; cos peaks at 0 and decreases symmetrically.
    sin_r = IV(_sin_reduced_point(r.lo, wbits).lo, _sin_reduced_point(r.hi, wbits).hi)
    c_lo = _cos_reduced_point(r.lo, wbits)
    c_hi = _cos_reduced_point(r.hi, wbits)
    cos_r = IV(
        min(c_lo.lo, c_hi.lo),
        Fraction(1) if r.contains_zero() else max(c_lo.hi, c_hi.hi),
    )
    quad = k % 4
    if quad == 0:
        s, c = sin_r, cos_r
    elif quad == 1:
        s, c = cos_r, _iv_neg(sin_r)
    elif quad == 2:
        s, c = _iv_neg(sin_r), _iv_neg(cos_r)
    else:
        s, c = _iv_neg(cos_r), sin_r
    s = _round_out(max(Fraction(-1), s.lo), min(Fraction(1), s.hi), bits)
    c = _round_out(max(Fraction(-1), c.lo), min(Fraction(1), c.hi), bits)
    return s, c


def _has_integer(iv: IV) -> bool:
    return math.ceil(iv.lo) <= math.floor(iv.hi)


def _iv_sin(a: IV, bits: int) -> IV:
    sa, _ = _sin_cos_point(a.lo, bits)
    if a.lo == a.hi:
        return sa
    wbits = bits + 24
    pi_enc = pi_iv(wbits)
    two_pi = IV(pi_enc.lo * 2, pi_enc.hi * 2)
    if a.hi - a.lo >= two_pi.lo:
        return IV(Fraction(-1), Fraction(1))
    sb, _ = _sin_cos_point(a.hi, bits)
    lo = min(sa.lo, sb.lo)
    hi = max(sa.hi, sb.hi)
    pi2 = IV(pi_enc.lo / 2, pi_enc.hi / 2)
    if _has_integer(_iv_div(_iv_sub(a, pi2, wbits), two_pi, wbits)):
        hi = Fraction(1)
    if _has_integer(_iv_div(_iv_add(a, pi2, wbits), two_pi, wbits)):
        lo = Fraction(-1)
    return IV(lo, hi)


def _iv_cos(a: IV, bits: int) -> IV:
    _, ca = _sin_cos_point(a.lo, bits)
    if a.lo == a.hi:
        return ca
    wbits = bits + 24
    pi_enc = pi_iv(wbits)
    two_pi = IV(pi_enc.lo * 2, pi_enc.hi * 2)
    if a.hi - a.lo >= two_pi.lo:
        return IV(Fraction(-1), Fraction(1))
    _, cb = _sin_cos_point(a.hi, bits)
    lo = min(ca.lo, cb.lo)
    hi = max(ca.hi, cb.hi)
    if _has_integer(_iv_div(a, two_pi, wbits)):
        hi = Fraction(1)
    if _has_integer(_iv_div(_iv_sub(a, pi_enc, wbits), two_pi, wbits)):
        lo = Fraction(-1)
    return IV(lo, hi)


def _iv_tan(a: IV, bits: int) -> IV:
    wbits = bits + 16
    c = _iv_cos(a, wbits)
    if c.contains_zero():
        raise EnclosureUnsupported("tan interval may contain a pole")
    s = _iv_sin(a, wbits)
    return _iv_div(s, c, bits)


def _atan_point(q: Fraction, bits: int) -> IV:
    if q == 0:
        return IV(Fraction(0), Fraction(0))
    if q < 0:
        return _iv_neg(_atan_point(-q, bits))
    wbits = bits + 24
    if q > 1:
        pi_enc = pi_iv(wbits)
        pi2 = IV(pi_enc.lo / 2, pi_enc.hi / 2)
        return _iv_sub(pi2, _atan_point(Fraction(1) / q, wbits), bits)
    # Half-angle reduction: atan(u) = 2 * atan(u / (1 + sqrt(1 + u^2))).
    u_iv = IV(q, q)
    halvings = 0
    one = IV(Fraction(1), Fraction(1))
    while u_iv.hi > Fraction(1, 4):
        u2 = _iv_pow_int(u_iv, 2, wbits)
        denom = _iv_add(one, _iv_sqrt(_iv_add(one, u2, wbits), wbits), wbits)
        u_iv = _iv_div(u_iv, denom, wbits)
        halvings += 1
    lo_val = _atan_point_reduced(u_iv.lo, wbits).lo
    hi_val = _atan_point_reduced(u_iv.hi, wbits).hi
    scale = 1 << halvings
    return _round_out(lo_val * scale, hi_val * scale, bits)


def _iv_atan(a: IV, bits: int) -> IV:
    if a.lo == a.hi:
        return _atan_point(a.lo, bits)
    return IV(_atan_point(a.lo, bits).lo, _atan_point(a.hi, bits).hi)


def _asin_point(q: Fraction, bits: int) -> IV:
    if q < -1 or q > 1:
        raise EnclosureUnsupported("asin outside [-1, 1]")
    if q == 0:
        return IV(Fraction(0), Fraction(0))
    if q == 1:
        p = pi_iv(bits + 8)
        return _round_out(p.lo / 2, p.hi / 2, bits)
    if q == -1:
        p = pi_iv(bits + 8)
        return _round_out(-p.hi / 2, -p.lo / 2, bits)
    wbits = bits + 24
    denom = _sqrt_point(Fraction(1) - q * q, wbits)
    arg = _iv_div(IV(q, q), denom, wbits)
    return IV(_atan_point(arg.lo, bits).lo, _atan_point(arg.hi, bits).hi)


def _iv_asin(a: IV, bits: int) -> IV:
    if a.lo < -1 or a.hi > 1:
        raise EnclosureUnsupported("asin interval outside [-1, 1]")
    if a.lo == a.hi:
        return _asin_point(a.lo, bits)
    return IV(_asin_point(a.lo, bits).lo, _asin_point(a.hi, bits).hi)


def _iv_acos(a: IV, bits: int) -> IV:
    wbits = bits + 16
    pi_enc = pi_iv(wbits)
    pi2 = IV(pi_enc.lo / 2, pi_enc.hi / 2)
    return _iv_sub(pi2, _iv_asin(a, wbits), bits)


def _sinh_point(q: Fraction, bits: int) -> IV:
    if q == 0:
        return IV(Fraction(0), Fraction(0))
    wbits = bits + 16
    ep = _exp_point(q, wbits)
    em = _exp_point(-q, wbits)
    diff = _iv_sub(ep, em, wbits)
    return _round_out(diff.lo / 2, diff.hi / 2, bits)


def _cosh_point(q: Fraction, bits: int) -> IV:
    if q == 0:
        return IV(Fraction(1), Fraction(1))
    wbits = bits + 16
    ep = _exp_point(q, wbits)
    em = _exp_point(-q, wbits)
    total = _iv_add(ep, em, wbits)
    return _round_out(max(Fraction(1), total.lo / 2), total.hi / 2, bits)


def _tanh_point(q: Fraction, bits: int) -> IV:
    if q == 0:
        return IV(Fraction(0), Fraction(0))
    if q < 0:
        return _iv_neg(_tanh_point(-q, bits))
    wbits = bits + 16
    e2 = _exp_point(-2 * q, wbits)
    one = IV(Fraction(1), Fraction(1))
    res = _iv_div(_iv_sub(one, e2, wbits), _iv_add(one, e2, wbits), bits)
    return IV(max(Fraction(-1), res.lo), min(Fraction(1), res.hi))


def _iv_sinh(a: IV, bits: int) -> IV:
    if a.lo == a.hi:
        return _sinh_point(a.lo, bits)
    return IV(_sinh_point(a.lo, bits).lo, _sinh_point(a.hi, bits).hi)


def _iv_cosh(a: IV, bits: int) -> IV:
    if a.lo == a.hi:
        return _cosh_point(a.lo, bits)
    ca = _cosh_point(a.lo, bits)
    cb = _cosh_point(a.hi, bits)
    lo = Fraction(1) if a.contains_zero() else min(ca.lo, cb.lo)
    return IV(lo, max(ca.hi, cb.hi))


def _iv_tanh(a: IV, bits: int) -> IV:
    if a.lo == a.hi:
        return _tanh_point(a.lo, bits)
    return IV(_tanh_point(a.lo, bits).lo, _tanh_point(a.hi, bits).hi)


def _cond_holds(cond, x, iv: IV, bits: int):
    """Return True if cond holds on all of iv, False if violated on all of iv, else None."""
    if cond is sp.true:
        return True
    if cond is sp.false:
        return False
    if isinstance(cond, sp.And):
        vals = [_cond_holds(arg, x, iv, bits) for arg in cond.args]
        if any(v is False for v in vals):
            return False
        if all(v is True for v in vals):
            return True
        return None
    if isinstance(cond, sp.Or):
        vals = [_cond_holds(arg, x, iv, bits) for arg in cond.args]
        if any(v is True for v in vals):
            return True
        if all(v is False for v in vals):
            return False
        return None
    if isinstance(cond, sp.Not):
        inner = _cond_holds(cond.args[0], x, iv, bits)
        return None if inner is None else not inner
    if isinstance(cond, sp.core.relational.Relational):
        try:
            diff = eval_interval(cond.lhs - cond.rhs, x, iv, bits)
        except EnclosureUnsupported:
            return None
        if isinstance(cond, sp.StrictGreaterThan):
            return True if diff.lo > 0 else (False if diff.hi <= 0 else None)
        if isinstance(cond, sp.GreaterThan):
            return True if diff.lo >= 0 else (False if diff.hi < 0 else None)
        if isinstance(cond, sp.StrictLessThan):
            return True if diff.hi < 0 else (False if diff.lo >= 0 else None)
        if isinstance(cond, sp.LessThan):
            return True if diff.hi <= 0 else (False if diff.lo > 0 else None)
        if isinstance(cond, sp.Equality):
            return (
                True
                if diff.lo == 0 and diff.hi == 0
                else (False if not diff.contains_zero() else None)
            )
        if isinstance(cond, sp.Unequality):
            return (
                True
                if not diff.contains_zero()
                else (False if diff.lo == 0 and diff.hi == 0 else None)
            )
    return None


def guards_hold(guards, x, iv: IV, bits: int = 128) -> bool:
    """Verify every expression guard holds on the entire closed interval iv."""
    return all(_cond_holds(g, x, iv, bits) is True for g in guards)


def eval_interval(expr, x, iv: IV | dict, bits: int = 128) -> IV:
    """Enclose an expression on one interval, or a box of symbol-to-interval bounds."""
    if expr is x:
        return iv
    if isinstance(expr, sp.Float):
        raise EnclosureUnsupported("approximate floating-point literal")
    if isinstance(expr, sp.Rational):
        q = Fraction(int(expr.p), int(expr.q))
        return IV(q, q)
    if expr is sp.pi:
        return pi_iv(bits)
    if expr is sp.E:
        return e_iv(bits)
    if isinstance(expr, sp.Symbol):
        if isinstance(iv, dict) and expr in iv:
            return iv[expr]
        raise EnclosureUnsupported(f"unresolved symbol {expr}")
    if isinstance(expr, sp.Add):
        acc = eval_interval(expr.args[0], x, iv, bits)
        for arg in expr.args[1:]:
            acc = _iv_add(acc, eval_interval(arg, x, iv, bits), bits)
        return acc
    if isinstance(expr, sp.Mul):
        acc = eval_interval(expr.args[0], x, iv, bits)
        for arg in expr.args[1:]:
            acc = _iv_mul(acc, eval_interval(arg, x, iv, bits), bits)
        return acc
    if isinstance(expr, sp.Pow):
        base_expr, exp_expr = expr.args
        base = eval_interval(base_expr, x, iv, bits + 8)
        if isinstance(exp_expr, sp.Integer):
            return _iv_pow_int(base, int(exp_expr), bits)
        if isinstance(exp_expr, sp.Rational):
            p, q = int(exp_expr.p), int(exp_expr.q)
            if q == 2:
                return _iv_pow_int(_iv_sqrt(base, bits + 8), p, bits)
            if base.lo > 0:
                wbits = bits + 24
                return _iv_exp(
                    _iv_mul(IV(Fraction(p, q), Fraction(p, q)), _iv_log(base, wbits), wbits), bits
                )
            if base.lo == 0 and p > 0:
                if base.hi == 0:
                    return IV(Fraction(0), Fraction(0))
                wbits = bits + 24
                hi = _iv_exp(
                    _iv_mul(IV(Fraction(p, q), Fraction(p, q)), _log_point(base.hi, wbits), wbits),
                    bits,
                ).hi
                return IV(Fraction(0), hi)
            raise EnclosureUnsupported("fractional power requires nonnegative/positive base")
        if base.lo <= 0:
            raise EnclosureUnsupported("general power requires strictly positive base")
        wbits = bits + 24
        exp_val = eval_interval(exp_expr, x, iv, wbits)
        return _iv_exp(_iv_mul(exp_val, _iv_log(base, wbits), wbits), bits)
    if isinstance(expr, sp.Abs):
        return _iv_abs(eval_interval(expr.args[0], x, iv, bits))
    if isinstance(expr, sp.sin):
        return _iv_sin(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.cos):
        return _iv_cos(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.tan):
        return _iv_tan(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.atan):
        return _iv_atan(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.asin):
        return _iv_asin(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.acos):
        return _iv_acos(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.sinh):
        return _iv_sinh(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.cosh):
        return _iv_cosh(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.tanh):
        return _iv_tanh(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.exp):
        return _iv_exp(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.log):
        return _iv_log(eval_interval(expr.args[0], x, iv, bits + 8), bits)
    if isinstance(expr, sp.Min):
        vals = [eval_interval(arg, x, iv, bits) for arg in expr.args]
        return IV(min(v.lo for v in vals), min(v.hi for v in vals))
    if isinstance(expr, sp.Max):
        vals = [eval_interval(arg, x, iv, bits) for arg in expr.args]
        return IV(max(v.lo for v in vals), max(v.hi for v in vals))
    if isinstance(expr, sp.Piecewise):
        for body, cond in expr.args:
            holds = _cond_holds(cond, x, iv, bits)
            if holds is True:
                return eval_interval(body, x, iv, bits)
            if holds is False:
                continue
            raise EnclosureUnsupported("piecewise branch undecided on interval")
        raise EnclosureUnsupported("no active piecewise branch on interval")
    raise EnclosureUnsupported(f"unsupported interval operation {type(expr).__name__}")


def _to_sp_rational(q: Fraction):
    return sp.Rational(q.numerator, q.denominator)


def _format_upper_bound(q: Fraction, sig_digits: int = 6) -> str:
    """Format a nonnegative rational as a decimal upper bound (never rounding down)."""
    if q <= 0:
        return "0"
    n, d = q.numerator, q.denominator
    # Find floor(log10(q)) using integer arithmetic.
    if n >= d:
        exp10 = len(str(n // d)) - 1
    else:
        exp10 = -(len(str(d // n)))
        while n * (10 ** (-exp10)) < d:
            exp10 -= 1
    shift = sig_digits - 1 - exp10
    if shift >= 0:
        scale = 10**shift
        scaled = (n * scale + d - 1) // d
        if scaled >= 10**sig_digits:
            scaled = (scaled + 9) // 10
            exp10 += 1
    else:
        scale = d * (10 ** (-shift))
        scaled = (n + scale - 1) // scale
        if scaled >= 10**sig_digits:
            scaled = (scaled + 9) // 10
            exp10 += 1
    digits_s = str(scaled).rjust(sig_digits, "0")
    mant = (
        digits_s[0] if sig_digits == 1 else f"{digits_s[0]}.{digits_s[1:]}".rstrip("0").rstrip(".")
    )
    return mant if exp10 == 0 else f"{mant}e{exp10:+d}"


def _mpf_to_fraction(val) -> Fraction:
    sign, man, exp, _ = val._mpf_
    if man == 0:
        return Fraction(0)
    signed = -man if sign else man
    if exp >= 0:
        return Fraction(signed << exp, 1)
    return Fraction(signed, 1 << (-exp))


def _decimal_bracket(
    a_q: Fraction, b_q: Fraction, lo_bound: Fraction, hi_bound: Fraction, places: int
):
    scale = 10**places
    l_q = Fraction((a_q.numerator * scale) // a_q.denominator, scale)
    h_q = Fraction(-((-b_q.numerator * scale) // b_q.denominator), scale)
    return max(l_q, lo_bound), min(h_q, hi_bound)


def _domain_bounds(interval: Interval, x, bits: int):
    """Return outward (A, B) and inward (in_lo, in_hi) exact rational bounds for interval."""
    if (
        interval.approximate
        or interval.guards
        or interval.lo.has(sp.Float)
        or interval.hi.has(sp.Float)
    ):
        raise EnclosureUnsupported("approximate or conditional interval endpoint")
    lo_iv = eval_interval(interval.lo, x, IV(Fraction(0), Fraction(0)), bits)
    hi_iv = eval_interval(interval.hi, x, IV(Fraction(0), Fraction(0)), bits)
    if lo_iv.hi > hi_iv.lo:
        raise EnclosureUnsupported("interval endpoints cannot be separated")
    return (lo_iv.lo, hi_iv.hi), (lo_iv.hi, hi_iv.lo)


def _is_certified_bracket(expr, x, lo: Fraction, hi: Fraction, guards, bits: int):
    """Check exact IVT conditions (or exact zero) on [lo, hi]."""
    iv = IV(lo, hi)
    eval_interval(expr, x, iv, bits)
    if not guards_hold(guards, x, iv, bits):
        return False
    if lo == hi:
        val = eval_interval(expr, x, iv, bits)
        return val.lo == 0 and val.hi == 0
    f_lo = eval_interval(expr, x, IV(lo, lo), bits)
    f_hi = eval_interval(expr, x, IV(hi, hi), bits)
    return (f_lo.strictly_negative() and f_hi.strictly_positive()) or (
        f_lo.strictly_positive() and f_hi.strictly_negative()
    )


def _check_uniqueness(
    expr, x, lo: Fraction, hi: Fraction, out_lo: Fraction, out_hi: Fraction, guards, bits: int
):
    """Check strict monotonicity of expr on [lo, hi] and on the full domain [out_lo, out_hi]."""
    unique_bracket = False
    unique_domain = False
    try:
        dexpr = sp.diff(expr, x)
        df_b = eval_interval(dexpr, x, IV(lo, hi), bits)
        if not df_b.contains_zero():
            unique_bracket = True
        if unique_bracket:
            # Verify expr itself has no pole or branch split on the full domain
            # before trusting its derivative enclosure for domain-wide uniqueness.
            eval_interval(expr, x, IV(out_lo, out_hi), bits)
            df_d = eval_interval(dexpr, x, IV(out_lo, out_hi), bits)
            if not df_d.contains_zero() and guards_hold(guards, x, IV(out_lo, out_hi), bits):
                unique_domain = True
    except (EnclosureUnsupported, ValueError, TypeError, NotImplementedError):
        pass
    return unique_bracket, unique_domain


def build_enclosure_report(
    expr,
    x,
    lo: Fraction,
    hi: Fraction,
    out_lo: Fraction,
    out_hi: Fraction,
    value_float,
    residual_str,
    guards,
    bits,
):
    unique_bracket, unique_domain = _check_uniqueness(expr, x, lo, hi, out_lo, out_hi, guards, bits)
    val_sp = sp.Rational(value_float)
    val_q = Fraction(int(val_sp.p), int(val_sp.q))
    err_q = max(abs(val_q - lo), abs(val_q - hi))
    lo_sp = _to_sp_rational(lo)
    hi_sp = _to_sp_rational(hi)
    enclosure = Interval(lo_sp, hi_sp)
    error = {
        "kind": "enclosure",
        "lower": scalar(lo_sp),
        "upper": scalar(hi_sp),
        "bound": _format_upper_bound(err_q),
        "unique": unique_bracket,
        "uniqueInDomain": unique_domain,
        "residual": residual_str,
    }
    return enclosure, error


def certify_root_bracket(
    expr, x, interval: Interval, a_mp, b_mp, value_float, residual, guards=(), digits=16
):
    """Attempt an independent exact-rational IVT certification of a numerical root bracket."""
    if expr.has(sp.Float) or any(g.has(sp.Float) for g in guards):
        return None
    bits = max(128, int(digits * 4) + 64)
    try:
        (out_lo, out_hi), (in_lo, in_hi) = _domain_bounds(interval, x, bits)
        a_q = _mpf_to_fraction(a_mp)
        b_q = _mpf_to_fraction(b_mp)
        if a_q > b_q:
            a_q, b_q = b_q, a_q
        candidates = []
        # A zero sample may be exact even if the solver retains a wide bracket.
        # Check that value independently before considering a larger enclosure.
        if residual == 0:
            stored = Fraction(sp.Rational(value_float))
            if in_lo <= stored <= in_hi:
                candidates.append((stored, stored))
        # Prefer clean decimal rational brackets (e.g. L = .../10^p, H = .../10^p) when valid.
        for places in (digits + 2, digits + 4):
            cand = _decimal_bracket(a_q, b_q, in_lo, in_hi, places)
            if cand[0] <= cand[1]:
                candidates.append(cand)
        exact_clamped = (max(a_q, in_lo), min(b_q, in_hi))
        if exact_clamped[0] <= exact_clamped[1]:
            candidates.append(exact_clamped)
        # Also allow slight outward expansion if floating-point endpoints collided at a root.
        eps = Fraction(1, 10 ** (digits + 1))
        widened = (max(a_q - eps, in_lo), min(b_q + eps, in_hi))
        if widened[0] <= widened[1]:
            candidates.append(widened)
        for cand_lo, cand_hi in candidates:
            for try_bits in (bits, bits * 2):
                try:
                    if _is_certified_bracket(expr, x, cand_lo, cand_hi, guards, try_bits):
                        return build_enclosure_report(
                            expr,
                            x,
                            cand_lo,
                            cand_hi,
                            out_lo,
                            out_hi,
                            value_float,
                            str(residual),
                            guards,
                            try_bits,
                        )
                except EnclosureUnsupported:
                    break
    except (EnclosureUnsupported, ValueError, ZeroDivisionError):
        return None
    return None


def prove_no_root(
    engine, expr, x, interval: Interval, guards=(), at=None, max_splits=64, bits=128
) -> bool:
    """Rigorously prove expr(x) != 0 for all x in interval using outward-rounded interval subdivision."""
    if expr.has(sp.Float) or any(g.has(sp.Float) for g in guards):
        return False
    try:
        (out_lo, out_hi), _ = _domain_bounds(interval, x, bits)
        queue = [IV(out_lo, out_hi)]
        splits = 0
        while queue:
            cur = queue.pop()
            if engine is not None and at is not None:
                engine.tick(at)
            val = eval_interval(expr, x, cur, bits)
            if not val.contains_zero():
                continue
            if splits >= max_splits or cur.lo == cur.hi:
                return False
            mid = (cur.lo + cur.hi) / 2
            if mid <= cur.lo or mid >= cur.hi:
                return False
            splits += 1
            queue.append(IV(mid, cur.hi))
            queue.append(IV(cur.lo, mid))
        return True
    except (EnclosureUnsupported, ValueError, ZeroDivisionError):
        return False


def interval_bisect_root(
    engine,
    expr,
    x,
    interval: Interval,
    guards,
    atol_q: Fraction,
    rtol_q: Fraction,
    max_steps: int,
    digits: int,
    at,
):
    """Pure exact-rational interval branch-and-prune plus bisection root solver.

    Returns one of:
      ("no_root", None)
      ("root", (lo, hi, out_lo, out_hi, iterations, bits))
      ("unresolved", (reason, bracket_or_none, iterations))
    """
    if expr.has(sp.Float) or any(g.has(sp.Float) for g in guards):
        return ("unresolved", ("interval method requires exact inputs", None, 0))
    bits = max(128, int(digits * 4) + 64)
    try:
        (out_lo, out_hi), (in_lo, in_hi) = _domain_bounds(interval, x, bits)
        whole = eval_interval(expr, x, IV(out_lo, out_hi), bits)
    except EnclosureUnsupported:
        return ("unresolved", ("expression unsupported by interval arithmetic", None, 0))
    if not whole.contains_zero():
        return ("no_root", None)
    if not guards_hold(guards, x, IV(in_lo, in_hi), bits):
        return ("unresolved", ("continuity or domain not established", None, 0))

    # Phase 1: locate a certified sign-changing bracket (or exact endpoint zero),
    # while pruning provably root-free subintervals.
    lo = hi = None
    f_lo = None
    try:
        f_a = eval_interval(expr, x, IV(in_lo, in_lo), bits)
        f_b = eval_interval(expr, x, IV(in_hi, in_hi), bits)
    except EnclosureUnsupported:
        return ("unresolved", ("expression unsupported by interval arithmetic", None, 0))
    if f_a.lo == 0 and f_a.hi == 0:
        return ("root", (in_lo, in_lo, out_lo, out_hi, 0, bits))
    if f_b.lo == 0 and f_b.hi == 0:
        return ("root", (in_hi, in_hi, out_lo, out_hi, 0, bits))
    if (f_a.strictly_negative() and f_b.strictly_positive()) or (
        f_a.strictly_positive() and f_b.strictly_negative()
    ):
        lo, hi, f_lo = in_lo, in_hi, f_a
    else:
        # Breadth-first subdivision on [out_lo, out_hi] to either prove E_NO_ROOT or find a bracket.
        queue = [IV(out_lo, out_hi)]
        splits = 0
        search_cap = min(128, max(32, max_steps))
        while queue and lo is None:
            cur = queue.pop(0)
            engine.tick(at)
            try:
                val = eval_interval(expr, x, cur, bits)
            except EnclosureUnsupported:
                return ("unresolved", ("expression unsupported by interval arithmetic", None, 0))
            if not val.contains_zero():
                continue
            c_lo = max(cur.lo, in_lo)
            c_hi = min(cur.hi, in_hi)
            if c_lo <= c_hi:
                try:
                    fl = eval_interval(expr, x, IV(c_lo, c_lo), bits)
                    fh = eval_interval(expr, x, IV(c_hi, c_hi), bits)
                except EnclosureUnsupported:
                    return (
                        "unresolved",
                        ("expression unsupported by interval arithmetic", None, 0),
                    )
                if fl.lo == 0 and fl.hi == 0:
                    return ("root", (c_lo, c_lo, out_lo, out_hi, 0, bits))
                if fh.lo == 0 and fh.hi == 0:
                    return ("root", (c_hi, c_hi, out_lo, out_hi, 0, bits))
                if (fl.strictly_negative() and fh.strictly_positive()) or (
                    fl.strictly_positive() and fh.strictly_negative()
                ):
                    lo, hi, f_lo = c_lo, c_hi, fl
                    break
            if splits < search_cap and cur.lo < cur.hi:
                mid = (cur.lo + cur.hi) / 2
                splits += 1
                queue.append(IV(cur.lo, mid))
                queue.append(IV(mid, cur.hi))
            else:
                queue.append(cur)
                break
        if lo is None:
            if not queue:
                return ("no_root", None)
            return ("unresolved", ("no certified sign-changing bracket", None, 0))

    # Phase 2: exact-rational interval bisection on certified bracket [lo, hi].
    cur_bits = bits
    for step in range(1, max_steps + 1):
        engine.tick(at)
        mid = (lo + hi) / 2
        half_width = (hi - lo) / 2
        if half_width <= atol_q + rtol_q * abs(mid):
            return ("root", (lo, hi, out_lo, out_hi, step - 1, cur_bits))
        try:
            f_mid = eval_interval(expr, x, IV(mid, mid), cur_bits)
            if f_mid.contains_zero() and f_mid.lo < f_mid.hi and cur_bits < bits * 4:
                cur_bits *= 2
                f_mid = eval_interval(expr, x, IV(mid, mid), cur_bits)
        except EnclosureUnsupported:
            return ("unresolved", ("expression unsupported by interval arithmetic", (lo, hi), step))
        if f_mid.lo == 0 and f_mid.hi == 0:
            return ("root", (mid, mid, out_lo, out_hi, step, cur_bits))
        if f_mid.contains_zero():
            return ("unresolved", ("enclosure precision limit", (lo, hi), step))
        if (f_lo.strictly_negative() and f_mid.strictly_positive()) or (
            f_lo.strictly_positive() and f_mid.strictly_negative()
        ):
            hi = mid
        else:
            lo, f_lo = mid, f_mid
        new_mid = (lo + hi) / 2
        if (hi - lo) / 2 <= atol_q + rtol_q * abs(new_mid):
            return ("root", (lo, hi, out_lo, out_hi, step, cur_bits))
    return ("unresolved", ("iteration limit", (lo, hi), max_steps))
