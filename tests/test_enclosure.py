import unittest
from fractions import Fraction

import mpmath as mp
import sympy as sp

from forma.enclosure import (
    IV,
    EnclosureUnsupported,
    e_iv,
    eval_interval,
    ln2_iv,
    pi_iv,
)
from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import Interval


class EnclosureTests(unittest.TestCase):
    def test_exact_constants_enclose_true_values(self):
        with mp.workdps(80):
            for iv, target in [
                (pi_iv(160), mp.pi),
                (e_iv(160), mp.e),
                (ln2_iv(160), mp.log(2)),
            ]:
                lo = mp.mpf(iv.lo.numerator) / mp.mpf(iv.lo.denominator)
                hi = mp.mpf(iv.hi.numerator) / mp.mpf(iv.hi.denominator)
                self.assertLessEqual(lo, target)
                self.assertGreaterEqual(hi, target)
                self.assertLess(hi - lo, mp.mpf("1e-40"))

    def test_elementary_interval_soundness_and_fail_closed(self):
        x = sp.Symbol("x", real=True)
        samples = [
            (sp.sin(x) + sp.cos(2 * x), IV(Fraction(-1, 2), Fraction(3, 2))),
            (sp.exp(x) - sp.log(x + 2), IV(Fraction(-1), Fraction(2))),
            (sp.sqrt(x + 1) + sp.atan(x), IV(Fraction(0), Fraction(3))),
            (sp.tan(x), IV(Fraction(-1), Fraction(1))),
            (sp.asin(x) + sp.acos(x), IV(Fraction(-1, 2), Fraction(1, 2))),
            (sp.sinh(x) + sp.cosh(x) + sp.tanh(x), IV(Fraction(-2), Fraction(2))),
            (sp.Abs(x - Fraction(1, 3)) + x**3 - x**2, IV(Fraction(-1), Fraction(1))),
            (x ** sp.Rational(1, 3), IV(Fraction(0), Fraction(2))),
            (sp.Min(x, sp.Rational(1, 2)) + sp.Max(x, 0), IV(Fraction(-1), Fraction(1))),
        ]
        with mp.workdps(50):
            for expr, box in samples:
                with self.subTest(expr=str(expr)):
                    out = eval_interval(expr, x, box, bits=128)
                    fn = sp.lambdify(x, expr, "mpmath", dummify=True)
                    lo_mp = mp.mpf(out.lo.numerator) / mp.mpf(out.lo.denominator)
                    hi_mp = mp.mpf(out.hi.numerator) / mp.mpf(out.hi.denominator)
                    for k in range(11):
                        pt = box.lo + (box.hi - box.lo) * Fraction(k, 10)
                        val = fn(mp.mpf(pt.numerator) / mp.mpf(pt.denominator))
                        self.assertLessEqual(lo_mp, val)
                        self.assertGreaterEqual(hi_mp, val)

        # Fail closed on domain violations, poles, approximate coefficients and undecided branches.
        for bad_expr, box in [
            (1 / x, IV(Fraction(-1), Fraction(1))),
            (sp.sqrt(x), IV(Fraction(-1, 10), Fraction(1))),
            (sp.log(x), IV(Fraction(0), Fraction(1))),
            (sp.tan(x), IV(Fraction(1), Fraction(2))),
            (sp.asin(x), IV(Fraction(0), Fraction(3, 2))),
            (sp.Float("0.5") * x, IV(Fraction(0), Fraction(1))),
            (sp.Piecewise((x, x >= 0), (-x, True)), IV(Fraction(-1), Fraction(1))),
        ]:
            with self.subTest(bad=str(bad_expr)), self.assertRaises(EnclosureUnsupported):
                eval_interval(bad_expr, x, box, bits=128)

        # Piecewise succeeds when one branch is provably active across the whole box.
        pw = sp.Piecewise((x + 1, x >= 0), (-x, True))
        self.assertEqual(
            eval_interval(pw, x, IV(Fraction(1), Fraction(2)), bits=128),
            IV(Fraction(2), Fraction(3)),
        )

    def test_heat_crossing_certified_enclosure(self):
        s = Session()
        s.submit("symbol t: Real")
        r = s.submit("numeric(root(t + sin(t) = 1, t in interval(0, 1)), digits: 15)")
        info = s.submit("info(numeric(root(t + sin(t) = 1, t in interval(0, 1)), digits: 15))")
        err = info["error"]
        self.assertEqual(err["kind"], "enclosure")
        self.assertEqual(info["evidence"], "checked_enclosure")
        self.assertTrue(err["unique"])
        self.assertTrue(err["uniqueInDomain"])
        self.assertIsInstance(info["enclosure"], Interval)
        lo = err["lower"].term
        hi = err["upper"].term
        self.assertTrue(lo.is_rational and hi.is_rational)
        self.assertTrue(0 <= lo < hi <= 1)
        # Verify the exact endpoints strictly bracket the crossing.
        with mp.workdps(50):
            f = lambda u: u + mp.sin(u) - 1
            lo_mp = mp.mpf(lo.p) / mp.mpf(lo.q)
            hi_mp = mp.mpf(hi.p) / mp.mpf(hi.q)
            self.assertLess(f(lo_mp), 0)
            self.assertGreater(f(hi_mp), 0)
            true_root = mp.findroot(f, mp.mpf("0.51"))
            stored_rat = sp.Rational(r.term)
            stored = mp.mpf(stored_rat.p) / mp.mpf(stored_rat.q)
            self.assertLessEqual(abs(stored - true_root), mp.mpf(err["bound"]))

    def test_interval_method_and_uniqueness_distinction(self):
        s = Session()
        s.submit("symbol t: Real")
        r_iv = s.submit('root(cos(t) = t, t in interval(0, 1), method: "interval")')
        self.assertEqual(r_iv.trace["method"], "interval")
        self.assertEqual(r_iv.trace["backend"], "forma")
        self.assertEqual(r_iv.trace["evidence"], "checked_enclosure")
        self.assertEqual(r_iv.trace["error"]["kind"], "enclosure")
        self.assertTrue(r_iv.trace["error"]["unique"])
        self.assertTrue(r_iv.trace["error"]["uniqueInDomain"])
        self.assertAlmostEqual(float(r_iv.term), 0.739085133215161, places=13)

        # backend: "forma" with method: "auto" selects interval.
        r_auto = s.submit('root(cos(t) = t, t in interval(0, 1), backend: "forma")')
        self.assertEqual(r_auto.trace["method"], "interval")
        self.assertEqual(r_auto.trace["error"]["kind"], "enclosure")

        # Non-monotone function on [0, 2]: unique in small bracket, NOT unique in domain.
        r_multi = s.submit('root(cos(4*t) = 0, t in interval(0, 2), method: "brent")')
        self.assertEqual(r_multi.trace["error"]["kind"], "enclosure")
        self.assertTrue(r_multi.trace["error"]["unique"])
        self.assertFalse(r_multi.trace["error"]["uniqueInDomain"])

        # High precision interval enclosure.
        r_hi = s.submit(
            'numeric(root(t + sin(t) = 1, t in interval(0, 1), method: "interval"), digits: 30)'
        )
        self.assertEqual(r_hi.trace["error"]["kind"], "enclosure")
        self.assertLess(mp.mpf(r_hi.trace["error"]["bound"]), mp.mpf("1e-29"))

        # Irrational domain endpoint handled conservatively.
        r_irr = s.submit('root(cos(t) = t, t in interval(0, pi), method: "interval")')
        self.assertEqual(r_irr.trace["error"]["kind"], "enclosure")
        self.assertAlmostEqual(float(r_irr.term), 0.739085133215161, places=13)

        # Unresolved iteration limit on method: "interval" still returns exact rational bracket.
        r_lim = s.submit('root(t^2 = 2, t in interval(1, 2), method: "interval", steps: 1)')
        self.assertEqual(r_lim.trace["kind"], "unresolved")
        self.assertEqual(r_lim.trace["reason"], "iteration limit")
        a, b = map(sp.Rational, r_lim.trace["bracket"])
        self.assertLess(a**2, 2)
        self.assertGreater(b**2, 2)

        # Non-dyadic even-multiplicity tangent root stays unresolved (never E_NO_ROOT).
        r_tan = s.submit(
            'root((t - 1/3)^2 = 0, t in interval(0, 1), method: "interval", steps: 10)'
        )
        self.assertEqual(r_tan.trace["kind"], "unresolved")
        # Dyadic tangent root hits exact zero at 1/2 with zero bound and unique == False.
        r_hit = s.submit(
            'root((t - 1/2)^2 = 0, t in interval(0, 1), method: "interval", steps: 10)'
        )
        self.assertEqual(r_hit.trace["error"]["kind"], "enclosure")
        self.assertEqual(r_hit.trace["enclosure"], Interval(sp.Rational(1, 2), sp.Rational(1, 2)))
        self.assertEqual(r_hit.trace["error"]["bound"], "0")
        self.assertFalse(r_hit.trace["error"]["unique"])
        # Non-dyadic rational root under Brent still gets a certified bracket enclosure.
        r_tenth = s.submit('root(10*t - 1 = 0, t in interval(0, 1), method: "brent")')
        self.assertEqual(r_tenth.trace["error"]["kind"], "enclosure")
        self.assertTrue(r_tenth.trace["error"]["uniqueInDomain"])

    def test_rigorous_nonexistence_and_pole_safety(self):
        s = Session()
        s.submit("symbol t: Real")
        for formula in [
            "root(t + sin(t) = 5, t in interval(0, 1))",
            "root(exp(t) + t^2 = 0, t in interval(-2, 2))",
            'root(cos(t) + 2 = 0, t in interval(0, 2*pi), method: "interval")',
            "exact(root(t + sin(t) = 5, t in interval(0, 1)))",
            "root((t - 1/2)^2 + 1/1000 + sin(t)^2 = 0, t in interval(0, 1))",
        ]:
            with self.subTest(formula=formula), self.assertRaisesRegex(FormaError, "E_NO_ROOT"):
                s.submit(formula)

        # A pole is NOT proven root-free; it remains unresolved.
        pole = s.submit('root(1/t = 0, t in interval(-1, 1), method: "interval")')
        self.assertEqual(pole.trace["kind"], "unresolved")

    def test_approximate_inputs_and_verified_guarantee_fail_closed(self):
        s = Session()
        s.submit("symbol t: Real; c := numeric(1)")
        # Approximate coefficients cannot yield a certified enclosure.
        approx_root = s.submit("root(cos(t) = c*t, t in interval(0, 1))")
        self.assertEqual(approx_root.trace["error"]["kind"], "observed residual")
        self.assertNotIn("enclosure", approx_root.trace)

        # guarantee: "verified" fails closed when certification is unavailable.
        unmet = s.submit('root(cos(t) = c*t, t in interval(0, 1), guarantee: "verified")')
        self.assertEqual(unmet.trace["kind"], "unresolved")
        self.assertEqual(unmet.trace["evidence"], "unmet")

        # guarantee: "verified" succeeds on certified numerical and exact roots.
        ok_num = s.submit('root(cos(t) = t, t in interval(0, 1), guarantee: "verified")')
        self.assertEqual(ok_num.trace["evidence"], "checked_enclosure")
        self.assertEqual(ok_num.trace["guarantee"], "verified")

        ok_exact = s.submit('exact(root(t^2 = 2, t in interval(0, 2), guarantee: "verified"))')
        self.assertEqual(ok_exact.term, sp.sqrt(2))
        self.assertEqual(ok_exact.trace["evidence"], "checked_exact")

        open_exact = s.submit('exact(root(cos(t) = t, t in interval(0, 1), guarantee: "verified"))')
        self.assertEqual(open_exact.trace["kind"], "unresolved")
        self.assertEqual(open_exact.trace["evidence"], "unmet")

        # Jump discontinuity in Piecewise must NOT claim domain-wide uniqueness.
        pw = s.submit(
            'root(if t > 1/2 then t + 1 else t - 1/4, t in interval(0, 1), method: "bisection")'
        )
        # Piecewise discontinuity at 1/2 fails continuity check -> unresolved.
        self.assertEqual(pw.trace["kind"], "unresolved")

    def test_verified_exact_roots_require_exact_unconditional_inputs(self):
        s = Session()
        s.submit("symbol t: Real, u: Real; c := numeric(1); d := numeric(0)")
        s.submit("v := assuming u > 0 { t - 1 }; hi := assuming u > 0 { 2 }")
        for equation, bounds in [
            ("t = c", "0,2"),
            ("t = d", "0,2"),
            ("t = 1", "d,2"),
            ("t = 1", "0,numeric(2)"),
            ("t = 1", "0,hi"),
            ("t = u", "0,2"),
            ("v = 0", "0,2"),
        ]:
            with self.subTest(equation=equation, bounds=bounds):
                r = s.submit(f'root({equation}, t in interval({bounds}), guarantee: "verified")')
                self.assertEqual(r.trace["kind"], "unresolved")
                self.assertEqual(r.trace["evidence"], "unmet")
                self.assertNotIn("enclosure", r.trace)

        s.submit('q := root(t^2 = 2, t in interval(1,2), guarantee: "verified")')
        rounded = s.submit("numeric(q, digits: 3)")
        self.assertEqual(rounded.trace["sourceEvidence"], "checked_exact")
        self.assertNotIn("evidence", rounded.trace)
        self.assertEqual(s.submit("info(q).evidence"), "checked_exact")

    def test_stored_root_value_and_zero_samples(self):
        s = Session()
        s.submit("symbol t: Real")
        for method in ("brent", "bisection", "interval"):
            with self.subTest(method=method):
                exact_hit = s.submit(f'root(t = 1/2, t in interval(0,1), method: "{method}")')
                self.assertEqual(exact_hit.trace["error"]["bound"], "0")
                self.assertEqual(exact_hit.trace["enclosure"], Interval(sp.S.Half, sp.S.Half))
                # Every point in the interval rounds to 1 at this precision.
                # The residual is undefined there, so retain the search bracket.
                rounded = s.submit(
                    "numeric(root(1/(t-1) = 10000, t in interval(1.00009, 1.00011), "
                    f'method: "{method}", guarantee: "verified"), digits: 2)'
                )
                self.assertEqual(rounded.trace["reason"], "rounded estimate outside domain")
                self.assertEqual(rounded.trace["evidence"], "unmet")
                self.assertIn("bracket", rounded.trace)

    def test_root_option_validation(self):
        s = Session()
        s.submit("symbol t: Real")
        for code, formula in [
            ("E_MODE", 'exact(root(cos(t) = t, t in interval(0, 1), method: "interval"))'),
            (
                "E_UNSUPPORTED",
                'root(cos(t) = t, t in interval(0, 1), method: "interval", backend: "mpmath")',
            ),
            (
                "E_UNSUPPORTED",
                'root(cos(t) = t, t in interval(0, 1), method: "brent", backend: "forma")',
            ),
            ("E_UNSUPPORTED", 'root(cos(t) = t, t in interval(0, 1), guarantee: "exact")'),
        ]:
            with self.subTest(formula=formula), self.assertRaisesRegex(FormaError, code):
                s.submit(formula)

    def test_certified_quadrature_heat_average_and_reversed_bounds(self):
        s = Session()
        s.submit("symbol t: Real")
        fwd = s.submit(
            'numeric(integrate(exp(-(t + sin(t))), t, 0, 1, method: "interval", guarantee: "verified"), digits: 15)'
        )
        err = fwd.trace["error"]
        self.assertEqual(fwd.trace["method"], "interval")
        self.assertEqual(fwd.trace["backend"], "forma")
        self.assertEqual(fwd.trace["evidence"], "checked_enclosure")
        self.assertEqual(fwd.trace["guarantee"], "verified")
        self.assertEqual(err["kind"], "enclosure")
        self.assertIsInstance(fwd.trace["enclosure"], Interval)
        with mp.workdps(50):
            true_val = mp.quad(lambda u: mp.exp(-(u + mp.sin(u))), [0, 1])
            lo_q, hi_q = err["lower"].term, err["upper"].term
            lo_mp = mp.mpf(lo_q.p) / mp.mpf(lo_q.q)
            hi_mp = mp.mpf(hi_q.p) / mp.mpf(hi_q.q)
            self.assertLessEqual(lo_mp, true_val)
            self.assertGreaterEqual(hi_mp, true_val)
            stored_rat = sp.Rational(fwd.term)
            stored = mp.mpf(stored_rat.p) / mp.mpf(stored_rat.q)
            self.assertLessEqual(abs(stored - true_val), mp.mpf(err["bound"]))
            self.assertLess(mp.mpf(err["bound"]), mp.mpf("1e-14"))

        # Reversed limits negate the certified enclosure.
        rev = s.submit(
            'numeric(integrate(exp(-(t + sin(t))), t, 1, 0, method: "interval"), digits: 15)'
        )
        self.assertEqual(rev.trace["enclosure"].lo, -fwd.trace["enclosure"].hi)
        self.assertEqual(rev.trace["enclosure"].hi, -fwd.trace["enclosure"].lo)

    def test_certified_quadrature_irrational_limits_kinks_and_exact_ftc(self):
        s = Session()
        s.submit("symbol t: Real")
        # Irrational endpoint pi handled via conservative endpoint sliver.
        area_pi = s.submit('numeric(integrate(sin(t), t, 0, pi, method: "interval"), digits: 15)')
        self.assertEqual(area_pi.trace["evidence"], "checked_enclosure")
        self.assertLessEqual(area_pi.trace["enclosure"].lo, 2)
        self.assertGreaterEqual(area_pi.trace["enclosure"].hi, 2)

        # Exact FTC verification vs numeric verified enclosure.
        ex = s.submit('exact(integrate(t^2, t, 0, 1, guarantee: "verified"))')
        self.assertEqual(ex.term, sp.Rational(1, 3))
        self.assertEqual(ex.trace["evidence"], "checked_exact")
        num_gauss = s.submit('numeric(integrate(exp(-t^2), t, 0, 1, guarantee: "verified"), digits: 15)')
        self.assertEqual(num_gauss.trace["evidence"], "checked_enclosure")
        self.assertEqual(num_gauss.trace["method"], "interval")
        with mp.workdps(50):
            ref = mp.sqrt(mp.pi) * mp.erf(1) / 2
            lo_q = num_gauss.trace["enclosure"].lo
            hi_q = num_gauss.trace["enclosure"].hi
            self.assertLessEqual(mp.mpf(lo_q.p) / mp.mpf(lo_q.q), ref)
            self.assertGreaterEqual(mp.mpf(hi_q.p) / mp.mpf(hi_q.q), ref)

        # Non-smooth continuous integrand uses adaptive Riemann fallback around kink at 1/3.
        kink = s.submit('integrate(abs(t - 1/3), t, 0, 1, method: "interval", atol: 1e-4)')
        self.assertEqual(kink.trace["evidence"], "checked_enclosure")
        self.assertLessEqual(kink.trace["enclosure"].lo, sp.Rational(5, 18))
        self.assertGreaterEqual(kink.trace["enclosure"].hi, sp.Rational(5, 18))
        self.assertLessEqual(mp.mpf(kink.trace["error"]["bound"]), mp.mpf("2e-4"))

        # Step limit stays unresolved with unmet guarantee, preserving valid partial enclosure.
        lim = s.submit(
            'integrate(exp(-(t + sin(t))), t, 0, 1, method: "interval", steps: 1, guarantee: "verified")'
        )
        self.assertEqual(lim.trace["kind"], "unresolved")
        self.assertEqual(lim.trace["reason"], "iteration limit")
        self.assertEqual(lim.trace["evidence"], "unmet")
        self.assertIsInstance(lim.trace["enclosure"], Interval)
        with mp.workdps(30):
            true_val = mp.quad(lambda u: mp.exp(-(u + mp.sin(u))), [0, 1])
            self.assertLessEqual(float(lim.trace["enclosure"].lo), float(true_val))
            self.assertGreaterEqual(float(lim.trace["enclosure"].hi), float(true_val))

    def test_quadrature_fail_closed_and_option_validation(self):
        s = Session()
        s.submit("symbol t: Real, y: Real; c := numeric(1); g := assuming y > 0 { 1 }")
        s_zero = Session(budget=0)
        s_zero.submit("symbol t: Real")
        r_ex_open = s_zero.submit(
            'exact(integrate(exp(-(t + sin(t))), t, 0, 1, guarantee: "verified"))'
        )
        self.assertEqual(r_ex_open.trace["kind"], "unresolved")
        self.assertEqual(r_ex_open.trace["evidence"], "unmet")

        # Rounding a checked_exact integral preserves sourceEvidence without claiming checked_exact.
        s.submit('iq := integrate(t^2, t, 0, 1, guarantee: "verified")')
        i_round = s.submit("numeric(iq, digits: 4)")
        self.assertEqual(i_round.trace["sourceEvidence"], "checked_exact")
        self.assertNotIn("evidence", i_round.trace)

        for formula in [
            'integrate(c * t^2, t, 0, 1, guarantee: "verified")',
            'integrate(t^2, t, 0, c, method: "interval", guarantee: "verified")',
            'integrate(t^2, t, 0, g, guarantee: "verified")',
            'integrate(1/sqrt(t), t, 0, 1, method: "interval", guarantee: "verified")',
            'numeric(integrate(exp(-(t + sin(t))), t, 0, 1, method: "tanh_sinh", guarantee: "verified"))',
            'numeric(integrate(t^2, t, 0, 1, backend: "mpmath", guarantee: "verified"))',
        ]:
            with self.subTest(formula=formula):
                r = s.submit(formula)
                self.assertEqual(r.trace["kind"], "unresolved")
                self.assertEqual(r.trace["evidence"], "unmet")

        with self.assertRaisesRegex(FormaError, "E_DIVERGENT"):
            s.submit('integrate(1/t, t, -1, 1, method: "interval")')

        for code, formula in [
            ("E_MODE", 'exact(integrate(t^2, t, 0, 1, method: "interval"))'),
            ("E_UNSUPPORTED", 'integrate(t^2, t, method: "interval")'),
            ("E_UNSUPPORTED", 'integrate(t^2, t, 0, 1, method: "interval", backend: "mpmath")'),
            ("E_UNSUPPORTED", 'integrate(t^2, t, 0, 1, method: "tanh_sinh", backend: "forma")'),
            ("E_UNSUPPORTED", 'integrate(t^2, t, 0, 1, method: "tanh_sinh", atol: 1e-6)'),
            ("E_UNSUPPORTED", 'integrate(t^2, t, 0, 1, guarantee: "strict")'),
            ("E_ARG", 'integrate(t^2, t, 0, 1, method: "interval", steps: 0)'),
            ("E_ARG", 'integrate(t^2, t, 0, 1, method: "interval", atol: -1)'),
        ]:
            with self.subTest(formula=formula), self.assertRaisesRegex(FormaError, code):
                s.submit(formula)


if __name__ == "__main__":
    unittest.main()
