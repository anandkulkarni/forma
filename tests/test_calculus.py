import unittest
from pathlib import Path

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


class CalculusTests(unittest.TestCase):
    def setUp(self):
        self.s = Session()
        self.s.submit("symbol x: Real, y: Real")

    def test_stationary_set(self):
        self.s.submit("volume(t):=t*(12-2*t)^2; slope:=factor(diff(volume(x),x))")
        x = self.s.env["x"].term
        self.assertEqual(sp.expand(self.s.env["slope"].term - 12 * (x - 2) * (x - 6)), 0)
        r = self.s.submit("solve(slope=0,x in interval(0,6))")
        self.assertEqual(r["coverage"], "complete")
        self.assertEqual({v.term for v in r["values"].items}, {2, 6})

    def test_symbolic(self):
        for formula, expected in [
            ("integrate(x^2,x,1,0)", "-1/3"),
            ("integrate(integrate(x+y,x,0,1),y,0,2)", "3"),
            ("limit(sin(x)/x,x,0)", "1"),
            ("subst(x-y,x=y,y=x)", "-x + y"),
            ("jacobian([x*y,x+y],[x,y])", "[[y, x], [1, 1]]"),
            ("hessian(x^2*y+sin(y),[x,y])", "[[2*y, 2*x], [2*x, -sin(y)]]"),
            ("solve([x+y=5,x-y=1],[x,y]).values", "set([3, 2])"),
            ("solve((x^2-1)/(x-1)=2,x).values", "set()"),
        ]:
            with self.subTest(formula=formula):
                self.assertEqual(show(self.s.submit(formula)), expected)

    def test_failures(self):
        for code, formula in [
            ("E_DIVERGENT", "integrate(1/x,x,-1,1)"),
            ("E_NO_ROOT", "root(x^2=-1,x in interval(0,1))"),
            ("E_DOMAIN", "subst(diff(abs(x),x),x=0)"),
            ("E_DOMAIN", "limit(1/x,x,0)"),
            ("E_ARG", "grad(x,[x,x])"),
        ]:
            with self.subTest(formula=formula), self.assertRaisesRegex(FormaError, code):
                self.s.submit(formula)

    def test_budget_and_continuity(self):
        s = Session(budget=0)
        s.submit("symbol t: Real")
        formula = "root(cos(t)=t,t in interval(0,1))"
        r = s.submit(formula)
        self.assertAlmostEqual(float(r.term), 0.739085133215161, places=13)
        self.assertEqual(r.trace["reason"], "exact budget exhausted")
        self.assertEqual(r.trace["kind"], "approximate")
        self.assertEqual(s.submit(f"info(exact({formula})).kind"), "unresolved")
        self.assertEqual(s.submit("info(root(1/t=0,t in interval(-1,1))).kind"), "unresolved")
        self.assertEqual(s.submit("solve(cos(t)=t,t).coverage"), "unknown")

    def test_numeric_endpoint_fallback_respects_domain_and_budget(self):
        # Endpoint limits can converge, but an interior pole cannot be
        # silently discarded. An exact evaluation also needs a budget.
        s = Session(budget=0)
        s.submit("symbol t: Real")
        self.assertEqual(s.submit("info(numeric(integrate(1/sqrt(t),t,0,1))).kind"), "unresolved")
        with self.assertRaisesRegex(FormaError, "E_DIVERGENT"):
            self.s.submit("numeric(integrate(1/x, x, -1, 1))")
        reversed_area = self.s.submit("numeric(integrate(1/sqrt(x), x, 1, 0))")
        self.assertTrue(reversed_area.approximate)
        self.assertAlmostEqual(float(reversed_area.term), -2)

    def test_substitution_keeps_logarithm_domain(self):
        self.s.submit("q := simplify(tanh(log(x)))")
        self.assertEqual(self.s.submit("subst(q, x=3)").term, sp.Rational(4, 5))
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            self.s.submit("subst(q, x=-3)")

    def test_heat(self):
        s = Session(output=lambda _: None)
        s.submit((Path(__file__).parents[1] / "examples/heat.forma").read_text())
        self.assertEqual(s.env["residual"].term, 0)
        self.assertEqual(
            show(s.submit("[temp(0,t,k), temp(1,t,k), simplify(temp(x,0,k)-sin(pi*x))]")),
            "[0, 0, 0]",
        )
        for k, v in [
            ("center", 0.158583979825949),
            ("crossing", 0.510973429388569),
            ("average", 0.441348384106590),
        ]:
            self.assertTrue(s.env[k].approximate)
            self.assertAlmostEqual(float(s.env[k].term), v, delta=1e-12)

    def test_root_brent_subbracketing_and_controls(self):
        s = Session()
        s.submit("symbol t: Real")
        # Brent converges rapidly to cos(t) = t on [0, 1] with fewer iterations than bisection.
        brent = s.submit('root(cos(t) = t, t in interval(0, 1), method: "brent")')
        bis = s.submit('root(cos(t) = t, t in interval(0, 1), method: "bisection")')
        self.assertAlmostEqual(float(brent.term), 0.739085133215161, places=13)
        self.assertEqual(brent.trace["method"], "brent")
        self.assertLess(brent.trace["iterations"], bis.trace["iterations"])

        # Sub-bracket scanning finds roots when outer endpoints share the same sign.
        r_same = s.submit('root(cos(4*t) = 0, t in interval(0, 2), method: "brent")')
        self.assertTrue(r_same.approximate)
        self.assertLess(abs(float(sp.cos(4 * r_same.term))), 1e-12)
        r_even = s.submit('root(t^2 - 1/2 = 0, t in interval(-1, 1), method: "bisection")')
        self.assertAlmostEqual(abs(float(r_even.term)), 2**-0.5, places=12)

        # Custom tolerances and step limits are respected.
        r_tol = s.submit(
            'root(t + sin(t) = 1, t in interval(0, 1), method: "brent", atol: 1e-8, rtol: 1e-8)'
        )
        self.assertAlmostEqual(float(r_tol.term), 0.510973429, places=7)
        limited = s.submit('root(cos(t) = t, t in interval(0, 1), method: "bisection", steps: 2)')
        self.assertEqual(limited.trace["kind"], "unresolved")
        self.assertEqual(limited.trace["reason"], "iteration limit")

        # Continuity check still blocks poles under Brent.
        pole = s.submit('root(1/t = 0, t in interval(-1, 1), method: "brent")')
        self.assertEqual(pole.trace["kind"], "unresolved")

        # Validation and exact-mode enforcement.
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            s.submit('exact(root(cos(t) = t, t in interval(0, 1), method: "brent"))')
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('root(cos(t) = t, t in interval(0, 1), method: "brent", atol: -1)')
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('root(cos(t) = t, t in interval(0, 1), method: "brent", steps: 0)')
        with self.assertRaisesRegex(FormaError, "E_UNSUPPORTED"):
            s.submit('root(cos(t) = t, t in interval(0, 1), method: "secant")')

    def test_piecewise_derivative_kink_guards(self):
        # Kink at x = 0 in piecewise |x| adds guard x != 0.
        self.s.submit("kink := diff(if x >= 0 then x else -x, x)")
        self.assertEqual(self.s.submit("subst(kink, x = 2)").term, 1)
        self.assertEqual(self.s.submit("subst(kink, x = -2)").term, -1)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            self.s.submit("subst(kink, x = 0)")

        # Smooth C^1 splice x^2 / -x^2 has no first-derivative kink at 0,
        # but its second derivative jumps (-2 vs 2) so diff(..., x, 2) guards x != 0.
        self.s.submit("smooth := if x >= 0 then x^2 else -x^2")
        self.s.submit("d1 := diff(smooth, x); d2 := diff(smooth, x, 2)")
        self.assertEqual(self.s.submit("subst(d1, x = 0)").term, 0)
        self.assertEqual(self.s.submit("subst(d2, x = 1)").term, 2)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            self.s.submit("subst(d2, x = 0)")

    def test_isolated_branch_and_parameterized_boundary(self):
        # The isolated value must agree with the limit. Its branch has no slope of its own.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            self.s.submit("subst(diff(if x=0 then 5 else x, x), x=0)")
        self.assertEqual(self.s.submit("subst(diff(if x=0 then 0 else x, x), x=0)").term, 1)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            self.s.submit("subst(diff(if x>=y then x-y else y-x, x), x=y)")

    def test_brent_final_step_and_unresolved_bracket(self):
        r = self.s.submit('root(x=1, x in interval(0,2), method:"brent", steps:1)')
        self.assertEqual(float(r.term), 1)
        self.assertEqual(r.trace["iterations"], 1)
        for method in ("brent", "bisection"):
            with self.subTest(method=method):
                r = self.s.submit(f'root(x^2=2, x in interval(1,2), method:"{method}", steps:1)')
                self.assertEqual(r.trace["kind"], "unresolved")
                self.assertEqual(r.trace["method"], method)
                self.assertEqual(r.trace["iterations"], 1)
                a, b = map(sp.Rational, r.trace["bracket"])
                self.assertLess(a**2, 2)
                self.assertGreater(b**2, 2)
        for control in ("steps:0", "atol:-1", "rtol:y"):
            with self.subTest(control=control), self.assertRaisesRegex(FormaError, "E_ARG"):
                self.s.submit(f"root(1/x=0, x in interval(-1,1), {control})")
