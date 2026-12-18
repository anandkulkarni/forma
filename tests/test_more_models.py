"""Focused tests for ODE/PDE solving, optimization models, and proofs.

Expected values are derived by hand from the analytic solutions and optima
noted in each test, following standard treatments such as OpenStax
Calculus Volume 2, Chapter 4 (differential equations) and the logistic
equation treatment at
https://math.libretexts.org/Bookshelves/Calculus/Calculus_(OpenStax)/08:_Introduction_to_Differential_Equations/8.04:_The_Logistic_Equation
"""

import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def ode_session(equation, initial, end=4):
    s = Session()
    s.submit(
        "symbol t: Real\n"
        "unknown y(t: Real): Real\n"
        f"m := ode(diff(y(t),t)={equation},y,t in interval(0,{end}),[y(0)={initial}])\n"
        "a := solve(m)"
    )
    return s


class MoreDifferentialTests(unittest.TestCase):
    def test_exponential_growth(self):
        # y' = y, y(0) = 1 has the unique solution y = exp(t).
        s = ode_session("y(t)", 1)
        self.assertEqual(show(s.submit("a.solution(0)")), "1")
        self.assertEqual(show(s.submit("a.solution(1)")), "e")
        self.assertEqual(show(s.submit("a.solution(2)")), "exp(2)")

    def test_affine_equilibrium_approach(self):
        # y' = 2 - y, y(0) = 0 gives y = 2*(1 - exp(-t)).
        s = ode_session("2-y(t)", 0)
        self.assertEqual(show(s.submit("a.solution(1)")), "2 - 2*exp(-1)")

    def test_polynomial_forcing(self):
        # y' = t, y(0) = 0 integrates to y = t^2/2.
        s = ode_session("t", 0)
        self.assertEqual(show(s.submit("a.solution(2)")), "2")
        self.assertEqual(show(s.submit("a.solution(3)")), "9/2")

    def test_newton_cooling(self):
        # y' = -3*(y-20), y(0) = 100 gives y = 20 + 80*exp(-3t).
        s = ode_session("-3*(y(t)-20)", 100)
        self.assertEqual(show(s.submit("a.solution(0)")), "100")
        self.assertEqual(show(s.submit("a.solution(1)")), "80*exp(-3) + 20")

    def test_variable_coefficient_growth(self):
        # y' = 2*t*y, y(0) = 1 gives y = exp(t^2), so y(1) = e.
        s = ode_session("2*t*y(t)", 1)
        self.assertEqual(show(s.submit("a.solution(1)")), "e")

    def test_logistic_exact_and_rk4(self):
        # y' = y*(1-y), y(0) = 1/2 gives y = 1/(1+exp(-t)).
        s = ode_session("y(t)*(1-y(t))", "1/2", end=2)
        self.assertEqual(show(s.submit("a.solution(0)")), "1/2")
        exact = float(s.submit("numeric(a.solution(1))").term)
        self.assertAlmostEqual(exact, 1 / (1 + math.exp(-1)), places=12)
        s.submit('b := numeric(solve(m,method:"rk4",step:1/100))')
        rk4 = float(s.submit("b.solution(1)").term)
        self.assertAlmostEqual(rk4, 1 / (1 + math.exp(-1)), delta=1e-8)

    def test_rk4_growth_matches_analytic(self):
        # RK4 with step 1/100 for y' = y tracks exp(t) closely at t = 1.
        s = Session()
        s.submit(
            "symbol t: Real\nunknown y(t: Real): Real\n"
            "m := ode(diff(y(t),t)=y(t),y,t in interval(0,2),[y(0)=1])\n"
            'a := numeric(solve(m,method:"rk4",step:1/100))'
        )
        self.assertAlmostEqual(float(s.submit("a.solution(1)").term), math.e, delta=1e-8)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(3)")

    def test_heat_second_eigenmode(self):
        # u_t = u_xx/pi^2 with u(x,0) = sin(2*pi*x) and zero endpoints has
        # solution sin(2*pi*x)*exp(-4t): the eigenvalue is (2*pi)^2/pi^2 = 4.
        s = Session()
        s.submit(
            "symbol x: Real, t: Real\n"
            "unknown u(x: Real,t: Real): Real\n"
            "rod := pde(diff(u(x,t),t)=(1/pi^2)*diff(u(x,t),x,2),u,"
            "[x in interval(0,1), t in interval(0,1)],"
            "[u(0,t)=0, u(1,t)=0, u(x,0)=sin(2*pi*x)])\n"
            "a := solve(rod)"
        )
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(show(s.submit("a.solution(1/4,0)")), "1")
        self.assertEqual(show(s.submit("a.solution(1/2,0)")), "0")
        self.assertEqual(show(s.submit("a.solution(1/4,1)")), "exp(-4)")


class MoreModelTests(unittest.TestCase):
    def solve(self, body):
        return Session().submit(body + "; solve(M())")

    def test_lp_minimum_at_corner(self):
        # Minimize 2x+3y subject to x+y>=4, x,y>=0: cheapest is x=4, y=0.
        r = self.solve(
            "model M(){decision x;decision y;constraint a:x+y>=4;"
            "constraint n:x>=0 and y>=0;minimize c:2*x+3*y}"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(show(r["point"]), "{x: 4, y: 0}")
        self.assertEqual(r["objectives"]["c"].term, 8)

    def test_lp_maximum_at_intersection(self):
        # Maximize x+y subject to 2x+y<=6, x+2y<=6, x,y>=0: optimum (2,2).
        r = self.solve(
            "model M(){decision x;decision y;constraint a:2*x+y<=6;"
            "constraint b:x+2*y<=6;constraint n:x>=0 and y>=0;maximize obj:x+y}"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(show(r["point"]), "{x: 2, y: 2}")
        self.assertEqual(r["objectives"]["obj"].term, 4)

    def test_equality_lp(self):
        # Minimize x+2y subject to x+y=5, x,y>=0: put everything in x.
        r = self.solve(
            "model M(){decision x;decision y;constraint a:x+y=5;"
            "constraint n:x>=0 and y>=0;minimize c:x+2*y}"
        )
        self.assertEqual(show(r["point"]), "{x: 5, y: 0}")
        self.assertEqual(r["objectives"]["c"].term, 5)

    def test_binary_choice(self):
        # Binary a,b with 3a+2b<=4, maximize 5a+4b: a alone (5) beats b (4);
        # both together need weight 5 and are infeasible.
        r = self.solve(
            "model M(){decision a:Binary;decision b:Binary;"
            "constraint w:3*a+2*b<=4;maximize v:5*a+4*b}"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(show(r["point"]), "{a: 1, b: 0}")
        self.assertEqual(r["objectives"]["v"].term, 5)

    def test_integer_knapsack(self):
        # Integer a,b>=0, 2a+3b<=12, maximize 3a+4b: value per weight favors
        # a (3/2 > 4/3), so a=6, b=0 gives 18.
        r = self.solve(
            "model M(){decision a:Int;decision b:Int;constraint w:2*a+3*b<=12;"
            "constraint n:a>=0 and b>=0;maximize v:3*a+4*b}"
        )
        self.assertEqual(show(r["point"]), "{a: 6, b: 0}")
        self.assertEqual(r["objectives"]["v"].term, 18)

    def test_infeasible_and_unbounded(self):
        r = self.solve(
            "model M(){decision x;constraint a:x>=2;constraint b:x<=1;minimize c:x}"
        )
        self.assertEqual(r["status"], "infeasible")
        self.assertFalse(r["hasPoint"])
        r = self.solve("model M(){decision x;constraint a:x>=0;maximize c:x}")
        self.assertEqual(r["status"], "unbounded")
        self.assertFalse(r["hasPoint"])

    def test_quadratic_on_interval(self):
        # (x-3)^2+1 on [0,10] is minimized at the vertex x=3 with value 1.
        r = self.solve(
            "model M(){decision x;constraint a:x>=0;constraint b:x<=10;"
            "minimize c:(x-3)^2+1}"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(show(r["point"]), "{x: 3}")
        self.assertEqual(r["objectives"]["c"].term, 1)


class MoreProofTests(unittest.TestCase):
    def status(self, source):
        return Session().submit(source, mode="verify")["t"]

    def test_verified_variants(self):
        for src in [
            # Difference of squares identity.
            "theorem t(x:Real,y:Real) prove (x-y)*(x+y)=x^2-y^2 by ring",
            # Sum of two squares is nonnegative.
            "theorem t(x:Real,y:Real) prove (x-1)^2+(y+2)^2>=0 by nonnegative",
            # Linear consequence of a hypothesis.
            "theorem t(x:Real) given x<=3 prove 2*x+1<=7 by order",
            # Product of squares is nonnegative.
            "theorem t(x:Real,y:Real) prove x^2*y^2>=0 by nonnegative",
            # Even power is nonnegative.
            "theorem t(x:Real) prove x^4>=0 by squares",
            # Explicit two-step plan with order finish.
            (
                "theorem t(x:Real,y:Real) prove (x-1)^2+(y+2)^2>=0 by "
                "{have a:(x-1)^2>=0 by squares; have b:(y+2)^2>=0 by squares; finish order}"
            ),
        ]:
            with self.subTest(src=src):
                report = self.status(src)
                self.assertEqual(report["status"], "verified")
                self.assertFalse(report["goals"])

    def test_open_failed_unsupported(self):
        for status, src in [
            # True but no proof plan supplied: stays open.
            ("open", "theorem t(x:Real) prove (x+1)^2>=0"),
            # False at x=1/2, so the squares hint cannot verify it.
            ("failed", "theorem t(x:Real) prove x^2>=x by squares"),
            # exp is outside the polynomial fragment.
            ("unsupported", "theorem t(x:Real) prove exp(x)>0 by order"),
        ]:
            with self.subTest(src=src):
                self.assertEqual(self.status(src)["status"], status)

    def test_denominator_guards_become_goals(self):
        # (x^2-1)/(x-1) = x+1 only where x != 1; the guard stays as a goal.
        report = self.status("theorem t(x:Real) prove (x^2-1)/(x-1)=x+1 by ring")
        self.assertEqual(report["status"], "open")
        self.assertIn("x-1 != 0", report["goals"])
        # Even a denominator that is never zero leaves its guard goal; the
        # checker does not discharge x^2+1 != 0 on its own.
        report = self.status("theorem t(x:Real) prove (x^2+1)/(x^2+1)=1 by ring")
        self.assertEqual(report["status"], "open")
        self.assertIn("x^2+1 != 0", report["goals"])


if __name__ == "__main__":
    unittest.main()
