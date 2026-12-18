"""Deeper ODE, optimization-model, and proof/guard conformance tests.

Expected values are derived analytically in each test. Method references:
first-order linear and Bernoulli equations, e.g.
https://math.libretexts.org/Bookshelves/Differential_Equations/A_First_Course_in_Differential_Equations_for_Scientists_and_Engineers_(Herman)/01:_First_Order_ODEs/1.04:_Other_First_Order_Equations
and the Forma language guide's ODE/optimization/verification sections.
"""

import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def ode_session(rhs, initial="1", interval="interval(0,4)", at="y(0)"):
    s = Session()
    s.submit(
        "symbol t: Real\nunknown y(t: Real): Real\n"
        f"p := ode(diff(y(t),t)={rhs}, y, t in {interval}, [{at}={initial}]); "
        "a := solve(p)"
    )
    return s


class MoreDifferential2Tests(unittest.TestCase):
    def test_sine_forcing_pure(self):
        # y' = sin(t), y(0)=1 integrates to y = 2 - cos(t).
        s = ode_session("sin(t)")
        self.assertEqual(show(s.submit("a.solution(0)")), "1")
        self.assertEqual(show(s.submit("a.solution(1)")), "2 - cos(1)")
        self.assertAlmostEqual(
            float(s.submit("numeric(a.solution(pi))").term), 3.0, places=12
        )

    def test_damped_sine_forcing(self):
        # Integrating factor e^t for y' + y = sin(t), y(0)=0 gives
        # y = (sin(t) - cos(t) + exp(-t)) / 2.
        s = ode_session("-y(t)+sin(t)", initial="0")
        self.assertEqual(
            show(s.submit("a.solution(1)")), "-cos(1)/2 + exp(-1)/2 + sin(1)/2"
        )
        self.assertAlmostEqual(
            float(s.submit("numeric(a.solution(2))").term),
            (math.sin(2) - math.cos(2) + math.exp(-2)) / 2,
            places=12,
        )

    def test_bernoulli_equation(self):
        # y' = -y + y^2 is Bernoulli with n=2; v=1/y gives v' = v - 1,
        # and y(0)=1/2 fixes y = 1 / (1 + exp(t)).
        s = ode_session("-y(t)+y(t)^2", initial="1/2")
        self.assertEqual(show(s.submit("a.solution(0)")), "1/2")
        self.assertEqual(show(s.submit("a.solution(1)")), "1/(1 + e)")
        self.assertAlmostEqual(
            float(s.submit("numeric(a.solution(2))").term),
            1 / (1 + math.exp(2)),
            places=12,
        )

    def test_exponential_and_cosine_forcing(self):
        # y' = exp(t), y(0)=0 -> exp(t)-1; y' = cos(2t), y(0)=0 -> sin(2t)/2.
        s = ode_session("exp(t)", initial="0")
        self.assertEqual(show(s.submit("a.solution(1)")), "-1 + e")
        s = ode_session("cos(2*t)", initial="0")
        self.assertEqual(show(s.submit("a.solution(1)")), "sin(2)/2")

    def test_initial_value_at_nonzero_time(self):
        # y' = -y with y(1)=2 gives y(t) = 2*exp(1-t) on [1,3] only.
        s = ode_session("-y(t)", initial="2", interval="interval(1,3)", at="y(1)")
        self.assertEqual(show(s.submit("a.solution(1)")), "2")
        self.assertEqual(show(s.submit("a.solution(2)")), "2*exp(-1)")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(0)")

    def test_rk4_step_sensitivity(self):
        # For y'=y, y(0)=1 the exact value at t=1 is e. RK4 error is
        # O(h^4), so halving-ish steps must strictly shrink the error.
        errors = []
        for step in ("1/2", "1/4", "1/10"):
            s = Session()
            s.submit(
                "symbol t: Real\nunknown y(t: Real): Real\n"
                "p := ode(diff(y(t),t)=y(t), y, t in interval(0,1), [y(0)=1]); "
                f'a := numeric(solve(p, method:"rk4", step:{step}))'
            )
            errors.append(abs(float(s.submit("a.solution(1)").term) - math.e))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[2], 1e-5)

    def test_heat_third_eigenmode(self):
        # u_t = u_xx/pi^2 with u(x,0)=sin(3*pi*x) separates as
        # u = exp(-9*t)*sin(3*pi*x); residual must vanish exactly.
        s = Session()
        s.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real,t: Real): Real
            rod := pde(diff(u(x,t),t)=(1/pi^2)*diff(u(x,t),x,2), u,
                [x in interval(0,1), t in interval(0,1)],
                [u(0,t)=0, u(1,t)=0, u(x,0)=sin(3*pi*x)])
            a := solve(rod)
            """
        )
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(show(s.submit("a.solution(1/6,0)")), "1")
        self.assertEqual(show(s.submit("a.solution(1/2,1)")), "-exp(-9)")
        self.assertEqual(show(s.submit("a.solution(1/3,1)")), "0")

    def test_ode_solution_satisfies_initial_and_decay_rate(self):
        # y' = -3y + 6, y(0)=0 -> y = 2 - 2*exp(-3t), approaching 2.
        s = ode_session("-3*y(t)+6", initial="0")
        self.assertEqual(show(s.submit("a.solution(1)")), "2 - 2*exp(-3)")
        value = float(s.submit("numeric(a.solution(4))").term)
        self.assertAlmostEqual(value, 2 - 2 * math.exp(-12), places=12)
        self.assertLess(value, 2.0)


class MoreModel2Tests(unittest.TestCase):
    def test_lp_three_variables(self):
        # Fill highest coefficients first: b=4, a=4, then c=2 of the
        # shared cap 10, giving 2*4 + 3*4 + 2 = 22.
        p = Session().submit(
            """
            model M() {
                decision a
                decision b
                decision c
                constraint n: a>=0 and b>=0 and c>=0
                constraint cap: a+b+c<=10
                constraint ca: a<=4
                constraint cb: b<=4
                constraint cc: c<=4
                maximize f: 2*a+3*b+c
            }
            solve(M())
            """
        )
        self.assertEqual(p["status"], "optimal")
        self.assertEqual(show(p["point"]), "{a: 4, b: 4, c: 2}")
        self.assertEqual(p["objectives"]["f"].term, 22)
        self.assertEqual(p["gap"].term, 0)

    def test_integer_parity_and_equality(self):
        # 2x<=7 with x integer caps at 3, not the continuous 7/2.
        p = Session().submit(
            "model M(){decision x:Int; constraint c:x>=0 and 2*x<=7; "
            "maximize f:x}; solve(M())"
        )
        self.assertEqual(p["point"]["x"].term, 3)
        # x+y=7, maximize 2x+3y puts everything into y: 21.
        p = Session().submit(
            "model M(){decision x:Int; decision y:Int; "
            "constraint c:x>=0 and y>=0 and x+y=7; maximize f:2*x+3*y}; solve(M())"
        )
        self.assertEqual(show(p["point"]), "{x: 0, y: 7}")
        self.assertEqual(p["objectives"]["f"].term, 21)

    def test_weighted_policy_direction(self):
        # cost=x, emissions=10-x on [0,10]. Heavy cost weight picks
        # x=0; heavy emissions weight picks x=10.
        base = (
            "model M(){decision x; constraint c:x>=0 and x<=10; "
            "minimize cost:x; minimize emissions:10-x}\n"
        )
        p = Session().submit(base + "solve(M(),policy:weighted(cost:1,emissions:1/10))")
        self.assertEqual(p["point"]["x"].term, 0)
        self.assertEqual(show(p["objectives"]), "{cost: 0, emissions: 10}")
        p = Session().submit(base + "solve(M(),policy:weighted(cost:1/10,emissions:1))")
        self.assertEqual(p["point"]["x"].term, 10)
        self.assertEqual(show(p["objectives"]), "{cost: 10, emissions: 0}")

    def test_lex_policy_emissions_first(self):
        base = (
            "model M(){decision x; constraint c:x>=0 and x<=10; "
            "minimize cost:x; minimize emissions:10-x}\n"
        )
        p = Session().submit(base + 'solve(M(),policy:lex("emissions","cost"))')
        self.assertEqual(p["point"]["x"].term, 10)
        p = Session().submit(base + 'solve(M(),policy:lex("cost","emissions"))')
        self.assertEqual(p["point"]["x"].term, 0)

    def test_pareto_endpoints(self):
        # Every x in [0,10] is Pareto-optimal for (x, 10-x); sampled
        # points must include both endpoints and report partial coverage.
        p = Session().submit(
            "model M(){decision x; constraint c:x>=0 and x<=10; "
            "minimize cost:x; minimize emissions:10-x}\n"
            "solve(M(),policy:pareto(limit:5))"
        )
        self.assertEqual(p["coverage"], "partial")
        xs = {point["point"]["x"].term for point in p["points"]}
        self.assertIn(0, xs)
        self.assertIn(10, xs)
        for point in p["points"]:
            total = point["objectives"]["cost"].term + point["objectives"]["emissions"].term
            self.assertEqual(total, 10)

    def test_three_scenario_expected_cost(self):
        # Reserve costs 2/unit, recourse 1/unit/scenario, demands
        # 2/5/9. Total at reserve r is 2r + sum(max(0, d-r)), minimized
        # at 14 (attained for r in [2,5], so check the objective).
        p = Session().submit(
            """
            model R() {
                scenarios := 1..3
                demand := [2,5,9]
                decision reserve
                decision extra[s in scenarios]
                constraint i: reserve>=0
                constraint r[s in scenarios]: extra[s]>=0
                constraint cover[s in scenarios]: reserve+extra[s]>=demand[s]
                minimize expected: 2*reserve+sum(i in scenarios,extra[i])
            }
            solve(R())
            """
        )
        self.assertEqual(p["status"], "optimal")
        self.assertEqual(p["objectives"]["expected"].term, 14)
        self.assertEqual(p["bound"].term, 14)
        reserve = p["point"]["reserve"].term
        self.assertGreaterEqual(reserve, 2)
        self.assertLessEqual(reserve, 5)

    def test_positive_definite_quadratic_two_variables(self):
        # x^2-4x+y^2+2y = (x-2)^2 + (y+1)^2 - 5, minimum -5 at (2,-1).
        p = Session().submit(
            "model M(){decision x; decision y; "
            "minimize f:x^2-4*x+y^2+2*y}; solve(M())"
        )
        self.assertEqual(p["status"], "optimal")
        self.assertEqual(show(p["point"]), "{x: 2, y: -1}")
        self.assertEqual(p["objectives"]["f"].term, -5)

    def test_require_precondition(self):
        model = (
            "model M(cap){require cap>0; decision x; "
            "constraint c:x>=0 and x<=cap; maximize f:x}\n"
        )
        p = Session().submit(model + "solve(M(5))")
        self.assertEqual(p["point"]["x"].term, 5)
        with self.assertRaisesRegex(FormaError, "E_INPUT"):
            Session().submit(model + "solve(M(-1))")

    def test_indexed_integer_decisions(self):
        # Five units to allocate, values 2/5/3: all five go to item 2.
        p = Session().submit(
            """
            model M() {
                items := 1..3
                decision q[i in items]:Int
                constraint n[i in items]: q[i]>=0
                constraint cap: sum(i in items,q[i])<=5
                maximize f: sum(i in items,[2,5,3][i]*q[i])
            }
            solve(M())
            """
        )
        self.assertEqual(show(p["point"]["q"]), "[0, 5, 0]")
        self.assertEqual(p["objectives"]["f"].term, 25)


class MoreProof2Tests(unittest.TestCase):
    def status(self, src):
        return Session().submit(src, mode="verify")["t"]

    def test_hypothesis_chains(self):
        for src in [
            "theorem t(x:Real,y:Real,z:Real) given x<=y and y<=z prove x<=z by order",
            "theorem t(x:Real,y:Real) given x>=2 and y>=3 prove x+y>=5 by order",
            "theorem t(x:Real,y:Real) given x>=1 and y>=x prove y>=1 by order",
            "theorem t(x:Real) given x>=2 and x<=5 prove x<=10 by order",
        ]:
            with self.subTest(src=src):
                report = self.status(src)
                self.assertEqual(report["status"], "verified")
                self.assertFalse(report["goals"])

    def test_affine_bound_from_hypothesis(self):
        report = self.status(
            "theorem t(x:Real) given x>=3 prove 2*x+1>=7 by order"
        )
        self.assertEqual(report["status"], "verified")

    def test_have_chain(self):
        # x^2>=0 by squares, then order finishes x^2+2>=2.
        report = self.status(
            "theorem t(x:Real) prove x^2+2>=2 "
            "by {have h: x^2>=0 by squares; finish order}"
        )
        self.assertEqual(report["status"], "verified")
        self.assertIn("squares", report["hints"])

    def test_even_power_nonnegative(self):
        for src in [
            "theorem t(x:Real) prove x^4>=0 by squares",
            "theorem t(x:Real,y:Real) prove x^2+y^4>=0 by nonnegative",
            "theorem t(x:Int) prove x+1>x by order",
        ]:
            with self.subTest(src=src):
                self.assertEqual(self.status(src)["status"], "verified")

    def test_sqrt_guard_assumptions(self):
        # sqrt(x^2) is |x| in general; the sign assumption decides it.
        s = Session()
        s.submit("symbol x: Real")
        self.assertEqual(show(s.submit("simplify(sqrt(x^2))")), "abs(x)")
        self.assertEqual(
            show(s.submit("assuming x>=0 {simplify(sqrt(x^2))}")), "x where x >= 0"
        )
        self.assertEqual(
            show(s.submit("assuming x<0 {simplify(sqrt(x^2))}")), "-x where x < 0"
        )
        # The polynomial checker has no sqrt definition, even guarded.
        report = self.status(
            "theorem t(x:Real) given x>=0 prove sqrt(x^2)=x by ring"
        )
        self.assertEqual(report["status"], "unsupported")
        self.assertTrue(any("sqrt" in goal for goal in report["goals"]))

    def test_log_exp_guards(self):
        s = Session()
        s.submit("symbol x: Real")
        # log(exp(x)) = x for all real x; exp(log(x)) needs x > 0.
        self.assertEqual(show(s.submit("simplify(log(exp(x)))")), "x")
        self.assertEqual(
            show(s.submit("simplify(exp(log(x)))")), "x where x > 0"
        )
        report = self.status("theorem t(x:Real) prove log(exp(x))=x by ring")
        self.assertEqual(report["status"], "unsupported")
        self.assertTrue(any("log" in goal for goal in report["goals"]))

    def test_denominator_guard_goals(self):
        # A variable denominator leaves a nonzero obligation, even when
        # the same fact is stated as a hypothesis.
        report = self.status("theorem t(x:Real) prove 1/(x+1)=1/(x+1) by ring")
        self.assertEqual(report["status"], "open")
        self.assertIn("x+1 != 0", report["goals"])
        report = self.status(
            "theorem t(x:Real) given x!=0 prove x/x=1 by ring"
        )
        self.assertEqual(report["status"], "open")
        self.assertIn("x != 0", report["goals"])

    def test_cancellation_condition_travels(self):
        # (x^2-1)/(x-1) simplifies to x+1 only where x != 1; the
        # condition must block substitution at the pole.
        s = Session()
        s.submit("symbol x: Real")
        self.assertEqual(
            show(s.submit("conditions(simplify((x^2-1)/(x-1)))")), "x - 1 != 0"
        )
        self.assertEqual(
            show(s.submit("subst(simplify((x^2-1)/(x-1)),x=3)")), "4"
        )
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("subst(simplify((x^2-1)/(x-1)),x=1)")


if __name__ == "__main__":
    unittest.main()
