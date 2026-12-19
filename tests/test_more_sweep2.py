"""Wave-7 sweep: proof plans, model reports/policies, ODE/PDE adapters.

Expected values are derived by hand from the mathematics (separation of
variables, integrating factors, LP vertices, polynomial identities) and the
contracts in docs/Forma-Specification.md sections 08-13.  Mathematical
background: OpenStax Calculus Volume 2, differential equations
(https://openstax.org/books/calculus-volume-2/pages/4-introduction) and
OpenStax Calculus Volume 1, optimization
(https://openstax.org/books/calculus-volume-1/pages/4-7-applied-optimization-problems).
Cases where the
implementation reports a limitation (unsupported / failed / open) assert that
honest report rather than a fabricated success; they are characterization
tests, not claims that the limitation is mathematically necessary.
"""

import math
import unittest
from importlib.util import find_spec

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def verify(src):
    return Session().submit(src + "; verify(t)")


class ProofSweepTests(unittest.TestCase):
    def test_multi_variable_ring_and_squares(self):
        self.assertEqual(
            verify("theorem t(x:Real,y:Real) prove (x+y)^2=x^2+2*x*y+y^2 by ring")["status"],
            "verified",
        )
        r = verify("theorem t(x:Real,y:Real) prove x^2+y^2>=0 by nonnegative")
        self.assertEqual((r["status"], r["goals"]), ("verified", ()))

    def test_int_and_rat_domains(self):
        self.assertEqual(verify("theorem t(n:Int) prove n^2>=0 by squares")["status"], "verified")
        r = verify("theorem t(q:Rat) given q>=1/2 prove q>=0 by order")
        self.assertEqual((r["status"], r["given"]), ("verified", "q>=1/2"))

    def test_given_equality_and_chained_bounds(self):
        self.assertEqual(
            verify("theorem t(x:Real) given x=3 prove x+1=4 by order")["status"], "verified"
        )
        self.assertEqual(
            verify("theorem t(x:Real) given 0<=x<=2 prove x<=3 by order")["status"], "verified"
        )

    def test_false_have_fails_and_names_goal(self):
        r = verify("theorem t(x:Real) prove x>=0 by {have h: x>=0 by order; finish order}")
        self.assertEqual(r["status"], "failed")
        self.assertIn("h failed: x>=0", r["goals"])
        self.assertIn("x>=0", r["goals"])

    def test_unknown_hint_is_name_error(self):
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit("theorem t(x:Real) prove x=x by magic")

    def test_strict_product_is_not_verified(self):
        # x*x > 0 is true for x > 0, but the nonnegative hint only composes
        # non-strict facts, so the checker must not claim verification.
        r = verify("theorem t(x:Real) given x>0 prove x*x>0 by nonnegative")
        self.assertEqual(r["status"], "failed")
        self.assertIn("x*x>0", r["goals"])

    def test_false_and_unsupported_statements(self):
        self.assertEqual(verify("theorem t(x:Real) prove x^2<0 by squares")["status"], "failed")
        self.assertEqual(
            verify("theorem t(x:Real) prove x^3>=0 by nonnegative")["status"], "failed"
        )
        self.assertEqual(
            verify("theorem t(x:Real) prove abs(x)>=0 by nonnegative")["status"], "verified"
        )
        r = verify("theorem t(x:Real) prove sin(x)>=-1 by nonnegative")
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("unsupported function sin", r["goals"])

    def test_denominator_obligation_survives_given_neq(self):
        # Spec A13: the nonzero obligation is retained; a stated x != 0
        # hypothesis does not discharge it in this checker.
        r = verify("theorem t(x:Real) given x!=0 prove x/x=1 by ring")
        self.assertEqual(r["status"], "open")
        self.assertIn("x != 0", r["goals"])

    def test_digest_depends_on_statement(self):
        s = Session()
        s.submit(
            "theorem a(x:Real) prove x=x by ring;"
            "theorem b(x:Real) prove x+0=x by ring"
        )
        self.assertNotEqual(s.submit("verify(a).digest"), s.submit("verify(b).digest"))
        self.assertEqual(s.submit("verify(a).digest"), s.submit("verify(a).digest"))

    def test_theorem_redefinition_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit(
                "theorem t(x:Real) prove x=x by ring;"
                "theorem t(x:Real) prove x+1=x by ring"
            )

    def test_nested_function_unfolding(self):
        s = Session()
        s.submit("f(x):=x+1; g(x):=f(x)^2; theorem t(x:Real) prove g(x)=x^2+2*x+1 by ring")
        self.assertEqual(s.submit("verify(t).status"), "verified")

    def test_have_chain_uses_previous_facts(self):
        # x >= 2 implies x^2 - 4 = (x-2)(x+2) >= 0.
        r = verify(
            "theorem t(x:Real) given x>=2 prove x^2>=4 by "
            "{have h: x>=0 by order; have s: (x-2)*(x+2)>=0 by nonnegative; finish order}"
        )
        self.assertEqual(r["status"], "verified")
        self.assertEqual(r["hints"], ("order", "nonnegative", "order"))


class ModelSweepTests(unittest.TestCase):
    def test_derived_member_depends_on_decision(self):
        r = Session().submit(
            "model M(){decision x; y:=2*x+1; constraint c:x>=3; minimize f:y}; solve(M())"
        )
        self.assertEqual((r["status"], show(r["point"]), show(r["objectives"])),
                         ("optimal", "{x: 3}", "{f: 7}"))
        self.assertEqual((r["bound"].term, r["gap"].term), (7, 0))

    def test_empty_constraint_family_contributes_nothing(self):
        # Spec section 10: an empty indexed family adds no constraints, so
        # minimizing a free decision is unbounded, not infeasible.
        r = Session().submit(
            "model M(){decision x; constraint c[i in 3..1]: x>=i; minimize f:x}; solve(M())"
        )
        self.assertEqual((r["status"], r["hasPoint"]), ("unbounded", False))

    def test_indexed_decisions_point_shape(self):
        r = Session().submit(
            "model M(){decision x[i in 1..3]; constraint c[i in 1..3]: x[i]>=i;"
            " minimize f:sum(i in 1..3,x[i])}; solve(M())"
        )
        self.assertEqual(show(r["point"]), "{x: [1, 2, 3]}")
        self.assertEqual(r["objectives"]["f"].term, 6)

    def test_set_index_keys_are_retained(self):
        r = Session().submit(
            "model M(){decision x[i in set(3,1,2)];"
            " constraint c[i in set(3,1,2)]: x[i]>=i;"
            " minimize f:sum(i in set(3,1,2),x[i])}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 6)
        for key in ("[3]: 3", "[1]: 1", "[2]: 2"):
            self.assertIn(key, show(r["point"]))

    def test_guarded_objective_preserves_zero_exclusion(self):
        # x/x excludes 0 (spec section 10); the solver must preserve x != 0
        # rather than silently returning 0 or dropping the guard.
        r = Session().submit(
            "model M(){decision x; constraint c:-1<=x<=1; minimize f:x/x}; solve(M())"
        )
        self.assertEqual((r["termination"], r["status"], r["hasPoint"]), ("completed", "optimal", True))
        self.assertNotEqual(r["point"]["x"].term, 0)
        self.assertEqual(r["objectives"]["f"].term, 1)
        # Narrowing the box to {0} must be infeasible because x/x excludes 0.
        r0 = Session().submit(
            "model M0(){decision x; constraint c:x=0; minimize f:x/x}; solve(M0())"
        )
        self.assertEqual((r0["termination"], r0["status"], r0["hasPoint"]), ("completed", "infeasible", False))

    def test_weighted_policy_converts_maximization_sign(self):
        # Weighted sum is -a + b = -x + x = 0 everywhere on [0,4]; any
        # feasible point is optimal and original objective signs are kept.
        r = Session().submit(
            "model M(){decision x; constraint c:0<=x<=4; maximize a:x; minimize b:x};"
            " solve(M(),policy:weighted(a:1,b:1))"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["a"].term, r["objectives"]["b"].term)
        self.assertTrue(0 <= r["point"]["x"].term <= 4)

    def test_policy_validation_errors(self):
        base = ("model M(){decision x; constraint c:0<=x<=1;"
                " minimize a:x; minimize b:1-x}; ")
        for suffix in ('solve(M(),policy:weighted(a:0,b:0))',
                       'solve(M(),policy:weighted(a:-1,b:1))',
                       'solve(M(),policy:lex("a"))',
                       'solve(M(),policy:pareto(limit:0))'):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(FormaError, "E_POLICY"):
                Session().submit(base + suffix)

    def test_guarantee_requests_are_reported_honestly(self):
        base = "model M(){decision x; constraint c:x>=2; minimize f:x}; "
        r = Session().submit(base + 'solve(M(),guarantee:"global")')
        self.assertEqual((r["status"], tuple(r["diagnostics"])), ("optimal", ()))
        # Continuous rational LP produces an independently checked dual certificate.
        r = Session().submit(base + 'solve(M(),guarantee:"verified")')
        self.assertEqual(r["evidence"], "checked_certificate")
        self.assertEqual(tuple(r["diagnostics"]), ())
        # Integer optimization without a checked certificate reports unmet guarantee honestly.
        int_m = "model I(){decision x: Int; constraint c:x>=2; minimize f:x}; "
        ri = Session().submit(int_m + 'solve(I(),guarantee:"verified")')
        self.assertEqual(ri["evidence"], "solver_report")
        self.assertIn("unmet guarantee verified", ri["diagnostics"])

    def test_free_decision_has_no_implicit_nonnegativity(self):
        r = Session().submit(
            "model M(){decision x; constraint c:x>=-5; minimize f:x}; solve(M())"
        )
        self.assertEqual((show(r["point"]), r["bound"].term), ("{x: -5}", -5))
        self.assertEqual(r["trace"]["boundDirection"], "lower")

    def test_degenerate_and_redundant_constraints(self):
        r = Session().submit(
            "model M(){decision x; decision y; constraint c:x+y=4;"
            " constraint d:x>=0 and y>=0; maximize f:x+y}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 4)
        self.assertEqual(r["trace"]["boundDirection"], "upper")
        r = Session().submit(
            "model M(){decision x; constraint a:x>=1; constraint b:x>=0;"
            " constraint c:x<=10; minimize f:x}; solve(M())"
        )
        self.assertEqual(show(r["point"]), "{x: 1}")

    def test_training_control_validation(self):
        base = "model M(){decision x; minimize f:(x-1)^2}; "
        for suffix in ('solve(M(),method:"gradient_descent",batch:5,steps:2)',
                       'solve(M(),method:"gradient_descent",rate:-1,steps:2)',
                       'solve(M(),method:"adam",start:point(y:0),steps:2)'):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(FormaError, "E_ARG"):
                Session().submit(base + suffix)

    def test_start_at_optimum_is_stationary(self):
        r = Session().submit(
            "model M(){decision x; minimize f:(x-3)^2};"
            ' solve(M(),method:"gradient_descent",start:point(x:3),rate:1/10,steps:5)'
        )
        self.assertEqual(r["status"], "stationary")
        self.assertAlmostEqual(float(r["point"]["x"].term), 3.0, places=12)
        self.assertIsNone(r["bound"])  # stationarity is not a global bound

    def test_gradient_descent_seed_is_reproducible(self):
        s = Session()
        s.submit("model M(){decision x; minimize f:(x-2)^2}")
        call = 'solve(M(),method:"gradient_descent",rate:1/10,steps:3,seed:7)'
        self.assertEqual(s.submit(call + ".point.x").term,
                         s.submit(call + ".point.x").term)

    def test_seconds_and_tolerance_controls(self):
        base = "model M(){decision x; constraint c:x>=0; minimize f:x}; "
        r = Session().submit(base + "solve(M(),seconds:5)")
        self.assertEqual((r["status"], r["trace"]["seconds"]), ("optimal", 5.0))
        r = Session().submit(base + "solve(M(),atol:-1)")
        self.assertEqual((r["termination"], r["status"]), ("unsupported", "unknown"))

    def test_pareto_maximization_endpoints(self):
        r = Session().submit(
            "model M(){decision x; constraint c:0<=x<=4;"
            " maximize a:x; maximize b:4-x}; solve(M(),policy:pareto(limit:3))"
        )
        self.assertEqual(r["coverage"], "partial")
        pairs = {(p["objectives"]["a"].term, p["objectives"]["b"].term)
                 for p in r["points"]}
        self.assertEqual(pairs, {(4, 0), (0, 4)})

    def test_require_with_undecided_data(self):
        with self.assertRaisesRegex(FormaError, "E_UNDECIDED"):
            Session().submit(
                "symbol d:Real; model M(v){require v>=0; decision x; minimize f:x};"
                " solve(M(d))"
            )

    def test_lex_three_objectives(self):
        r = Session().submit(
            "model M(){decision x; decision y; constraint c:x+y=4;"
            " constraint d:x>=0 and y>=0; minimize a:x+y; minimize b:x;"
            ' minimize c2:y}; solve(M(),policy:lex("a","b","c2"))'
        )
        self.assertEqual(show(r["point"]), "{x: 0, y: 4}")
        self.assertEqual(show(r["objectives"]), "{a: 4, b: 0, c2: 4}")

    def test_binary_indexed_selection(self):
        # Choose exactly two of weights 1..4 maximizing the sum: {3,4} -> 7.
        r = Session().submit(
            "model M(){decision b[i in 1..4]:Binary;"
            " constraint c:sum(i in 1..4,b[i])=2;"
            " maximize f:sum(i in 1..4,i*b[i])}; solve(M())"
        )
        self.assertEqual(show(r["point"]), "{b: [0, 0, 1, 1]}")
        self.assertEqual(r["objectives"]["f"].term, 7)

    def test_integer_negative_bounds(self):
        # 2x >= -7 with x integer means x >= -3 (not -7/2 rounded down).
        r = Session().submit(
            "model M(){decision x:Int; constraint c:-7<=2*x;"
            " constraint d:x<=0; minimize f:x}; solve(M())"
        )
        self.assertEqual(show(r["point"]), "{x: -3}")

    def test_quadratic_maximum_and_cubic_on_interval(self):
        r = Session().submit(
            "model M(){decision x; constraint c:0<=x<=4;"
            " maximize f:-(x-1)^2+5}; solve(M())"
        )
        self.assertEqual((show(r["point"]), r["objectives"]["f"].term), ("{x: 1}", 5))
        r = Session().submit(
            "model M(){decision x; constraint c:-1<=x<=2;"
            " minimize f:x^3-3*x}; solve(M())"
        )
        self.assertEqual((show(r["point"]), r["objectives"]["f"].term), ("{x: 1}", -2))

    def test_abs_objective_unsupported(self):
        r = Session().submit(
            "model M(){decision x; constraint c:-2<=x<=2;"
            " minimize f:abs(x-1)}; solve(M())"
        )
        self.assertEqual((r["termination"], r["hasPoint"]), ("unsupported", False))

    def test_model_instance_is_reusable(self):
        s = Session()
        s.submit("model M(v){decision x; constraint c:x>=v; minimize f:x}; m:=M(2)")
        self.assertEqual(show(s.submit("[solve(m).objectives.f, solve(m).objectives.f]")),
                         "[2, 2]")

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_highs_maximization_bound_direction(self):
        r = Session().submit(
            "model M(){decision x; decision y; constraint c:x+y<=4;"
            ' constraint d:x>=0 and y>=0; maximize f:2*x+y}; solve(M(),method:"highs")'
        )
        self.assertEqual(r["status"], "optimal")
        self.assertAlmostEqual(float(r["objectives"]["f"].term), 8.0, places=9)
        self.assertEqual(r["trace"]["boundDirection"], "upper")


ODE = "symbol t:Real\nunknown y(t:Real):Real\n"


class OdeSweepTests(unittest.TestCase):
    def solve_value(self, problem, value_at):
        s = Session()
        s.submit(ODE + problem)
        return s, s.submit(value_at)

    def test_separable_quadratic_growth(self):
        # y' = y^2, y(0)=1  =>  y = 1/(1-t), so y(1/4) = 4/3.
        _, v = self.solve_value(
            "p:=ode(diff(y(t),t)=y(t)^2,y,t in interval(0,1/2),[y(0)=1]); a:=solve(p)",
            "a.solution(1/4)",
        )
        self.assertEqual(show(v), "4/3")

    def test_variable_coefficient_and_cos_forcing(self):
        # y' = t*y, y(0)=2 => y = 2*exp(t^2/2); y(1) = 2*exp(1/2).
        _, v = self.solve_value(
            "p:=ode(diff(y(t),t)=t*y(t),y,t in interval(0,2),[y(0)=2]); a:=solve(p)",
            "a.solution(1)",
        )
        self.assertEqual(show(v), "2*exp(1/2)")
        # y' = cos t, y(0)=0 => y = sin t; y(pi/2) = 1.
        _, v = self.solve_value(
            "p:=ode(diff(y(t),t)=cos(t),y,t in interval(0,3),[y(0)=0]); a:=solve(p)",
            "a.solution(pi/2)",
        )
        self.assertEqual(show(v), "1")

    def test_resonant_exponential_forcing(self):
        # y' = y + exp(t), y(0)=0 => y = t*exp(t); y(1) = e.
        _, v = self.solve_value(
            "p:=ode(diff(y(t),t)=y(t)+exp(t),y,t in interval(0,2),[y(0)=0]); a:=solve(p)",
            "a.solution(1)",
        )
        self.assertEqual(show(v), "e")

    def test_reversed_interval_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            Session().submit(
                ODE + "p:=ode(diff(y(t),t)=-y(t),y,t in interval(2,0),[y(0)=1])"
            )

    def test_initial_condition_outside_interval_has_no_solution(self):
        s = Session()
        s.submit(ODE + "p:=ode(diff(y(t),t)=-y(t),y,t in interval(0,1),[y(2)=1]);"
                       " a:=solve(p)")
        with self.assertRaisesRegex(FormaError, "E_FIELD"):
            s.submit("a.solution(0)")

    def test_two_initial_conditions_unsupported(self):
        r = Session().submit(
            ODE + "p:=ode(diff(y(t),t)=-y(t),y,t in interval(0,1),"
                  "[y(0)=1,y(1)=0]); solve(p)"
        )
        self.assertEqual((r["termination"], r["status"]), ("unsupported", "unknown"))

    def test_vector_ode_unsupported(self):
        r = Session().submit(
            ODE + "unknown z(t:Real):Real;"
                  " p:=ode([diff(y(t),t)=z(t),diff(z(t),t)=-y(t)],y,"
                  "t in interval(0,1),[y(0)=0]); solve(p)"
        )
        self.assertEqual((r["termination"], r["status"]), ("unsupported", "unknown"))

    def test_rk4_interpolated_value(self):
        # Linear interpolation between RK4 nodes at 0 and 1/2 for y'=-y.
        s = Session()
        s.submit(ODE + 'p:=ode(diff(y(t),t)=-y(t),y,t in interval(0,1),[y(0)=1]);'
                       ' a:=numeric(solve(p,method:"rk4",step:1/2))')
        v = s.submit("a.solution(1/4)")
        self.assertAlmostEqual(float(v.term), 0.8033854166666667, places=12)
        self.assertEqual(s.submit("info(a.solution(1/4)).sample"), "interpolated")
        # Interpolation is not the analytic value exp(-1/4).
        self.assertGreater(abs(float(v.term) - math.exp(-0.25)), 0.01)

    def test_rk4_step_and_method_validation(self):
        base = ODE + "p:=ode(diff(y(t),t)=-y(t),y,t in interval(0,1),[y(0)=1]); "
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit(base + 'solve(p,method:"rk4",step:-1)')
        r = Session().submit(base + 'solve(p,method:"euler")')
        self.assertEqual((r["termination"], r["status"]), ("unsupported", "unknown"))

    def test_symbolic_solution_argument_carries_interval_guard(self):
        s = Session()
        s.submit(ODE + "p:=ode(diff(y(t),t)=-y(t),y,t in interval(0,4),[y(0)=3]);"
                       " a:=solve(p); symbol s:Real")
        self.assertEqual(show(s.submit("a.solution(s)")),
                         "3*exp(-s) where (s >= 0) and (s <= 4)")

    def heat(self, equation, bounds, initial, tail):
        src = ("symbol x:Real,t:Real\nunknown u(x:Real,t:Real):Real\n"
               f"p:=pde({equation},u,{bounds},{initial}); {tail}")
        return Session().submit(src)

    def test_heat_amplitude_two(self):
        v = self.heat(
            "diff(u(x,t),t)=diff(u(x,t),x,2)/pi^2",
            "[x in interval(0,1),t in interval(0,1)]",
            "[u(0,t)=0,u(1,t)=0,u(x,0)=2*sin(pi*x)]",
            "a:=solve(p); a.solution(1/2,0)",
        )
        self.assertEqual(show(v), "2")

    def test_heat_length_two_rod(self):
        # Eigenmode sin(pi*x/2) on [0,2] decays like exp(-pi^2*t/4).
        s = Session()
        s.submit(
            "symbol x:Real,t:Real\nunknown u(x:Real,t:Real):Real\n"
            "p:=pde(diff(u(x,t),t)=diff(u(x,t),x,2),u,"
            "[x in interval(0,2),t in interval(0,1)],"
            "[u(0,t)=0,u(2,t)=0,u(x,0)=sin(pi*x/2)]); a:=solve(p)"
        )
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(show(s.submit("a.solution(1,1)")), "exp(-pi^2/4)")

    def test_heat_nonzero_boundary_unsupported(self):
        r = self.heat(
            "diff(u(x,t),t)=diff(u(x,t),x,2)/pi^2",
            "[x in interval(0,1),t in interval(0,1)]",
            "[u(0,t)=1,u(1,t)=0,u(x,0)=sin(pi*x)]",
            "solve(p)",
        )
        self.assertEqual((r["termination"], r["status"]), ("unsupported", "unknown"))

    def test_heat_cos_initial_profile_unsupported(self):
        # cos(pi*x) does not meet the zero boundary values.
        r = self.heat(
            "diff(u(x,t),t)=diff(u(x,t),x,2)/pi^2",
            "[x in interval(0,1),t in interval(0,1)]",
            "[u(0,t)=0,u(1,t)=0,u(x,0)=cos(pi*x)]",
            "solve(p)",
        )
        self.assertEqual((r["termination"], r["status"]), ("unsupported", "unknown"))


class EquationSweepTests(unittest.TestCase):
    def test_cubic_solve_complete_coverage(self):
        s = Session()
        s.submit("symbol x:Real")
        r = s.submit("solve(x^3=x,x)")
        self.assertEqual((show(r["values"]), r["coverage"]), ("set(-1, 0, 1)", "complete"))

    def test_abs_and_exp_solve(self):
        s = Session()
        s.submit("symbol x:Real")
        self.assertEqual(show(s.submit("solve(abs(x)=2,x).values")), "set(-2, 2)")
        r = s.submit("solve(exp(x)=2,x)")
        self.assertEqual((show(r["values"]), r["coverage"]), ("set(log(2))", "complete"))

    def test_nonlinear_system_polynomial_complete_and_transcendental_unknown(self):
        # x+y=3, xy=2 has solutions (1,2) and (2,1) via exact Gröbner basis;
        # a transcendental nonlinear system stays unknown coverage (spec section 08).
        s = Session()
        s.submit("symbol x:Real,y:Real")
        r = s.submit("solve([x+y=3,x*y=2],[x,y])")
        self.assertEqual((show(r["values"]), r["coverage"]), ("set([1, 2], [2, 1])", "complete"))
        r_trans = s.submit("solve([sin(x)+y=1,x+cos(y)=2],[x,y])")
        self.assertEqual((show(r_trans["values"]), r_trans["coverage"]), ("set()", "unknown"))


if __name__ == "__main__":
    unittest.main()
