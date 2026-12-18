"""Wave-6 conformance sweep against docs/Forma-Specification.md.

Expected behaviour is taken from the specification (section cited per test),
not from observed output.  Two tests deliberately keep spec-correct
expectations that the current implementation does not meet; they are marked
as potential bugs in their docstrings.
"""

import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def run(src):
    return Session().submit(src)


def shown(src):
    return show(run(src))


class PrecedenceTests(unittest.TestCase):
    # Spec section 03, precedence table.
    def test_power_binds_tighter_than_unary_minus(self):
        self.assertEqual(shown("-3^2"), "-9")
        self.assertEqual(shown("(-3)^2"), "9")

    def test_power_right_associative_with_signed_exponent(self):
        self.assertEqual(shown("2^2^3"), "256")
        self.assertEqual(shown("2^-2^2"), "1/16")

    def test_multiplication_before_addition_left_associative(self):
        self.assertEqual(shown("1+2*3^2"), "19")
        self.assertEqual(shown("10-4-3"), "3")
        self.assertEqual(shown("16/4/2"), "2")

    def test_logic_precedence_not_and_or(self):
        self.assertEqual(shown("not true and false"), "false")
        self.assertEqual(shown("true or false and false"), "true")
        self.assertEqual(shown("not 1<2"), "false")

    def test_comparison_chains(self):
        self.assertEqual(shown("1<2<3"), "true")
        self.assertEqual(shown("3>2>1"), "true")
        self.assertEqual(shown("0<=2<=2"), "true")
        self.assertEqual(shown("1<2>5"), "false")

    def test_range_binds_weaker_than_addition(self):
        self.assertEqual(shown("1..2+1"), "[1, 2, 3]")
        self.assertEqual(shown("1+1..3"), "[2, 3]")

    def test_elementwise_power_and_product(self):
        self.assertEqual(shown("[1,2].^[2,3]"), "[1, 8]")
        self.assertEqual(shown("[1,2].*[3,4]"), "[3, 8]")


class GuardTests(unittest.TestCase):
    # Spec section 04, "Conditions travel with expressions".
    def test_log_guard_is_positive(self):
        self.assertEqual(shown("symbol x: Real; conditions(log(x))"), "x > 0")

    def test_sqrt_guard_is_nonnegative(self):
        self.assertEqual(shown("symbol x: Real; conditions(sqrt(x))"), "x >= 0")
        self.assertEqual(
            shown("symbol x: Real; conditions(sqrt(x-1))"), "x - 1 >= 0"
        )

    def test_denominator_guard_names_shifted_pole(self):
        self.assertEqual(
            shown("symbol x: Real; conditions(1/(x-1))"), "x - 1 != 0"
        )

    def test_substitution_checks_guard_before_value(self):
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("symbol x: Real; subst(1/(x-1), x=1)")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("symbol x: Real; subst(sqrt(x), x=-1)")

    def test_assumption_discharges_abs_both_signs(self):
        self.assertEqual(
            shown("symbol x: Real; assuming x>0 {simplify(abs(x))}"),
            "x where x > 0",
        )
        self.assertEqual(
            shown("symbol x: Real; assuming x<0 {simplify(abs(x))}"),
            "-x where x < 0",
        )

    def test_assumption_travels_with_simplified_root(self):
        self.assertEqual(
            shown("symbol x: Real; assuming x>1 {simplify(sqrt((x-1)^2))}"),
            "x - 1 where x > 1",
        )

    def test_binary_symbol_carries_refinement_guard(self):
        self.assertEqual(
            shown("symbol b: Binary; b"), "b where b = 0 or b = 1"
        )

    def test_check_reports_obligations_without_evaluating(self):
        # Spec sections 13/16 C23: check inspects, it does not run.
        report = run("symbol x: Real; check(sqrt(x))")
        self.assertEqual(report["type"], "Real")
        self.assertEqual(report["obligations"], ("x >= 0",))
        report = run("check(1/0)")
        self.assertEqual(report["obligations"], ("0 != 0",))


class ShapeTests(unittest.TestCase):
    # Spec section 05 collections and linear algebra table.
    def test_vector_times_vector_rejected_use_dot(self):
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            run("[1,2]*[3,4]")

    def test_no_scalar_broadcasting_in_addition(self):
        for src in ("[1,2]+1", "[1,2]+[1,2,3]", "[[1,2],[3,4]]+[1,2]"):
            with self.subTest(src=src):
                with self.assertRaisesRegex(FormaError, "E_SHAPE"):
                    run(src)

    def test_dot_needs_equal_lengths(self):
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            run("dot([1,2],[1,2,3])")

    def test_matrix_power_zero_and_negative(self):
        self.assertEqual(shown("[[1,2],[3,4]]^0"), "[[1, 0], [0, 1]]")
        self.assertEqual(
            shown("[[1,2],[3,4]]^-1"), "[[-2, 1], [3/2, -1/2]]"
        )
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("[[1,2],[2,4]]^-1")

    def test_reshape_preserves_count_last_index_fastest(self):
        self.assertEqual(shown("reshape([[1,2],[3,4]],[4])"), "[1, 2, 3, 4]")
        self.assertEqual(
            shown("reshape([1,2,3,4],[4,1])"), "[[1], [2], [3], [4]]"
        )
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            run("reshape([1,2,3],[2,2])")

    def test_contract_paired_axes(self):
        self.assertEqual(
            shown("contract([[1,2],[3,4]],[[5,6],[7,8]],[2],[1])"),
            "[[19, 22], [43, 50]]",
        )
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            run("contract([[1,2]],[[3],[4]],[1],[1])")

    def test_index_arity_and_bounds(self):
        for src in ("v:=[1,2]; v[3]", "v:=[1,2]; v[1,2]",
                    "A:=[[1,2],[3,4]]; A[2]", "A:=[[1,2],[3,4]]; A[2,3]"):
            with self.subTest(src=src):
                with self.assertRaisesRegex(FormaError, "E_INDEX"):
                    run(src)

    def test_adjoint_conjugates_and_transposes(self):
        self.assertEqual(
            shown("adjoint([[im,1],[2,3]])"), "[[-im, 2], [1, 3]]"
        )
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            run("transpose([1,2])")

    def test_set_seq_range_interval_types(self):
        self.assertEqual(shown("set(2,1,2)"), "set(2, 1)")
        self.assertEqual(shown("seq(2,1,2)"), "seq(2, 1, 2)")
        self.assertEqual(run("typeOf(1..3)"), "Range")
        self.assertEqual(run("typeOf(interval(0,1))"), "Interval")
        self.assertEqual(run("typeOf(set(1,2))"), "Set[Int]")
        self.assertEqual(run("typeOf(seq(1,2))"), "Seq[Int]")

    def test_range_step_rules(self):
        self.assertEqual(shown("range(1,6,step:2)"), "[1, 3, 5]")
        self.assertEqual(shown("range(5,1,step:-2)"), "[5, 3, 1]")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("range(1,3,step:0)")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("interval(2,1)")
        self.assertEqual(shown("interval(1,1)"), "interval(1, 1)")


class ModeAndEvidenceTests(unittest.TestCase):
    # Spec section 07 exact/numerical evaluation and evidence.
    def test_typeof_domains(self):
        for src, expected in [
            ("typeOf(1/2)", "Rat"), ("typeOf(pi)", "Real"),
            ("typeOf(im)", "Imaginary"), ("typeOf(true)", "Bool"),
            ("typeOf([1,2])", "Vec[2, Int]"),
            ("typeOf([[1],[2]])", "Mat[2, 1, Int]"),
            ("symbol n: Int; typeOf(n+1)", "Int"),
            ("symbol q: Rat; typeOf(q+1)", "Rat"),
        ]:
            with self.subTest(src=src):
                self.assertEqual(run(src), expected)

    def test_info_exact_and_approximate(self):
        exact = run("info(1/3)")
        self.assertEqual(exact["kind"], "exact")
        approx = run("info(numeric(pi,digits:5))")
        self.assertEqual(approx["kind"], "approximate")
        self.assertEqual(approx["mode"], "numeric")
        self.assertEqual(approx["precision"], 5)
        self.assertEqual(run("info(numeric(pi,digits:30)).precision"), 30)

    def test_approximate_propagates_through_arithmetic(self):
        self.assertEqual(run("info(numeric(pi)+1).kind"), "approximate")
        value = run("numeric(pi)+1")
        self.assertAlmostEqual(float(value.term), math.pi + 1, places=12)

    def test_approximate_cannot_index(self):
        # Spec section 04: no lifting for an array index.
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            run("[1,2][numeric(1)]")

    def test_nested_mode_conflicts(self):
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            run("exact(numeric(1/3))")
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            run("numeric(exact(1/3))")

    def test_exact_open_request_stays_unresolved(self):
        self.assertEqual(
            run("symbol x: Real; "
                "info(exact(root(cos(x)=x,x in interval(0,1)))).kind"),
            "unresolved",
        )

    def test_numeric_digits_validated(self):
        for src in ("numeric(pi,digits:0)", "numeric(pi,digits:-1)"):
            with self.subTest(src=src):
                with self.assertRaisesRegex(FormaError, "E_ARG"):
                    run(src)

    def test_near_tolerance_formula_and_validation(self):
        # Spec section 07: abs(a-b) <= atol + rtol*max(abs(a),abs(b)).
        self.assertEqual(shown("near(1,1.05,atol:0.1,rtol:0)"), "true")
        self.assertEqual(shown("near(100,101,atol:0,rtol:0.01)"), "true")
        self.assertEqual(shown("near(100,102,atol:0,rtol:0.01)"), "false")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            run("near(1,2,atol:-1,rtol:0)")

    def test_narrowing_asint(self):
        self.assertEqual(shown("asInt(6/3)"), "2")
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            run("asInt(3/2)")


class CalculusEquationTests(unittest.TestCase):
    # Spec section 08 calculus and equations.
    def test_diff_order_zero_and_negative(self):
        self.assertEqual(shown("symbol x: Real; diff(x^3,x,0)"), "x^3")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("symbol x: Real; diff(x^3,x,-1)")

    def test_grad_respects_variable_order(self):
        self.assertEqual(
            shown("symbol x: Real, y: Real; grad(x*y,[y,x])"), "[x, y]"
        )

    def test_integral_variable_not_bound_in_limits(self):
        self.assertEqual(
            shown("symbol x: Real; integrate(1,x,x,2)"), "2 - x"
        )

    def test_one_sided_limits_must_agree_for_both(self):
        self.assertEqual(
            shown('symbol x: Real; limit(abs(x)/x,x,0,side:"left")'), "-1"
        )
        self.assertEqual(
            shown('symbol x: Real; limit(abs(x)/x,x,0,side:"right")'), "1"
        )
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("symbol x: Real; limit(abs(x)/x,x,0)")

    def test_solve_values_and_domain_restriction(self):
        self.assertEqual(
            shown("symbol x: Real; solve(x^2=4,x).values"), "set(-2, 2)"
        )
        self.assertEqual(
            shown("symbol x: Real; solve(x^2=4,x in interval(0,3)).values"),
            "set(2)",
        )

    def test_solve_identity_reports_complete_coverage(self):
        report = run("symbol x: Real; solve(x=x,x)")
        self.assertEqual(report["coverage"], "complete")

    def test_root_across_pole_is_not_a_root(self):
        # Spec section 08: a sign change across a pole is insufficient;
        # 1/x = 0 has no admissible root.
        with self.assertRaisesRegex(FormaError, "E_NO_ROOT"):
            run("symbol x: Real; root(1/x=0,x in interval(-1,1))")


class ModelProofOdeTests(unittest.TestCase):
    # Spec sections 08 (ODE), 10-11 (models/reports), 13 (proofs).
    def test_ode_missing_initial_condition_unsupported(self):
        report = run(
            "symbol t: Real; unknown y(t: Real): Real; "
            "solve(ode(diff(y(t),t)=y(t),y,t in interval(0,1),[]))"
        )
        self.assertEqual(report["termination"], "unsupported")
        self.assertEqual(report["status"], "unknown")
        self.assertIn("initial condition", report["diagnostics"])

    def test_ode_constant_rate_exact_solution(self):
        self.assertEqual(
            shown(
                "symbol t: Real; unknown y(t: Real): Real; "
                "a:=solve(ode(diff(y(t),t)=1,y,t in interval(0,2),"
                "[y(0)=5])); a.solution(2)"
            ),
            "7",
        )

    def test_rk4_last_step_shortens_to_endpoint(self):
        s = Session()
        s.submit(
            "symbol t: Real; unknown y(t: Real): Real; "
            'a:=numeric(solve(ode(diff(y(t),t)=y(t),y,'
            't in interval(0,1),[y(0)=1]),method:"rk4",step:3/10))'
        )
        value = s.submit("a.solution(1)")
        self.assertAlmostEqual(float(value.term), math.e, delta=1e-3)
        self.assertEqual(s.submit("info(a.solution(1)).sample"), "node")

    def test_feasibility_only_model(self):
        report = run(
            "model M(){decision x; constraint c:x>=2}; r:=solve(M()); "
            "[r.status,r.hasPoint]"
        )
        self.assertEqual(shown(
            "model M(){decision x; constraint c:x>=2}; r:=solve(M()); "
            "[r.status,r.hasPoint]"), "[feasible, true]")

    def test_binary_decision_domain(self):
        self.assertEqual(
            shown(
                "model M(){decision x: Binary; maximize f:x}; "
                "r:=solve(M()); [r.point.x,r.objectives.f]"
            ),
            "[1, 1]",
        )

    def test_weighted_policy_validation(self):
        base = ("model M(){decision x; constraint c:x>=0; "
                "minimize a:x; minimize b:2*x}; ")
        for policy in ("weighted(a:1)", "weighted(a:0,b:0)",
                       "weighted(a:-1,b:2)"):
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(FormaError, "E_POLICY"):
                    run(base + f"solve(M(),policy:{policy})")

    def test_exact_report_bound_gap_evidence(self):
        self.assertEqual(
            shown(
                "model M(){decision x; constraint c:x>=0 and x<=1; "
                "maximize f:x}; r:=solve(M()); "
                "[r.point.x,r.bound,r.gap,r.evidence]"
            ),
            "[1, 1, 0, solver_report]",
        )

    def test_unconstrained_positive_definite_quadratic(self):
        """Potential bug: language guide lists an unconstrained positive
        definite quadratic as a default polynomial-solver route, and the
        optimum of (x-3)^2+1 is plainly x=3, f=1.  Currently the report
        is unknown/unsupported with no point."""
        report = run(
            "model M(){decision x; minimize f:(x-3)^2+1}; solve(M())"
        )
        self.assertEqual(report["status"], "optimal")
        self.assertEqual(report["point"]["x"].term, 3)
        self.assertEqual(report["objectives"]["f"].term, 1)

    def test_verified_guarantee_needs_checked_evidence(self):
        """Potential bug: spec section 11 says guarantee:"verified"
        requires independently checked global evidence, and an unmet
        request must be reported explicitly.  Currently the report claims
        optimal with only solver_report evidence and no unmet marker."""
        report = run(
            "model M(){decision x; constraint c:x>=0; minimize f:x}; "
            'solve(M(),guarantee:"verified")'
        )
        self.assertIn(
            report["evidence"], ("checked_certificate", "checked_proof")
        )

    def test_proof_squares_and_strictness(self):
        self.assertEqual(
            run("theorem t(x: Real) prove (x+1)^2>=0 by squares; "
                "verify(t).status"),
            "verified",
        )
        # x^2 > 0 is false at x=0; squares must not verify it.
        self.assertEqual(
            run("theorem t(x: Real) prove x^2>0 by squares; "
                "verify(t).status"),
            "failed",
        )

    def test_proof_order_with_hypothesis(self):
        self.assertEqual(
            run("theorem t(x: Real) given x>2 prove x>1 by order; "
                "verify(t).status"),
            "verified",
        )

    def test_record_named_fields_and_arity(self):
        self.assertEqual(
            shown("record P{x: Real; y: Real}; p:=P(y:4,x:3); p.x"), "3"
        )
        self.assertEqual(
            run("record P{x: Real; y: Real}; typeOf(P(3,4))"), "P"
        )
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            run("record P{x: Real}; P(1,2)")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            run("record P{x: Real}; P(z:1)")

    def test_call_arity_and_named_arguments(self):
        self.assertEqual(shown("f(x,y):=x-y; f(y:1,x:5)"), "4")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            run("f(x):=x+1; f()")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            run("f(x):=x+1; f(1,2)")

    def test_compose_and_map_shape(self):
        self.assertEqual(
            shown("compose(fn(t)=>t+1,fn(t)=>t*2)(3)"), "7"
        )
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            run("map(fn(t)=>t^2,[[1,2],[3,4]])")


if __name__ == "__main__":
    unittest.main()
