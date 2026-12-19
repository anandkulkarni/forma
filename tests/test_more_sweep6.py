"""Wave-11 sweep: sessions, literals, membership, reports, CLI modes.

Expectations are derived by hand from the mathematics and the contracts in
docs/language.md / docs/Forma-Specification.md (sections 03-16), not copied
from observed output: e.g. 0.1 + 0.2 is exactly 3/10 because finite decimal
literals are exact rationals (spec section 04), the integers 1..100 sum to
100*101/2 = 5050, and int_0^pi sin(x) dx = 2 (NIST DLMF 4.26,
https://dlmf.nist.gov/4.26).  Where the implementation reports a limitation
(unsupported / unknown), the test asserts that honest report rather than a
fabricated success.  Background: OpenStax Calculus Volume 1
(https://openstax.org/books/calculus-volume-1) and MIT OCW 18.01
(https://ocw.mit.edu/courses/18-01-single-variable-calculus-fall-2006/).
"""

import os
import subprocess
import sys
import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


class SessionAndBindingTests(unittest.TestCase):
    def test_later_submission_shadows_but_captured_value_is_kept(self):
        # Spec section 14: a later binding shadows an earlier one and
        # leaves previously captured values unchanged.  f captured a = 1,
        # so f(1) stays 2 even after a is rebound to 10.
        s = Session()
        s.submit("a := 1; f(t) := t + a")
        s.submit("a := 10")
        self.assertEqual(show(s.submit("f(1)")), "2")
        self.assertEqual(show(s.submit("a")), "10")

    def test_builtin_constant_can_be_shadowed_in_a_session(self):
        # Shadowing is lexical: binding pi in this session replaces the
        # built-in exact constant for later submissions in it.
        s = Session()
        s.submit("pi := 3")
        self.assertEqual(show(s.submit("pi")), "3")
        # A fresh session still sees the built-in.
        self.assertEqual(shown("cos(pi)"), "-1")

    def test_names_are_case_sensitive(self):
        # X and x are different unknowns; Pi is not the constant pi.
        self.assertEqual(shown("symbol X: Real; symbol x: Real; X - x"), "X - x")
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit("Pi")

    def test_library_name_shadowed_by_user_function(self):
        # Spec section 03: a user function shadowing a library name
        # follows ordinary call rules, so this sin adds one.
        self.assertEqual(shown("sin := fn(t) => t + 1; sin(1)"), "2")
        self.assertEqual(shown("sin(0)"), "0")

    def test_failed_submission_publishes_no_bindings(self):
        # The division by zero aborts the submission, so b never binds;
        # the earlier binding a survives.
        s = Session()
        s.submit("a := 5")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("b := 1/0")
        self.assertEqual(show(s.submit("a")), "5")
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            s.submit("b")

    def test_print_returns_unit_and_separates_arguments(self):
        out = []
        result = Session(output=out.append).submit("print(1, 2)")
        self.assertEqual(out, ["1 2"])
        self.assertEqual(show(result), "unavailable")


class LiteralAndPrecedenceTests(unittest.TestCase):
    def test_decimal_literals_are_exact_rationals(self):
        # 1/10 + 2/10 = 3/10 exactly; no binary rounding is introduced.
        self.assertEqual(shown("0.1 + 0.2"), "3/10")
        self.assertEqual(shown("0.1 + 0.2 = 0.3"), "true")
        self.assertEqual(shown("1.5e-2"), "3/200")

    def test_integer_literals_are_arbitrary_precision(self):
        # 123456789 * 987654321 and 2^100, computed exactly.
        self.assertEqual(shown("123456789*987654321"), "121932631112635269")
        self.assertEqual(shown("2^100"), "1267650600228229401496703205376")

    def test_subtraction_and_division_are_left_associative(self):
        # (10 - 4) - 3 = 3 and (100 / 10) / 2 = 5, not 9 or 20.
        self.assertEqual(shown("10 - 4 - 3"), "3")
        self.assertEqual(shown("100/10/2"), "5")
        self.assertEqual(shown("8/4*2"), "4")

    def test_power_binds_before_multiplication_and_sign(self):
        # 2^3*4 = 32, 2*3^2 = 18, and -(2^-2) = -1/4.
        self.assertEqual(shown("2^3*4"), "32")
        self.assertEqual(shown("2*3^2"), "18")
        self.assertEqual(shown("-2^-2"), "-1/4")

    def test_logic_and_comparison_precedence(self):
        # and binds tighter than or; comparisons bind tighter than and.
        self.assertEqual(shown("true or false and false"), "true")
        self.assertEqual(shown("1 < 2 and 3 < 4"), "true")
        self.assertEqual(shown("not 1 = 2"), "true")

    def test_malformed_literals_are_parse_errors(self):
        # No leading-dot, hex, or underscore literals in the grammar.
        for src in (".5", "0x10", "1_000"):
            with self.assertRaisesRegex(FormaError, "E_PARSE"):
                Session().submit(src)


class CollectionAndMembershipTests(unittest.TestCase):
    def test_interval_membership_includes_endpoints(self):
        # interval(0, 1) is the closed interval [0, 1].
        self.assertEqual(shown("0 in interval(0, 1)"), "true")
        self.assertEqual(shown("1 in interval(0, 1)"), "true")
        self.assertEqual(shown("2 in interval(0, 1)"), "false")

    def test_symbolic_interval_membership_is_a_proposition(self):
        # For a free real x, membership is the conjunction of the two
        # endpoint inequalities, not a decided boolean.
        self.assertEqual(
            shown("symbol x: Real; x in interval(0, 1)"),
            "(x >= 0) and (x <= 1)",
        )

    def test_set_and_range_membership(self):
        self.assertEqual(shown("3 in set(1, 2)"), "false")
        self.assertEqual(shown("1 in 1..3"), "true")
        self.assertEqual(shown('"a" in set("a", "b")'), "true")

    def test_binders_over_seq_and_nested_ranges(self):
        # 1 + 4 + 9 = 14; (1 + 2 + 3)^2 = 36 for the double sum.
        self.assertEqual(shown("sum(i in seq(1, 2, 3), i^2)"), "14")
        self.assertEqual(shown("product(i in seq(2, 3, 4), i)"), "24")
        self.assertEqual(shown("sum(i in 1..3, sum(j in 1..3, i*j))"), "36")

    def test_gauss_sum_factorial_and_mean(self):
        # 100*101/2 = 5050, 5! = 120, mean of 1..100 is 101/2.
        self.assertEqual(shown("sum(i in 1..100, i)"), "5050")
        self.assertEqual(shown("product(i in 1..5, i)"), "120")
        self.assertEqual(shown("mean(i in 1..100, i)"), "101/2")

    def test_identity_matrix_and_transpose_involution(self):
        self.assertEqual(
            shown("[[1, 0], [0, 1]]*[[5, 6], [7, 8]]"), "[[5, 6], [7, 8]]"
        )
        self.assertEqual(
            shown("transpose(transpose([[1, 2], [3, 4]]))"), "[[1, 2], [3, 4]]"
        )
        self.assertEqual(shown("dot([1, 0], [0, 1])"), "0")

    def test_reshape_to_column_and_back_to_vector(self):
        # Reshaping preserves the entry count and reading order.
        self.assertEqual(shown("reshape([1, 2, 3], [3, 1])"), "[[1], [2], [3]]")
        self.assertEqual(shown("reshape([[1, 2], [3, 4]], [4])"), "[1, 2, 3, 4]")

    def test_empty_collections_and_vector_shape_error(self):
        self.assertEqual(shown("seq()"), "seq()")
        self.assertEqual(shown("set()"), "set()")
        self.assertEqual(shown("[] + []"), "[]")
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            Session().submit("[1, 2] + [3]")


class FunctionAndProgramTests(unittest.TestCase):
    def test_named_arguments_may_be_reordered(self):
        # f(x, y) = x - y with x = 5, y = 1 gives 4 either way round.
        self.assertEqual(shown("f(x, y) := x - y; f(y: 1, x: 5)"), "4")
        self.assertEqual(shown("f(x, y) := x - y; f(5, 1)"), "4")

    def test_arity_errors_are_argument_errors(self):
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit("f(x) := x; f(1, 2)")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit("f(x) := x; f()")

    def test_typed_parameter_rejects_a_string(self):
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit('f(x: Real) := x + 1; f("a")')
        self.assertEqual(shown("f(x: Real) := x + 1; f(2)"), "3")

    def test_function_value_maps_over_a_vector(self):
        # Squaring entry by entry: 1, 4; and f(-3) = 9.
        self.assertEqual(shown("f(x) := x^2; map(f, [1, 2])"), "[1, 4]")
        self.assertEqual(shown("f(x) := x^2; f(-3)"), "9")

    def test_local_cell_doubles_in_a_loop(self):
        # Starting at 1 and doubling three times gives 8.
        self.assertEqual(
            shown("do {var x := 1; for i in 1..3 {x <- x*2}; x}"), "8"
        )
        self.assertEqual(shown("do {var x := 1; x <- x + 1; x}"), "2")

    def test_symbolic_branch_substitutes_to_the_taken_side(self):
        # The piecewise value at x = -1 takes the else branch, 2.
        self.assertEqual(
            shown("symbol x: Real; subst(if x > 0 then 1 else 2, x = -1)"),
            "2",
        )
        self.assertEqual(shown('if 1 < 2 then "yes" else "no"'), "yes")

    def test_record_fields_add_and_type_is_named(self):
        self.assertEqual(shown("record P {x; y}; p := P(3, 4); p.x + p.y"), "7")
        self.assertEqual(shown("record P {x; y}; typeOf(P(1, 2))"), "P[Int, Int]")


class CalculusAndEquationTests(unittest.TestCase):
    def test_higher_derivatives_of_a_cubic(self):
        # d^3/dx^3 x^3 = 6 and the fourth derivative vanishes.
        self.assertEqual(shown("symbol x: Real; diff(x^3, x, 3)"), "6")
        self.assertEqual(shown("symbol x: Real; diff(x^3, x, 4)"), "0")
        self.assertEqual(shown("symbol x: Real; diff(x^4, x, 2)"), "12*x^2")

    def test_derivative_of_log_carries_its_domain(self):
        # d/dx log(x) = 1/x, valid only where log is defined: x > 0.
        self.assertEqual(
            shown("symbol x: Real; diff(log(x), x)"), "1/x where x > 0 and x != 0"
        )

    def test_definite_integrals_with_exact_values(self):
        # int_0^pi sin = 2, int_1^e dx/x = 1, int_0^(pi/2) cos = 1.
        self.assertEqual(shown("symbol x: Real; integrate(sin(x), x, 0, pi)"), "2")
        self.assertEqual(shown("symbol x: Real; integrate(1/x, x, 1, e)"), "1")
        self.assertEqual(
            shown("symbol x: Real; integrate(cos(x), x, 0, pi/2)"), "1"
        )
        self.assertEqual(shown("symbol x: Real; integrate(x, x, 0, 2)"), "2")

    def test_one_sided_limits_at_a_pole_have_opposite_signs(self):
        # 1/x tends to +oo from the right and -oo from the left.
        self.assertEqual(
            shown('symbol x: Real; limit(1/x, x, 0, side: "right")'), "oo"
        )
        self.assertEqual(
            shown('symbol x: Real; limit(1/x, x, 0, side: "left")'), "-oo"
        )
        self.assertEqual(shown("symbol x: Real; limit(exp(x), x, 0)"), "1")

    def test_linear_equation_solve_is_complete(self):
        # 2x + 4 = 10 has the single solution x = 3.
        self.assertEqual(
            shown("symbol x: Real; solve(2*x + 4 = 10, x).values"), "set(3)"
        )
        self.assertEqual(
            shown("symbol x: Real; solve(2*x + 4 = 10, x).coverage"), "complete"
        )

    def test_no_real_solution_is_empty_but_complete(self):
        # x^2 + 1 = 0 has no real root, and the search proves it.
        self.assertEqual(
            shown("symbol x: Real; solve(x^2 + 1 = 0, x).values"), "set()"
        )
        self.assertEqual(
            shown("symbol x: Real; solve(x^2 + 1 = 0, x).coverage"), "complete"
        )

    def test_root_of_x_squared_minus_two_is_sqrt_two(self):
        # The root in [0, 2] is sqrt(2) exactly, approx 1.414213562373095.
        self.assertEqual(
            shown("symbol x: Real; root(x^2 - 2 = 0, x in interval(0, 2))"),
            "sqrt(2)",
        )
        self.assertEqual(
            shown("symbol x: Real; numeric(root(x^2 - 2 = 0, x in interval(0, 2)))"),
            "≈ 1.414213562373095",
        )

    def test_substituting_into_a_derivative(self):
        # d/dx x^2 = 2x, which at x = 5 is 10.
        self.assertEqual(
            shown("symbol x: Real; subst(diff(x^2, x), x = 5)"), "10"
        )
        self.assertEqual(
            shown("symbol x: Real, y: Real; subst(x + y, x = 1, y = 2)"), "3"
        )


class ModeGuardAndInfoTests(unittest.TestCase):
    def test_conditions_name_sqrt_and_log_domains(self):
        self.assertEqual(shown("symbol x: Real; conditions(sqrt(x))"), "x >= 0")
        self.assertEqual(shown("symbol x: Real; conditions(log(x))"), "x > 0")
        self.assertEqual(shown("conditions(sqrt(4))"), "true")
        self.assertEqual(shown("conditions(1/2)"), "true")

    def test_contradictory_assumptions_are_conflicts(self):
        with self.assertRaisesRegex(FormaError, "E_CONFLICT"):
            Session().submit("assuming 1 < 0 { 5 }")
        with self.assertRaisesRegex(FormaError, "E_CONFLICT"):
            Session().submit(
                "symbol x: Real; assuming x > 0 { assuming x < 0 { x } }"
            )

    def test_exact_and_numeric_modes_report_their_kind(self):
        self.assertEqual(shown("info(1/2).kind"), "exact")
        self.assertEqual(shown("info(exact(pi)).kind"), "exact")
        self.assertEqual(shown("info(numeric(pi)).kind"), "approximate")
        self.assertEqual(shown("info(numeric(pi)).precision"), "16")
        self.assertEqual(shown("numeric(sqrt(2), digits: 5)"), "≈ 1.4142")

    def test_check_reports_obligation_without_evaluating(self):
        # check inspects: 1/0 has type Rat and the obligation 0 != 0,
        # and print is reported as an effect, not performed.
        self.assertEqual(
            shown("check(1/0)"), "{type: Rat, obligations: [0 != 0], effects: []}"
        )
        out = []
        result = Session(output=out.append).submit("check(print(1))")
        self.assertEqual(out, [])
        self.assertEqual(
            show(result), "{type: Unit, obligations: [], effects: [print]}"
        )

    def test_special_values_of_elementary_functions(self):
        # Standard exact values: sin(0)+cos(0) = 1, exp(0) = 1,
        # log(1) = 0, cosh(0) = 1, sinh(0) = tanh(0) = 0.
        self.assertEqual(shown("sin(0) + cos(0)"), "1")
        self.assertEqual(shown("exp(0)"), "1")
        self.assertEqual(shown("log(1)"), "0")
        self.assertEqual(shown("cosh(0)"), "1")
        self.assertEqual(shown("sinh(0) + tanh(0)"), "0")
        self.assertEqual(shown("floor(pi)"), "3")
        self.assertEqual(shown("ceil(pi)"), "4")


class ModelAndProofTests(unittest.TestCase):
    def test_maximizing_a_decreasing_objective_hits_the_bound(self):
        # Maximize -x subject to x >= 2: optimum at x = 2.
        src = (
            "model M(){decision x: Real; constraint lo: x >= 2;"
            " maximize f: -x}; r := solve(M()); "
        )
        self.assertEqual(shown(src + "r.status"), "optimal")
        self.assertEqual(shown(src + "r.point.x"), "2")

    def test_integer_decision_reaches_its_upper_bound(self):
        # An integer x with 2 <= x <= 5 maximizes x at x = 5.
        src = (
            "model M(){decision x: Int; constraint lo: x >= 2;"
            " constraint hi: x <= 5; maximize f: x}; r := solve(M()); "
        )
        self.assertEqual(shown(src + "r.point.x"), "5")

    def test_quadratic_objective_with_linear_equality(self):
        # x = 3 is affine. Its only feasible point gives the minimum 3^2 = 9.
        src = (
            "model M(){decision x: Real; constraint eq: x = 3;"
            " minimize f: x^2}; r := solve(M()); "
        )
        self.assertEqual(shown(src + "r.status"), "optimal")
        self.assertEqual(shown(src + "r.point.x"), "3")
        self.assertEqual(shown(src + "r.objectives.f"), "9")

    def test_nonlinear_equality_constraint_is_honestly_unsupported(self):
        # A quadratic equality is outside the exact solver's affine fragment.
        src = (
            "model M(){decision x: Real; constraint eq: x^2 = 9;"
            " minimize f: x^2}; r := solve(M()); "
        )
        self.assertEqual(shown(src + "r.termination"), "unsupported")
        self.assertEqual(shown(src + "r.hasPoint"), "false")
        self.assertEqual(shown(src + "r.objectives"), "{}")

    def test_ring_and_squares_prove_elementary_identities(self):
        # x + x = 2x by ring; (x - 1)^2 >= 0 by squares.
        self.assertEqual(
            shown("theorem t(x: Real) prove x + x = 2*x by ring; verify(t).status"),
            "verified",
        )
        self.assertEqual(
            shown(
                "theorem t(x: Real) prove (x - 1)^2 >= 0 by squares;"
                " verify(t).status"
            ),
            "verified",
        )

    def test_order_uses_the_given_hypothesis(self):
        # From x >= 2 it follows that x >= 1, by linear order reasoning.
        self.assertEqual(
            shown(
                "theorem t(x: Real) given x >= 2 prove x >= 1 by order;"
                " verify(t).status"
            ),
            "verified",
        )
        self.assertEqual(
            shown("theorem t(x: Real) prove x >= x by order; verify(t).status"),
            "verified",
        )


class GraphicsOdeAndCliTests(unittest.TestCase):
    def test_figure_type_and_layered_plot(self):
        self.assertEqual(
            shown("symbol x: Real; typeOf(plot(sin(x), x in interval(0, 1)))"),
            "Figure",
        )
        self.assertEqual(
            shown(
                'symbol x: Real; plot(sin(x), x in interval(0, 1))'
                ' + labels(title: "T")'
            ),
            "<Figure>",
        )
        self.assertEqual(
            shown(
                "symbol x: Real; parametric([cos(x), sin(x)],"
                " x in interval(0, 1))"
            ),
            "<Figure>",
        )

    def test_constant_rate_ode_solution_value(self):
        # y' = 2 with y(0) = 1 gives y(t) = 1 + 2t, so y(3) = 7.
        self.assertEqual(
            shown(
                "symbol t: Real; unknown y(t: Real): Real;"
                " d := ode(diff(y(t), t) = 2, y, t in interval(0, 3),"
                " [y(0) = 1]); solve(d).solution(3)"
            ),
            "7",
        )

    def test_decay_ode_meets_its_initial_value(self):
        # y' = -y with y(0) = 1 gives y(0) = 1 exactly at the start.
        self.assertEqual(
            shown(
                "symbol t: Real; unknown y(t: Real): Real;"
                " d := ode(diff(y(t), t) = -y(t), y, t in interval(0, 1),"
                " [y(0) = 1]); solve(d).solution(0)"
            ),
            "1",
        )

    def invoke(self, *args):
        proc = subprocess.run(
            [sys.executable, "-m", "forma", *args],
            check=False,
            text=True,
            encoding="utf8",
            capture_output=True,
            timeout=30,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        self.assertNotIn("Traceback", proc.stderr)
        return proc

    def test_cli_check_mode_does_not_print(self):
        # check elaborates without performing effects: no "9" is printed.
        proc = self.invoke("check", "-e", "print(9)")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "<expression>: OK")

    def test_cli_verify_mode_reports_verified_theorem(self):
        proc = self.invoke(
            "verify", "-e", "theorem t(x: Real) prove x^2 >= 0 by squares"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("status: verified", proc.stdout)

    def test_cli_run_mode_shows_final_value(self):
        proc = self.invoke("run", "-e", "a := 2\na*3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "6")


if __name__ == "__main__":
    unittest.main()
