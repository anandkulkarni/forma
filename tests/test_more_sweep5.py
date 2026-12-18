"""Wave-10 sweep: grammar static checks, domains, guards, modules, reports.

Expectations are derived by hand from the mathematics and the contracts in
docs/language.md / docs/Forma-Specification.md (sections 03-16, esp. the
section 15 grammar static checks and the section 16 conformance table),
not copied from observed output: e.g. the integer program below is solved
by enumerating the feasible lattice points, int_{-1}^{1} dx/x diverges at
the pole (spec C15, never zero by symmetry), and exp(log(x)) = x only on
x > 0 while log(exp(x)) = x on all of R (NIST DLMF 4.2,
https://dlmf.nist.gov/4.2).  Where the implementation reports a limitation
(unsupported / unknown), the test asserts that honest report rather than a
fabricated success.  Background: OpenStax Calculus Volume 1
(https://openstax.org/books/calculus-volume-1) and MIT OCW 18.01
(https://ocw.mit.edu/courses/18-01-single-variable-calculus-fall-2006/).
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def verify(src):
    return Session().submit(src + "; verify(t)")


class GrammarStaticCheckTests(unittest.TestCase):
    def test_empty_and_comment_only_submissions_are_noops(self):
        # Spec section 15: an empty or comment-only program does nothing.
        out = []
        s = Session(output=out.append)
        self.assertIsNone(s.submit(""))
        self.assertIsNone(s.submit("# just a note\n"))
        self.assertEqual(out, [])
        # And the session is still usable afterwards.
        self.assertEqual(show(s.submit("1 + 2")), "3")

    def test_duplicate_parameter_is_rejected(self):
        # Section 15 static checks: one occurrence per parameter.
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit("f(x, x) := x; f(1, 2)")

    def test_repeated_named_argument_is_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit("f(x, y) := x - y; f(x: 1, x: 2)")

    def test_positional_after_named_argument_is_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit("f(x, y) := x - y; f(y: 2, 1)")

    def test_semicolon_cannot_separate_call_arguments(self):
        with self.assertRaisesRegex(FormaError, "E_PARSE"):
            Session().submit("f(x, y) := x + y; f(1; 2)")

    def test_duplicate_record_field_is_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit("record R {a; a}; R(1, 2)")

    def test_duplicate_theorem_parameter_is_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit(
                "theorem t(x: Real, x: Real) prove x = x by ring; verify(t)"
            )

    def test_duplicate_model_member_is_rejected(self):
        # A decision and an objective each own their name in the model.
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit(
                "model M(){decision x; decision x; minimize f: x}; solve(M())"
            )
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit(
                "model M(){decision x; minimize f: x; minimize f: -x};"
                " solve(M())"
            )


class DomainAndTypeTests(unittest.TestCase):
    def test_binary_symbol_keeps_its_refinement(self):
        # b is 0 or 1, so b + 1 is an integer in {1, 2}; the guard that
        # says so travels with the value instead of being dropped.
        self.assertEqual(
            shown("symbol b: Binary; b + 1"), "b + 1 where b = 0 or b = 1"
        )
        self.assertEqual(shown("symbol b: Binary; typeOf(b + b)"), "Int")

    def test_imaginary_domain_is_closed_under_addition(self):
        self.assertEqual(
            shown("symbol z: Imaginary; typeOf(z + z)"), "Imaginary"
        )

    def test_rational_arithmetic_stays_rational(self):
        # 1/2 + 1/3 = 5/6 exactly; a negative power of an integer is a
        # rational, not an integer and not a float.
        self.assertEqual(shown("1/2 + 1/3"), "5/6")
        self.assertEqual(shown("typeOf(1/2 + 1/3)"), "Rat")
        self.assertEqual(shown("typeOf(2^-1)"), "Rat")
        self.assertEqual(shown("2^-1"), "1/2")

    def test_undecided_symbolic_comparison_stays_a_proposition(self):
        # Nothing decides x > 0 for a free real x, so it must not
        # collapse to true or false.
        self.assertEqual(shown("symbol x: Real; x > 0"), "x > 0")

    def test_string_arithmetic_and_ordering_are_type_errors(self):
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit('"a" + "b"')
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit('"a" < "b"')
        # Equality of strings is still decided.
        self.assertEqual(shown('"a" = "a"'), "true")
        self.assertEqual(shown('"a" = "b"'), "false")

    def test_empty_vector_has_zero_length_and_open_element_type(self):
        self.assertEqual(shown("typeOf([])"), "Vec[0, ?]")

    def test_typeof_function_and_model_values(self):
        self.assertEqual(shown("typeOf(fn(t) => t + 1)"), "Function[?, ?]")
        self.assertEqual(
            shown("model M(){decision x; minimize f: x}; typeOf(M)"),
            "Function[Model]",
        )


class CollectionAndProgramTests(unittest.TestCase):
    def test_boolean_truth_table_entries(self):
        self.assertEqual(
            shown("[not true, true and false, true or false, not (1 < 2)]"),
            "[false, false, true, false]",
        )

    def test_elementwise_division_and_power(self):
        # ./ and .^ act entry by entry: 6/2, 8/4 and 2^2, 3^2.
        self.assertEqual(shown("[6, 8] ./ [2, 4]"), "[3, 2]")
        self.assertEqual(shown("[2, 3] .^ 2"), "[4, 9]")

    def test_descending_range_with_negative_step(self):
        # Language guide: range(5, 1, step: -2) counts 5, 3, 1; sum 9.
        self.assertEqual(shown("range(5, 1, step: -2)"), "[5, 3, 1]")
        self.assertEqual(shown("sum(i in range(5, 1, step: -2), i)"), "9")

    def test_empty_product_is_one_but_empty_mean_is_undefined(self):
        # The empty product is the multiplicative identity; a mean over
        # no terms would divide by zero, so it is a domain error.
        self.assertEqual(shown("product(i in 3..1, i)"), "1")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            Session().submit("mean(i in 3..1, i)")

    def test_set_equality_ignores_order_seq_indexing_is_one_based(self):
        self.assertEqual(shown("set(1, 2) = set(2, 1)"), "true")
        self.assertEqual(shown("seq(10, 20, 30)[2]"), "20")
        self.assertEqual(
            shown("record P {x; y}; P(1, 2) = P(1, 2)"), "true"
        )
        self.assertEqual(
            shown("record P {x; y}; P(1, 2) = P(2, 1)"), "false"
        )

    def test_lambda_applies_immediately_and_through_map_compose(self):
        self.assertEqual(shown("(fn(t) => t^2 + 1)(3)"), "10")
        self.assertEqual(shown("map(fn(t) => t^2, [1, 2, 3])"), "[1, 4, 9]")
        # compose(f, g)(3) = f(g(3)) = 2*3 + 1 = 7.
        self.assertEqual(
            shown("compose(fn(t) => t + 1, fn(t) => t*2)(3)"), "7"
        )

    def test_recursion_counts_down_and_forward_reference_fails(self):
        self.assertEqual(
            shown("f(n) := if n <= 0 then 0 else f(n - 1) + 1; f(50)"), "50"
        )
        # A body may only close over previous bindings, so mutual
        # recursion through a not-yet-declared name is a name error.
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit(
                "even(n) := if n = 0 then true else odd(n - 1); even(4)"
            )

    def test_while_false_and_for_over_range_accumulate(self):
        self.assertEqual(
            shown("do {var s := 7; while false {s <- 0}; s}"), "7"
        )
        # 1 + 2 + 3 + 4 = 10 accumulated through a cell.
        self.assertEqual(
            shown("do {var s := 0; for i in 1..4 {s <- s + i}; s}"), "10"
        )


class CalculusAndEquationTests(unittest.TestCase):
    def setUp(self):
        self.s = Session()
        self.s.submit("symbol x: Real, y: Real")

    def test_integral_across_pole_diverges_not_zero_by_symmetry(self):
        # Spec C15: 1/x is odd, but the ordinary integral over [-1, 1]
        # diverges at 0; the principal value 0 must not be returned.
        with self.assertRaisesRegex(FormaError, "E_DIVERGENT"):
            self.s.submit("integrate(1/x, x, -1, 1)")

    def test_root_at_interval_endpoint_is_found(self):
        self.assertEqual(
            show(self.s.submit("root(x - 1 = 0, x in interval(0, 1))")), "1"
        )

    def test_limit_side_must_be_left_right_or_both(self):
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            self.s.submit('limit(x, x, 0, side: "up")')
        # At a pole the two one-sided limits disagree in sign, so the
        # two-sided request is a domain error, not a signed infinity.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            self.s.submit("limit(1/x, x, 0)")
        self.assertEqual(
            show(self.s.submit('limit(1/x, x, 0, side: "right")')), "oo"
        )

    def test_diff_needs_a_real_variable(self):
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            self.s.submit("diff(x^2, 2)")

    def test_jacobian_of_rectangular_map(self):
        # Rows are gradients of x*y, x + y, x - y.
        self.assertEqual(
            show(self.s.submit("jacobian([x*y, x + y, x - y], [x, y])")),
            "[[y, x], [1, 1], [1, -1]]",
        )

    def test_integral_with_symbolic_upper_limit(self):
        # int_0^a x dx = a^2/2 for every real a, sign included.
        self.assertEqual(
            shown("symbol x: Real, a: Real; integrate(x, x, 0, a)"), "a^2/2"
        )

    def test_chain_rule_identity_simplifies_to_zero(self):
        self.assertEqual(
            show(self.s.submit("simplify(diff(sin(x^2), x) - 2*x*cos(x^2))")),
            "0",
        )

    def test_integer_domain_solve_can_prove_emptiness(self):
        # 2n = 3 has no integer solution, and coverage is complete, so
        # the empty set is proved, not a failed search.
        self.assertEqual(
            shown("symbol n: Int; solve(2*n = 3, n).values"), "set()"
        )
        self.assertEqual(
            shown("symbol n: Int; solve(2*n = 3, n).coverage"), "complete"
        )
        self.assertEqual(
            shown("symbol n: Int; solve(2*n = 4, n).values"), "set(2)"
        )

    def test_exp_log_and_log_exp_have_different_domains(self):
        # DLMF 4.2: exp(log(x)) = x only where log is defined, x > 0;
        # log(exp(x)) = x for every real x, no guard needed.
        self.assertEqual(
            show(self.s.submit("simplify(exp(log(x)))")), "x where x > 0"
        )
        self.assertEqual(show(self.s.submit("simplify(log(exp(x)))")), "x")


class GuardAndInfoTests(unittest.TestCase):
    def test_conditions_name_every_excluded_pole(self):
        # 1/(x(x-1)(x-2)) excludes all three roots of the denominator.
        conditions = shown(
            "symbol x: Real; conditions(simplify(1/(x*(x - 1)*(x - 2))))"
        )
        self.assertIn("!= 0", conditions)
        for factor in ("x", "x - 1", "x - 2"):
            self.assertIn(factor, conditions)

    def test_substituting_into_a_cancelled_pole_is_domain_error(self):
        # (x^2 - 4)/(x - 2) simplifies to x + 2, but x = 2 was never in
        # the original domain.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            Session().submit(
                "symbol x: Real; subst(simplify((x^2 - 4)/(x - 2)), x = 2)"
            )
        self.assertEqual(
            shown("symbol x: Real; subst(simplify((x^2 - 4)/(x - 2)), x = 3)"),
            "5",
        )

    def test_assumption_selects_the_abs_branch(self):
        self.assertEqual(
            shown("symbol x: Real; assuming x > 2 {simplify(abs(x - 1))}"),
            "x - 1 where x > 2",
        )
        self.assertEqual(
            shown("symbol x: Real; assuming x < 0 {simplify(abs(x))}"),
            "-x where x < 0",
        )

    def test_info_distinguishes_exact_from_symbolic(self):
        exact = Session().submit("info(1/3)")
        self.assertEqual(exact["kind"], "exact")
        self.assertIsNone(exact["precision"])
        symbolic = Session().submit("symbol x: Real; info(x + 1)")
        self.assertEqual(symbolic["kind"], "symbolic")

    def test_check_reports_print_effect_without_running_it(self):
        out = []
        report = Session(output=out.append).submit("check(print(1))")
        self.assertEqual(report["type"], "Unit")
        self.assertEqual(report["effects"], ("print",))
        self.assertEqual(out, [])


class ProofAndModelTests(unittest.TestCase):
    def test_order_hint_uses_the_hypothesis(self):
        # x >= 2 implies x + 3 >= 5 by adding 3 to both sides.
        report = verify(
            "theorem t(x: Real) given x >= 2 prove x + 3 >= 5 by order"
        )
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["goals"], ())

    def test_order_hint_rejects_a_stronger_claim(self):
        # x >= 2 does not imply x >= 5 (x = 3 is a counterexample), so
        # the report must fail and keep the goal, never verify.
        report = verify("theorem t(x: Real) given x >= 2 prove x >= 5 by order")
        self.assertEqual(report["status"], "failed")
        self.assertIn("x >= 5", report["goals"])

    def test_nonnegative_product_of_squares_verifies(self):
        report = verify(
            "theorem t(x: Real, y: Real) prove (x^2)*(y^2) >= 0"
            " by nonnegative"
        )
        self.assertEqual(report["status"], "verified")

    def test_false_intermediate_fact_fails_the_proof(self):
        # x^2 >= 1 is false at x = 0; a have-step cannot smuggle it in.
        report = verify(
            "theorem t(x: Real) prove x^2 >= 0 by"
            " {have h: x^2 >= 1 by squares; finish order}"
        )
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any("h failed" in goal for goal in report["goals"]))

    def test_inconsistent_hypotheses_are_not_a_free_proof(self):
        # Vacuous truth is not claimed: contradictory givens report
        # unsupported with the goal retained.
        report = verify(
            "theorem t(x: Real) given x > 1 and x < 0 prove x > 5 by order"
        )
        self.assertEqual(report["status"], "unsupported")
        self.assertIn("x > 5", report["goals"])

    def test_integer_program_optimum_by_enumeration(self):
        # Feasible (x, y) >= 0 integers with 3x + 2y <= 10: checking the
        # boundary points, 2x + 3y is largest at (0, 5) with value 15
        # (next best (2, 2) gives 10, (3, 0) gives 6).
        report = Session().submit(
            "model M(){decision x: Int; decision y: Int;"
            " constraint a: x >= 0; constraint b: y >= 0;"
            " constraint c: 3*x + 2*y <= 10; maximize f: 2*x + 3*y};"
            " solve(M())"
        )
        self.assertEqual(report["status"], "optimal")
        self.assertEqual(show(report["point"]["x"]), "0")
        self.assertEqual(show(report["point"]["y"]), "5")
        self.assertEqual(show(report["objectives"]["f"]), "15")
        self.assertEqual(show(report["bound"]), "15")
        self.assertEqual(show(report["gap"]), "0")

    def test_decision_pinned_by_two_bounds(self):
        report = Session().submit(
            "model M(){decision x; constraint a: x >= 1;"
            " constraint b: x <= 1; minimize f: x}; solve(M())"
        )
        self.assertEqual(report["status"], "optimal")
        self.assertEqual(show(report["point"]["x"]), "1")


class GraphicsModuleCliTests(unittest.TestCase):
    def invoke(self, *args, stdin="", code=0):
        proc = subprocess.run(
            [sys.executable, "-m", "forma", *args],
            check=False,
            text=True,
            encoding="utf8",
            input=stdin,
            capture_output=True,
            timeout=30,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        self.assertEqual(proc.returncode, code, (proc.stdout, proc.stderr))
        self.assertNotIn("Traceback", proc.stderr)
        return proc

    def test_log_scale_layer_is_recorded_and_bad_scale_rejected(self):
        fig = Session().submit(
            'symbol x: Real; plot(x, x in interval(1, 10)) + scale(y: "log")'
        )
        self.assertEqual(fig.kind, "plot")
        self.assertEqual(fig.layers[-1].name, "scale")
        self.assertEqual(fig.layers[-1].options, {"y": "log"})
        with self.assertRaisesRegex(FormaError, "E_UNSUPPORTED"):
            Session().submit(
                'symbol x: Real; plot(x, x in interval(1, 10))'
                ' + scale(y: "bogus")'
            )

    def test_module_import_beside_the_importing_file(self):
        # Spec section 14 example: volume(2) = 2*(12 - 4)^2 = 128.
        with TemporaryDirectory() as folder:
            Path(folder, "Geometry.forma").write_text(
                "module Geometry\nvolume(x) := x*(12 - 2*x)^2\nexport volume\n",
                encoding="utf8",
            )
            main = Path(folder, "main.forma")
            main.write_text(
                "import Geometry as geo\nprint(geo.volume(2))\n",
                encoding="utf8",
            )
            proc = self.invoke("run", str(main))
            self.assertEqual(proc.stdout, "128\n")

    def test_module_name_mismatch_is_module_error(self):
        with TemporaryDirectory() as folder:
            Path(folder, "Bad.forma").write_text(
                "module Other\nf(x) := x\nexport f\n", encoding="utf8"
            )
            main = Path(folder, "main.forma")
            main.write_text("import Bad as b\nprint(b.f(1))\n", encoding="utf8")
            proc = self.invoke("run", str(main), code=1)
            self.assertIn("E_MODULE", proc.stderr)

    def test_exports_stay_qualified_and_missing_module_is_named(self):
        with TemporaryDirectory() as folder:
            Path(folder, "Geometry.forma").write_text(
                "module Geometry\nvolume(x) := x*(12 - 2*x)^2\nexport volume\n",
                encoding="utf8",
            )
            main = Path(folder, "main.forma")
            main.write_text(
                "import Geometry as geo\nprint(volume(2))\n", encoding="utf8"
            )
            proc = self.invoke("run", str(main), code=1)
            self.assertIn("E_NAME", proc.stderr)
            main.write_text(
                "import Missing as m\nprint(m.f(1))\n", encoding="utf8"
            )
            proc = self.invoke("run", str(main), code=1)
            self.assertIn("E_MODULE", proc.stderr)
            self.assertIn("Missing.forma", proc.stderr)

    def test_cli_run_prints_each_statement_value_once(self):
        proc = self.invoke("run", "-e", "print(1); print(2)")
        self.assertEqual(proc.stdout, "1\n2\n")
        # A bare expression submission prints only its final value.
        proc = self.invoke("run", "-e", "1 + 1\n2 + 2")
        self.assertEqual(proc.stdout, "4\n")


if __name__ == "__main__":
    unittest.main()
