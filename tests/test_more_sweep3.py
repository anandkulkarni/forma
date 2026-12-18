"""Wave-8 sweep: remaining language, graphics, model, proof and ODE surface.

Expectations are derived from the mathematics and the contracts in
docs/language.md / docs/Forma-Specification.md (sections 03-16), not copied
from observed output: e.g. the RK4 trace node count follows from the step
size, the gradient-descent point from one exact update x - rate*f'(x), and
the heat expression from separation of variables.  Background references:
OpenStax Calculus Volume 2 (https://openstax.org/books/calculus-volume-2)
and NIST DLMF chapter 4 (https://dlmf.nist.gov/4).  Where the implementation
reports a limitation (unsupported / open / failed), the test asserts that
honest report rather than a fabricated success.
"""

import math
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def verify(src):
    return Session().submit(src + "; verify(t)")


class LanguageSweepTests(unittest.TestCase):
    def test_failed_submission_rolls_back_bindings(self):
        s = Session()
        s.submit("x := 2")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("x := 3; 1/0")
        self.assertEqual(show(s.submit("x")), "2")

    def test_redeclaration_is_rejected(self):
        for src in (
            "f(x) := x + 1; f := fn(x) => x + 2",
            "symbol x: Real; symbol x: Real",
            "x := 1; symbol x: Real",
        ):
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, "E_NAME"):
                Session().submit(src)

    def test_record_named_fields_and_inferred_type(self):
        s = Session()
        self.assertEqual(
            show(s.submit("record P {a: Real; b}; p := P(b: 2, a: 1); p.a + p.b")),
            "3",
        )
        self.assertEqual(show(s.submit("typeOf(P(1, 2))")), "P[Int]")

    def test_loops_accumulate_exactly(self):
        self.assertEqual(
            show(Session().submit("do {var x := 0; while x < 3 {x <- x + 1}; x}")),
            "3",
        )
        # 1 + 2 + 3 = 6 exactly, no floating point involved.
        self.assertEqual(
            show(Session().submit("do {var x := 0; for i in 1..3 {x <- x + i}; x}")),
            "6",
        )

    def test_strings_logic_and_interval_type(self):
        s = Session()
        self.assertEqual(show(s.submit('"a" = "a"')), "true")
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            s.submit('"a" + "b"')
        self.assertEqual(show(s.submit("true and false or true")), "true")
        self.assertEqual(show(s.submit("typeOf(interval(0, 1))")), "Interval")

    def test_check_reports_effects_and_obligations_without_running(self):
        out = []
        s = Session(output=out.append)
        report = s.submit("check(print(1))")
        self.assertEqual((report["type"], report["effects"]), ("Unit", ("print",)))
        self.assertEqual(out, [])
        report = s.submit("check(1/0)")
        self.assertEqual(report["obligations"], ("0 != 0",))

    def test_module_exports_are_qualified(self):
        with TemporaryDirectory() as folder:
            Path(folder, "Geometry.forma").write_text(
                "module Geometry\nvolume(x) := x^3\nsecret := 9\nexport volume\n",
                encoding="utf8",
            )
            s = Session(roots=[folder])
            self.assertEqual(show(s.submit("import Geometry as g; g.volume(2)")), "8")
            with self.assertRaisesRegex(FormaError, "E_NAME"):
                s.submit("g.secret")
            self.assertEqual(show(s.submit("import Geometry as h; h.volume(3)")), "27")


class CalculusSweepTests(unittest.TestCase):
    def setUp(self):
        self.s = Session()
        self.s.submit("symbol x: Real, y: Real")

    def test_indefinite_integral_constant_convention(self):
        self.assertEqual(show(self.s.submit("integrate(x^2, x)")), "x^3/3 + C")
        self.assertEqual(show(self.s.submit("integrate(exp(x), x)")), "exp(x) + C")
        # Differentiating the antiderivative recovers the integrand.
        self.assertEqual(show(self.s.submit("diff(integrate(x^2, x), x)")), "x^2")

    def test_log_integral_carries_domain_guard(self):
        result = self.s.submit("integrate(1/x, x)")
        self.assertEqual(show(result), "log(abs(x)) + C where x != 0")
        self.assertEqual(show(self.s.submit("conditions(integrate(1/x, x))")), "x != 0")

    def test_one_sided_limits_at_pole_and_kink(self):
        self.assertEqual(show(self.s.submit('limit(1/x, x, 0, side: "right")')), "oo")
        self.assertEqual(show(self.s.submit('limit(1/x, x, 0, side: "left")')), "-oo")
        self.assertEqual(
            show(self.s.submit('limit(abs(x)/x, x, 0, side: "right")')), "1"
        )
        self.assertEqual(
            show(self.s.submit('limit(abs(x)/x, x, 0, side: "left")')), "-1"
        )

    def test_transcendental_solve_values_and_coverage(self):
        self.assertEqual(show(self.s.submit("solve(exp(x) = 1, x).values")), "set(0)")
        self.assertEqual(show(self.s.submit("solve(log(x) = 0, x).values")), "set(1)")
        self.assertEqual(
            show(self.s.submit("solve(sin(x) = 0, x).coverage")), "complete"
        )

    def test_root_exact_evidence(self):
        info = self.s.submit("info(root(x^2 - 2 = 0, x in interval(0, 2)))")
        self.assertEqual(info["kind"], "exact")
        self.assertEqual(info["method"], "solveset")
        self.assertEqual(
            show(self.s.submit("exact(root(x^2 - 2 = 0, x in interval(0, 2)))")),
            "sqrt(2)",
        )

    def test_numeric_root_precision(self):
        result = self.s.submit("numeric(root(x^2 - 2 = 0, x in interval(0, 2)), digits: 10)")
        self.assertAlmostEqual(float(result.term), math.sqrt(2), places=9)
        self.assertTrue(show(result).startswith("≈"))

    def test_substitution_and_higher_derivatives(self):
        self.assertEqual(show(self.s.submit("subst(x + y, x = 1, y = 2)")), "3")
        self.assertEqual(show(self.s.submit("diff(x^3, x, 2)")), "6*x")
        self.assertEqual(show(self.s.submit("diff(sin(x), x, 4)")), "sin(x)")

    def test_linear_solve_affine_and_inconsistent(self):
        # x + y = 3, 2x + 2y = 6: one free parameter, x = 3 - t, y = t.
        report = self.s.submit("linearSolve([[1, 1], [2, 2]], [3, 6])")
        self.assertEqual(report["status"], "affine")
        first, second = report["solution"]
        self.assertEqual(first.term + second.term, 3)
        report = self.s.submit("linearSolve([[1, 1], [2, 2]], [3, 7])")
        self.assertEqual(report["status"], "inconsistent")


class GraphicsSweepTests(unittest.TestCase):
    def test_parametric_figure_shape(self):
        fig = Session().submit(
            "symbol t: Real; parametric([cos(t), sin(t)], t in interval(0, 6))"
        )
        self.assertEqual(fig.kind, "parametric")
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(len(fig.domains), 1)
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            Session().submit("symbol t: Real; parametric([cos(t)], t in interval(0, 1))")

    def test_two_variable_figure_domains(self):
        for kind in ("heatmap", "contour", "surface"):
            with self.subTest(kind=kind):
                fig = Session().submit(
                    f"symbol x: Real, y: Real; {kind}(x*y, x in interval(0, 1),"
                    " y in interval(0, 2))"
                )
                self.assertEqual(fig.kind, kind)
                self.assertEqual(len(fig.domains), 2)
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit("symbol x: Real, y: Real; heatmap(x + y, x in interval(0, 1))")

    def test_layer_options_recorded(self):
        fig = Session().submit(
            'symbol x: Real; plot(sin(x), x in interval(0, 1))'
            ' + labels(title: "T", x: "X", y: "Y") + points(size: 3)'
            ' + line(width: 2) + theme("paper")'
        )
        self.assertEqual(
            [layer.name for layer in fig.layers],
            ["labels", "points", "line", "theme"],
        )
        self.assertEqual(fig.layers[0].options["title"], "T")
        self.assertEqual(fig.layers[3].arg, "paper")
        with self.assertRaisesRegex(FormaError, "E_UNSUPPORTED"):
            Session().submit(
                'symbol x: Real; plot(sin(x), x in interval(0, 1)) + theme("dark")'
            )

    def test_scale_per_axis_rules(self):
        fig = Session().submit(
            'symbol x: Real; plot(exp(x), x in interval(0, 1))'
            ' + scale(x: "log") + scale(y: "log")'
        )
        self.assertEqual([layer.name for layer in fig.layers], ["scale", "scale"])
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit(
                'symbol x: Real; plot(sin(x), x in interval(0, 1))'
                ' + scale(y: "log") + scale(y: "linear")'
            )
        with self.assertRaisesRegex(FormaError, "E_UNSUPPORTED"):
            Session().submit(
                'symbol x: Real; plot(sin(x), x in interval(0, 1)) + scale(y: "sqrt")'
            )

    def test_table_band_and_facet_validation(self):
        fig = Session().submit(
            'plot(table(x: [1, 2], y: [2, 3], lo: [1, 1], hi: [3, 4],'
            ' g: ["A", "B"]), x: "x", y: "y") + band(low: "lo", high: "hi")'
            ' + facet("g")'
        )
        self.assertEqual([layer.name for layer in fig.layers], ["band", "facet"])
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit(
                'plot(table(x: [1, 2], y: [2, 3]), x: "x", y: "y")'
                ' + band(low: "lo", high: "hi")'
            )
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit(
                'symbol x: Real; plot(sin(x), x in interval(0, 1)) + facet("g")'
            )

    def test_bars_and_histogram_layers(self):
        fig = Session().submit(
            'plot(table(x: [1, 2], y: [3, 4]), x: "x", y: "y") + bars()'
        )
        self.assertEqual([layer.name for layer in fig.layers], ["bars"])
        fig = Session().submit(
            'plot(table(x: [1, 2], y: [3, 4]), x: "x", y: "y") + histogram(bins: 5)'
        )
        self.assertEqual(fig.layers[0].name, "histogram")
        self.assertEqual(show(fig.layers[0].options["bins"]), "5")

    def test_figure_arithmetic_is_type_error(self):
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit("symbol x: Real; plot(sin(x), x in interval(0, 1)) + 1")
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit(
                'plot(table(x: [1, 2], y: [2, 3], g: ["A", "B"]),'
                ' x: "x", y: "y", color: col("missing"))'
            )

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_display_numbering_and_save_dimensions(self):
        with TemporaryDirectory() as folder:
            out = []
            s = Session(output_dir=folder, output=out.append)
            s.submit("symbol x: Real; display(plot(sin(x), x in interval(0, 1)))")
            s.submit("symbol x: Real; display(plot(cos(x), x in interval(0, 1)))")
            self.assertEqual(
                sorted(p.name for p in Path(folder).iterdir()),
                ["forma-1.svg", "forma-2.svg"],
            )
            self.assertIn("sin(x)", out[0])
            with self.assertRaisesRegex(FormaError, "E_ARG"):
                s.submit(
                    "symbol x: Real; save(plot(sin(x), x in interval(0, 1)),"
                    f' "{folder}/a.svg", width: 99)'
                )


class ModelSweepTests(unittest.TestCase):
    def test_unknown_method_and_backend_are_unsupported_reports(self):
        for option, diagnostic in (
            ('method: "bogus"', "unknown method"),
            ('backend: "bogus"', "unknown backend"),
        ):
            with self.subTest(option=option):
                report = Session().submit(
                    f"model M(){{decision x; minimize f: x}}; solve(M(), {option})"
                )
                self.assertEqual(report["status"], "unknown")
                self.assertEqual(report["termination"], "unsupported")
                self.assertFalse(report["hasPoint"])
                self.assertEqual(report["diagnostics"], diagnostic)

    def test_incompatible_controls_for_exact_solver(self):
        report = Session().submit(
            "model M(){decision x; minimize f: x}; solve(M(), gap: -1)"
        )
        self.assertEqual(report["termination"], "unsupported")
        self.assertIn("incompatible controls", report["diagnostics"])

    def test_exact_lp_report_fields(self):
        report = Session().submit(
            "model M(){decision x; constraint c: x >= 2; minimize f: x}; solve(M())"
        )
        self.assertEqual(report["status"], "optimal")
        self.assertEqual(show(report["point"]["x"]), "2")
        self.assertEqual(show(report["bound"]), "2")
        self.assertEqual(show(report["gap"]), "0")
        self.assertEqual(report["evidence"], "solver_report")
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["diagnostics"], ())
        self.assertEqual(report["trace"]["boundDirection"], "lower")

    def test_gradient_descent_start_point_step(self):
        # One step from x=5 with rate 1/4: 5 - (1/4)*2*(5-1) = 3, f = 4.
        report = Session().submit(
            "model M(){decision x; minimize f: (x - 1)^2};"
            ' solve(M(), method: "gradient_descent", start: point(x: 5),'
            " steps: 1, rate: 1/4)"
        )
        self.assertEqual(report["status"], "feasible")
        self.assertEqual(report["evidence"], "candidate")
        self.assertAlmostEqual(float(report["point"]["x"].term), 3.0, places=12)
        self.assertAlmostEqual(float(report["objectives"]["f"].term), 4.0, places=12)
        self.assertIsNone(report["bound"])

    def test_adam_two_decisions_improves_objective(self):
        report = Session().submit(
            "model M(){decision x; decision y;"
            " minimize f: (x - 1)^2 + (y + 2)^2};"
            ' solve(M(), method: "adam", steps: 20, rate: 1/10, seed: 3)'
        )
        self.assertEqual(report["status"], "feasible")
        self.assertEqual(report["trace"]["method"], "adam")
        self.assertEqual(report["trace"]["seed"], 3)
        # Optimum value is 0 at (1, -2); the candidate must be well below
        # the value 5 at the origin and carry no optimality bound.
        self.assertLess(float(report["objectives"]["f"].term), 1.0)
        self.assertIsNone(report["gap"])

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_highs_trace_validation_fields(self):
        report = Session().submit(
            'model M(){decision x: Binary; maximize f: x}; solve(M(), method: "highs")'
        )
        self.assertEqual(report["status"], "optimal")
        self.assertEqual(show(report["point"]["x"]), "1")
        trace = report["trace"]
        self.assertEqual(trace["backend"], "scipy")
        self.assertEqual(trace["kind"], "approximate")
        self.assertEqual(trace["precision"], "binary64")
        self.assertEqual(trace["boundDirection"], "upper")
        self.assertEqual(trace["discrete"], ("x",))

    def test_unbounded_model_has_no_point(self):
        report = Session().submit("model M(){decision x; minimize f: x}; solve(M())")
        self.assertEqual(report["status"], "unbounded")
        self.assertFalse(report["hasPoint"])
        self.assertEqual(report["evidence"], "solver_report")


class ProofSweepTests(unittest.TestCase):
    def test_report_metadata(self):
        report = verify("theorem t(x: Real) prove x^2 >= 0 by squares")
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["statement"], "x^2 >= 0")
        self.assertEqual(report["given"], ())
        self.assertEqual(report["goals"], ())
        self.assertEqual(report["checker"], "forma-polynomial-1")
        self.assertEqual(report["hints"], ("squares",))
        self.assertIn("ordered field laws", report["trusted"])
        self.assertEqual(len(report["digest"]), 64)

    def test_missing_plan_stays_open(self):
        report = verify("theorem t(x: Real) prove x >= 0")
        self.assertEqual(report["status"], "open")
        self.assertEqual(report["goals"], ("x >= 0",))
        self.assertEqual(report["hints"], ())

    def test_wrong_hint_fails_not_verifies(self):
        # ring checks identities, not inequalities.
        report = verify("theorem t(x: Real) prove x^2 >= 0 by ring")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["goals"], ("x^2 >= 0",))

    def test_nonnegative_shifted_square(self):
        report = verify("theorem t(x: Real) prove (x - 1)^2 >= 0 by nonnegative")
        self.assertEqual((report["status"], report["goals"]), ("verified", ()))

    def test_given_is_reported(self):
        report = verify("theorem t(x: Real) given x >= 1 prove x >= 0 by order")
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["given"], "x >= 1")


class OdeSweepTests(unittest.TestCase):
    def test_exact_ode_expression_trace_and_residual(self):
        s = Session()
        s.submit("symbol t: Real; unknown y(t: Real): Real")
        report = s.submit(
            "solve(ode(diff(y(t), t) = 2*y(t), y, t in interval(0, 1), [y(0) = 3]))"
        )
        self.assertEqual(report["status"], "solved")
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(show(report["expression"]), "3*exp(2*t)")
        self.assertEqual(show(report["residual"]), "0")
        self.assertEqual(
            report["trace"],
            {"method": "dsolve", "kind": "exact", "conditionsChecked": 1},
        )

    def test_ode_solution_endpoint_values(self):
        s = Session()
        s.submit("symbol t: Real; unknown y(t: Real): Real")
        s.submit(
            "a := solve(ode(diff(y(t), t) = -y(t), y, t in interval(0, 1), [y(0) = 1]))"
        )
        self.assertEqual(show(s.submit("a.solution(0)")), "1")
        self.assertAlmostEqual(
            float(s.submit("numeric(a.solution(1))").term), math.exp(-1), places=12
        )
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(2)")

    def test_rk4_trace_nodes_and_interpolant(self):
        s = Session()
        s.submit("symbol t: Real; unknown y(t: Real): Real")
        report = s.submit(
            "numeric(solve(ode(diff(y(t), t) = -y(t), y, t in interval(0, 1),"
            ' [y(0) = 1]), method: "rk4", step: 1/4))'
        )
        trace = report["trace"]
        self.assertEqual(trace["method"], "rk4")
        self.assertEqual(trace["kind"], "approximate")
        # Step 1/4 over [0, 1] gives 4 steps and 5 nodes.
        self.assertEqual(trace["nodes"], 5)
        self.assertEqual(trace["interpolant"], "linear")
        self.assertIsNone(trace["error"])

    def test_heat_eigenmode_expression_and_conditions(self):
        s = Session()
        s.submit("symbol x: Real, t: Real; unknown u(x: Real, t: Real): Real")
        report = s.submit(
            "solve(pde(diff(u(x, t), t) = diff(u(x, t), x, 2)/pi^2, u,"
            " [x in interval(0, 1), t in interval(0, 1)],"
            " [u(0, t) = 0, u(1, t) = 0, u(x, 0) = sin(pi*x)]))"
        )
        self.assertEqual(report["status"], "solved")
        self.assertEqual(show(report["expression"]), "exp(-t)*sin(x*pi)")
        self.assertEqual(show(report["residual"]), "0")
        self.assertEqual(report["trace"]["conditionsChecked"], 3)
        self.assertEqual(report["trace"]["kind"], "exact")


class CliSweepTests(unittest.TestCase):
    def invoke(self, *args, stdin="", code=0):
        proc = subprocess.run(
            [sys.executable, "-m", "forma", *args],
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

    def test_help_lists_subcommands(self):
        proc = self.invoke("--help")
        for name in ("run", "check", "verify", "repl"):
            self.assertIn(name, proc.stdout)
        proc = self.invoke("run", "--help")
        self.assertIn("--budget", proc.stdout)
        self.assertIn("--output-dir", proc.stdout)

    def test_negative_budget_is_usage_error(self):
        proc = self.invoke("run", "--budget", "-1", "-e", "1", code=2)
        self.assertIn("--budget must be nonnegative", proc.stderr)

    def test_repl_quit_aliases_and_incomplete_input(self):
        self.assertEqual(self.invoke("repl", stdin="x := 2\n:q\n").returncode, 0)
        proc = self.invoke("repl", stdin="do {\n1 + 2\n", code=1)
        self.assertIn("Incomplete submission", proc.stderr)

    def test_verify_no_theorems_and_eval_modes(self):
        proc = self.invoke("verify", "-e", "1 + 1")
        self.assertIn("No theorems.", proc.stdout)
        proc = self.invoke("check", "-e", "1/0")
        self.assertIn("OK", proc.stdout)
        proc = self.invoke("run", "-e", "1/0", code=1)
        self.assertIn("E_DOMAIN", proc.stderr)


if __name__ == "__main__":
    unittest.main()
