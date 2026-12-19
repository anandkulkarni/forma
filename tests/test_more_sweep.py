"""Wave-5 sweep: CLI modes, graphics data, checker diagnostics, solver
statuses, proof variants, and ODE variants.

Expected behavior is taken from docs/language.md (CLI guide, graphics,
optimization, verification sections) and elementary mathematics derived
independently of the implementation.
"""

import math
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.compiler import Compiler
from forma.graphics import segments
from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


class CliSweepTests(unittest.TestCase):
    def invoke(self, *args, stdin="", code=0):
        p = subprocess.run(
            [sys.executable, "-m", "forma", *args],
            check=False,
            text=True,
            encoding="utf8",
            input=stdin,
            capture_output=True,
            timeout=30,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        self.assertEqual(p.returncode, code, (p.stdout, p.stderr))
        self.assertNotIn("Traceback", p.stderr)
        return p

    def test_version_and_subcommand_help(self):
        self.assertIn("Forma 0.1", self.invoke("--version").stdout)
        for cmd in ("run", "check", "verify", "repl"):
            with self.subTest(cmd=cmd):
                self.assertIn("usage: forma " + cmd, self.invoke(cmd, "--help").stdout)

    def test_unknown_command_is_usage_error(self):
        p = self.invoke("bogus", code=2)
        self.assertIn("invalid choice", p.stderr)

    def test_missing_file_reports_eio(self):
        p = self.invoke("run", "definitely-missing-file.forma", code=1)
        self.assertIn("E_IO", p.stderr)

    def test_check_eval_does_not_execute(self):
        # language.md: check inspects code without running it.
        p = self.invoke("check", "-e", 'print("hidden"); 1/0')
        self.assertIn("OK", p.stdout)
        self.assertNotIn("hidden", p.stdout)

    def test_verify_exit_codes_by_status(self):
        ok = self.invoke("verify", "-e", "theorem t() prove 1+1=2 by ring")
        self.assertIn("status: verified", ok.stdout)
        for src, status in [
            ("theorem t(x:Real) prove x^2>=0", "open"),
            ("theorem t() prove 1=2 by ring", "failed"),
        ]:
            with self.subTest(status=status):
                p = self.invoke("verify", "-e", src, code=1)
                self.assertIn("status: " + status, p.stdout)

    def test_comments_and_print_formatting(self):
        self.assertEqual(self.invoke("run", "-e", "# lead\n1+2 # tail").stdout.strip(), "3")
        p = self.invoke("run", "-e", 'print("a", 1/2, true)')
        self.assertEqual(p.stdout.strip(), "a 1/2 true")

    def test_budget_zero_forces_approximate_root(self):
        # language.md documents --budget 0 exercising numerical fallback.
        p = self.invoke(
            "run", "--budget", "0", "-e",
            "symbol x: Real; info(root(cos(x)=x, x in interval(0,1))).kind",
        )
        self.assertEqual(p.stdout.strip(), "approximate")

    def test_step_limit_is_reported(self):
        p = self.invoke("run", "--steps", "5", "-e", "sum(i in 1..100, i)", code=1)
        self.assertIn("E_LIMIT", p.stderr)

    def test_repl_persists_bindings_across_lines(self):
        p = self.invoke("repl", stdin="1+1\nx:=3\nx*2\n:quit\n")
        self.assertEqual(p.stdout.split(), ["2", "6"])

    def test_module_path_flag(self):
        with TemporaryDirectory() as folder:
            Path(folder, "Geometry.forma").write_text(
                "module Geometry\nsquare(t) := t^2\nexport square\n", encoding="utf8"
            )
            p = self.invoke("run", "-I", folder, "-e", "import Geometry as g; g.square(9)")
            self.assertEqual(p.stdout.strip(), "81")
            missing = self.invoke("run", "-e", "import Geometry as g; g.square(9)", code=1)
            self.assertIn("E_MODULE", missing.stderr)

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_output_dir_display_writes_svg(self):
        with TemporaryDirectory() as folder:
            p = self.invoke(
                "run", "--output-dir", folder, "-e",
                "symbol x: Real; display(plot(sin(x), x in interval(0,1)))",
            )
            svg = Path(folder, "forma-1.svg")
            self.assertTrue(svg.exists())
            self.assertIn("forma-1.svg", p.stdout)


class GraphicsSweepTests(unittest.TestCase):
    def test_plot_layers_and_labels_recorded(self):
        fig = Session().submit(
            'symbol x: Real; plot([sin(x),cos(x)], x in interval(0,2*pi))'
            ' + labels(title:"Waves", x:"angle") + scale(y:"log")'
        )
        self.assertEqual(fig.kind, "plot")
        self.assertEqual([layer.name for layer in fig.layers], ["labels", "scale"])
        self.assertEqual(fig.layers[0].options["title"], "Waves")
        self.assertEqual(fig.layers[1].options["y"], "log")
        self.assertEqual(len(fig.domains), 1)

    def test_two_variable_figure_kinds(self):
        for kind in ("contour", "heatmap", "surface"):
            with self.subTest(kind=kind):
                fig = Session().submit(
                    f"symbol x: Real, y: Real; {kind}(x^2+y^2,"
                    " x in interval(-1,1), y in interval(-1,1))"
                )
                self.assertEqual(fig.kind, kind)
                self.assertEqual(len(fig.domains), 2)

    def test_table_plot_layers(self):
        fig = Session().submit(
            'plot(table(x:[1,2],y:[3,4],g:["A","B"]),x:"x",y:"y",color:col("g"))'
            ' + points() + facet("g")'
        )
        self.assertEqual(fig.kind, "table")
        self.assertEqual([layer.name for layer in fig.layers], ["points", "facet"])
        self.assertEqual(fig.layers[1].arg, "g")

    def test_segments_split_at_domain_boundary(self):
        # log and sqrt are real only for nonnegative arguments, so sampling
        # over (-1, 2) / (-1, 1) must start at the boundary, with a gap.
        for expr, lo in [("log(x)", 0), ("sqrt(x)", 0)]:
            with self.subTest(expr=expr):
                s = Session()
                fig = s.submit(f"symbol x: Real; plot({expr}, x in interval(-1,2))")
                x, domain = fig.domains[0]
                paths, gaps = segments(fig.data, x.term, domain, None)
                self.assertEqual(len(paths), 1)
                self.assertGreaterEqual(paths[0][0][0], lo)
                self.assertGreater(gaps, 0)

    def test_segments_smooth_curve_has_no_gaps(self):
        s = Session()
        fig = s.submit("symbol x: Real; plot(sin(x), x in interval(-1,1))")
        x, domain = fig.domains[0]
        paths, gaps = segments(fig.data, x.term, domain, None)
        self.assertEqual((len(paths), gaps), (1, 0))
        self.assertEqual((paths[0][0][0], paths[0][-1][0]), (-1.0, 1.0))

    def test_segments_periodic_poles_and_essential_accumulation(self):
        # Finite periodic poles such as tan(x) on [0, pi] isolate cleanly at pi/2,
        # while infinitely many accumulating poles such as tan(1/x) on [0, 1] stay unsupported.
        import math

        s = Session()
        fig = s.submit("symbol x: Real; plot(tan(x), x in interval(0,pi))")
        x, domain = fig.domains[0]
        paths, gaps = segments(fig.data, x.term, domain, None)
        self.assertEqual(len(paths), 2)
        self.assertLess(paths[0][-1][0], math.pi / 2)
        self.assertGreater(paths[1][0][0], math.pi / 2)
        self.assertGreater(gaps, 0)

        fig_bad = s.submit("plot(tan(1/x), x in interval(0, 1))")
        x2, dom2 = fig_bad.domains[0]
        with self.assertRaisesRegex(FormaError, "E_UNSUPPORTED"):
            segments(fig_bad.data, x2.term, dom2, None)

    def test_reversed_interval_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            Session().submit("symbol x: Real; plot(sin(x), x in interval(1,0))")

    def test_save_rejects_unknown_extension_and_non_figure(self):
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit('symbol x: Real; save(plot(sin(x),x in interval(0,1)),"x.bmp")')
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit('save(1,"x.svg")')

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_save_svg_contains_title(self):
        with TemporaryDirectory() as folder:
            s = Session(output_dir=folder, output=lambda _: None)
            path = Path(folder, "waves.svg")
            s.submit(
                'symbol x: Real; save(plot(sin(x), x in interval(0,pi))'
                f' + labels(title:"Sine wave"), "{path.as_posix()}")'
            )
            self.assertIn("Sine wave", path.read_text(encoding="utf8"))


class CheckerSweepTests(unittest.TestCase):
    def test_more_diagnostics(self):
        for code, src in [
            ("E_NAME", "x := 1; y := x + z"),
            ("E_TYPE", "f(x:Int) := x+1; f(1/2)"),
            ("E_ARG", "symbol x: Real; integrate(x,x,x)"),
            ("E_SHAPE", "[1,2] + [1,2,3]"),
            ("E_TYPE", 'record R {a: Real}; R("s")'),
            ("E_TYPE", "if 1 then 2 else 3"),
            ("E_NAME", "theorem t(x:Real) prove x=x by bogus"),
        ]:
            with self.subTest(src=src), self.assertRaises(FormaError) as cm:
                Compiler().compile(src)
            self.assertEqual(cm.exception.code, code)
        # These argument/shape failures surface at runtime, not statically
        # (the checker is conservative; see language.md).
        for code, src in [
            ("E_SHAPE", "dot([1,2],[1])"),
            ("E_ARG", "plot(1,2)"),
            ("E_ARG", "numeric(pi,digits:0)"),
        ]:
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, code):
                Session().submit(src)

    def test_check_reports_obligations_without_running(self):
        # 1/0 has a nonzero-denominator obligation; check must not raise.
        report = Session().submit("check(1/0)")
        self.assertEqual(report["type"], "Rat")
        self.assertEqual(report["obligations"], ("0 != 0",))
        self.assertEqual(report["effects"], ())

    def test_typeof_does_not_evaluate(self):
        self.assertEqual(Session().submit("typeOf(1/0)"), "Rat")

    def test_binary_domain_guard_travels(self):
        # A Binary symbol is 0 or 1; the condition travels with the value.
        self.assertEqual(
            show(Session().submit("symbol b: Binary; b+2")), "b + 2 where b = 0 or b = 1"
        )

    def test_multi_objective_without_policy_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_POLICY"):
            Session().submit(
                "model M() {decision x; minimize f:x; minimize g:x}; solve(M())"
            )


class ModelSweepTests(unittest.TestCase):
    def test_exact_lp_evidence_and_bound(self):
        r = Session().submit(
            "model M(){decision x; constraint c:x>=2; minimize f:x}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["evidence"], "solver_report")
        self.assertEqual(r["point"]["x"].term, 2)
        self.assertEqual(r["objectives"]["f"].term, 2)

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_highs_statuses(self):
        cases = [
            ("model M(){decision x; constraint c:x>=2; minimize f:x}", "optimal"),
            ("model M(){decision x; minimize f:-x}", "unbounded"),
            ("model M(){decision x; constraint c:x>=1 and x<=0; minimize f:x}", "infeasible"),
        ]
        for model, status in cases:
            with self.subTest(status=status):
                r = Session().submit(model + '; solve(M(),method:"highs")')
                self.assertEqual(r["status"], status)

    def test_binary_decision_maximum(self):
        r = Session().submit("model M(){decision x:Binary; maximize f:x}; solve(M())")
        self.assertEqual(r["point"]["x"].term, 1)
        self.assertEqual(r["objectives"]["f"].term, 1)

    def test_weighted_policy_unbounded_has_no_point(self):
        # Weighted objective x - 2x = -x over x>=0 is unbounded below.
        r = Session().submit(
            "model M(){decision x; constraint c:x>=0; minimize a:x; minimize b:-x};"
            " solve(M(),policy:weighted(a:1,b:2))"
        )
        self.assertEqual(r["status"], "unbounded")
        self.assertFalse(r["hasPoint"])

    def test_pareto_coverage_partial(self):
        r = Session().submit(
            "model M(){decision x; constraint c:x>=0 and x<=10;"
            " minimize a:x; minimize b:10-x}; solve(M(),policy:pareto(limit:3))"
        )
        self.assertEqual(r["coverage"], "partial")

    def test_gradient_descent_approaches_vertex(self):
        # (x-2)^2 has its minimum at x=2 with value 0.
        r = Session().submit(
            'model M(){decision x; minimize f:(x-2)^2};'
            ' solve(M(),method:"gradient_descent",steps:500,rate:0.1)'
        )
        self.assertAlmostEqual(float(r["point"]["x"].term), 2.0, places=6)
        self.assertLess(float(r["objectives"]["f"].term), 1e-10)

    def test_adam_seed_is_deterministic(self):
        src = (
            'model M(){decision x; minimize f:(x-2)^2};'
            ' solve(M(),method:"adam",steps:2000,seed:7)'
        )
        first = Session().submit(src)
        second = Session().submit(src)
        self.assertEqual(first["point"]["x"].term, second["point"]["x"].term)
        self.assertLess(abs(float(first["point"]["x"].term) - 2.0), 0.1)

    def test_solver_limits_must_be_positive(self):
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit("model M(){decision x; minimize f:x}; solve(M(),steps:0)")


class ProofSweepTests(unittest.TestCase):
    def status(self, src):
        return Session().submit(src + "; verify(t)")

    def test_ring_difference_of_squares(self):
        r = self.status("theorem t(x:Real) prove (x-1)*(x+1)=x^2-1 by ring")
        self.assertEqual(r["status"], "verified")
        self.assertEqual(r["goals"], ())

    def test_nonnegative_square_of_difference(self):
        r = self.status("theorem t(x:Real,y:Real) prove (x-y)^2>=0 by nonnegative")
        self.assertEqual(r["status"], "verified")

    def test_order_scales_hypothesis(self):
        r = self.status("theorem t(x:Real) given x<=3 prove 2*x<=6 by order")
        self.assertEqual(r["status"], "verified")

    def test_power_above_64_unsupported(self):
        # language.md: accepted powers are positive integers up to 64.
        r = self.status("theorem t(x:Real) prove x^65>=0 by squares")
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("only positive integer powers up to 64", r["goals"])

    def test_denominator_obligation_stays_open(self):
        # 1/(x^2+1) > 0 is true, but the denominator obligation is not
        # discharged automatically, so the theorem stays open.
        r = self.status("theorem t(x:Real) prove 1/(x^2+1)>0 by order")
        self.assertEqual(r["status"], "open")
        self.assertIn("x^2+1 != 0", r["goals"])

    def test_int_domain_squares(self):
        r = self.status("theorem t(x:Int) prove x^2>=0 by squares")
        self.assertEqual(r["status"], "verified")

    def test_report_metadata(self):
        r = self.status("theorem t() prove 2<3 by order")
        self.assertEqual(r["checker"], "forma-polynomial-1")
        self.assertIn("ordered field laws", r["trusted"])
        self.assertEqual(len(r["digest"]), 64)


class OdeSweepTests(unittest.TestCase):
    PREFIX = "symbol t: Real\nunknown y(t: Real): Real\n"

    def test_cosine_forcing(self):
        # y' = cos t, y(0)=0  =>  y = sin t.
        r = Session().submit(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=cos(t),y,t in interval(0,3),[y(0)=0])).solution(1)"
        )
        self.assertEqual(show(r), "sin(1)")

    def test_polynomial_forcing_value(self):
        # y' = 2t, y(0)=1  =>  y = t^2+1, so y(2)=5.
        r = Session().submit(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*t,y,t in interval(0,3),[y(0)=1])).solution(2)"
        )
        self.assertEqual(r.term, 5)

    def test_nonlinear_ode_unsupported(self):
        # language.md: selected explicit scalar first-order IVPs only;
        # y'=y^2 (finite-time blow-up) is outside the adapter.
        r = Session().submit(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t)^2,y,t in interval(0,1),[y(0)=1]))"
        )
        self.assertEqual(r["termination"], "unsupported")
        self.assertNotIn("solution", r)

    def test_second_order_ode_unsupported(self):
        r = Session().submit(
            self.PREFIX
            + "solve(ode(diff(y(t),t,2)=-y(t),y,t in interval(0,1),[y(0)=0]))"
        )
        self.assertEqual(r["termination"], "unsupported")

    def test_rk4_decay_matches_analytic(self):
        r = Session().submit(
            self.PREFIX
            + 'numeric(solve(ode(diff(y(t),t)=-y(t),y,t in interval(0,1),[y(0)=1]),'
            'method:"rk4",step:1/10)).solution(1)'
        )
        self.assertAlmostEqual(float(r.term), math.exp(-1), delta=1e-6)


if __name__ == "__main__":
    unittest.main()
