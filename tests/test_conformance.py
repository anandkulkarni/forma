"""End-to-end conformance tests for Specification Section 16 (C01-C25, A01-A16) and examples/."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import sympy as sp

from forma.graphics import segments
from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import Interval, show

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


class SpecCoreConformanceTests(unittest.TestCase):
    """Spec section 16: Core and calculus conformance rows C01 through C25."""

    def test_c01_through_c06(self):
        # C01: -2^2 + 2^-3 => -31/8 exactly.
        self.assertEqual(show(Session().submit("-2^2 + 2^-3")), "-31/8")
        # C02: 2^3^2 => 512.
        self.assertEqual(show(Session().submit("2^3^2")), "512")
        # C03: 0.1 + 0.2 = 0.3 => true.
        self.assertEqual(show(Session().submit("0.1 + 0.2 = 0.3")), "true")
        # C04: 2x => E_PARSE, suggest 2*x.
        with self.assertRaisesRegex(FormaError, r"E_PARSE.*2\*x"):
            Session().submit("symbol x; 2x")
        # C05: x := 3; x(4) => E_CALL, suggest *.
        with self.assertRaisesRegex(FormaError, r"E_CALL.*\*"):
            Session().submit("x := 3; x(4)")
        # C06: f(t) := t^2; [f(2), f(im)] => [4, -1].
        self.assertEqual(show(Session().submit("f(t) := t^2; [f(2), f(im)]")), "[4, -1]")

    def test_c07_through_c13(self):
        # C07 & C08: simplify(sqrt(x^2)) = abs(x), assuming x >= 0 gives x without leaking.
        s = Session()
        s.submit("symbol x: Real")
        self.assertEqual(show(s.submit("simplify(sqrt(x^2))")), "abs(x)")
        self.assertEqual(
            show(s.submit("assuming x >= 0 { simplify(sqrt(x^2)) }")),
            "x where x >= 0",
        )
        self.assertEqual(show(s.submit("simplify(sqrt(x^2))")), "abs(x)")
        # C09: subst(simplify(x/x), x = 0) => E_DOMAIN even after cancellation.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("subst(simplify(x/x), x = 0)")
        # C10: symbol z: Complex; z > 0 => E_TYPE.
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit("symbol z: Complex; z > 0")
        # C11: [[1, 2]] * [1, 2, 3] => E_SHAPE, inner dimensions 2 and 3.
        with self.assertRaisesRegex(FormaError, r"E_SHAPE.*2.*3"):
            Session().submit("[[1, 2]] * [1, 2, 3]")
        # C12: v := [3, 4]; v[0] => E_INDEX, expected 1 through 2.
        with self.assertRaisesRegex(FormaError, r"E_INDEX.*1.*2"):
            Session().submit("v := [3, 4]; v[0]")
        # C13: sum(i in 3..1, i) => 0.
        self.assertEqual(show(Session().submit("sum(i in 3..1, i)")), "0")

    def test_c14_through_c25(self):
        # C14: integrate(x^2, x, 1, 0) => -1/3.
        self.assertEqual(show(Session().submit("symbol x: Real; integrate(x^2, x, 1, 0)")), "-1/3")
        # C15: integrate(1/x, x, -1, 1) => divergent ordinary integral (never 0).
        with self.assertRaisesRegex(FormaError, "E_DIVERGENT"):
            Session().submit("symbol x: Real; integrate(1/x, x, -1, 1)")
        # C16: if true then 4 else 1/0 => 4.
        self.assertEqual(show(Session().submit("if true then 4 else 1/0")), "4")
        # C17: exact(numeric(pi)) => E_MODE; bound approx => E_INEXACT.
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            Session().submit("exact(numeric(pi))")
        with self.assertRaisesRegex(FormaError, "E_INEXACT"):
            Session().submit("a := numeric(pi); exact(a)")
        # C18: f(x) := print(x) => E_EFFECT, suggest procedure.
        with self.assertRaisesRegex(FormaError, r"E_EFFECT.*proc"):
            Session().submit("f(x) := print(x)")
        # C19: assuming x > 1 and x < 0 { x } => E_CONFLICT.
        with self.assertRaisesRegex(FormaError, "E_CONFLICT"):
            Session().submit("symbol x: Real; assuming x > 1 and x < 0 { x }")
        # C20: a := missingName + 1 => E_NAME, suggest declaration.
        with self.assertRaisesRegex(FormaError, r"E_NAME.*symbol"):
            Session().submit("a := missingName + 1")
        # C21: var x := 0; x<-1 => updates cell to 1.
        self.assertEqual(show(Session().submit("do { var x := 0; x<-1; x }")), "1")
        # C22: x := -2; x < -1 => true.
        self.assertEqual(show(Session().submit("x := -2; x < -1")), "true")
        # C23: symbol x: Real; check(1/x) => Real with nonzero obligation.
        chk = Session().submit("symbol x: Real; check(1/x)")
        self.assertEqual(chk["type"], "Real")
        self.assertIn("x != 0", chk["obligations"])
        # C24: root(x^2 = -1, x in interval(0, 1)) => E_NO_ROOT.
        with self.assertRaisesRegex(FormaError, "E_NO_ROOT"):
            Session().submit("symbol x: Real; root(x^2 = -1, x in interval(0, 1))")
        # C25: typeOf(Sample(0, 21)) => Sample[Int].
        self.assertEqual(
            Session().submit("record Sample { time: Real; value }; typeOf(Sample(0, 21))"),
            "Sample[Int]",
        )


class SpecIntegratedConformanceTests(unittest.TestCase):
    """Spec section 16: Integrated behavior rows A01 through A16."""

    def test_a01_box_problem(self):
        s = Session()
        s.submit(
            """
            volume(x) := x*(12 - 2*x)^2
            symbol x: Real
            critical := solve(diff(volume(x), x) = 0, x in interval(0, 6))
            model Box() {
                decision cut: Real
                constraint fits: 0 <= cut <= 6
                maximize capacity: volume(cut)
            }
            best := solve(Box(), guarantee: "verified")
            """
        )
        self.assertEqual(show(s.submit("critical.values")), "set(2, 6)")
        self.assertEqual(s.submit("critical.coverage"), "complete")
        self.assertEqual(s.submit("best.point.cut").term, 2)
        self.assertEqual(s.submit("best.objectives.capacity").term, 128)
        self.assertEqual(s.submit("best.status"), "optimal")
        self.assertEqual(s.submit("best.evidence"), "checked_certificate")

    def test_a02_budget_fallback_and_exact_open(self):
        s = Session(budget=0)
        s.submit("symbol t: Real")
        approx = s.submit("root(t + sin(t) = 1, t in interval(0, 1))")
        self.assertTrue(approx.approximate)
        self.assertIn("budget", approx.trace["reason"])
        open_req = s.submit("exact(root(t + sin(t) = 1, t in interval(0, 1)))")
        self.assertEqual(open_req.trace["kind"], "unresolved")

    def test_a03_and_a04_heat_flow_and_free_parameter(self):
        s = Session()
        s.submit(
            """
            symbol x: Real, t: Real, k: Real
            amplitude(t, k) := exp(-k*(t + sin(t)))
            temp(x, t, k) := sin(pi*x)*amplitude(t, k)
            u := temp(x, t, k)
            D := k*(1 + cos(t))/pi^2
            """
        )
        self.assertEqual(s.submit("simplify(diff(u, t) - D*diff(u, x, 2))").term, 0)
        self.assertEqual(s.submit("subst(u, x = 0)").term, 0)
        self.assertEqual(s.submit("subst(u, x = 1)").term, 0)
        self.assertEqual(
            sp.simplify(s.submit("subst(u, t = 0)").term - sp.sin(sp.pi * s.env["x"].term)), 0
        )
        crossing = s.submit("numeric(root(t + sin(t) = 1, t in interval(0, 1)), digits: 16)")
        self.assertAlmostEqual(float(crossing.term), 0.510973429388569, delta=1e-12)

        # A04: Heat PDE with free k must never fall back to a numerical field assuming k.
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, t: Real, k: Real
            unknown v(x: Real, t: Real): Real
            p := pde(diff(v(x, t), t) = k*diff(v(x, t), x, 2), v,
                     [x in interval(0, 1), t in interval(0, 1)],
                     [v(0, t) = 0, v(1, t) = 0, v(x, 0) = x*(1 - x)])
            """
        )
        self.assertEqual(s2.submit("solve(p)")["termination"], "unsupported")

    def test_a05_through_a10_optimization_models(self):
        supply = (EXAMPLES_DIR / "supply.forma").read_text(encoding="utf-8")
        # Extract model declaration only.
        model_def = supply.split("plan :=")[0]
        s = Session()
        s.submit(model_def)
        # A05: Supply at demand 9.5 => cost 37.5, use [1, 0, 1], q [3/2, 0, 8].
        r = s.submit("solve(Supply(19/2))")
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["cost"].term, sp.Rational(75, 2))
        self.assertEqual(show(r["point"]["use"]), "[1, 0, 1]")
        self.assertEqual(show(r["point"]["q"]), "[3/2, 0, 8]")
        # A06: demand -1 => E_INPUT; demand 19 => infeasible.
        with self.assertRaisesRegex(FormaError, "E_INPUT"):
            s.submit("Supply(-1)")
        self.assertEqual(s.submit("solve(Supply(19))")["status"], "infeasible")
        # A07: Extended Supply with two objectives requires policy; lex gives [3, 0, 8].
        ext = model_def.replace("}", "minimize emissions: sum(i in lines, [1, 3, 5][i]*q[i])\n}")
        se = Session()
        se.submit(ext)
        with self.assertRaisesRegex(FormaError, "E_POLICY"):
            se.submit("solve(Supply(11))")
        lex = se.submit('solve(Supply(11), policy: lex("cost", "emissions"))')
        self.assertEqual(show(lex["point"]["q"]), "[3, 0, 8]")
        # A08: Supply with method: "adam" => unsupported.
        self.assertEqual(s.submit('solve(Supply(19/2), method: "adam")')["termination"], "unsupported")
        # A09: Step/time limit with valid incumbent and no bound => limit, hasPoint, feasible, gap None.
        lim = Session().submit(
            """
            model Fit() {
                decision w: Real
                minimize loss: (w - 5)^2
            }
            solve(Fit(), method: "gradient_descent", start: point(w: 0), rate: 1/10, steps: 2)
            """
        )
        self.assertEqual(lim["termination"], "limit")
        self.assertTrue(lim["hasPoint"])
        self.assertEqual(lim["status"], "feasible")
        self.assertIsNone(lim["gap"])
        # A10: Finite uncertainty (ExpectedReserve vs RobustReserve).
        res_src = (EXAMPLES_DIR / "reserve.forma").read_text(encoding="utf-8")
        sr = Session(output=lambda *_: None)
        sr.submit(res_src)
        self.assertEqual(sr.env["expPlan"]["point"]["reserve"].term, 1)
        self.assertEqual(sr.env["expPlan"]["objectives"]["expected"].term, 8)
        self.assertEqual(sr.env["robPlan"]["point"]["reserve"].term, 3)
        self.assertEqual(sr.env["robPlan"]["objectives"]["robust"].term, 9)

    def test_a11_through_a16_graphics_proofs_and_adapters(self):
        # A11: Plot of 1/x on interval(-1, 1) never connects across the pole at 0.
        s = Session()
        s.submit("symbol x: Real")
        expr = s.submit("1/x")
        segs, gaps = segments([expr], s.env["x"].term, Interval(sp.Integer(-1), sp.Integer(1)), None)
        self.assertGreaterEqual(len(segs), 2)
        self.assertGreaterEqual(gaps, 1)
        for seg in segs:
            xs = [pt[0] for pt in seg]
            self.assertFalse(min(xs) < 0 < max(xs))

        # A12: Theorem without proof stays open (never verified).
        r12 = Session().submit("theorem pending(x: Real) prove x^2 >= 0; verify(pending)")
        self.assertEqual(r12["status"], "open")
        self.assertTrue(r12["goals"])

        # A13: Theorem claiming x/x = 1 retains nonzero obligation.
        r13 = Session().submit("theorem ratio(x: Real) prove x/x = 1 by ring; verify(ratio)")
        self.assertEqual(r13["status"], "open")
        self.assertTrue(r13["goals"])

        # A14: Unconstrained BFGS stationary point is not upgraded to local/global.
        r14 = Session().submit(
            """
            model Smooth() {
                decision x: Real
                minimize f: (x - 1)^4
            }
            solve(Smooth(), method: "bfgs", start: point(x: 0))
            """
        )
        self.assertEqual(r14["status"], "stationary")
        self.assertEqual(r14["evidence"], "candidate")

        # A15 & A16: Workshop continuous (49/3) vs integer (16) and numeric rounding check.
        workshop = """
        model Workshop(wood: Real, labor: Real) {
            decision a: Real
            decision b: Real
            constraint w: 2*a + b <= wood
            constraint l: a + 2*b <= labor
            constraint nonneg: a >= 0 and b >= 0
            maximize profit: 3*a + 2*b
        }
        model WorkshopInt(wood: Real, labor: Real) {
            decision a: Int
            decision b: Int
            constraint w: 2*a + b <= wood
            constraint l: a + 2*b <= labor
            constraint nonneg: a >= 0 and b >= 0
            maximize profit: 3*a + 2*b
        }
        """
        sw = Session()
        sw.submit(workshop)
        cont = sw.submit('solve(Workshop(10, 9), guarantee: "verified")')
        self.assertEqual(cont["objectives"]["profit"].term, sp.Rational(49, 3))
        self.assertEqual(cont["evidence"], "checked_certificate")
        inte = sw.submit("solve(WorkshopInt(10, 9))")
        self.assertEqual(inte["objectives"]["profit"].term, 16)
        rounded_cert = sw.submit('numeric(solve(Workshop(10, 9), guarantee: "verified"), digits: 6)')
        self.assertIn("rounded candidate requires a fresh feasibility check", rounded_cert["diagnostics"])
        if find_spec("scipy"):
            sci = sw.submit('solve(Workshop(10, 9), backend: "scipy")')
            self.assertEqual(sci["trace"]["kind"], "approximate")
            self.assertAlmostEqual(float(sci["objectives"]["profit"].term), 49 / 3, places=6)


class ExamplesCorpusTests(unittest.TestCase):
    """Every script in examples/ parses, type-checks, and runs cleanly end to end."""

    def test_all_examples_check_and_run(self):
        scripts = sorted(EXAMPLES_DIR.glob("*.forma"))
        self.assertGreaterEqual(len(scripts), 10)
        for path in scripts:
            with self.subTest(example=path.name), TemporaryDirectory() as tmp:
                lines = []
                session = Session(output=lines.append, output_dir=tmp)
                source = path.read_text(encoding="utf-8-sig")
                session.submit(source, str(path), mode="check")
                if path.name == "box-bound.forma":
                    reports = session.submit(source, str(path), mode="verify")
                    self.assertTrue(reports)
                    self.assertTrue(all(rep["status"] == "verified" for rep in reports.values()))
                elif path.name in (
                    "graphs.forma",
                    "box.forma",
                    "membrane.forma",
                    "spikey.forma",
                ) and not find_spec("matplotlib"):
                    self.skipTest("running this example requires the optional plots extra")
                elif path.name == "graphs.forma":
                    # Keep generated images out of the repository.
                    destination = Path(tmp).as_posix()
                    session.submit(source.replace('"docs/graphs/', f'"{destination}/'), str(path))
                    for name in ("rod.png", "box.png", "cooling.png"):
                        self.assertTrue((Path(tmp) / name).read_bytes().startswith(b"\x89PNG"))
                else:
                    session.submit(source, str(path), mode="run")
                    self.assertTrue(lines, f"{path.name} produced no output")


if __name__ == "__main__":
    unittest.main()
