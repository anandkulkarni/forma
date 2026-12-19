import math
import unittest
from importlib.util import find_spec

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show
from tests.test_models import SUPPLY, WORKSHOP


class SolverTests(unittest.TestCase):
    def test_numeric_status_and_binary_values(self):
        p = Session().submit(SUPPLY + "numeric(solve(Supply(19/2)))")
        self.assertEqual(show(p["point"]["use"]), "[1, 0, 1]")
        self.assertEqual(p["status"], "optimal")
        self.assertTrue(all(v.approximate for v in p["point"]["q"]))

    def test_no_implicit_method_change(self):
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            Session().submit(WORKSHOP + 'exact(solve(Workshop(10,9),method:"highs"))')
        r = Session().submit(WORKSHOP + 'solve(Workshop(10,9),method:"unknown")')
        self.assertEqual(r["termination"], "unsupported")

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_rational_cross_check(self):
        s = Session()
        s.submit(WORKSHOP + "instance:=Workshop(10,9)")
        exact = s.submit("solve(instance)")
        approx = s.submit('solve(instance,backend:"scipy")')
        self.assertEqual(exact["trace"]["digest"], approx["trace"]["digest"])
        self.assertEqual(exact["trace"]["kind"], "exact")
        self.assertEqual(approx["trace"]["kind"], "approximate")
        self.assertTrue(approx["point"]["a"].approximate)
        self.assertFalse(exact["point"]["a"].approximate)
        self.assertEqual(approx["trace"]["boundDirection"], "upper")
        for trial in (exact, approx):
            a, b = (float(trial["point"][k].term) for k in ("a", "b"))
            tol = trial["trace"].get("validationAtol", 0)
            self.assertGreaterEqual(min(a, b), 0)
            self.assertLessEqual(2 * a + b, 10 + tol)
            self.assertLessEqual(a + 2 * b, 9 + tol)
            self.assertTrue(math.isclose(3 * a + 2 * b, 49 / 3, rel_tol=1e-12))
            self.assertEqual(trial["evidence"], "solver_report")

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_milp(self):
        r = Session().submit(SUPPLY + 'solve(Supply(19/2),method:"highs")')
        self.assertEqual(r["termination"], "completed")
        self.assertEqual(show(r["point"]["use"]), "[1, 0, 1]")
        self.assertTrue(all(v.approximate for v in r["point"]["q"]))
        self.assertAlmostEqual(float(r["objectives"]["cost"].term), 37.5)
        self.assertEqual(r["trace"]["boundDirection"], "lower")

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_highs_multiobjective_policies(self):
        ext = SUPPLY.replace("}", "minimize emissions: sum(i in lines,[1,3,5][i]*q[i])\n}")
        s = Session()
        s.submit(ext)
        # Lexicographic policy via HiGHS matches exact Supply(11) tie-break: [3, 0, 8].
        lex = s.submit('solve(Supply(11), policy: lex("cost", "emissions"), method: "highs")')
        self.assertEqual(lex["termination"], "completed")
        self.assertEqual(lex["status"], "optimal")
        self.assertEqual(lex["trace"]["backend"], "scipy")
        self.assertEqual(lex["trace"]["policy"], "lex")
        self.assertAlmostEqual(float(lex["objectives"]["cost"].term), 42.0, places=6)
        self.assertAlmostEqual(float(lex["objectives"]["emissions"].term), 43.0, places=6)
        qs = [float(v.term) for v in lex["point"]["q"]]
        self.assertAlmostEqual(qs[0], 3.0, places=6)
        self.assertAlmostEqual(qs[1], 0.0, places=6)
        self.assertAlmostEqual(qs[2], 8.0, places=6)
        self.assertEqual(len(lex["trace"]["priorities"]), 2)
        self.assertEqual(lex["trace"]["priorities"][0]["objective"], "cost")
        self.assertEqual(lex["trace"]["priorities"][1]["objective"], "emissions")
        self.assertEqual(lex["trace"]["priorities"][0]["degradationAllowance"].term, 0)
        self.assertFalse(lex["trace"]["conditional"])

        # Weighted policy via HiGHS matches exact solver on original named objectives.
        exact_w = s.submit("solve(Supply(11), policy: weighted(cost: 1, emissions: 1/10))")
        highs_w = s.submit(
            'solve(Supply(11), policy: weighted(cost: 1, emissions: 1/10), method: "highs")'
        )
        self.assertEqual(highs_w["status"], "optimal")
        self.assertEqual(highs_w["trace"]["policy"], "weighted")
        self.assertAlmostEqual(
            float(highs_w["objectives"]["cost"].term)
            + 0.1 * float(highs_w["objectives"]["emissions"].term),
            float(exact_w["objectives"]["cost"].term)
            + 0.1 * float(exact_w["objectives"]["emissions"].term),
            places=6,
        )
        self.assertIsNotNone(highs_w["bound"])
        self.assertAlmostEqual(float(highs_w["gap"].term), 0.0, places=6)

        # Pareto policy via HiGHS on both a 3-vertex LP and an unsupported discrete MILP.
        lp = """
        model Corner() {
            decision x
            decision y
            constraint nonneg: x >= 0 and y >= 0
            constraint c1: x + 2*y >= 4
            constraint c2: 2*x + y >= 4
            minimize a: x
            minimize b: y
        }
        """
        par_lp = Session().submit(
            lp + 'solve(Corner(), policy: pareto(limit: 10), method: "highs")'
        )
        self.assertEqual(par_lp["termination"], "completed")
        self.assertEqual(par_lp["coverage"], "partial")
        self.assertEqual(par_lp["nondominance"], "among_returned")
        self.assertEqual(par_lp["trace"]["backend"], "scipy")
        self.assertEqual(len(par_lp["points"]), 3)
        self.assertTrue(
            any(
                math.isclose(float(p["objectives"]["a"].term), 4 / 3, rel_tol=1e-6)
                and math.isclose(float(p["objectives"]["b"].term), 4 / 3, rel_tol=1e-6)
                for p in par_lp["points"]
            )
        )

        milp = """
        model Pick() {
            decision x: Binary
            decision y: Binary
            decision z: Binary
            constraint one: x + y + z = 1
            minimize cost: 6*y + 10*z
            minimize risk: 10*x + 6*y
        }
        """
        par_milp = Session().submit(
            milp + 'solve(Pick(), policy: pareto(limit: 10), backend: "scipy")'
        )
        m_pts = {
            (round(float(p["objectives"]["cost"].term)), round(float(p["objectives"]["risk"].term)))
            for p in par_milp["points"]
        }
        self.assertEqual(m_pts, {(0, 10), (6, 6), (10, 0)})

        # Exact mode still forbids HiGHS even with policies.
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            s.submit('exact(solve(Supply(11), policy: lex("cost", "emissions"), method: "highs"))')
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            s.submit('exact(solve(Supply(11), policy: pareto(limit: 4), method: "highs"))')

        # Mixed-direction lex preserves original signs and bound directions.
        mixed = """
        model Mix() {
            decision x
            decision y
            constraint c: x >= 0 and y >= 0 and x + y <= 4 and x <= 3
            maximize gain: x + y
            minimize risk: x
        }
        """
        mix_r = Session().submit(
            mixed + 'solve(Mix(), policy: lex("gain", "risk"), method: "highs")'
        )
        self.assertEqual(mix_r["status"], "optimal")
        self.assertAlmostEqual(float(mix_r["objectives"]["gain"].term), 4.0, places=6)
        self.assertAlmostEqual(float(mix_r["objectives"]["risk"].term), 0.0, places=6)
        self.assertEqual(mix_r["trace"]["priorities"][0]["boundDirection"], "upper")
        self.assertEqual(mix_r["trace"]["priorities"][1]["boundDirection"], "lower")

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_lex_never_relaxes_an_integer_optimum_at_large_scale(self):
        # Forma specification §10, lexicographic preservation. The first
        # objective fixes the unique optimum at the lower endpoint.
        r = Session().submit(
            "model M(){decision x:Int; constraint c:1000000000000<=x<=1000000000020;"
            'minimize a:x; maximize b:x}; solve(M(),method:"highs",policy:lex("a","b"))'
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["point"]["x"].term, 10**12)
        self.assertEqual(r["objectives"]["b"].term, 10**12)

    def test_pareto_limit_retains_the_incumbent_and_partial_coverage(self):
        # §§10–11. Two exact priorities use two searches. Additional
        # directions must respect the original budget.
        model = "model M(){decision x; constraint c:0<=x<=2; maximize a:x; minimize b:x};"
        for steps in (1, 2):
            with self.subTest(steps=steps):
                r = Session().submit(model + f"solve(M(),policy:pareto(),steps:{steps})")
                self.assertEqual(r["termination"], "limit")
                self.assertEqual(r["coverage"], "partial")
                self.assertEqual(r["trace"]["steps"], steps)
                self.assertEqual(len(r["points"]), 1)
                self.assertEqual(r["points"][0]["point"]["x"].term, 2)

    def test_mixed_directions_preserve_bounds_and_original_values(self):
        # §§10–11. The weighted objective is -2*(x+1)+x, minimized at 2.
        s = Session()
        s.submit("model M(){decision x; constraint c:0<=x<=2; maximize a:x+1; minimize b:x}")
        r = s.submit("solve(M(),policy:weighted(a:2,b:1))")
        self.assertEqual(r["bound"].term, -4)
        self.assertEqual(r["objectives"]["a"].term, 3)
        self.assertEqual(r["gap"].term, 0)
        p, q = s.submit('solve(M(),policy:lex("a","b"))')["trace"]["priorities"]
        self.assertEqual((p["boundDirection"], p["bound"].term), ("upper", 3))
        self.assertEqual((q["boundDirection"], q["bound"].term), ("lower", 2))

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_slsqp_limits_and_first_order_validation(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        s = Session()
        s.submit("model M(){decision x; constraint c:x>=-1; minimize f:x}")
        # A backend can flag success at a feasible, nonstationary point.
        result = SimpleNamespace(x=[0.0], success=True, status=0, nit=1)
        with patch("scipy.optimize.minimize", return_value=result) as minimize:
            limited = s.submit('solve(M(),method:"slsqp",seconds:1e-20)')
            self.assertEqual(limited["termination"], "limit")
            minimize.assert_not_called()
            report = s.submit('solve(M(),method:"slsqp",guarantee:"verified")')
        self.assertEqual(report["status"], "feasible")
        self.assertEqual(report["evidence"], "candidate")
        self.assertIn("unmet guarantee verified", report["diagnostics"])
        self.assertEqual(report["trace"]["stationarityResidual"], 1)

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_slsqp_smooth_constrained_nonlinear(self):
        # 1. Nonlinear inequality constraint (unit disk): max x + y s.t. x^2 + y^2 <= 1 => (sqrt(2)/2, sqrt(2)/2).
        disk = Session().submit(
            """
            model Disk() {
                decision x: Real
                decision y: Real
                constraint unit: x^2 + y^2 <= 1
                maximize sumxy: x + y
            }
            solve(Disk(), method: "slsqp", start: point(x: 1/2, y: 1/2))
            """
        )
        self.assertEqual(disk["termination"], "completed")
        self.assertEqual(disk["status"], "stationary")
        self.assertEqual(disk["evidence"], "candidate")
        self.assertIsNone(disk["bound"])
        self.assertIsNone(disk["gap"])
        self.assertEqual(disk["trace"]["method"], "slsqp")
        for name in ("stationarityResidual", "complementarityResidual"):
            self.assertLessEqual(disk["trace"][name], disk["trace"]["stationarityTolerance"])
        self.assertAlmostEqual(float(disk["point"]["x"].term), 2**-0.5, places=6)
        self.assertAlmostEqual(float(disk["point"]["y"].term), 2**-0.5, places=6)
        self.assertAlmostEqual(float(disk["objectives"]["sumxy"].term), 2**0.5, places=6)

        # 2. Nonlinear equality constraint (circle): min (x - 2)^2 + (y - 2)^2 s.t. x^2 + y^2 = 1.
        circle = Session().submit(
            """
            model Circle() {
                decision p[i in 1..2]: Real
                constraint ring: p[1]^2 + p[2]^2 = 1
                minimize dist2: (p[1] - 2)^2 + (p[2] - 2)^2
            }
            solve(Circle(), method: "slsqp", start: point(p: [1, 0]), guarantee: "global")
            """
        )
        self.assertEqual(circle["status"], "stationary")
        self.assertIn("unmet guarantee global", circle["diagnostics"])
        self.assertAlmostEqual(float(circle["point"]["p"][0].term), 2**-0.5, places=5)
        self.assertAlmostEqual(float(circle["point"]["p"][1].term), 2**-0.5, places=5)

        # 3. Exact mode, incompatible backend, discrete decisions, and strict/nonsmooth constraints rejected.
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            Session().submit(
                'model M(){decision x; constraint c:x^2<=1; minimize f:x}; exact(solve(M(),method:"slsqp"))'
            )
        for src in (
            'model M(){decision x; constraint c:x^2<=1; minimize f:x}; solve(M(),method:"slsqp",backend:"forma")',
            'model M(){decision x:Int; constraint c:x^2<=4; minimize f:x}; solve(M(),method:"slsqp")',
            'model M(){decision x; constraint c:x>0; minimize f:x^2}; solve(M(),method:"slsqp")',
            'model M(){decision x; constraint c:abs(x)<=1; minimize f:x}; solve(M(),method:"slsqp")',
        ):
            with self.subTest(src=src):
                self.assertEqual(Session().submit(src)["termination"], "unsupported")

    def test_training_and_bfgs_second_order_curvature_and_saddle_detection(self):
        # 1. Strict local minimizer: eigenvalues 2 and 6.
        convex = Session().submit(
            """
            model Q() {
                decision x: Real
                decision y: Real
                minimize f: (x - 2)^2 + 3*(y + 1)^2
            }
            solve(Q(), method: "bfgs", start: point(x: 0, y: 0))
            """
        )
        self.assertEqual(convex["status"], "stationary")
        self.assertEqual(convex["trace"]["secondOrder"], "positive_definite")
        self.assertFalse(convex["trace"]["saddleDetected"])
        self.assertAlmostEqual(convex["trace"]["hessianMinEigenvalue"], 2.0, places=6)
        self.assertAlmostEqual(convex["trace"]["hessianMaxEigenvalue"], 6.0, places=6)

        # 2. Indefinite saddle at (0, 0) detected by both BFGS and Adam.
        for method in ("bfgs", "adam"):
            with self.subTest(method=method):
                saddle = Session().submit(
                    f"""
                    model S() {{
                        decision x: Real
                        decision y: Real
                        minimize f: x^2 - y^2
                    }}
                    solve(S(), method: "{method}", start: point(x: 0, y: 0))
                    """
                )
                self.assertEqual(saddle["status"], "stationary")
                self.assertEqual(saddle["trace"]["secondOrder"], "indefinite")
                self.assertTrue(saddle["trace"]["saddleDetected"])
                self.assertAlmostEqual(saddle["trace"]["hessianMinEigenvalue"], -2.0, places=6)
                self.assertAlmostEqual(saddle["trace"]["hessianMaxEigenvalue"], 2.0, places=6)

        # 3. Local maximum (negative definite) and degenerate flat quartic (positive semidefinite).
        neg = Session().submit(
            """
            model Neg() {
                decision x: Real
                decision y: Real
                minimize f: -x^2 - 4*y^2
            }
            solve(Neg(), method: "gradient_descent", start: point(x: 0, y: 0))
            """
        )
        self.assertEqual(neg["trace"]["secondOrder"], "negative_definite")
        self.assertFalse(neg["trace"]["saddleDetected"])

        flat = Session().submit(
            """
            model Flat() {
                decision x: Real
                minimize f: x^4
            }
            solve(Flat(), method: "bfgs", start: point(x: 0))
            """
        )
        self.assertEqual(flat["trace"]["secondOrder"], "positive_semidefinite")
        self.assertFalse(flat["trace"]["saddleDetected"])

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_slsqp_second_order_reduced_hessian_and_multipliers(self):
        # 1. Unit disk maximum: active inequality + positive definite 1D reduced Hessian.
        disk = Session().submit(
            """
            model Disk() {
                decision x: Real
                decision y: Real
                constraint unit: x^2 + y^2 <= 1
                maximize sumxy: x + y
            }
            solve(Disk(), method: "slsqp", start: point(x: 1/2, y: 1/2))
            """
        )
        self.assertEqual(disk["status"], "stationary")
        self.assertEqual(disk["trace"]["activeConstraintCount"], 1)
        self.assertEqual(disk["trace"]["tangentSpaceDimension"], 1)
        self.assertEqual(disk["trace"]["secondOrder"], "positive_definite")
        self.assertFalse(disk["trace"]["saddleDetected"])
        self.assertGreater(disk["trace"]["reducedHessianMinEigenvalue"], 1.0)
        self.assertAlmostEqual(disk["trace"]["lagrangeMultipliers"][0], 2**-0.5, places=5)

        # 2. Constrained indefinite saddle on the plane z = 0.
        saddle = Session().submit(
            """
            model ConstrainedSaddle() {
                decision x: Real
                decision y: Real
                decision z: Real
                constraint plane: z = 0
                minimize f: x^2 - y^2 + z^2
            }
            solve(ConstrainedSaddle(), method: "slsqp", start: point(x: 0, y: 0, z: 0))
            """
        )
        self.assertEqual(saddle["status"], "stationary")
        self.assertEqual(saddle["trace"]["tangentSpaceDimension"], 2)
        self.assertEqual(saddle["trace"]["secondOrder"], "indefinite")
        self.assertTrue(saddle["trace"]["saddleDetected"])
        self.assertAlmostEqual(saddle["trace"]["reducedHessianMinEigenvalue"], -2.0, places=6)
        self.assertAlmostEqual(saddle["trace"]["reducedHessianMaxEigenvalue"], 2.0, places=6)

        # 3. Vertex-determined optimum (0D tangent space).
        vertex = Session().submit(
            """
            model Corner() {
                decision x: Real
                decision y: Real
                constraint nonneg: x >= 0 and y >= 0
                minimize f: x + y
            }
            solve(Corner(), method: "slsqp", start: point(x: 1, y: 1))
            """
        )
        self.assertEqual(vertex["status"], "stationary")
        self.assertEqual(vertex["trace"]["tangentSpaceDimension"], 0)
        self.assertEqual(vertex["trace"]["secondOrder"], "vertex_determined")
        self.assertFalse(vertex["trace"]["saddleDetected"])

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_highs_lp_duals_and_verified_farkas_infeasibility(self):
        r = Session().submit(WORKSHOP + 'solve(Workshop(10, 9), method: "highs")')
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(len(r["trace"]["dualMarginals"]), 4)
        self.assertLess(r["trace"]["dualStationarityResidual"], 1e-9)
        self.assertLess(r["trace"]["dualComplementarityResidual"], 1e-9)
        self.assertLess(r["trace"]["dualityGap"], 1e-9)

        inf = Session().submit(
            """
            model Bad() {
                decision x: Real
                constraint lo: x >= 2
                constraint hi: x <= 1
                minimize f: x
            }
            solve(Bad(), method: "highs", guarantee: "verified")
            """
        )
        self.assertEqual(inf["status"], "infeasible")
        self.assertEqual(inf["evidence"], "checked_certificate")
        self.assertEqual(inf["trace"]["certificate"]["kind"], "farkas_infeasibility")
        self.assertTrue(inf["trace"]["certificate"]["verified"])
