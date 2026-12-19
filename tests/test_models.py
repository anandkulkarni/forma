import itertools
import unittest
from fractions import Fraction
from pathlib import Path

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show

SUPPLY = (Path(__file__).parents[1] / "examples/supply.forma").read_text().split("plan :=")[0]
WORKSHOP = """
model Workshop(hours,material) {
    decision a
    decision b
    constraint positive: a>=0 and b>=0
    constraint labor: 2*a+b<=hours
    constraint stock: a+2*b<=material
    maximize profit: 3*a+2*b
}
"""
RESERVE = """
model Reserve() {
    scenarios := 1..2
    demand := [1,3]
    decision reserve
    decision extra[s in scenarios]
    constraint initial: reserve >= 0
    constraint recourse[s in scenarios]: extra[s]>=0
    constraint cover[s in scenarios]: reserve+extra[s]>=demand[s]
"""
FIT = """
model Fit(xs: Vec[4, Real], ys: Vec[4, Real]) {
    decision w: Real
    decision b: Real
    minimize loss: mean(i in 1..4,(w*xs[i]+b-ys[i])^2)
}
data := Fit([0,1,2,3],[1,3,5,7])
"""


class ModelTests(unittest.TestCase):
    def test_all_activations(self):
        # Independent oracle: buy from open lines in ascending variable cost.
        costs = {}
        for bits in itertools.product((0, 1), repeat=3):
            remaining = Fraction(19, 2)
            cost = sum(u * f for u, f in zip(bits, [8, 11, 17]))
            for flag, cap, unit in zip(reversed(bits), [8, 6, 4], [1, 2, 3]):
                quantity = min(remaining, flag * cap)
                remaining -= quantity
                cost += unit * quantity
            if not remaining:
                costs[bits] = cost
        self.assertEqual(len(costs), 4)
        p = Session().submit(SUPPLY + "solve(Supply(19/2))")
        self.assertEqual(p["status"], "optimal")
        self.assertEqual(tuple(v.term for v in p["point"]["use"]), min(costs, key=costs.get))
        self.assertEqual(p["objectives"]["cost"].term, min(costs.values()))
        self.assertEqual(show(p["point"]["q"]), "[3/2, 0, 8]")

    def test_input_infeasibility_and_methods(self):
        s = Session()
        s.submit(SUPPLY)
        with self.assertRaisesRegex(FormaError, "E_INPUT"):
            s.submit("Supply(-1)")
        self.assertEqual(s.submit("solve(Supply(19)).status"), "infeasible")
        self.assertEqual(s.submit('solve(Supply(1),method:"adam").termination'), "unsupported")
        self.assertEqual(s.submit("solve(Supply(1),steps:1).termination"), "limit")
        with self.assertRaisesRegex(FormaError, "E_FIELD"):
            s.submit("solve(Supply(19)).point")

    def test_policies(self):
        s = Session()
        s.submit(SUPPLY.replace("}", "minimize emissions: sum(i in lines,[1,3,5][i]*q[i])\n}"))
        with self.assertRaisesRegex(FormaError, "E_POLICY"):
            s.submit("solve(Supply(11))")
        p = s.submit('solve(Supply(11),policy:lex("cost","emissions"))')
        self.assertEqual(show(p["point"]["q"]), "[3, 0, 8]")
        self.assertEqual(show(p["objectives"]), "{cost: 42, emissions: 43}")
        self.assertEqual(s.submit("solve(Supply(11),policy:pareto(limit:2)).coverage"), "partial")

    def test_pareto_discovers_interior_and_unsupported_points(self):
        # Bi-objective LP with three extreme Pareto vertices: (0, 4), (4/3, 4/3), (4, 0).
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
        r = Session().submit(lp + "solve(Corner(), policy: pareto(limit: 10))")
        self.assertEqual(r["coverage"], "partial")
        self.assertEqual(r["nondominance"], "solver_report")
        pts = {(p["objectives"]["a"].term, p["objectives"]["b"].term) for p in r["points"]}
        self.assertEqual(len(pts), 3)
        self.assertIn((0, 4), pts)
        self.assertIn((4, 0), pts)
        self.assertTrue(any(a * 3 == 4 and b * 3 == 4 for a, b in pts))
        # Cap respects limit: 2.
        capped = Session().submit(lp + "solve(Corner(), policy: pareto(limit: 2))")
        self.assertEqual(len(capped["points"]), 2)

        # Discrete MILP with an unsupported interior Pareto point (6, 6) above the chord (0,10)-(10,0).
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
        m_res = Session().submit(milp + "solve(Pick(), policy: pareto(limit: 10))")
        m_pts = {
            (p["objectives"]["cost"].term, p["objectives"]["risk"].term) for p in m_res["points"]
        }
        self.assertEqual(m_pts, {(0, 10), (6, 6), (10, 0)})
        self.assertEqual(m_res["nondominance"], "solver_report")

        # Three-objective LP with an interior vertex (1, 1, 1) plus extremes.
        tri = """
        model Tri() {
            decision x
            decision y
            decision z
            constraint box: x >= 0 and y >= 0 and z >= 0
            constraint c1: x + y + z >= 3
            constraint c2: x + y >= 2
            constraint c3: y + z >= 2
            constraint c4: x + z >= 2
            minimize f1: x
            minimize f2: y
            minimize f3: z
        }
        """
        t_res = Session().submit(tri + "solve(Tri(), policy: pareto(limit: 10))")
        t_pts = {
            (p["objectives"]["f1"].term, p["objectives"]["f2"].term, p["objectives"]["f3"].term)
            for p in t_res["points"]
        }
        self.assertIn((1, 1, 1), t_pts)
        self.assertGreaterEqual(len(t_pts), 4)

    def test_continuous_and_integer(self):
        for suffix, profit in [("", "49/3"), (":Int", "16")]:
            model = WORKSHOP.replace("decision a", "decision a" + suffix).replace(
                "decision b", "decision b" + suffix
            )
            p = Session().submit(model + "solve(Workshop(10,9))")
            self.assertEqual(show(p["objectives"]["profit"]), profit)
            self.assertEqual(p["trace"]["boundDirection"], "upper")
            self.assertEqual(p["gap"].term, 0)

    def test_scenarios(self):
        expected = "minimize expected: 3*reserve+(5/2)*sum(i in scenarios,extra[i]) }"
        robust = """decision worst
        constraint bound[i in scenarios]: worst>=5*extra[i]
        minimize robust: 3*reserve+worst }"""
        for objective, amount, cost in [(expected, 1, 8), (robust, 3, 9)]:
            r = Session().submit(RESERVE + objective + "; solve(Reserve())")
            self.assertEqual(r["point"]["reserve"].term, amount)
            self.assertEqual(r["bound"].term, cost)

    def test_training(self):
        s = Session()
        s.submit(FIT)
        self.assertEqual(show(s.submit("solve(data).point")), "{w: 2, b: 1}")
        r = s.submit('solve(data,method:"adam",rate:0.05,batch:2,steps:2000,seed:17)')
        self.assertLess(float(r["objectives"]["loss"].term), 1e-10)
        self.assertIn(r["status"], ("stationary", "feasible"))
        self.assertIsNone(r["bound"])
        limited = s.submit('solve(data,method:"gradient_descent",steps:1)')
        self.assertEqual(
            (limited["termination"], limited["status"], limited["gap"]), ("limit", "feasible", None)
        )
        self.assertTrue(limited["hasPoint"])

    def test_indexed_and_sum_loss_training(self):
        # Indexed decision vector with separable finite sum loss and structured start point.
        src = """
        model SumFit(xs: Vec[4, Real], ys: Vec[4, Real]) {
            decision p[k in 1..2]: Real
            minimize loss: sum(i in 1..4, (p[1]*xs[i] + p[2] - ys[i])^2)
        }
        data := SumFit([0, 1, 2, 3], [1, 3, 5, 7])
        """
        s = Session()
        s.submit(src)
        r = s.submit(
            'solve(data, method: "adam", start: point(p: [0, 0]), '
            "rate: 0.05, batch: 2, steps: 2000, seed: 17)"
        )
        self.assertIn(r["status"], ("stationary", "feasible"))
        self.assertEqual(r["trace"]["lossKind"], "sum")
        self.assertTrue(len(r["trace"]["permutations"]) > 0)
        self.assertAlmostEqual(float(r["point"]["p"][0].term), 2.0, places=4)
        self.assertAlmostEqual(float(r["point"]["p"][1].term), 1.0, places=4)
        self.assertLess(float(r["objectives"]["loss"].term), 1e-8)
        # Wrong starting shape for indexed decision raises E_ARG.
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('solve(data, method: "adam", start: point(p: [0, 0, 0]), steps: 5)')
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('solve(data, method: "adam", start: point(p: 0), steps: 5)')

    def test_smooth_nonlinear_bfgs_and_auto(self):
        # Section 10 nonquadratic exponential fit: w*exp(b*xs[i]) - ys[i].
        exp_fit = """
        model ExpFit(xs: Vec[4, Real], ys: Vec[4, Real]) {
            decision w: Real
            decision b: Real
            minimize loss: mean(i in 1..4, (w*exp(b*xs[i]) - ys[i])^2)
        }
        data := ExpFit([0, 1, 2, 3], [2, 2*e, 2*e^2, 2*e^3])
        """
        s = Session()
        s.submit(exp_fit)
        # Automatic smooth nonlinear dispatch finds stationary point without claiming optimality.
        auto_r = s.submit("solve(data)")
        self.assertEqual(auto_r["termination"], "completed")
        self.assertEqual(auto_r["status"], "stationary")
        self.assertEqual(auto_r["evidence"], "candidate")
        self.assertIsNone(auto_r["bound"])
        self.assertIsNone(auto_r["gap"])
        self.assertEqual(auto_r["trace"]["method"], "bfgs")
        self.assertAlmostEqual(float(auto_r["point"]["w"].term), 2.0, places=6)
        self.assertAlmostEqual(float(auto_r["point"]["b"].term), 1.0, places=6)
        self.assertLess(float(auto_r["objectives"]["loss"].term), 1e-12)

        # Explicit BFGS with starting point and guarantee check.
        explicit = s.submit(
            'solve(data, method: "bfgs", start: point(w: 1, b: 1/2), guarantee: "global")'
        )
        self.assertEqual(explicit["status"], "stationary")
        self.assertIn("unmet guarantee global", explicit["diagnostics"])

        # Exact mode forbids numerical fallback and conflicts with explicit BFGS.
        self.assertEqual(s.submit("exact(solve(data)).termination"), "unsupported")
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            s.submit('exact(solve(data, method: "bfgs"))')

        # Rosenbrock banana function via BFGS converges to (1, 1).
        rosen = Session().submit(
            "model R() { decision x: Real; decision y: Real; "
            "minimize f: (1 - x)^2 + 100*(y - x^2)^2 }; "
            'solve(R(), method: "bfgs", start: point(x: -1, y: 1))'
        )
        self.assertEqual(rosen["status"], "stationary")
        self.assertAlmostEqual(float(rosen["point"]["x"].term), 1.0, places=6)
        self.assertAlmostEqual(float(rosen["point"]["y"].term), 1.0, places=6)

        # Nonsmooth, constrained, and discrete models remain unsupported for BFGS.
        for model_src in (
            'model M() { decision x; minimize f: abs(x) }; solve(M(), method: "bfgs")',
            'model M() { decision x; constraint c: x >= 0; minimize f: x^2 }; solve(M(), method: "bfgs")',
            'model M() { decision x: Binary; minimize f: x^2 }; solve(M(), method: "bfgs")',
        ):
            with self.subTest(model_src=model_src):
                self.assertEqual(Session().submit(model_src)["termination"], "unsupported")

    def test_batch_scaling_and_short_final_batch(self):
        # Sections 10 and 11. Each term has ascent gradient 2*(1-x).
        # A mean step covers 20% of the remaining distance and a sum step covers 60%.
        for reduction, target, scale in (("mean", 0.36, 1), ("sum", 0.84, 3)):
            with self.subTest(reduction=reduction):
                r = Session().submit(
                    "model T() { decision x; maximize gain: "
                    + reduction
                    + "(i in 1..3, 5-(x-1)^2) }; "
                    'solve(T(), method:"gradient_descent", rate:1/10, steps:2, batch:2)'
                )
                self.assertEqual((r["termination"], r["status"]), ("limit", "feasible"))
                self.assertAlmostEqual(float(r["point"]["x"].term), target)
                self.assertAlmostEqual(
                    float(r["objectives"]["gain"].term), scale * (5 - (1 - target) ** 2)
                )
                self.assertAlmostEqual(r["trace"]["gradientNorm"], scale * 2 * (1 - target))
                self.assertEqual(len(r["trace"]["permutations"]), 1)
                self.assertEqual(sorted(r["trace"]["permutations"][0]), [1, 2, 3])

    def test_training_keeps_last_valid_point_on_overflow(self):
        r = Session().submit(
            "model T() { decision x; minimize f: exp(x^2) }; "
            'solve(T(), method:"gradient_descent", start:point(x:20), rate:1, steps:5)'
        )
        self.assertEqual((r["termination"], r["status"]), ("failed", "feasible"))
        self.assertIn("nonfinite", r["diagnostics"])
        self.assertEqual(float(r["point"]["x"].term), 20)
        self.assertEqual(r["evidence"], "candidate")
        self.assertIsNone(r["bound"])

    def test_numerical_method_controls(self):
        s = Session()
        s.submit("model T() { decision x; minimize f: (x-1)^4 }")
        for method in ("bfgs", "gradient_descent", "adam"):
            with self.subTest(method=method):
                r = s.submit(f'solve(T(), method:"{method}", backend:"scipy")')
                self.assertEqual(r["termination"], "unsupported")
                with self.assertRaisesRegex(FormaError, "E_ARG"):
                    s.submit(f'solve(T(), method:"{method}", atol:10^500)')
        self.assertEqual(s.submit('solve(T(),method:"bfgs",batch:1).termination'), "unsupported")
        # The first accepted BFGS step goes from 0 to 1 after two halvings.
        r = s.submit("solve(T(), steps:1)")
        self.assertEqual(r["trace"]["steps"], 1)
        self.assertEqual(r["status"], "stationary")
        self.assertAlmostEqual(float(r["point"]["x"].term), 1.0)

    def test_indexed_matrix_start(self):
        s = Session()
        s.submit("model M() { decision a[i in 1..2, j in 1..2]; minimize f:(a[2,1]-2)^2 }")
        r = s.submit('solve(M(), method:"bfgs", start:point(a:[[1,2],[3,4]]))')
        self.assertEqual(r["status"], "stationary")
        self.assertEqual([float(v.term) for v in r["point"]["a"].entries.values()], [1, 2, 2, 4])
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('solve(M(), method:"bfgs", start:point(a:[1,2,3,4]))')

    def test_no_strengthening(self):
        self.assertEqual(
            Session().submit("model M() {decision x; minimize f:x}; solve(M()).status"), "unbounded"
        )
        r = Session().submit("model M() {decision x; constraint c:x>0; minimize f:x}; solve(M())")
        self.assertEqual(r["termination"], "completed")
        self.assertEqual(r["status"], "unknown")
        self.assertFalse(r["hasPoint"])
        self.assertEqual(r["bound"].term, 0)
        self.assertEqual(r["diagnostics"], "unattained")

    def test_verified_certificates_lp_farkas_quadratic_and_box(self):
        # 1. Section 10 Workshop LP optimality dual certificate (multipliers 4/3 and 1/3 -> 49/3).
        w = Session().submit(WORKSHOP + 'solve(Workshop(10, 9), guarantee: "verified")')
        self.assertEqual(w["status"], "optimal")
        self.assertEqual(w["evidence"], "checked_certificate")
        self.assertEqual(w["diagnostics"], ())
        cert = w["trace"]["certificate"]
        self.assertEqual(cert["kind"], "lp_duality")
        self.assertTrue(cert["verified"])
        nonzero = sorted(show(m) for m in cert["multipliers"] if m.term > 0)
        self.assertEqual(nonzero, ["1/3", "4/3"])

        # 2. Farkas infeasibility certificate for contradictory linear constraints.
        inf = Session().submit(
            "model Bad() { decision x; decision y; constraint c1: x + y <= 1; "
            'constraint c2: x + y >= 3; minimize f: x }; solve(Bad(), guarantee: "verified")'
        )
        self.assertEqual(inf["status"], "infeasible")
        self.assertEqual(inf["evidence"], "checked_certificate")
        self.assertEqual(inf["diagnostics"], ())
        self.assertEqual(inf["trace"]["certificate"]["kind"], "farkas_infeasibility")
        self.assertLess(inf["trace"]["certificate"]["rhsCombination"].term, 0)

        # 3. Unconstrained PD quadratic LDL^T certificate (Section 10 line Fit).
        fit = Session().submit(FIT + 'solve(data, guarantee: "verified")')
        self.assertEqual(fit["status"], "optimal")
        self.assertEqual(fit["evidence"], "checked_certificate")
        self.assertEqual(fit["diagnostics"], ())
        self.assertEqual(fit["trace"]["certificate"]["kind"], "pd_quadratic_ldl")
        self.assertTrue(all(p.term > 0 for p in fit["trace"]["certificate"]["pivots"]))

        # 4. Section 01 Box univariate polynomial factor certificate on [0, 6].
        box = Session().submit(
            """
            volume(x) := x*(12 - 2*x)^2
            model Box() {
                decision cut: Real
                constraint fits: 0 <= cut <= 6
                maximize capacity: volume(cut)
            }
            solve(Box(), guarantee: "verified")
            """
        )
        self.assertEqual(box["status"], "optimal")
        self.assertEqual(box["evidence"], "checked_certificate")
        self.assertEqual(box["diagnostics"], ())
        self.assertEqual(box["trace"]["certificate"]["kind"], "polynomial_factor_witness")
        self.assertEqual(box["point"]["cut"].term, 2)
        self.assertEqual(box["objectives"]["capacity"].term, 128)

        # 5. Integer programs still honestly report unmet guarantee verified.
        mip = Session().submit(
            "model I() { decision x: Int; constraint c: 2*x >= 3; minimize f: x }; "
            'solve(I(), guarantee: "verified")'
        )
        self.assertEqual(mip["status"], "optimal")
        self.assertEqual(mip["evidence"], "solver_report")
        self.assertIn("unmet guarantee verified", mip["diagnostics"])

    def test_certificate_verifiers_reject_invalid_evidence(self):
        from forma.certificate import verify_lp_infeasible, verify_lp_optimal

        # Minimize x subject to -x <= -1. Only y=1 can certify the bound 1.
        self.assertIsNotNone(verify_lp_optimal([(-1, -1)], [1], 0, [1], [1]))
        for rows, point, dual in (
            ([(-1, -1)], [0], [1]),  # infeasible
            ([(-1, -1)], [2], [1]),  # feasible but strictly worse
            ([(-1, -1)], [1], [-1]),  # invalid multiplier
            ([(-1, -1)], [1.0], [1]),
            ([(-1.0, -1)], [1], [1]),
            ([(-1, 2, -1)], [1], [1]),
            ([(1,)], [1], [1]),
        ):
            with self.subTest(rows=rows, point=point, dual=dual):
                self.assertIsNone(verify_lp_optimal(rows, [1], 0, point, dual))
        # x <= 0 and -x <= -1 sum to 0 <= -1.
        rows = [(1, 0), (-1, -1)]
        self.assertIsNotNone(verify_lp_infeasible(rows, [1, 1]))
        self.assertIsNone(verify_lp_infeasible(rows, [1, 2]))
        self.assertIsNone(verify_lp_infeasible(rows, [1.0, 1]))
        self.assertIsNone(verify_lp_infeasible([(1, 0), (-1, 0, -1)], [1, 1]))

    def test_polynomial_certificates_require_a_global_bound(self):
        import sympy as sp

        from forma.certificate import certify_pd_quadratic, certify_univariate_interval

        x, y = sp.symbols("x y", real=True)
        self.assertIsNone(certify_pd_quadratic(x**2 - y**2, [x, y], [0, 0]))
        self.assertIsNone(certify_pd_quadratic(x**2 + y**2, [x, y], [0, 1]))
        self.assertIsNone(certify_pd_quadratic(x**2 + y**2, [x, y], [0]))
        # A gap positive at both endpoints can be negative in the interior.
        self.assertIsNone(certify_univariate_interval(x**2 * (x**2 - 2), x, -2, 2, 0))
        self.assertIsNone(certify_univariate_interval(x**2, x, 1, 2, 0))
        r = Session().submit(
            "model M() {decision x; constraint c:0<=x<=2;minimize f:sqrt(2)*x^2}; "
            'solve(M(),guarantee:"verified")'
        )
        self.assertEqual(r["evidence"], "solver_report")
        self.assertIn("unmet guarantee verified", r["diagnostics"])

    def test_rounded_certificate_and_multiobjective_scope(self):
        # A16. At two digits the rounded candidate fails the equality 3*x=1.
        s = Session()
        s.submit("model M() {decision x; constraint c:3*x=1; minimize f:x}")
        s.submit('r:=solve(M(),guarantee:"verified")')
        self.assertEqual(s.submit("r.evidence"), "checked_certificate")
        rounded = s.submit("numeric(r, digits:2)")
        self.assertFalse(rounded["hasPoint"])
        self.assertEqual(rounded["evidence"], "candidate")
        self.assertIn("unmet guarantee verified", rounded["diagnostics"])
        self.assertEqual(show(rounded["trace"]["exactPoint"]["x"]), "1/3")

        s.submit("model T(){decision x; constraint c:0<=x<=1; minimize f:-x; maximize g:2*x}")
        weighted = s.submit('solve(T(),policy:weighted(f:1,g:2),guarantee:"verified")')
        self.assertEqual(weighted["evidence"], "checked_certificate")
        self.assertEqual(weighted["bound"].term, -5)
        self.assertEqual(weighted["trace"]["certificate"]["minimizedBound"].term, -5)
        frontier = s.submit('solve(T(),policy:pareto(limit:3),guarantee:"verified")')
        self.assertIn("unmet guarantee verified", frontier["diagnostics"])

    def test_qp_certificate_negative_checks(self):
        import sympy as sp

        from forma.certificate import verify_convex_qp_kkt

        # §11. For min x² on x >= 1, stationarity at 1 requires lambda=2.
        x = sp.Symbol("x")
        valid = verify_convex_qp_kkt(x**2, [x], [(-1, -1)], [1], [2])
        self.assertEqual(valid["minimizedBound"].term, 1)
        for row, point, multiplier in (
            ((-1, -1), 1, 1),  # incorrect gradient balance
            ((-1, -1), 0, 0),  # infeasible
            ((-1, -1), 2, 4),  # nonzero multiplier on a slack constraint
            ((1, 1), 1, -2),  # invalid sign
            ((-1, -1), 1.0, 2),
            ((-1, 0, -1), 1, 2),
            ((), 1, 2),
        ):
            with self.subTest(row=row, point=point, multiplier=multiplier):
                self.assertIsNone(verify_convex_qp_kkt(x**2, [x], [row], [point], [multiplier]))

    def test_half_line_qp_and_iteration_limits(self):
        s = Session()
        s.submit("model M(){decision x; constraint lower:x>=1; maximize gain:5-x^2}")
        r = s.submit('solve(M(),guarantee:"verified")')
        self.assertEqual(r["evidence"], "checked_certificate")
        self.assertEqual(r["point"]["x"].term, 1)
        self.assertEqual(r["bound"].term, 4)
        self.assertEqual(r["trace"]["boundDirection"], "upper")
        self.assertEqual(r["trace"]["certificate"]["minimizedBound"].term, -4)
        limited = s.submit('solve(M(),method:"qp",steps:1,guarantee:"verified")')
        self.assertEqual(limited["termination"], "limit")
        self.assertFalse(limited["hasPoint"])
        self.assertIn("unmet guarantee verified", limited["diagnostics"])

    def test_exact_constrained_convex_qp_and_kkt_certificate(self):
        # 1. Projection onto a half-space: min (x-3)^2 + (y-4)^2 s.t. x+y<=4, x>=0, y>=0 => (3/2, 5/2), obj 9/2.
        proj = Session().submit(
            """
            model Proj() {
                decision x
                decision y
                constraint c1: x + y <= 4
                constraint c2: x >= 0 and y >= 0
                minimize dist2: (x - 3)^2 + (y - 4)^2
            }
            solve(Proj(), guarantee: "verified")
            """
        )
        self.assertEqual(proj["status"], "optimal")
        self.assertEqual(proj["evidence"], "checked_certificate")
        self.assertEqual(proj["diagnostics"], ())
        self.assertEqual(show(proj["point"]), "{x: 3/2, y: 5/2}")
        self.assertEqual(show(proj["objectives"]["dist2"]), "9/2")
        self.assertEqual(proj["trace"]["certificate"]["kind"], "convex_qp_kkt")
        self.assertTrue(proj["trace"]["certificate"]["verified"])

        # 2. Equality-constrained minimum-norm QP: min x^2 + 2*y^2 + 3*z^2 s.t. x+y+z=11 => (6, 3, 2), obj 66.
        eq_qp = Session().submit(
            """
            model Norm() {
                decision x
                decision y
                decision z
                constraint budget: x + y + z = 11
                minimize energy: x^2 + 2*y^2 + 3*z^2
            }
            solve(Norm(), guarantee: "verified")
            """
        )
        self.assertEqual(eq_qp["status"], "optimal")
        self.assertEqual(eq_qp["evidence"], "checked_certificate")
        self.assertEqual(show(eq_qp["point"]), "{x: 6, y: 3, z: 2}")
        self.assertEqual(show(eq_qp["objectives"]["energy"]), "66")

        # 3. Simplex projection with degenerate/boundary active face => (1, 0, 0).
        simp = Session().submit(
            """
            model Simplex() {
                decision x
                decision y
                decision z
                constraint nonneg: x >= 0 and y >= 0 and z >= 0
                constraint sum1: x + y + z = 1
                minimize f: (x - 2)^2 + (y + 1)^2 + z^2
            }
            solve(Simplex(), method: "qp", guarantee: "verified")
            """
        )
        self.assertEqual(simp["status"], "optimal")
        self.assertEqual(simp["evidence"], "checked_certificate")
        self.assertEqual(show(simp["point"]), "{x: 1, y: 0, z: 0}")
        self.assertEqual(show(simp["objectives"]["f"]), "2")

        # 4. Infeasible QP produces Farkas certificate under guarantee: "verified".
        inf = Session().submit(
            """
            model BadQP() {
                decision x
                decision y
                constraint c1: x + y <= 1
                constraint c2: x + y >= 3
                minimize f: x^2 + y^2
            }
            solve(BadQP(), guarantee: "verified")
            """
        )
        self.assertEqual(inf["status"], "infeasible")
        self.assertEqual(inf["evidence"], "checked_certificate")
        self.assertEqual(inf["trace"]["certificate"]["kind"], "farkas_infeasibility")

        # 5. Non-convex quadratic with linear constraints stays unsupported.
        nonconv = Session().submit(
            """
            model Saddle() {
                decision x
                decision y
                constraint box: 0 <= x <= 1 and 0 <= y <= 1
                minimize f: x^2 - y^2
            }
            solve(Saddle())
            """
        )
        self.assertEqual(nonconv["termination"], "unsupported")

    def test_strict_inequalities_guards_and_unattained_bounds(self):
        # 1. Spec §10: x/x on [-1, 1] excludes 0, attains 1 at a verified nonzero point.
        punct = Session().submit(
            """
            model Punctured() {
                decision x: Real
                constraint box: -1 <= x <= 1
                minimize f: x / x
            }
            solve(Punctured(), guarantee: "verified")
            """
        )
        self.assertEqual(punct["status"], "optimal")
        self.assertEqual(punct["evidence"], "checked_certificate")
        self.assertNotEqual(punct["point"]["x"].term, 0)
        self.assertEqual(punct["objectives"]["f"].term, 1)

        # 2. Spec §10–11: guard x != 0 excludes the only boundary minimizer => unattained bound 0.
        unatt_guard = Session().submit(
            """
            model PuncturedZero() {
                decision x: Real
                constraint box: 0 <= x <= 1
                minimize f: x + (x / x - 1)
            }
            solve(PuncturedZero())
            """
        )
        self.assertEqual(unatt_guard["status"], "unknown")
        self.assertEqual(unatt_guard["termination"], "completed")
        self.assertFalse(unatt_guard["hasPoint"])
        self.assertEqual(unatt_guard["bound"].term, 0)
        self.assertEqual(unatt_guard["trace"]["boundDirection"], "lower")
        self.assertEqual(unatt_guard["diagnostics"], "unattained")

        # 3. Strict upper bound on maximization reports upper bound and unattained reason.
        unatt_max = Session().submit(
            """
            model OpenMax() {
                decision x: Real
                constraint c: x < 5
                maximize gain: x
            }
            solve(OpenMax())
            """
        )
        self.assertEqual(unatt_max["status"], "unknown")
        self.assertEqual(unatt_max["termination"], "completed")
        self.assertFalse(unatt_max["hasPoint"])
        self.assertEqual(unatt_max["bound"].term, 5)
        self.assertEqual(unatt_max["trace"]["boundDirection"], "upper")
        self.assertEqual(unatt_max["diagnostics"], "unattained")

        # 4. Multivariable LP with strict constraint: attained face vs unattained face vs unbounded.
        lp_att = Session().submit(
            """
            model AttainedFace() {
                decision x: Real
                decision y: Real
                constraint c1: x > 0
                constraint c2: y >= 0
                constraint c3: x + y <= 4
                minimize f: y
            }
            solve(AttainedFace(), guarantee: "verified")
            """
        )
        self.assertEqual(lp_att["status"], "optimal")
        self.assertEqual(lp_att["evidence"], "checked_certificate")
        self.assertGreater(lp_att["point"]["x"].term, 0)
        self.assertEqual(lp_att["point"]["y"].term, 0)
        self.assertEqual(lp_att["objectives"]["f"].term, 0)

        lp_unatt = Session().submit(
            """
            model UnattainedLP() {
                decision x: Real
                decision y: Real
                constraint c1: x > 0
                constraint c2: y >= 0
                minimize f: x + y
            }
            solve(UnattainedLP(), guarantee: "global")
            """
        )
        self.assertEqual(lp_unatt["status"], "unknown")
        self.assertEqual(lp_unatt["termination"], "completed")
        self.assertFalse(lp_unatt["hasPoint"])
        self.assertEqual(lp_unatt["bound"].term, 0)
        self.assertIn("unattained", lp_unatt["diagnostics"])
        self.assertIn("unmet guarantee global", lp_unatt["diagnostics"])

        lp_unb = Session().submit(
            """
            model OpenUnbounded() {
                decision x: Real
                constraint c: x > 0
                maximize f: x
            }
            solve(OpenUnbounded())
            """
        )
        self.assertEqual(lp_unb["status"], "unbounded")
        self.assertFalse(lp_unb["hasPoint"])

        # 5. Strict/disequality infeasibility produces verified Motzkin certificates.
        motz = Session().submit(
            """
            model StrictInfeas() {
                decision x: Real
                constraint c1: x <= 0
                constraint c2: x > 0
                minimize f: x
            }
            solve(StrictInfeas(), guarantee: "verified")
            """
        )
        self.assertEqual(motz["status"], "infeasible")
        self.assertEqual(motz["evidence"], "checked_certificate")
        self.assertEqual(motz["trace"]["certificate"]["kind"], "motzkin_infeasibility")

        motz_neq = Session().submit(
            """
            model NeqInfeas() {
                decision x: Real
                constraint c1: x = 0
                minimize f: x / x
            }
            solve(NeqInfeas(), guarantee: "verified")
            """
        )
        self.assertEqual(motz_neq["status"], "infeasible")
        self.assertEqual(motz_neq["evidence"], "checked_certificate")
        self.assertEqual(
            motz_neq["trace"]["certificate"]["kind"], "motzkin_disequality_infeasibility"
        )

        # 6. Pure-integer strict inequalities and disequalities tighten exactly without margins.
        int_strict = Session().submit(
            """
            model IntStrict() {
                decision x: Int
                constraint c: x > 1
                minimize f: x
            }
            solve(IntStrict())
            """
        )
        self.assertEqual(int_strict["status"], "optimal")
        self.assertEqual(int_strict["point"]["x"].term, 2)

        int_neq = Session().submit(
            """
            model IntNeq() {
                decision x: Int
                constraint c: 0 <= x <= 3
                minimize f: x + (x / x - 1)
            }
            solve(IntNeq())
            """
        )
        self.assertEqual(int_neq["status"], "optimal")
        self.assertEqual(int_neq["point"]["x"].term, 1)

        # 7. Convex QP and 1D polynomial over open/punctured domains.
        open_qp = Session().submit(
            """
            model OpenQP() {
                decision x: Real
                decision y: Real
                constraint c: x + y > 2
                minimize f: x^2 + y^2
            }
            solve(OpenQP())
            """
        )
        self.assertEqual(open_qp["status"], "unknown")
        self.assertEqual(open_qp["termination"], "completed")
        self.assertEqual(open_qp["bound"].term, 2)
        self.assertEqual(open_qp["diagnostics"], "unattained")

        open_qp_att = Session().submit(
            """
            model OpenQPAtt() {
                decision x: Real
                decision y: Real
                constraint c: x + y > 2
                minimize f: (x - 2)^2 + (y - 2)^2
            }
            solve(OpenQPAtt(), guarantee: "verified")
            """
        )
        self.assertEqual(open_qp_att["status"], "optimal")
        self.assertEqual(open_qp_att["evidence"], "checked_certificate")
        self.assertEqual(show(open_qp_att["point"]), "{x: 2, y: 2}")

        box_open_max = Session().submit(
            """
            model OpenBox() {
                decision x: Real
                constraint c: 0 < x < 6
                maximize vol: x * (12 - 2*x)^2
            }
            solve(OpenBox(), guarantee: "verified")
            """
        )
        self.assertEqual(box_open_max["status"], "optimal")
        self.assertEqual(box_open_max["evidence"], "checked_certificate")
        self.assertEqual(box_open_max["point"]["x"].term, 2)
        self.assertEqual(box_open_max["objectives"]["vol"].term, 128)

        box_open_min = Session().submit(
            """
            model OpenBoxMin() {
                decision x: Real
                constraint c: 0 < x < 6
                minimize vol: x * (12 - 2*x)^2
            }
            solve(OpenBoxMin())
            """
        )
        self.assertEqual(box_open_min["status"], "unknown")
        self.assertEqual(box_open_min["termination"], "completed")
        self.assertEqual(box_open_min["bound"].term, 0)
        self.assertEqual(box_open_min["diagnostics"], "unattained")

        punct_poly = Session().submit(
            """
            model PunctPoly() {
                decision x: Real
                constraint c1: 0 <= x <= 4
                constraint c2: x != 2
                minimize f: (x - 2)^2
            }
            solve(PunctPoly())
            """
        )
        self.assertEqual(punct_poly["status"], "unknown")
        self.assertEqual(punct_poly["termination"], "completed")
        self.assertEqual(punct_poly["bound"].term, 0)
        self.assertEqual(punct_poly["diagnostics"], "unattained")

    def test_open_certificate_verifiers_reject_boundary_points(self):
        import sympy as sp

        from forma.certificate import (
            verify_convex_qp_kkt,
            verify_lp_optimal,
            verify_motzkin_infeasible,
        )

        # LP: minimize 0 on [-1, 1] with x != 0. x = 0 fails neqs; x = 1 succeeds.
        self.assertIsNone(verify_lp_optimal([(1, 1), (-1, 1)], [0], 1, [0], [0, 0], neqs=[((1,), 0)]))
        self.assertIsNotNone(
            verify_lp_optimal([(1, 1), (-1, 1)], [0], 1, [1], [0, 0], neqs=[((1,), 0)])
        )
        # Strict inequality x > 0 (-x < 0): x = 0 must be rejected.
        self.assertIsNone(verify_lp_optimal([(-1, 0)], [1], 0, [0], [1], strict_rows=[(-1, 0)]))
        # Motzkin: x <= 0 and -x < 0 (y_w=1, y_s=1 gives 0 <= 0 with strict weight 1 > 0).
        self.assertIsNotNone(verify_motzkin_infeasible([(1, 0)], [(-1, 0)], [1], [1]))
        self.assertIsNone(verify_motzkin_infeasible([(1, 0)], [(-1, 0)], [0], [0]))
        # QP: minimize x^2 with x != 0. x = 0 must be rejected.
        x = sp.Symbol("x")
        self.assertIsNone(verify_convex_qp_kkt(x**2, [x], (), [0], (), neqs=[((1,), 0)]))
