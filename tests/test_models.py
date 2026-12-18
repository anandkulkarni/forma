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

    def test_no_strengthening(self):
        self.assertEqual(
            Session().submit("model M() {decision x; minimize f:x}; solve(M()).status"), "unbounded"
        )
        self.assertEqual(
            Session().submit(
                "model M() {decision x; constraint c:x>0; minimize f:x}; solve(M()).termination"
            ),
            "unsupported",
        )
