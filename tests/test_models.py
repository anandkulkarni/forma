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
        m_pts = {(p["objectives"]["cost"].term, p["objectives"]["risk"].term) for p in m_res["points"]}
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
