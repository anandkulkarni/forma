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
            'model I() { decision x: Int; constraint c: 2*x >= 3; minimize f: x }; '
            'solve(I(), guarantee: "verified")'
        )
        self.assertEqual(mip["status"], "optimal")
        self.assertEqual(mip["evidence"], "solver_report")
        self.assertIn("unmet guarantee verified", mip["diagnostics"])
