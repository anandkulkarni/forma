import unittest

import sympy as sp

from forma.runtime import Session
from forma.values import show


class ExactMiqpTests(unittest.TestCase):
    def test_tree_needs_both_sides_of_a_split(self):
        from forma.miqp import _covers_tree, _node_rows

        split = {((0,), (1,)): (0, 0)}
        leaves = [("infeasible", _node_rows([], (i,), (i,), 1), {0: i}) for i in (0, 1)]
        self.assertTrue(_covers_tree(leaves, [], ["Binary"], split, []))
        self.assertFalse(_covers_tree(leaves[:1], [], ["Binary"], split, []))
        self.assertFalse(_covers_tree([leaves[0]] * 2, [], ["Binary"], split, []))
        self.assertFalse(_covers_tree([], [], ["Int"], {}, []))

    def test_unconstrained_and_coupled_integer_least_squares(self):
        r = Session().submit(
            """
            model Lattice() {
                decision x: Int
                decision y: Int
                minimize dist: (x - 7/3)^2 + (y - 5/4)^2
            }
            solve(Lattice(), guarantee: "verified")
            """
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["evidence"], "checked_certificate")
        self.assertEqual(r["trace"]["certificate"]["kind"], "miqp_branch_and_bound")
        self.assertEqual((r["point"]["x"].term, r["point"]["y"].term), (2, 1))
        self.assertEqual(r["objectives"]["dist"].term, sp.Rational(25, 144))

        # Coupled integer quadratic where naive rounding of continuous (3/2, 3/4) fails.
        coupled = Session().submit(
            """
            model Coupled() {
                decision x: Int
                decision y: Int
                minimize f: (x - 3/2)^2 + 10*(y - x/2)^2
            }
            solve(Coupled(), guarantee: "verified")
            """
        )
        self.assertEqual(coupled["status"], "optimal")
        self.assertEqual(coupled["evidence"], "checked_certificate")
        self.assertEqual((coupled["point"]["x"].term, coupled["point"]["y"].term), (2, 1))
        self.assertEqual(coupled["objectives"]["f"].term, sp.Rational(1, 4))

    def test_mixed_integer_quadratic_supply_with_binary_setup(self):
        model = """
        model QuadSupply(demand: Real) {
            decision use[i in 1..2]: Binary
            decision q[i in 1..2]: Real
            constraint cap[i in 1..2]: 0 <= q[i] <= 4 * use[i]
            constraint bal: q[1] + q[2] = demand
            minimize cost: q[1]^2 + 2*q[2]^2 + 5*use[1] + 7*use[2]
        }
        """
        # Demand = 5 requires both lines: q = [10/3, 5/3], cost = 86/3.
        r5 = Session().submit(model + 'solve(QuadSupply(5), guarantee: "verified")')
        self.assertEqual(r5["status"], "optimal")
        self.assertEqual(r5["evidence"], "checked_certificate")
        self.assertEqual(show(r5["point"]["use"]), "[1, 1]")
        self.assertEqual(show(r5["point"]["q"]), "[10/3, 5/3]")
        self.assertEqual(r5["objectives"]["cost"].term, sp.Rational(86, 3))

        # Demand = 3 is cheaper with only line 1 active: use = [1, 0], q = [3, 0], cost = 14.
        r3 = Session().submit(model + 'solve(QuadSupply(3), guarantee: "verified")')
        self.assertEqual(r3["status"], "optimal")
        self.assertEqual(r3["evidence"], "checked_certificate")
        self.assertEqual(show(r3["point"]["use"]), "[1, 0]")
        self.assertEqual(show(r3["point"]["q"]), "[3, 0]")
        self.assertEqual(r3["objectives"]["cost"].term, 14)

    def test_concave_integer_maximization_and_infeasible_relaxation(self):
        r = Session().submit(
            """
            model ConcaveMax() {
                decision x: Int
                decision y: Int
                constraint cap: x + y <= 3
                maximize gain: -x^2 + 5*x - y^2 + 3*y
            }
            solve(ConcaveMax(), method: "qp", guarantee: "verified")
            """
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["evidence"], "checked_certificate")
        self.assertEqual((r["point"]["x"].term, r["point"]["y"].term), (2, 1))
        self.assertEqual(r["objectives"]["gain"].term, 8)

        # Continuous relaxation feasible on [1/4, 3/4], but integer problem infeasible.
        inf = Session().submit(
            """
            model NoInt() {
                decision x: Int
                constraint band: 1/4 <= x <= 3/4
                minimize f: x^2
            }
            solve(NoInt(), guarantee: "verified")
            """
        )
        self.assertEqual(inf["status"], "infeasible")
        self.assertEqual(inf["evidence"], "checked_certificate")
        self.assertEqual(inf["trace"]["certificate"]["kind"], "miqp_infeasible_tree")

    def test_nonconvex_cubic_and_incompatible_methods_stay_unsupported(self):
        for src in (
            "model M(){decision x:Int; constraint c:0<=x<=5; minimize f:-x^2}; solve(M())",
            "model M(){decision x:Int; constraint c:0<=x<=5; minimize f:x^3}; solve(M())",
            'model M(){decision x:Binary; minimize f:x^2}; solve(M(), method: "bfgs")',
            'model M(){decision x:Int; constraint c:0<=x<=5; minimize f:x^2}; solve(M(), method: "polynomial")',
        ):
            with self.subTest(src=src):
                self.assertEqual(Session().submit(src)["termination"], "unsupported")


if __name__ == "__main__":
    unittest.main()
