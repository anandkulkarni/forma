import unittest

import sympy as sp

from forma.runtime import Session


class MultiObjectiveQpTests(unittest.TestCase):
    def test_lex_linear_tiebroken_by_minimum_norm_qp(self):
        s = Session()
        # Minimum cost x + y = 2 has infinitely many solutions on the segment;
        # secondary strictly convex energy x^2 + y^2 picks the unique point (1, 1).
        rep = s.submit(
            """
            model MinNorm() {
                decision x: Real
                decision y: Real
                constraint c1: x + y >= 2
                constraint c2: x >= 0 and y >= 0
                minimize cost: x + y
                minimize energy: x^2 + y^2
            }
            exact(solve(MinNorm(), policy: lex("cost", "energy")))
            """
        )
        self.assertEqual(rep["status"], "optimal")
        self.assertEqual(rep["point"]["x"].term, 1)
        self.assertEqual(rep["point"]["y"].term, 1)
        self.assertEqual(rep["objectives"]["cost"].term, 2)
        self.assertEqual(rep["objectives"]["energy"].term, 2)
        self.assertEqual(rep["trace"]["method"], "exact lexicographic LP/QP")
        self.assertEqual(len(rep["trace"]["priorities"]), 2)
        self.assertTrue(rep["trace"]["priorities"][1]["unique"])

    def test_lex_strictly_convex_qp_pins_unique_secondary_objective(self):
        s = Session()
        # Markowitz portfolio: minimize risk = x^2 + 4*y^2 subject to x + y = 1, x,y >= 0.
        # Minimum risk is uniquely at x = 4/5, y = 1/5 (risk = 4/5, ret = 13/5).
        rep = s.submit(
            """
            model Portfolio() {
                decision x: Real
                decision y: Real
                constraint budget: x + y = 1
                constraint nonneg: x >= 0 and y >= 0
                minimize risk: x^2 + 4 * y^2
                maximize ret: 2 * x + 5 * y
            }
            exact(solve(Portfolio(), policy: lex("risk", "ret")))
            """
        )
        self.assertEqual(rep["status"], "optimal")
        self.assertEqual(rep["point"]["x"].term, sp.Rational(4, 5))
        self.assertEqual(rep["point"]["y"].term, sp.Rational(1, 5))
        self.assertEqual(rep["objectives"]["risk"].term, sp.Rational(4, 5))
        self.assertEqual(rep["objectives"]["ret"].term, sp.Rational(13, 5))
        self.assertTrue(rep["trace"]["priorities"][1]["uniqueFromPrevious"])
        profit = rep["trace"]["priorities"][1]
        self.assertEqual(profit["bound"].term, sp.Rational(13, 5))
        self.assertEqual(profit["boundDirection"], "upper")

        # Reversed priority lex("ret", "risk"): max return is uniquely at (0, 1), ret = 5, risk = 4.
        rev = s.submit('exact(solve(Portfolio(), policy: lex("ret", "risk")))')
        self.assertEqual(rev["status"], "optimal")
        self.assertEqual(rev["point"]["x"].term, 0)
        self.assertEqual(rev["point"]["y"].term, 1)
        self.assertEqual(rev["objectives"]["ret"].term, 5)
        self.assertEqual(rev["objectives"]["risk"].term, 4)
        self.assertEqual(rev["trace"]["priorities"][0]["bound"].term, 5)
        limited = s.submit('solve(Portfolio(), policy: lex("risk", "ret"), steps: 1)')
        self.assertEqual(limited["termination"], "limit")
        self.assertEqual(limited["trace"]["steps"], 1)

    def test_irrational_linear_priority_reports_unsupported(self):
        rep = Session().submit("""
            model Mix() {
                decision x: Real
                constraint c: x >= 1
                minimize length: sqrt(2)*x
                minimize energy: x^2
            }
            exact(solve(Mix(), policy: lex("length", "energy")))
        """)
        self.assertEqual(rep["termination"], "unsupported")

    def test_markowitz_pareto_efficient_frontier_exact_rational(self):
        s = Session()
        front = s.submit(
            """
            model Portfolio() {
                decision x: Real
                decision y: Real
                constraint budget: x + y = 1
                constraint nonneg: x >= 0 and y >= 0
                minimize risk: x^2 + 4 * y^2
                maximize ret: 2 * x + 5 * y
            }
            exact(solve(Portfolio(), policy: pareto(limit: 7)))
            """
        )
        self.assertEqual(front["termination"], "completed")
        self.assertEqual(front["nondominance"], "solver_report")
        pts = front["points"]
        self.assertEqual(len(pts), 7)
        # Points sorted by risk ascending; return must be strictly increasing along efficient frontier.
        risks = [p["objectives"]["risk"].term for p in pts]
        rets = [p["objectives"]["ret"].term for p in pts]
        self.assertEqual(risks[0], sp.Rational(4, 5))
        self.assertEqual(rets[-1], 5)
        for i in range(len(pts) - 1):
            self.assertLess(risks[i], risks[i + 1])
            self.assertLess(rets[i], rets[i + 1])
        # Every point must satisfy the exact budget and exact Markowitz parabola:
        # With y = (ret - 2)/3, x = (5 - ret)/3 => risk = x^2 + 4*y^2.
        for p in pts:
            xv, yv = p["point"]["x"].term, p["point"]["y"].term
            self.assertEqual(xv + yv, 1)
            self.assertGreaterEqual(xv, 0)
            self.assertGreaterEqual(yv, 0)
            self.assertEqual(p["objectives"]["risk"].term, xv**2 + 4 * yv**2)

    def test_unconstrained_biobjective_and_three_objective_qp_pareto(self):
        s = Session()
        # Unconstrained bi-objective QP: min (x-1)^2 + y^2, min x^2 + (y-2)^2.
        # Efficient set is the line segment y = 2*(1 - x) for x in [0, 1].
        unc = s.submit(
            """
            model UncBiQP() {
                decision x: Real
                decision y: Real
                minimize f1: (x - 1)^2 + y^2
                minimize f2: x^2 + (y - 2)^2
            }
            exact(solve(UncBiQP(), policy: pareto(limit: 5)))
            """
        )
        self.assertEqual(unc["termination"], "completed")
        self.assertEqual(len(unc["points"]), 5)
        for p in unc["points"]:
            xv, yv = p["point"]["x"].term, p["point"]["y"].term
            self.assertEqual(yv, 2 * (1 - xv))

        # 3-objective QP Pareto surface.
        tri = s.submit(
            """
            model TriQP() {
                decision x: Real
                decision y: Real
                constraint boxx: 0 <= x and x <= 2
                constraint boxy: 0 <= y and y <= 2
                minimize f1: x^2 + y^2
                minimize f2: (x - 2)^2 + y^2
                minimize f3: x^2 + (y - 2)^2
            }
            solve(TriQP(), policy: pareto(limit: 6))
            """
        )
        self.assertEqual(tri["termination"], "completed")
        self.assertEqual(len(tri["points"]), 6)
        self.assertEqual(tri["nondominance"], "solver_report")

    def test_nonconvex_quadratic_lex_stays_unsupported(self):
        s = Session()
        rep = s.submit(
            """
            model BadLex() {
                decision x: Real
                decision y: Real
                constraint b: 0 <= x and x <= 1 and 0 <= y and y <= 1
                minimize f1: x^2 - y^2
                minimize f2: x + y
            }
            solve(BadLex(), policy: lex("f1", "f2"))
            """
        )
        self.assertEqual(rep["termination"], "unsupported")


if __name__ == "__main__":
    unittest.main()
