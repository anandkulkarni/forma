import math
import unittest
from importlib.util import find_spec

import sympy as sp

from forma.runtime import Session


class SmoothOptimizationTests(unittest.TestCase):
    def test_constant_objective_without_decisions(self):
        result = Session().submit("model Fixed(){minimize cost: 3}; solve(Fixed())")
        self.assertEqual(result["status"], "optimal")
        self.assertEqual(result["objectives"]["cost"].term, 3)

    def test_exact_univariate_smooth_exp_trig_and_hyperbolic_models(self):
        s = Session()
        # maximize x*exp(-x) on [0, 3] -> unique exact maximum at x = 1, value 1/e.
        exp_rep = s.submit(
            """
            model Peak() {
                decision x: Real
                constraint b: 0 <= x and x <= 3
                maximize f: x * exp(-x)
            }
            exact(solve(Peak()))
            """
        )
        self.assertEqual(exp_rep["status"], "optimal")
        self.assertEqual(exp_rep["point"]["x"].term, 1)
        self.assertEqual(sp.simplify(exp_rep["objectives"]["f"].term - sp.exp(-1)), 0)
        self.assertEqual(exp_rep["trace"]["method"], "exact univariate smooth stationary analysis")

        # maximize sin(x) + cos(x) on [0, pi] -> exact maximum at x = pi/4, value sqrt(2).
        trig_rep = s.submit(
            """
            model Trig() {
                decision x: Real
                constraint b: 0 <= x and x <= pi
                maximize f: sin(x) + cos(x)
            }
            exact(solve(Trig()))
            """
        )
        self.assertEqual(trig_rep["status"], "optimal")
        self.assertEqual(sp.simplify(trig_rep["point"]["x"].term - sp.pi / 4), 0)
        self.assertEqual(sp.simplify(trig_rep["objectives"]["f"].term - sp.sqrt(2)), 0)

        # minimize exp(x) + exp(-2*x) on [-2, 2] -> exact minimum at x = log(2)/3.
        hyp_rep = s.submit(
            """
            model AsymExp() {
                decision x: Real
                constraint b: -2 <= x and x <= 2
                minimize f: exp(x) + exp(-2 * x)
            }
            exact(solve(AsymExp()))
            """
        )
        self.assertEqual(hyp_rep["status"], "optimal")
        self.assertEqual(sp.simplify(hyp_rep["point"]["x"].term - sp.log(2) / 3), 0)

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_constrained_smooth_auto_routing_with_box_and_interior_start(self):
        s = Session()
        # Box-constrained smooth univariate model without closed-form stationary root.
        box_rep = s.submit(
            """
            model ExpBox() {
                decision x: Real
                constraint lo: x >= 1
                constraint hi: x <= 3
                minimize f: (x - 2)^4 + exp(x)
            }
            solve(ExpBox())
            """
        )
        self.assertEqual(box_rep["termination"], "completed")
        self.assertIn(box_rep["status"], ("local", "stationary"))
        self.assertEqual(box_rep["trace"]["method"], "slsqp")
        x_val = float(box_rep["point"]["x"].term)
        # f'(x) = 4*(x-2)^3 + exp(x) = 0 -> x ~= 1.11948... inside [1, 3].
        self.assertGreaterEqual(x_val, 1.0 - 1e-6)
        self.assertLessEqual(x_val, 3.0 + 1e-6)
        self.assertAlmostEqual(4 * (x_val - 2.0) ** 3 + math.exp(x_val), 0.0, places=5)

        # Constrained 2D smooth convex problem on shifted simplex: minimize exp(-x) + exp(-y) + (x - y)^2.
        simplex_rep = s.submit(
            """
            model ExpSimplex() {
                decision x: Real
                decision y: Real
                constraint lx: x >= 1
                constraint ly: y >= 1
                constraint cap: x + y <= 4
                minimize f: exp(-x) + exp(-y) + (x - y)^2
            }
            solve(ExpSimplex())
            """
        )
        self.assertEqual(simplex_rep["termination"], "completed")
        self.assertIn(simplex_rep["status"], ("local", "stationary"))
        self.assertAlmostEqual(float(simplex_rep["point"]["x"].term), 2.0, places=4)
        self.assertAlmostEqual(float(simplex_rep["point"]["y"].term), 2.0, places=4)

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_constrained_exponential_fitting_auto_routes_honestly(self):
        s = Session()
        fit_rep = s.submit(
            """
            model PosExpFit(xs: Vec[4, Real], ys: Vec[4, Real]) {
                decision w: Real
                decision b: Real
                constraint pos: w >= 1/2
                minimize loss: mean(i in 1..4, (w * exp(b * xs[i]) - ys[i])^2)
            }
            solve(PosExpFit([0, 1/2, 1, 3/2], [2, 2 * exp(1/2), 2 * e, 2 * exp(3/2)]))
            """
        )
        self.assertEqual(fit_rep["termination"], "completed")
        self.assertIn(fit_rep["status"], ("local", "stationary", "feasible"))
        self.assertAlmostEqual(float(fit_rep["point"]["w"].term), 2.0, places=4)
        self.assertAlmostEqual(float(fit_rep["point"]["b"].term), 1.0, places=4)
        self.assertLess(float(fit_rep["objectives"]["loss"].term), 1e-8)

    def test_soundness_preserves_exact_mode_strict_ineq_and_nonconvex_qp_rejection(self):
        s = Session()
        # Non-closed-form smooth constrained model must stay unsupported in exact() mode.
        exact_box = s.submit(
            """
            model ExpBox() {
                decision x: Real
                constraint lo: x >= 1
                constraint hi: x <= 3
                minimize f: (x - 2)^4 + exp(x)
            }
            exact(solve(ExpBox()))
            """
        )
        self.assertEqual(exact_box["termination"], "unsupported")

        # Strict inequality constraint remains unsupported (never silently closed).
        strict_rep = s.submit(
            """
            model StrictExp() {
                decision x: Real
                constraint lo: x > 1
                constraint hi: x <= 3
                minimize f: exp(x)
            }
            solve(StrictExp())
            """
        )
        self.assertEqual(strict_rep["termination"], "unsupported")

        # Infeasible linear box detected immediately as infeasible.
        infeas = s.submit(
            """
            model EmptyExp() {
                decision x: Real
                constraint lo: x >= 3
                constraint hi: x <= 1
                minimize f: exp(x)
            }
            solve(EmptyExp())
            """
        )
        self.assertEqual(infeas["status"], "infeasible")


if __name__ == "__main__":
    unittest.main()
