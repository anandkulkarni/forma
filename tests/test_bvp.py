import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError


def _bratu_theta(lam=1.0):
    """Solve theta = sqrt(2 * lam) * cosh(theta / 4) for the smaller Bratu branch."""
    theta = 1.0
    for _ in range(30):
        f = theta - math.sqrt(2.0 * lam) * math.cosh(theta / 4.0)
        df = 1.0 - math.sqrt(2.0 * lam) * math.sinh(theta / 4.0) / 4.0
        theta -= f / df
    return theta


class OdeBvpTests(unittest.TestCase):
    def test_nonlinear_bratu_bvp_matches_exact_branch(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real
            unknown y(x: Real): Real
            bvp := ode(
                diff(y(x), x, 2) + exp(y(x)) = 0,
                y,
                x in interval(0, 1),
                [y(0) = 0, y(1) = 0]
            )
            solve(bvp)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["status"], "solved")
        trace = report["trace"]
        self.assertEqual(trace["kind"], "approximate")
        self.assertEqual(trace["method"], "bvp_fd_newton")
        self.assertEqual(trace["backend"], "forma")
        self.assertEqual(trace["boundaries"], ("dirichlet", "dirichlet"))
        self.assertEqual(trace["interpolant"], "cubic_hermite")
        self.assertLess(trace["maxDiscreteResidual"], 1e-10)
        self.assertEqual(trace["error"]["method"], "richardson")
        self.assertLess(trace["error"]["value"], 1e-4)

        theta = _bratu_theta(1.0)

        def exact_bratu(xv):
            return -2.0 * math.log(math.cosh((xv - 0.5) * theta / 2.0) / math.cosh(theta / 4.0))

        sol = report["solution"]
        for xv, expected_sample in (
            (0, "node"),
            (0.5, "node"),
            (0.37, "interpolated"),
            (1, "node"),
        ):
            val = s.submit(f"r := solve(bvp); r.solution({xv})")
            self.assertAlmostEqual(float(val.term), exact_bratu(xv), places=4)
            self.assertEqual(val.trace["sample"], expected_sample)
        # Symmetry at interpolated points.
        v_left = float(s.submit("solve(bvp).solution(0.23)").term)
        v_right = float(s.submit("solve(bvp).solution(0.77)").term)
        self.assertAlmostEqual(v_left, v_right, places=10)
        self.assertIsNotNone(sol)

    def test_variable_coefficient_linear_bvp_converges_in_one_newton_step(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real
            unknown y(x: Real): Real
            bvp := ode(
                diff(y(x), x, 2) + (x - 1/2)^2 * y(x) = 1,
                y,
                x in interval(0, 1),
                [y(0) = 0, y(1) = 0]
            )
            solve(bvp)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["method"], "bvp_fd_newton")
        self.assertEqual(report["trace"]["newtonIterations"], 1)
        self.assertLess(report["trace"]["maxDiscreteResidual"], 1e-10)
        self.assertLess(report["trace"]["error"]["value"], 1e-4)

        # Symmetry around x = 1/2 and ODE residual via centered finite difference.
        s.submit("sol := solve(bvp).solution")
        y_q1 = float(s.submit("sol(1/4)").term)
        y_q3 = float(s.submit("sol(3/4)").term)
        self.assertAlmostEqual(y_q1, y_q3, places=10)
        h = 1 / 64
        ym = float(s.submit("sol(1/2)").term)
        yp = float(s.submit(f"sol(1/2 + {h})").term)
        yn = float(s.submit(f"sol(1/2 - {h})").term)
        # At x = 1/2, (x - 1/2)^2 = 0 so y''(1/2) = 1.
        self.assertAlmostEqual((yn - 2 * ym + yp) / (h * h), 1.0, places=4)

    def test_nonlinear_mixed_neumann_dirichlet_bvp(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real
            unknown y(x: Real): Real
            bvp := ode(
                diff(y(x), x, 2) = y(x)^2 - 1,
                y,
                x in interval(0, 1),
                [subst(diff(y(x), x), x = 0) = 0, y(1) = 0]
            )
            solve(bvp)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["method"], "bvp_fd_newton")
        self.assertEqual(report["trace"]["boundaries"], ("neumann", "dirichlet"))
        self.assertLess(report["trace"]["maxDiscreteResidual"], 1e-10)
        s.submit("sol := solve(bvp).solution")
        # y(1) = 0 and y'(0) = 0 (forward 2nd-order slope check).
        self.assertAlmostEqual(float(s.submit("sol(1)").term), 0.0, places=10)
        y0 = float(s.submit("sol(0)").term)
        y1 = float(s.submit("sol(1/64)").term)
        y2 = float(s.submit("sol(2/64)").term)
        slope0 = (-3 * y0 + 4 * y1 - y2) / (2 / 64)
        self.assertAlmostEqual(slope0, 0.0, places=3)
        # Interior ODE check at x = 1/2: y''(1/2) = y(1/2)^2 - 1.
        h = 1 / 64
        ym = float(s.submit("sol(1/2)").term)
        y_lo = float(s.submit("sol(31/64)").term)
        y_hi = float(s.submit("sol(33/64)").term)
        self.assertAlmostEqual((y_lo - 2 * ym + y_hi) / (h * h), ym * ym - 1.0, places=6)

    def test_pure_neumann_nonlinear_bvp_unique_equilibrium(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real
            unknown y(x: Real): Real
            bvp := ode(
                diff(y(x), x, 2) = exp(y(x)) - 2,
                y,
                x in interval(0, 1),
                [subst(diff(y(x), x), x = 0) = 0, subst(diff(y(x), x), x = 1) = 0]
            )
            solve(bvp)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["boundaries"], ("neumann", "neumann"))
        self.assertAlmostEqual(
            float(s.submit("solve(bvp).solution(1/2)").term), math.log(2.0), places=8
        )

    def test_approximate_bvp_inputs_route_directly_to_bvp_solver(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real
            unknown y(x: Real): Real
            bvp := ode(
                diff(y(x), x, 2) = numeric(1) * y(x),
                y,
                x in interval(0, 1),
                [y(0) = 1, y(1) = e]
            )
            solve(bvp)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["method"], "bvp_fd_newton")
        self.assertEqual(report["trace"]["reason"], "approximate inputs")
        self.assertEqual(s.submit('solve(bvp, backend: "sympy")')["termination"], "unsupported")
        self.assertEqual(s.submit("exact(solve(bvp))")["termination"], "unsupported")
        val = float(s.submit("solve(bvp).solution(1/2)").term)
        self.assertAlmostEqual(val, math.exp(0.5), places=4)

    def test_bvp_domain_and_symbolic_coordinate_guards(self):
        s = Session()
        s.submit(
            """
            symbol x: Real, z: Real
            unknown y(x: Real): Real
            bvp := ode(
                diff(y(x), x, 2) = -sin(y(x)),
                y,
                x in interval(0, 1),
                [y(0) = 0, y(1) = 1]
            )
            sol := solve(bvp).solution
            """
        )
        self.assertGreater(float(s.submit("sol(0.5)").term), 0.0)
        with self.assertRaises(FormaError) as out_domain:
            s.submit("sol(1.5)")
        self.assertEqual(out_domain.exception.code, "E_DOMAIN")
        with self.assertRaises(FormaError) as sym_coord:
            s.submit("sol(z)")
        self.assertEqual(sym_coord.exception.code, "E_ARG")

    def test_bvp_soundness_rejections(self):
        s = Session()
        s.submit(
            """
            symbol x: Real, k: Real
            unknown y(x: Real): Real
            bratu := ode(
                diff(y(x), x, 2) + exp(y(x)) = 0,
                y,
                x in interval(0, 1),
                [y(0) = 0, y(1) = 0]
            )
            """
        )
        # Exact mode and explicit sympy backend must not silently approximate.
        self.assertEqual(s.submit("exact(solve(bratu))")["termination"], "unsupported")
        self.assertEqual(s.submit('solve(bratu, backend: "sympy")')["termination"], "unsupported")

        # Free parameter in nonlinear BVP must not fall back to numeric solver.
        param_report = s.submit(
            """
            pbvp := ode(
                diff(y(x), x, 2) + k * exp(y(x)) = 0,
                y,
                x in interval(0, 1),
                [y(0) = 0, y(1) = 0]
            )
            solve(pbvp)
            """
        )
        self.assertEqual(param_report["termination"], "unsupported")

        # Resonant / singular linear BVP (no solution by Fredholm alternative) must be rejected.
        resonant = s.submit(
            """
            res := ode(
                diff(y(x), x, 2) + pi^2 * y(x) = 1,
                y,
                x in interval(0, 1),
                [y(0) = 0, y(1) = 0]
            )
            solve(res)
            """
        )
        self.assertEqual(resonant["termination"], "unsupported")

        # Singular leading coefficient x*y'' = 1 on [0, 1] must be rejected.
        singular = s.submit(
            """
            sing := ode(
                x * diff(y(x), x, 2) = 1,
                y,
                x in interval(0, 1),
                [y(0) = 0, y(1) = 0]
            )
            solve(sing)
            """
        )
        self.assertEqual(singular["termination"], "unsupported")

        # Second-order IVP with non-symbolic RHS is NOT misrouted to the BVP solver.
        ivp = s.submit(
            """
            ivp := ode(
                diff(y(x), x, 2) + exp(y(x)) = 0,
                y,
                x in interval(0, 1),
                [y(0) = 0, subst(diff(y(x), x), x = 0) = 0]
            )
            solve(ivp)
            """
        )
        self.assertEqual(ivp["termination"], "unsupported")


if __name__ == "__main__":
    unittest.main()
