import math
import unittest

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError


class HigherOrderOdeSystemsTests(unittest.TestCase):
    def test_exact_coupled_harmonic_oscillators(self):
        s = Session()
        report = s.submit(
            """
            symbol t: Real
            unknown x(t: Real): Real
            unknown y(t: Real): Real
            osc := ode(
                [diff(x(t), t, 2) = -2 * x(t) + y(t), diff(y(t), t, 2) = x(t) - 2 * y(t)],
                [x, y],
                t in interval(0, 2 * pi),
                [
                    x(0) = 1,
                    subst(diff(x(t), t), t = 0) = 0,
                    y(0) = 0,
                    subst(diff(y(t), t), t = 0) = 0
                ]
            )
            solve(osc)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["status"], "solved")
        self.assertEqual(report["trace"]["kind"], "exact")
        self.assertEqual(report["trace"]["orders"], (2, 2))
        self.assertEqual(report["trace"]["stateDimension"], 4)

        # Exact solution: x(t) = (cos(t) + cos(sqrt(3)*t))/2, y(t) = (cos(t) - cos(sqrt(3)*t))/2.
        s.submit("sol := solve(osc).solutions")
        dx = s.submit(
            "assuming t in interval(0, 2 * pi) { simplify(sol.x(t) - (cos(t) + cos(sqrt(3) * t)) / 2) }"
        )
        dy = s.submit(
            "assuming t in interval(0, 2 * pi) { simplify(sol.y(t) - (cos(t) - cos(sqrt(3) * t)) / 2) }"
        )
        self.assertEqual(dx.term, 0)
        self.assertEqual(dy.term, 0)

    def test_mixed_order_coupled_system_and_coupled_bvp(self):
        s = Session()
        # Mixed order: x'' = -x + z, z' = -z with x(0)=0, x'(0)=0, z(0)=2 -> z=2*e^-t, x=e^-t - cos(t) + sin(t).
        mixed = s.submit(
            """
            symbol t: Real
            unknown x(t: Real): Real
            unknown z(t: Real): Real
            sys := ode(
                [diff(x(t), t, 2) = -x(t) + z(t), diff(z(t), t) = -z(t)],
                [x, z],
                t in interval(0, 2),
                [x(0) = 0, subst(diff(x(t), t), t = 0) = 0, z(0) = 2]
            )
            solve(sys)
            """
        )
        self.assertEqual(mixed["termination"], "completed")
        self.assertEqual(mixed["trace"]["orders"], (2, 1))
        for method in ("rk4", "rk45", "trapezoidal"):
            with self.subTest(method=method):
                s.submit(f'num := solve(sys, method: "{method}", step: 1/100)')
                self.assertEqual(s.submit("num.trace.method"), method)
                state = s.submit("num.solution(1)")
                self.assertEqual(len(state), 2)
                self.assertAlmostEqual(float(state[1].term), 2 * math.exp(-1), delta=1e-4)
                self.assertEqual(state[1].term, s.submit("num.solutions.z(1)").term)
                limited = s.submit(f'solve(sys, method: "{method}", step: 1/100, steps: 1)')
                self.assertEqual(limited["termination"], "limit")
        s.submit("ms := solve(sys).solutions")
        self.assertEqual(
            s.submit("assuming t in interval(0, 2) { simplify(ms.z(t) - 2 * exp(-t)) }").term,
            0,
        )
        self.assertEqual(
            s.submit(
                "assuming t in interval(0, 2) { simplify(ms.x(t) - (exp(-t) - cos(t) + sin(t))) }"
            ).term,
            0,
        )

        # Coupled 2nd-order BVP: x'' = 0, y'' = -1 with x(0)=0, x(1)=1, y(0)=0, y(1)=0.
        bvp = s.submit(
            """
            unknown y(t: Real): Real
            cbvp := ode(
                [diff(x(t), t, 2) = 0, diff(y(t), t, 2) = -1],
                [x, y],
                t in interval(0, 1),
                [x(0) = 0, x(1) = 1, y(0) = 0, y(1) = 0]
            )
            solve(cbvp)
            """
        )
        self.assertEqual(bvp["termination"], "completed")
        s.submit("bs := solve(cbvp).solutions")
        self.assertEqual(s.submit("bs.x(1/2)").term, sp.Rational(1, 2))
        self.assertEqual(s.submit("bs.y(1/2)").term, sp.Rational(1, 8))

    def test_nonlinear_coupled_orbit_rk4_auto_and_explicit(self):
        s = Session()
        # Nonlinear central-force system: x'' = -x*(1 + x^2 + y^2), y'' = -y*(1 + x^2 + y^2).
        # With r(0)=1, v(0)=(0, sqrt(2)), r(t)=1 stays constant -> exact orbit x=cos(sqrt(2)*t), y=sin(sqrt(2)*t).
        report = s.submit(
            """
            symbol t: Real
            unknown x(t: Real): Real
            unknown y(t: Real): Real
            orbit := ode(
                [
                    diff(x(t), t, 2) = -x(t) * (1 + x(t)^2 + y(t)^2),
                    diff(y(t), t, 2) = -y(t) * (1 + x(t)^2 + y(t)^2)
                ],
                [x, y],
                t in interval(0, 1),
                [
                    x(0) = 1,
                    subst(diff(x(t), t), t = 0) = 0,
                    y(0) = 0,
                    subst(diff(y(t), t), t = 0) = sqrt(2)
                ]
            )
            solve(orbit, method: "rk4", step: 1 / 50)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["method"], "rk4")
        self.assertEqual(report["trace"]["orders"], (2, 2))
        s.submit('os := solve(orbit, method: "rk4", step: 1 / 50)')
        pt = s.submit("os.solution(1)")
        self.assertEqual(len(pt), 2)
        w = math.sqrt(2.0)
        self.assertAlmostEqual(float(pt[0].term), math.cos(w), places=5)
        self.assertAlmostEqual(float(pt[1].term), math.sin(w), places=5)
        self.assertAlmostEqual(
            float(s.submit("os.solutions.x(1/2)").term), math.cos(0.5 * w), places=5
        )
        self.assertAlmostEqual(
            float(s.submit("os.solutions.y(1/2)").term), math.sin(0.5 * w), places=5
        )

        # Automatic fallback to RK4 when dsolve_system cannot solve nonlinear system.
        auto_rep = s.submit("solve(orbit)")
        self.assertEqual(auto_rep["termination"], "completed")
        self.assertEqual(auto_rep["trace"]["method"], "rk4")

        # Domain error on out-of-bounds evaluation.
        with self.assertRaises(FormaError) as err:
            s.submit("os.solutions.x(2)")
        self.assertEqual(err.exception.code, "E_DOMAIN")

    def test_soundness_rejections_for_higher_order_systems(self):
        s = Session()
        s.submit(
            """
            symbol t: Real, k: Real
            unknown x(t: Real): Real
            unknown y(t: Real): Real
            orbit := ode(
                [
                    diff(x(t), t, 2) = -x(t) * (1 + x(t)^2 + y(t)^2),
                    diff(y(t), t, 2) = -y(t) * (1 + x(t)^2 + y(t)^2)
                ],
                [x, y],
                t in interval(0, 1),
                [
                    x(0) = 1,
                    subst(diff(x(t), t), t = 0) = 0,
                    y(0) = 0,
                    subst(diff(y(t), t), t = 0) = sqrt(2)
                ]
            )
            """
        )
        # Exact mode and explicit sympy backend must not silently approximate.
        self.assertEqual(s.submit("exact(solve(orbit))")["termination"], "unsupported")
        self.assertEqual(s.submit('solve(orbit, backend: "sympy")')["termination"], "unsupported")

        # Wrong number of conditions rejected cleanly.
        under = s.submit(
            """
            bad := ode(
                [diff(x(t), t, 2) = -x(t), diff(y(t), t, 2) = -y(t)],
                [x, y],
                t in interval(0, 1),
                [x(0) = 1, y(0) = 0]
            )
            solve(bad)
            """
        )
        self.assertEqual(under["termination"], "unsupported")

        # Singular highest-derivative matrix rejected cleanly.
        sing = s.submit(
            """
            s_ode := ode(
                [diff(x(t), t, 2) + diff(y(t), t, 2) = 0, 2 * diff(x(t), t, 2) + 2 * diff(y(t), t, 2) = 1],
                [x, y],
                t in interval(0, 1),
                [x(0) = 0, subst(diff(x(t), t), t = 0) = 0, y(0) = 0, subst(diff(y(t), t), t = 0) = 0]
            )
            solve(s_ode)
            """
        )
        self.assertEqual(sing["termination"], "unsupported")


if __name__ == "__main__":
    unittest.main()
