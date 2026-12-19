import math
import unittest
from unittest.mock import patch

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError


class EllipticPdeTests(unittest.TestCase):
    def test_unrepresentable_stencil_weights(self):
        s = Session()
        s.submit("symbol x: Real, y: Real; unknown u(x: Real, y: Real): Real")
        for edge in ("1e-200", "1e200"):
            report = s.submit(f"""
                solve(pde(diff(u(x,y),x,2)+diff(u(x,y),y,2)=numeric(1), u,
                  [x in interval(0,{edge}), y in interval(0,1)],
                  [u(0,y)=0, u({edge},y)=0, u(x,0)=0, u(x,1)=0]))
            """)
            self.assertEqual(report["termination"], "unsupported")
            self.assertIn("binary64", report["diagnostics"])

    def test_exact_2d_poisson_sine_modes_and_polynomials(self):
        # 1. Separable 2D sine-mode Poisson on [0, 1]^2.
        s = Session()
        s.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            p := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = -2*pi^2*sin(pi*x)*sin(pi*y), u,
                     [x in interval(0, 1), y in interval(0, 1)],
                     [u(0, y) = 0, u(1, y) = 0, u(x, 0) = 0, u(x, 1) = 0])
            a := solve(p)
            """
        )
        self.assertEqual(s.submit("a.termination"), "completed")
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(s.submit("a.solution(1/2, 1/2)").term, 1)
        self.assertEqual(s.submit("a.trace.kind"), "exact")

        # 2. Exact harmonic polynomial u = x^2 - y^2 (not a finite sine sum).
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            p := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = 0, u,
                     [x in interval(0, 1), y in interval(0, 1)],
                     [u(0, y) = -y^2, u(1, y) = 1 - y^2, u(x, 0) = x^2, u(x, 1) = x^2 - 1])
            a := solve(p)
            """
        )
        self.assertEqual(s2.submit("a.residual").term, 0)
        self.assertEqual(s2.submit("a.solution(1/2, 1/4)").term, sp.Rational(3, 16))

        # 3. Exact polynomial Poisson u_xx + u_yy = 4 with u = x^2 + y^2 on boundary.
        s3 = Session()
        s3.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            p := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = 4, u,
                     [x in interval(0, 1), y in interval(0, 1)],
                     [u(0, y) = y^2, u(1, y) = 1 + y^2, u(x, 0) = x^2, u(x, 1) = x^2 + 1])
            a := solve(p)
            """
        )
        self.assertEqual(s3.submit("a.residual").term, 0)
        self.assertEqual(s3.submit("a.solution(1/2, 1/2)").term, sp.Rational(1, 2))

        # 4. Hybrid constant Poisson + harmonic sine boundary mode.
        s4 = Session()
        s4.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            p := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = 4, u,
                     [x in interval(0, 1), y in interval(0, 1)],
                     [u(0, y) = y^2, u(1, y) = 1 + y^2,
                      u(x, 0) = x^2, u(x, 1) = x^2 + 1 + sin(pi*x)])
            a := solve(p)
            """
        )
        self.assertEqual(s4.submit("a.residual").term, 0)
        expected = sp.Rational(1, 2) + sp.sinh(sp.pi / 2) / sp.sinh(sp.pi)
        self.assertEqual(sp.simplify(s4.submit("a.solution(1/2, 1/2)").term - expected), 0)

    def test_numerical_2d_poisson_and_laplace_fd_and_sor_fallback(self):
        # 1. Torsion membrane Poisson: u_xx + u_yy = -1 on [0, 1]^2, u = 0 on boundary.
        s = Session()
        s.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            p := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = -1, u,
                     [x in interval(0, 1), y in interval(0, 1)],
                     [u(0, y) = 0, u(1, y) = 0, u(x, 0) = 0, u(x, 1) = 0])
            """
        )
        # Exact mode and backend: "sympy" must not fall back numerically.
        self.assertEqual(s.submit("exact(solve(p))")["termination"], "unsupported")
        self.assertEqual(s.submit('solve(p, backend: "sympy")')["termination"], "unsupported")

        sol = s.submit("a := solve(p); a")
        self.assertEqual(sol["termination"], "completed")
        self.assertEqual(sol["trace"]["method"], "finite_difference_2d")
        self.assertEqual(sol["trace"]["kind"], "approximate")
        self.assertLess(sol["trace"]["maxDiscreteResidual"], 1e-10)
        # Exact Fourier double series at (1/2, 1/2):
        ref_poisson = sum(
            (16.0 / (math.pi**4))
            * math.sin(m * math.pi / 2.0)
            * math.sin(n * math.pi / 2.0)
            / (m * n * (m * m + n * n))
            for m in range(1, 40, 2)
            for n in range(1, 40, 2)
        )
        val_scipy = float(s.submit("a.solution(1/2, 1/2)").term)
        self.assertAlmostEqual(val_scipy, ref_poisson, delta=2e-4)
        self.assertEqual(s.submit("info(a.solution(1/2, 1/2)).sample"), "node")
        self.assertEqual(s.submit("info(a.solution(1/3, 1/3)).sample"), "interpolated")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(2, 1/2)")

        # Pure-Python Red-Black SOR fallback matches the sparse direct solve closely.
        with patch("forma.elliptic._solve_5pt_scipy", return_value=None):
            sor_sol = s.submit("b := solve(p); b")
        self.assertEqual(sor_sol["termination"], "completed")
        self.assertLess(sor_sol["trace"]["maxDiscreteResidual"], 1e-9)
        val_sor = float(s.submit("b.solution(1/2, 1/2)").term)
        self.assertAlmostEqual(val_sor, val_scipy, delta=1e-9)

        # 2. Non-eigenmode Laplace u(x, 1) = x*(1 - x) on [0, 1]^2.
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            p := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = 0, u,
                     [x in interval(0, 1), y in interval(0, 1)],
                     [u(0, y) = 0, u(1, y) = 0, u(x, 0) = 0, u(x, 1) = x*(1 - x)])
            a := solve(p)
            """
        )
        ref_lap = sum(
            (8.0 / ((n**3) * (math.pi**3)))
            * math.sin(n * math.pi / 2.0)
            * math.sinh(n * math.pi / 2.0)
            / math.sinh(n * math.pi)
            for n in range(1, 30, 2)
        )
        self.assertAlmostEqual(float(s2.submit("a.solution(1/2, 1/2)").term), ref_lap, delta=2e-4)

        # 3. Free symbolic parameter never falls back to a numerical field.
        free = Session().submit(
            """
            symbol x: Real, y: Real, k: Real
            unknown u(x: Real, y: Real): Real
            solve(pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = -k, u,
                      [x in interval(0, 1), y in interval(0, 1)],
                      [u(0, y) = 0, u(1, y) = 0, u(x, 0) = 0, u(x, 1) = 0]))
            """
        )
        self.assertEqual(free["termination"], "unsupported")


if __name__ == "__main__":
    unittest.main()
