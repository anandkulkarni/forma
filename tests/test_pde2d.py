import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError


class Pde2DTests(unittest.TestCase):
    def test_exact_2d_heat_multimode_and_parametric(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real, y: Real, t: Real, D: Real
            unknown u(x: Real, y: Real, t: Real): Real
            plate := assuming D > 0 {
                pde(
                    diff(u(x, y, t), t) = D * (diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2)),
                    u,
                    [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1)],
                    [
                        u(0, y, t) = 0,
                        u(1, y, t) = 0,
                        u(x, 0, t) = 0,
                        u(x, 1, t) = 0,
                        u(x, y, 0) = sin(pi * x) * sin(pi * y) + 2 * sin(2 * pi * x) * sin(pi * y)
                    ]
                )
            }
            solve(plate)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["kind"], "symbolic")
        self.assertEqual(report["trace"]["method"], "2D separation of variables")
        diff_expr = s.submit(
            """
            sol := solve(plate).solution
            assuming x in interval(0, 1) and y in interval(0, 1) and t in interval(0, 1) and D > 0 {
                simplify(
                    sol(x, y, t)
                    - (exp(-2 * D * pi^2 * t) * sin(pi * x) * sin(pi * y)
                       + 2 * exp(-5 * D * pi^2 * t) * sin(2 * pi * x) * sin(pi * y))
                )
            }
            """
        )
        self.assertEqual(diff_expr.term, 0)

    def test_exact_2d_heat_insulated_neumann_and_constant_shift(self):
        s = Session()
        neumann = s.submit(
            """
            symbol x: Real, y: Real, t: Real
            unknown u(x: Real, y: Real, t: Real): Real
            box := pde(
                diff(u(x, y, t), t) = diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1)],
                [
                    subst(diff(u(x, y, t), x), x = 0) = 0,
                    subst(diff(u(x, y, t), x), x = 1) = 0,
                    subst(diff(u(x, y, t), y), y = 0) = 0,
                    subst(diff(u(x, y, t), y), y = 1) = 0,
                    u(x, y, 0) = 3 + cos(pi * x) * cos(pi * y)
                ]
            )
            solve(box)
            """
        )
        self.assertEqual(neumann["termination"], "completed")
        self.assertEqual(neumann["trace"]["kind"], "exact")
        diff_neu = s.submit(
            """
            sol_neu := solve(box).solution
            assuming x in interval(0, 1) and y in interval(0, 1) and t in interval(0, 1) {
                simplify(sol_neu(x, y, t) - (3 + exp(-2 * pi^2 * t) * cos(pi * x) * cos(pi * y)))
            }
            """
        )
        self.assertEqual(diff_neu.term, 0)

        shifted = s.submit(
            """
            warm := pde(
                diff(u(x, y, t), t) = diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1)],
                [
                    u(0, y, t) = 5,
                    u(1, y, t) = 5,
                    u(x, 0, t) = 5,
                    u(x, 1, t) = 5,
                    u(x, y, 0) = 5 + sin(pi * x) * sin(pi * y)
                ]
            )
            solve(warm)
            """
        )
        self.assertEqual(shifted["termination"], "completed")
        diff_shift = s.submit(
            """
            sol_w := solve(warm).solution
            assuming x in interval(0, 1) and y in interval(0, 1) and t in interval(0, 1) {
                simplify(sol_w(x, y, t) - (5 + exp(-2 * pi^2 * t) * sin(pi * x) * sin(pi * y)))
            }
            """
        )
        self.assertEqual(diff_shift.term, 0)

    def test_2d_heat_adi_crank_nicolson_numerical_and_mixed_bc(self):
        s = Session()
        # Compare explicit ADI Crank-Nicolson against exact eigenmode solution.
        report = s.submit(
            """
            symbol x: Real, y: Real, t: Real
            unknown u(x: Real, y: Real, t: Real): Real
            plate := pde(
                diff(u(x, y, t), t) = (1 / 10) * (diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2)),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/2)],
                [
                    u(0, y, t) = 0,
                    u(1, y, t) = 0,
                    u(x, 0, t) = 0,
                    u(x, 1, t) = 0,
                    u(x, y, 0) = sin(pi * x) * sin(pi * y)
                ]
            )
            solve(plate, method: "crank_nicolson")
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["method"], "adi_crank_nicolson")
        self.assertEqual(report["trace"]["backend"], "forma")
        s.submit('sol := solve(plate, method: "crank_nicolson").solution')
        node_val = s.submit("sol(1/2, 1/2, 1/2)")
        exact_mid = math.exp(-0.2 * math.pi**2 * 0.5)
        self.assertAlmostEqual(float(node_val.term), exact_mid, delta=2e-3)
        self.assertEqual(node_val.trace["sample"], "node")

        interp_val = s.submit("sol(0.37, 0.63, 0.25)")
        exact_interp = (
            math.exp(-0.2 * math.pi**2 * 0.25) * math.sin(math.pi * 0.37) * math.sin(math.pi * 0.63)
        )
        self.assertAlmostEqual(float(interp_val.term), exact_interp, delta=5e-3)
        self.assertEqual(interp_val.trace["sample"], "interpolated")

        # Automatic ADI fallback on non-eigenmode polynomial initial profile x*(1-x)*y*(1-y).
        poly_rep = s.submit(
            """
            poly := pde(
                diff(u(x, y, t), t) = (1 / 10) * (diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2)),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/2)],
                [
                    u(0, y, t) = 0,
                    u(1, y, t) = 0,
                    u(x, 0, t) = 0,
                    u(x, 1, t) = 0,
                    u(x, y, 0) = x * (1 - x) * y * (1 - y)
                ]
            )
            solve(poly)
            """
        )
        self.assertEqual(poly_rep["termination"], "completed")
        self.assertEqual(poly_rep["trace"]["method"], "adi_crank_nicolson")
        # Independent Fourier series reference for x(1-x)y(1-y) at (1/2, 1/2, 1/2).
        ref = 0.0
        for m in (1, 3, 5, 7):
            for n in (1, 3, 5, 7):
                sign = (-1) ** ((m - 1) // 2 + (n - 1) // 2)
                ref += (
                    (64.0 / (math.pi**6 * m**3 * n**3))
                    * sign
                    * math.exp(-0.1 * (m * m + n * n) * math.pi**2 * 0.5)
                )
        got = float(s.submit("solve(poly).solution(1/2, 1/2, 1/2)").term)
        self.assertAlmostEqual(got, ref, delta=1e-3)

        # Mixed Dirichlet/Neumann ADI test: exact mode exp(-pi^2/2 * D * t) * sin(pi*x/2) * sin(pi*y/2).
        mixed = s.submit(
            """
            mix := pde(
                diff(u(x, y, t), t) = (1 / 10) * (diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2)),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/2)],
                [
                    u(0, y, t) = 0,
                    subst(diff(u(x, y, t), x), x = 1) = 0,
                    u(x, 0, t) = 0,
                    subst(diff(u(x, y, t), y), y = 1) = 0,
                    u(x, y, 0) = sin(pi * x / 2) * sin(pi * y / 2)
                ]
            )
            solve(mix, method: "crank_nicolson")
            """
        )
        self.assertEqual(mixed["termination"], "completed")
        self.assertEqual(
            mixed["trace"]["boundaries"], ("dirichlet", "neumann", "dirichlet", "neumann")
        )
        got_corner = float(
            s.submit('solve(mix, method: "crank_nicolson").solution(1, 1, 1/2)').term
        )
        exact_corner = math.exp(-0.1 * (math.pi**2 / 2.0) * 0.5)
        self.assertAlmostEqual(got_corner, exact_corner, delta=2e-3)

    def test_exact_2d_wave_membrane_and_zero_mode(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real, y: Real, t: Real, c: Real
            unknown u(x: Real, y: Real, t: Real): Real
            drum := assuming c > 0 {
                pde(
                    diff(u(x, y, t), t, 2) = c^2 * (diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2)),
                    u,
                    [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1)],
                    [
                        u(0, y, t) = 0,
                        u(1, y, t) = 0,
                        u(x, 0, t) = 0,
                        u(x, 1, t) = 0,
                        u(x, y, 0) = sin(pi * x) * sin(2 * pi * y),
                        subst(diff(u(x, y, t), t), t = 0) = sin(pi * x) * sin(pi * y)
                    ]
                )
            }
            solve(drum)
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["kind"], "symbolic")
        self.assertEqual(report["trace"]["method"], "2D separation of variables")
        diff_wave = s.submit(
            """
            sol_d := solve(drum).solution
            assuming x in interval(0, 1) and y in interval(0, 1) and t in interval(0, 1) and c > 0 {
                simplify(
                    sol_d(x, y, t)
                    - (cos(sqrt(5) * pi * c * t) * sin(pi * x) * sin(2 * pi * y)
                       + sin(sqrt(2) * pi * c * t) / (sqrt(2) * pi * c)
                       * sin(pi * x) * sin(pi * y))
                )
            }
            """
        )
        self.assertEqual(diff_wave.term, 0)

        # Pure Neumann zero-frequency mode: u(x,y,0) = 1, u_t(x,y,0) = 2 -> u = 1 + 2*t.
        drift = s.submit(
            """
            free := pde(
                diff(u(x, y, t), t, 2) = diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1)],
                [
                    subst(diff(u(x, y, t), x), x = 0) = 0,
                    subst(diff(u(x, y, t), x), x = 1) = 0,
                    subst(diff(u(x, y, t), y), y = 0) = 0,
                    subst(diff(u(x, y, t), y), y = 1) = 0,
                    u(x, y, 0) = 1,
                    subst(diff(u(x, y, t), t), t = 0) = 2
                ]
            )
            solve(free)
            """
        )
        self.assertEqual(drift["termination"], "completed")
        diff_drift = s.submit(
            """
            sol_f := solve(free).solution
            assuming x in interval(0, 1) and y in interval(0, 1) and t in interval(0, 1) {
                simplify(sol_f(x, y, t) - (1 + 2 * t))
            }
            """
        )
        self.assertEqual(diff_drift.term, 0)

    def test_2d_wave_leapfrog_numerical_and_cfl_guard(self):
        s = Session()
        report = s.submit(
            """
            symbol x: Real, y: Real, t: Real
            unknown u(x: Real, y: Real, t: Real): Real
            drum := pde(
                diff(u(x, y, t), t, 2) = diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/2)],
                [
                    u(0, y, t) = 0,
                    u(1, y, t) = 0,
                    u(x, 0, t) = 0,
                    u(x, 1, t) = 0,
                    u(x, y, 0) = sin(pi * x) * sin(pi * y),
                    subst(diff(u(x, y, t), t), t = 0) = 0
                ]
            )
            solve(drum, method: "leapfrog")
            """
        )
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["trace"]["method"], "leapfrog_2d")
        self.assertLess(report["trace"]["cfl"], 1.0)
        got = float(s.submit('solve(drum, method: "leapfrog").solution(1/2, 1/2, 1/2)').term)
        expected = math.cos(math.sqrt(2.0) * math.pi * 0.5)
        self.assertAlmostEqual(got, expected, delta=5e-3)

        # Step violating 2D CFL condition must be rejected.
        bad_cfl = s.submit('solve(drum, method: "leapfrog", step: 0.2)')
        self.assertEqual(bad_cfl["termination"], "unsupported")
        tiny = s.submit('solve(drum, method: "leapfrog", step: 1e-310)')
        self.assertEqual(tiny["termination"], "unsupported")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('solve(drum, method: "leapfrog", step: t)')

    def test_2d_pde_soundness_rejections_and_domain_guards(self):
        s = Session()
        s.submit(
            """
            symbol x: Real, y: Real, t: Real, z: Real
            unknown u(x: Real, y: Real, t: Real): Real
            poly := pde(
                diff(u(x, y, t), t) = diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/4)],
                [
                    u(0, y, t) = 0,
                    u(1, y, t) = 0,
                    u(x, 0, t) = 0,
                    u(x, 1, t) = 0,
                    u(x, y, 0) = x * (1 - x) * y * (1 - y)
                ]
            )
            """
        )
        # Exact mode and sympy backend must not silently approximate.
        self.assertEqual(s.submit("exact(solve(poly))")["termination"], "unsupported")
        self.assertEqual(s.submit('solve(poly, backend: "sympy")')["termination"], "unsupported")

        # Domain and symbolic-coordinate errors on numerical evaluator.
        s.submit("sol := solve(poly).solution")
        with self.assertRaises(FormaError) as out_dom:
            s.submit("sol(1.5, 0.5, 0.1)")
        self.assertEqual(out_dom.exception.code, "E_DOMAIN")
        with self.assertRaises(FormaError) as sym_err:
            s.submit("sol(z, 0.5, 0.1)")
        self.assertEqual(sym_err.exception.code, "E_ARG")

        # Negative diffusivity (backward heat) rejected.
        back_heat = s.submit(
            """
            bh := pde(
                diff(u(x, y, t), t) = -(diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2)),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/4)],
                [
                    u(0, y, t) = 0,
                    u(1, y, t) = 0,
                    u(x, 0, t) = 0,
                    u(x, 1, t) = 0,
                    u(x, y, 0) = x * (1 - x) * y * (1 - y)
                ]
            )
            solve(bh)
            """
        )
        self.assertEqual(back_heat["termination"], "unsupported")

        # Negative c^2 in wave equation rejected.
        bad_wave = s.submit(
            """
            bw := pde(
                diff(u(x, y, t), t, 2) = -(diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2)),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/4)],
                [
                    u(0, y, t) = 0,
                    u(1, y, t) = 0,
                    u(x, 0, t) = 0,
                    u(x, 1, t) = 0,
                    u(x, y, 0) = sin(pi * x) * sin(pi * y),
                    subst(diff(u(x, y, t), t), t = 0) = 0
                ]
            )
            solve(bw)
            """
        )
        self.assertEqual(bad_wave["termination"], "unsupported")

        # Incompatible corner/edge condition rejected.
        incompat = s.submit(
            """
            bad := pde(
                diff(u(x, y, t), t) = diff(u(x, y, t), x, 2) + diff(u(x, y, t), y, 2),
                u,
                [x in interval(0, 1), y in interval(0, 1), t in interval(0, 1/4)],
                [
                    u(0, y, t) = 1,
                    u(1, y, t) = 0,
                    u(x, 0, t) = 0,
                    u(x, 1, t) = 0,
                    u(x, y, 0) = 0
                ]
            )
            solve(bad)
            """
        )
        self.assertEqual(incompat["termination"], "unsupported")


if __name__ == "__main__":
    unittest.main()
