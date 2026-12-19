import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError


class ParabolicPdeTests(unittest.TestCase):
    def test_exact_forced_heat_duhamel_and_steady_polynomial_source(self):
        s = Session()
        # u_t = u_xx + sin(pi*x), u(0,t)=0, u(1,t)=0, u(x,0)=0
        # Exact solution: ((1 - exp(-pi^2*t)) / pi^2) * sin(pi*x).
        forced = s.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            rod := pde(
                diff(u(x, t), t) = diff(u(x, t), x, 2) + sin(pi * x),
                u,
                [x in interval(0, 1), t in interval(0, 1)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = 0]
            )
            exact(solve(rod))
            """
        )
        self.assertEqual(forced["termination"], "completed")
        self.assertEqual(forced["trace"]["kind"], "exact")
        s.submit("sol := solve(rod).solution")
        diff_f = s.submit(
            """
            assuming x in interval(0, 1) and t in interval(0, 1) {
                simplify(sol(x, t) - (1 - exp(-pi^2 * t)) / pi^2 * sin(pi * x))
            }
            """
        )
        self.assertEqual(diff_f.term, 0)

        # Constant source + steady polynomial + transient mode:
        # u_t = u_xx + 2, u(0,t)=0, u(1,t)=0, u(x,0) = x*(1-x) + sin(pi*x)
        # Exact solution: x*(1-x) + exp(-pi^2*t)*sin(pi*x).
        steady = s.submit(
            """
            bar := pde(
                diff(u(x, t), t) = diff(u(x, t), x, 2) + 2,
                u,
                [x in interval(0, 1), t in interval(0, 1)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = x * (1 - x) + sin(pi * x)]
            )
            exact(solve(bar))
            """
        )
        self.assertEqual(steady["termination"], "completed")
        s.submit("sol_b := solve(bar).solution")
        diff_b = s.submit(
            """
            assuming x in interval(0, 1) and t in interval(0, 1) {
                simplify(sol_b(x, t) - (x * (1 - x) + exp(-pi^2 * t) * sin(pi * x)))
            }
            """
        )
        self.assertEqual(diff_b.term, 0)

    def test_exact_parametric_reaction_diffusion_and_time_dependent_forcing(self):
        s = Session()
        # Parametric reaction-diffusion: u_t = D*u_xx - r*u, u(x,0)=sin(pi*x) -> exp(-(D*pi^2+r)*t)*sin(pi*x).
        react = s.submit(
            """
            symbol x: Real, t: Real, D: Real, r: Real
            unknown u(x: Real, t: Real): Real
            cable := assuming D > 0 and r > 0 {
                pde(
                    diff(u(x, t), t) = D * diff(u(x, t), x, 2) - r * u(x, t),
                    u,
                    [x in interval(0, 1), t in interval(0, 1)],
                    [u(0, t) = 0, u(1, t) = 0, u(x, 0) = sin(pi * x)]
                )
            }
            solve(cable)
            """
        )
        self.assertEqual(react["termination"], "completed")
        self.assertEqual(react["trace"]["kind"], "symbolic")
        s.submit("sc := solve(cable).solution")
        diff_c = s.submit(
            """
            assuming x in interval(0, 1) and t in interval(0, 1) and D > 0 and r > 0 {
                simplify(sc(x, t) - exp(-(D * pi^2 + r) * t) * sin(pi * x))
            }
            """
        )
        self.assertEqual(diff_c.term, 0)

        # Time-dependent source: u_t = u_xx - u + exp(-t)*sin(pi*x), u(x,0)=0
        # Modal ODE: a'(t) + (pi^2+1)*a(t) = exp(-t), a(0)=0 -> a(t) = (exp(-t) - exp(-(pi^2+1)*t)) / pi^2.
        t_forced = s.submit(
            """
            tf := pde(
                diff(u(x, t), t) = diff(u(x, t), x, 2) - u(x, t) + exp(-t) * sin(pi * x),
                u,
                [x in interval(0, 1), t in interval(0, 1)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = 0]
            )
            exact(solve(tf))
            """
        )
        self.assertEqual(t_forced["termination"], "completed")
        s.submit("st := solve(tf).solution")
        diff_t = s.submit(
            """
            assuming x in interval(0, 1) and t in interval(0, 1) {
                simplify(st(x, t) - (exp(-t) - exp(-(pi^2 + 1) * t)) / pi^2 * sin(pi * x))
            }
            """
        )
        self.assertEqual(diff_t.term, 0)

    def test_crank_nicolson_advection_diffusion_and_non_modal_forcing(self):
        s = Session()
        # Advection-diffusion benchmark with exact closed-form traveling-decaying mode:
        # u_t + v*u_x = D*u_xx with v=2, D=1:
        # Let u(x,t) = exp(x - (1 + pi^2)*t) * sin(pi*x).
        # Check: u_x = e^{...}(sin + pi*cos), u_xx = e^{...}((1-pi^2)*sin + 2*pi*cos)
        # u_t + 2*u_x - u_xx = e^{...}[-(1+pi^2)sin + 2*sin + 2*pi*cos - (1-pi^2)*sin - 2*pi*cos] = 0!
        adv = s.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            flow := pde(
                diff(u(x, t), t) + 2 * diff(u(x, t), x) = diff(u(x, t), x, 2),
                u,
                [x in interval(0, 1), t in interval(0, 1/5)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = exp(x) * sin(pi * x)]
            )
            solve(flow)
            """
        )
        self.assertEqual(adv["termination"], "completed")
        self.assertEqual(adv["trace"]["method"], "crank_nicolson")
        val = float(s.submit("solve(flow).solution(1/2, 1/5)").term)
        exact_val = math.exp(0.5 - (1.0 + math.pi**2) * 0.2) * math.sin(math.pi * 0.5)
        self.assertAlmostEqual(val, exact_val, delta=1e-3)

        # Non-modal constant forcing u_t = u_xx + 1, u(0,t)=0, u(1,t)=0, u(x,0)=0:
        # Exact Fourier series: x(1-x)/2 - (4/pi^3) * sum_{n odd} exp(-n^2*pi^2*t)/n^3 * sin(n*pi*x).
        non_modal = s.submit(
            """
            heat1 := pde(
                diff(u(x, t), t) = diff(u(x, t), x, 2) + 1,
                u,
                [x in interval(0, 1), t in interval(0, 1/2)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = 0]
            )
            solve(heat1)
            """
        )
        self.assertEqual(non_modal["termination"], "completed")
        self.assertEqual(non_modal["trace"]["method"], "crank_nicolson")
        got = float(s.submit("solve(heat1).solution(1/2, 1/2)").term)
        ref = 0.125 - (4.0 / math.pi**3) * sum(
            ((-1) ** ((n - 1) // 2)) * math.exp(-n * n * math.pi**2 * 0.5) / (n**3)
            for n in (1, 3, 5, 7)
        )
        self.assertAlmostEqual(got, ref, delta=1e-3)

    def test_forced_heat_uses_validated_time_grid(self):
        s = Session()
        s.submit("""
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            bar := pde(diff(u(x, t), t) = diff(u(x, t), x, 2) + 1, u,
                       [x in interval(0, 1), t in interval(0, 1)],
                       [u(0, t) = t, u(1, t) = t, u(x, 0) = 0])
        """)
        report = s.submit('r := solve(bar, method: "crank_nicolson", step: 3/10)\nr')
        self.assertEqual(report["trace"]["steps"], 4)
        self.assertEqual(report["trace"]["lastStep"].term * 10, 1)
        self.assertAlmostEqual(float(s.submit("r.solution(1/2, 19/20)").term), 0.95)
        tiny = s.submit('solve(bar, method: "crank_nicolson", step: 10^(-311))')
        self.assertEqual(tiny["termination"], "unsupported")

    def test_parabolic_soundness_rejections(self):
        s = Session()
        s.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            flow := pde(
                diff(u(x, t), t) + 2 * diff(u(x, t), x) = diff(u(x, t), x, 2),
                u,
                [x in interval(0, 1), t in interval(0, 1/5)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = exp(x) * sin(pi * x)]
            )
            """
        )
        # Exact mode and sympy backend reject non-closed-form advection-diffusion.
        self.assertEqual(s.submit("exact(solve(flow))")["termination"], "unsupported")
        self.assertEqual(s.submit('solve(flow, backend: "sympy")')["termination"], "unsupported")

        # Nonlinear reaction term u^2 rejected cleanly.
        nonlin = s.submit(
            """
            fisher := pde(
                diff(u(x, t), t) = diff(u(x, t), x, 2) + u(x, t)^2,
                u,
                [x in interval(0, 1), t in interval(0, 1)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = sin(pi * x)]
            )
            solve(fisher)
            """
        )
        self.assertEqual(nonlin["termination"], "unsupported")

        # Backward heat with source (D = -1 < 0) rejected cleanly.
        backward = s.submit(
            """
            back := pde(
                diff(u(x, t), t) = -diff(u(x, t), x, 2) + 1,
                u,
                [x in interval(0, 1), t in interval(0, 1)],
                [u(0, t) = 0, u(1, t) = 0, u(x, 0) = 0]
            )
            solve(back)
            """
        )
        self.assertEqual(backward["termination"], "unsupported")
        backward_mode = s.submit("""
            exact(solve(pde(diff(u(x, t), t) = -diff(u(x, t), x, 2) + u(x, t), u,
                            [x in interval(0, 1), t in interval(0, 1)],
                            [u(0, t) = 0, u(1, t) = 0, u(x, 0) = sin(pi*x)])))
        """)
        self.assertEqual(backward_mode["termination"], "unsupported")

        # Out-of-domain evaluation raises E_DOMAIN.
        s.submit("sf := solve(flow).solution")
        with self.assertRaises(FormaError) as err:
            s.submit("sf(1.5, 0.1)")
        self.assertEqual(err.exception.code, "E_DOMAIN")


if __name__ == "__main__":
    unittest.main()
