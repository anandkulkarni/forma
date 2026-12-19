import math
import unittest

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show

DECAY = """
symbol t: Real
unknown y(t: Real): Real
decay := ode(diff(y(t),t)=-2*y(t),y,t in interval(0,4),[y(0)=3])
"""

ROD = """
symbol x: Real, t: Real, k: Real
unknown u(x: Real,t: Real): Real
D(t,k) := k*(1+cos(t))/pi^2
rod := assuming k>0 {
    pde(diff(u(x,t),t)=D(t,k)*diff(u(x,t),x,2),u,
        [x in interval(0,1), t in interval(0,1)],
        [u(0,t)=0, u(1,t)=0, u(x,0)=sin(pi*x)])
}
"""


class DifferentialTests(unittest.TestCase):
    def test_differential_backend_is_binding(self):
        s = Session()
        s.submit(DECAY)
        self.assertEqual(s.submit('solve(decay,backend:"sympy").trace.backend'), "sympy")
        self.assertEqual(
            s.submit('solve(decay,method:"rk4",backend:"forma").trace.backend'), "forma"
        )
        s.submit(
            "symbol x:Real; unknown u(x:Real,t:Real):Real; "
            "p:=pde(diff(u(x,t),t)=diff(u(x,t),x,2),u,"
            "[x in interval(0,1),t in interval(0,1)],"
            "[u(0,t)=0,u(1,t)=0,u(x,0)=x*(1-x)])"
        )
        for problem, method in (("decay", "rk4"), ("p", "crank_nicolson")):
            with self.subTest(method=method):
                report = s.submit(f'solve({problem},method:"{method}",backend:"sympy")')
                self.assertEqual(report["termination"], "unsupported")
                self.assertNotIn("solution", report)
        # No finite eigenmode decomposition is available for this profile.
        self.assertEqual(s.submit('solve(p,backend:"sympy").termination'), "unsupported")
        self.assertEqual(s.submit("solve(p).trace.backend"), "forma")

    def test_unsupported_nonlocal_equation_and_nonlinear_diffusivity(self):
        # §§08–09. Neither the shifted function nor a solution-dependent
        # coefficient is available to the numerical steppers.
        for problem in (
            (
                "symbol t:Real; unknown y(t:Real):Real; "
                'solve(ode(diff(y(t),t)=y(t+1),y,t in interval(0,2),[y(0)=1]),method:"rk4")'
            ),
            (
                "symbol x:Real,t:Real; unknown u(x:Real,t:Real):Real; "
                "solve(pde(diff(u(x,t),t)=u(x,t)*diff(u(x,t),x,2),u,"
                "[x in interval(0,1),t in interval(0,1)],"
                '[u(0,t)=0,u(1,t)=0,u(x,0)=x*(1-x)]),method:"crank_nicolson")'
            ),
        ):
            with self.subTest(problem=problem):
                report = Session().submit(problem)
                self.assertEqual(report["termination"], "unsupported")
                self.assertNotIn("solution", report)

    def test_heat_precision_and_short_last_step(self):
        # §09. The linear steady state u(x,t)=x satisfies u_t=u_xx=0.
        s = Session()
        s.submit(
            "symbol x:Real,t:Real; unknown u(x:Real,t:Real):Real; "
            "p:=pde(diff(u(x,t),t)=diff(u(x,t),x,2),u,"
            "[x in interval(0,1),t in interval(0,1)],"
            "[u(0,t)=0,u(1,t)=1,u(x,0)=x]);"
            'a:=numeric(solve(p,method:"crank_nicolson",step:3/10),digits:40)'
        )
        self.assertEqual(s.submit("a.trace.nt"), 4)
        self.assertEqual(s.submit("a.trace.arithmetic"), "binary64")
        self.assertLessEqual(s.submit("a.trace.precision"), 16)
        self.assertEqual(s.submit("a.trace.requestedPrecision"), 40)
        self.assertAlmostEqual(float(s.submit("a.solution(1/2,1)").term), 0.5, places=12)

    def test_decay(self):
        s = Session()
        s.submit(DECAY + "a:=solve(decay)")
        self.assertEqual(show(s.submit("a.solution(0)")), "3")
        self.assertEqual(show(s.submit("a.solution(1)")), "3*exp(-2)")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(5)")

    def test_rk4(self):
        s = Session()
        s.submit(DECAY + 'a:=numeric(solve(decay,method:"rk4",step:3/100))')
        self.assertAlmostEqual(float(s.submit("a.solution(4)").term), 3 * math.exp(-8), delta=1e-8)
        self.assertEqual(s.submit("info(a.solution(4)).sample"), "node")
        self.assertEqual(s.submit("info(a.solution(1)).sample"), "interpolated")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('solve(decay,method:"rk4",step:0)')

    def test_heat_eigenmode(self):
        s = Session()
        s.submit(ROD + "a:=solve(rod)")
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(s.submit("a.trace.conditionsChecked"), 3)
        self.assertEqual(show(s.submit("a.solution(0,1)")), "0 where k > 0")
        self.assertEqual(show(s.submit("a.solution(1/2,0)")), "1 where k > 0")
        r = s.submit("numeric(solve(rod))")
        self.assertEqual(r["termination"], "unsupported")
        self.assertNotIn("solution", r)

    def test_missing_boundary(self):
        r = Session().submit(ROD.replace("u(1,t)=0,", "") + "solve(rod)")
        self.assertEqual(r["termination"], "unsupported")

    def test_higher_order_ode_symbolic_and_bvp(self):
        # Second-order harmonic oscillator IVP: y'' + y = 0, y(0) = 1, y'(0) = 0 => cos(t).
        s = Session()
        s.submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            ivp := ode(diff(y(t), t, 2) + y(t) = 0, y, t in interval(0, pi),
                       [y(0) = 1, subst(diff(y(t), t), t = 0) = 0])
            a := solve(ivp)
            """
        )
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(s.submit("a.trace.order"), 2)
        self.assertEqual(show(s.submit("a.solution(0)")), "1")
        self.assertEqual(show(s.submit("a.solution(pi)")), "-1")

        # Second-order boundary value problem: y'' + y = 0, y(0) = 0, y(pi/2) = 1 => sin(t).
        bvp = Session().submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            p := ode(diff(y(t), t, 2) + y(t) = 0, y, t in interval(0, pi), [y(0) = 0, y(pi/2) = 1])
            solve(p)
            """
        )
        self.assertEqual(bvp["termination"], "completed")
        self.assertEqual(bvp["residual"].term, 0)
        self.assertEqual(show(bvp["expression"]), "sin(t)")

        # Critically damped oscillator: y'' + 2*y' + y = 0, y(0) = 1, y'(0) = 1 => (2*t + 1)*exp(-t).
        damped = Session().submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            p := ode(diff(y(t), t, 2) + 2*diff(y(t), t) + y(t) = 0, y, t in interval(0, 2),
                     [y(0) = 1, subst(diff(y(t), t), t = 0) = 1])
            a := solve(p)
            a.solution(1)
            """
        )
        self.assertEqual(show(damped), "3*exp(-1)")

    def test_higher_order_ode_rk4(self):
        # RK4 via first-order system reduction for y'' + y = 0, y(0) = 1, y'(0) = 0.
        s = Session()
        s.submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            p := ode(diff(y(t), t, 2) + y(t) = 0, y, t in interval(0, 1),
                     [y(0) = 1, subst(diff(y(t), t), t = 0) = 0])
            a := numeric(solve(p, method: "rk4", step: 1/20))
            """
        )
        self.assertEqual(s.submit("a.trace.order"), 2)
        self.assertAlmostEqual(float(s.submit("a.solution(1)").term), math.cos(1.0), delta=1e-7)
        self.assertEqual(s.submit("info(a.solution(1)).sample"), "node")
        self.assertEqual(s.submit("info(a.solution(1/40)).sample"), "interpolated")
        # RK4 rejects BVPs without full start derivative initial conditions.
        bvp = Session().submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            p := ode(diff(y(t), t, 2) + y(t) = 0, y, t in interval(0, 1), [y(0) = 0, y(1) = 1])
            solve(p, method: "rk4", step: 1/10)
            """
        )
        self.assertEqual(bvp["termination"], "unsupported")

    def test_pde_multimode_and_steady_shift(self):
        # Two-mode Fourier superposition: u(x,0) = sin(pi*x) + (1/2)*sin(2*pi*x).
        s = Session()
        s.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            p := pde(diff(u(x, t), t) = diff(u(x, t), x, 2)/pi^2, u,
                     [x in interval(0, 1), t in interval(0, 1)],
                     [u(0, t) = 0, u(1, t) = 0, u(x, 0) = sin(pi*x) + (1/2)*sin(2*pi*x)])
            a := solve(p)
            """
        )
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(show(s.submit("a.solution(1/2, 1)")), "exp(-1)")
        self.assertAlmostEqual(
            float(s.submit("a.solution(1/4, 1)").term.evalf()),
            math.sin(math.pi / 4) * math.exp(-1) + 0.5 * math.exp(-4),
            places=12,
        )

        # Compatible nonhomogeneous constant Dirichlet ends with steady-state shift.
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            p := pde(diff(u(x, t), t) = diff(u(x, t), x, 2)/pi^2, u,
                     [x in interval(0, 1), t in interval(0, 1)],
                     [u(0, t) = 1, u(1, t) = 3, u(x, 0) = 1 + 2*x + sin(pi*x)])
            a := solve(p)
            """
        )
        self.assertEqual(s2.submit("a.residual").term, 0)
        self.assertEqual(show(s2.submit("a.solution(0, 1)")), "1")
        self.assertEqual(show(s2.submit("a.solution(1, 1)")), "3")
        self.assertEqual(show(s2.submit("a.solution(1/2, 1)")), "exp(-1) + 2")

    def test_pde_crank_nicolson_numerical(self):
        # Explicit Crank-Nicolson against exact heat-flow reference (Section 09: k=1 => ≈ 0.158584).
        s = Session()
        s.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            D(t) := (1 + cos(t))/pi^2
            p := pde(diff(u(x, t), t) = D(t)*diff(u(x, t), x, 2), u,
                     [x in interval(0, 1), t in interval(0, 1)],
                     [u(0, t) = 0, u(1, t) = 0, u(x, 0) = sin(pi*x)])
            a := numeric(solve(p, method: "crank_nicolson", step: 1/100))
            """
        )
        expected = math.exp(-(1.0 + math.sin(1.0)))
        self.assertAlmostEqual(float(s.submit("a.solution(1/2, 1)").term), expected, delta=5e-4)
        self.assertEqual(s.submit("a.trace.method"), "crank_nicolson")
        self.assertEqual(s.submit("a.trace.interpolant"), "bilinear")
        self.assertEqual(s.submit("info(a.solution(1/2, 1)).sample"), "node")
        self.assertEqual(s.submit("info(a.solution(1/3, 1/3)).sample"), "interpolated")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(2, 0)")
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            s.submit('exact(solve(p, method: "crank_nicolson"))')

        # Automatic numerical fallback for non-eigenmode smooth compatible profile u(x,0) = x*(1-x).
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            p := pde(diff(u(x, t), t) = diff(u(x, t), x, 2)/pi^2, u,
                     [x in interval(0, 1), t in interval(0, 1)],
                     [u(0, t) = 0, u(1, t) = 0, u(x, 0) = x*(1 - x)])
            """
        )
        # Under exact mode, fallback is forbidden.
        ex = s2.submit("exact(solve(p))")
        self.assertEqual(ex["termination"], "unsupported")
        # Under auto mode, falls back to Crank-Nicolson. Fourier series at (1/2, 1):
        # sum_{odd n} (8 / (n^3 pi^3)) * sin(n pi / 2) * exp(-n^2)
        fourier_ref = sum(
            (8.0 / ((n**3) * (math.pi**3))) * math.sin(n * math.pi / 2.0) * math.exp(-(n**2))
            for n in range(1, 20, 2)
        )
        num = s2.submit("a := solve(p); a")
        self.assertEqual(num["termination"], "completed")
        self.assertEqual(num["trace"]["method"], "crank_nicolson")
        self.assertAlmostEqual(float(s2.submit("a.solution(1/2, 1)").term), fourier_ref, delta=5e-4)

        # Negative diffusivity (backward heat equation) is rejected.
        bad = Session().submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            p := pde(diff(u(x, t), t) = -diff(u(x, t), x, 2), u,
                     [x in interval(0, 1), t in interval(0, 1)],
                     [u(0, t) = 0, u(1, t) = 0, u(x, 0) = x*(1 - x)])
            solve(p, method: "crank_nicolson")
            """
        )
        self.assertEqual(bad["termination"], "unsupported")

    def test_coupled_ode_systems_symbolic_and_rk4(self):
        # 1. Coupled harmonic oscillator: y' = z, z' = -y, y(0) = 0, z(0) = 1 => [sin(t), cos(t)].
        s = Session()
        s.submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            unknown z(t: Real): Real
            sys := ode([diff(y(t), t) = z(t), diff(z(t), t) = -y(t)], [y, z],
                       t in interval(0, pi), [y(0) = 0, z(0) = 1])
            a := solve(sys)
            """
        )
        self.assertEqual(s.submit("a.trace.method"), "dsolve_system")
        self.assertEqual(s.submit("a.trace.systemSize"), 2)
        self.assertEqual(show(s.submit("a.expression")), "[sin(t), cos(t)]")
        self.assertEqual(show(s.submit("a.solution(pi/2)")), "[1, 0]")
        self.assertEqual(show(s.submit("a.solutions.y(pi/2)")), "1")
        self.assertEqual(show(s.submit("a.solutions.z(pi)")), "-1")
        self.assertEqual(show(s.submit("a.residual")), "[0, 0]")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(4)")

        # 2. Coupled decay chain: y' = -y + z, z' = -2*z, y(0) = 1, z(0) = 2.
        s2 = Session()
        s2.submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            unknown z(t: Real): Real
            chain := ode([diff(y(t), t) = -y(t) + z(t), diff(z(t), t) = -2*z(t)], [y, z],
                         t in interval(0, 2), [y(0) = 1, z(0) = 2])
            num := numeric(solve(chain, method: "rk4", step: 1/50))
            """
        )
        pt = s2.submit("num.solution(1)")
        self.assertAlmostEqual(float(pt[0].term), 3 * math.exp(-1) - 2 * math.exp(-2), delta=1e-7)
        self.assertAlmostEqual(float(pt[1].term), 2 * math.exp(-2), delta=1e-7)
        self.assertAlmostEqual(
            float(s2.submit("num.solutions.z(1)").term), 2 * math.exp(-2), delta=1e-7
        )
        self.assertEqual(s2.submit("info(num.solutions.y(1)).sample"), "node")
        self.assertEqual(s2.submit("info(num.solutions.y(1/100)).sample"), "interpolated")

        # 3. Nonlinear Lotka-Volterra predator-prey system via RK4 conserves invariant H = x - ln x + y - ln y.
        lv = Session()
        lv.submit(
            """
            symbol t: Real
            unknown x(t: Real): Real
            unknown y(t: Real): Real
            prey := ode([diff(x(t), t) = x(t)*(1 - y(t)), diff(y(t), t) = y(t)*(x(t) - 1)], [x, y],
                        t in interval(0, 2), [x(0) = 2, y(0) = 1])
            r := numeric(solve(prey, method: "rk4", step: 1/50))
            """
        )
        end = lv.submit("r.solution(2)")
        xf, yf = float(end[0].term), float(end[1].term)
        h0 = 2.0 - math.log(2.0) + 1.0 - math.log(1.0)
        h1 = xf - math.log(xf) + yf - math.log(yf)
        self.assertAlmostEqual(h1, h0, delta=1e-6)

        # 4. Validation: missing IC, mismatched counts, and exact mode conflicts.
        bad = Session().submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            unknown z(t: Real): Real
            solve(ode([diff(y(t), t) = z(t), diff(z(t), t) = -y(t)], [y, z], t in interval(0, 1), [y(0) = 0]))
            """
        )
        self.assertEqual(bad["termination"], "unsupported")
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            lv.submit('exact(solve(prey, method: "rk4"))')

    def test_forced_system_component_order_and_mesh(self):
        # §08. Integrating z'=1 and y'=z gives z=1+t, y=t+t^2/2.
        # The declared order [z,y] differs from equation and initial data order.
        s = Session()
        s.submit(
            "symbol t:Real; unknown y(t:Real):Real; unknown z(t:Real):Real; "
            "p:=ode([diff(y(t),t)=z(t),diff(z(t),t)=1],[z,y],"
            "t in interval(0,1),[y(0)=0,z(0)=1]); a:=solve(p)"
        )
        self.assertEqual(show(s.submit("a.solution(1)")), "[2, 3/2]")
        self.assertEqual(show(s.submit("a.residual")), "[0, 0]")
        self.assertEqual(s.submit("a.trace.backend"), "sympy")
        s.submit('b:=numeric(solve(p,method:"rk4",step:3/10),digits:28)')
        self.assertEqual(s.submit("b.trace.nodes"), 5)
        self.assertEqual(s.submit("b.trace.backend"), "forma")
        self.assertEqual(s.submit("b.trace.precision"), 28)
        self.assertEqual(s.submit("b.trace.domain").hi, 1)
        self.assertEqual(s.submit("info(b.solutions.y(1)).sample"), "node")
        self.assertAlmostEqual(float(s.submit("b.solutions.y(1)").term), 1.5)
        self.assertAlmostEqual(float(s.submit("b.solution(19/20)[1]").term), 1.95)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("b.solutions.z(2)")

    def test_system_does_not_divide_by_singular_derivative_matrix(self):
        s = Session()
        s.submit("symbol t:Real, k:Real; unknown y(t:Real):Real; unknown z(t:Real):Real")
        for equation, method in (
            ("t*diff(y(t),t)=1", "rk4"),
            ("(2*t-1)*diff(y(t),t)=2*t-1", "rk4"),
            ("k*diff(y(t),t)=k", "auto"),
        ):
            with self.subTest(equation=equation):
                r = s.submit(
                    f"solve(ode([{equation},diff(z(t),t)=1],[y,z],"
                    f't in interval(0,1),[y(0)=0,z(0)=1]),method:"{method}")'
                )
                self.assertEqual(r["termination"], "unsupported")
                self.assertNotIn("solution", r)

    def test_heat_neumann_and_mixed_boundaries(self):
        # 1. Insulated rod (Neumann-Neumann): u_t = u_xx / pi^2, u_x(0,t)=0, u_x(1,t)=0,
        #    u(x,0) = 2 + cos(pi*x) => 2 + cos(pi*x)*exp(-t).
        s = Session()
        s.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            ins := pde(diff(u(x, t), t) = diff(u(x, t), x, 2) / pi^2, u,
                       [x in interval(0, 1), t in interval(0, 2)],
                       [subst(diff(u(x, t), x), x = 0) = 0,
                        subst(diff(u(x, t), x), x = 1) = 0,
                        u(x, 0) = 2 + cos(pi*x)])
            a := solve(ins)
            num := numeric(solve(ins, method: "crank_nicolson", step: 1/100))
            """
        )
        self.assertEqual(s.submit("a.trace.method"), "separation of variables")
        self.assertEqual(sp.simplify(s.submit("a.solution(0, 1)").term - (2 + sp.exp(-1))), 0)
        self.assertEqual(sp.simplify(s.submit("a.solution(1, 1)").term - (2 - sp.exp(-1))), 0)
        self.assertEqual(s.submit("num.trace.boundaries"), ("neumann", "neumann"))
        self.assertAlmostEqual(
            float(s.submit("num.solution(0, 1)").term), 2.0 + math.exp(-1.0), delta=5e-4
        )
        self.assertAlmostEqual(
            float(s.submit("num.solution(1, 1)").term), 2.0 - math.exp(-1.0), delta=5e-4
        )

        # 2. Mixed Dirichlet-Neumann: u(0,t) = 1, u_x(1,t) = 0, u(x,0) = 1 + sin(pi*x/2)
        #    => 1 + sin(pi*x/2)*exp(-t/4) when D = 1/pi^2.
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            mix := pde(diff(u(x, t), t) = diff(u(x, t), x, 2) / pi^2, u,
                       [x in interval(0, 1), t in interval(0, 2)],
                       [u(0, t) = 1,
                        subst(diff(u(x, t), x), x = 1) = 0,
                        u(x, 0) = 1 + sin(pi*x/2)])
            a := solve(mix)
            num := numeric(solve(mix, method: "crank_nicolson", step: 1/100))
            """
        )
        self.assertEqual(
            sp.simplify(s2.submit("a.solution(1, 2)").term - (1 + sp.exp(-sp.Rational(1, 2)))), 0
        )
        self.assertAlmostEqual(
            float(s2.submit("num.solution(1, 2)").term), 1.0 + math.exp(-0.5), delta=5e-4
        )
        # Incompatible Neumann corner derivative u_x(0,0) = 1 != 0 rejected.
        bad = s2.submit(
            """
            solve(pde(diff(u(x, t), t) = diff(u(x, t), x, 2), u,
                      [x in interval(0, 1), t in interval(0, 1)],
                      [subst(diff(u(x, t), x), x = 0) = 0,
                       subst(diff(u(x, t), x), x = 1) = 0,
                       u(x, 0) = x]))
            """
        )
        self.assertEqual(bad["termination"], "unsupported")

    def test_wave_equation_symbolic_and_leapfrog(self):
        # 1. Symbolic vibrating string with symbolic c > 0 and both displacement & velocity modes.
        s = Session()
        s.submit(
            """
            symbol x: Real, t: Real, c: Real
            unknown u(x: Real, t: Real): Real
            string := assuming c > 0 {
                pde(diff(u(x, t), t, 2) = c^2 * diff(u(x, t), x, 2), u,
                    [x in interval(0, 1), t in interval(0, 2)],
                    [u(0, t) = 0, u(1, t) = 0,
                     u(x, 0) = sin(pi*x),
                     subst(diff(u(x, t), t), t = 0) = sin(2*pi*x)])
            }
            a := solve(string)
            """
        )
        self.assertEqual(s.submit("a.trace.method"), "separation of variables")
        x_sym, t_sym, c_sym = s.env["x"].term, s.env["t"].term, s.env["c"].term
        expected = sp.sin(sp.pi * x_sym) * sp.cos(sp.pi * c_sym * t_sym) + sp.sin(
            2 * sp.pi * x_sym
        ) * sp.sin(2 * sp.pi * c_sym * t_sym) / (2 * sp.pi * c_sym)
        self.assertEqual(sp.simplify(s.submit("a.expression").term - expected), 0)

        # 2. Concrete wave equation solved numerically via leapfrog + CFL stability guard.
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            w := pde(diff(u(x, t), t, 2) = 4 * diff(u(x, t), x, 2), u,
                     [x in interval(0, 1), t in interval(0, 1)],
                     [u(0, t) = 0, u(1, t) = 0,
                      u(x, 0) = sin(pi*x),
                      subst(diff(u(x, t), t), t = 0) = 0])
            num := numeric(solve(w, method: "leapfrog", step: 1/200))
            """
        )
        # Exact solution: sin(pi*x)*cos(2*pi*t); at x=1/2, t=1/4 => 0, at t=1/2 => -1.
        self.assertEqual(s2.submit("num.trace.method"), "leapfrog")
        self.assertEqual(s2.submit("num.trace.backend"), "forma")
        self.assertLessEqual(s2.submit("num.trace.cfl"), 1.0)
        self.assertAlmostEqual(float(s2.submit("num.solution(1/2, 1/4)").term), 0.0, delta=2e-3)
        self.assertAlmostEqual(float(s2.submit("num.solution(1/2, 1/2)").term), -1.0, delta=3e-3)

        # CFL violation (c = 2, dx = 1/64, dt = 1/10 => cfl = 12.8 > 1) rejected cleanly.
        unstable = s2.submit('solve(w, method: "leapfrog", step: 1/10)')
        self.assertEqual(unstable["termination"], "unsupported")
        self.assertIn("CFL", unstable["diagnostics"])

        # Incompatible method/backend and exact mode conflict.
        self.assertEqual(
            s2.submit('solve(w, method: "crank_nicolson")')["termination"], "unsupported"
        )
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            s2.submit('exact(solve(w, method: "leapfrog"))')

        # Neumann wave equation: u_x(0,t)=0, u_x(1,t)=0, u(x,0)=cos(pi*x), u_t(x,0)=1
        # => cos(pi*x)*cos(pi*t) + t when c=1.
        s3 = Session()
        s3.submit(
            """
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            nw := pde(diff(u(x, t), t, 2) = diff(u(x, t), x, 2), u,
                      [x in interval(0, 1), t in interval(0, 1)],
                      [subst(diff(u(x, t), x), x = 0) = 0,
                       subst(diff(u(x, t), x), x = 1) = 0,
                       u(x, 0) = cos(pi*x),
                       subst(diff(u(x, t), t), t = 0) = 1])
            a := solve(nw)
            num := numeric(solve(nw, method: "leapfrog"))
            """
        )
        self.assertEqual(sp.simplify(s3.submit("a.solution(0, 1)").term), 0)  # -1 + 1 = 0
        self.assertAlmostEqual(float(s3.submit("num.solution(0, 1)").term), 0.0, delta=3e-3)

        # Unconstrained c with nonzero initial velocity stays unsupported (cannot divide by c=0),
        # and auto fallback on smooth non-eigenmode wave respects exact/backend controls.
        s4 = Session()
        s4.submit(
            """
            symbol x: Real, t: Real, c: Real
            unknown u(x: Real, t: Real): Real
            ambig := pde(diff(u(x, t), t, 2) = c^2 * diff(u(x, t), x, 2), u,
                         [x in interval(0, 1), t in interval(0, 1)],
                         [u(0, t) = 0, u(1, t) = 0,
                          u(x, 0) = 0, subst(diff(u(x, t), t), t = 0) = sin(pi*x)])
            plucked := pde(diff(u(x, t), t, 2) = diff(u(x, t), x, 2), u,
                           [x in interval(0, 1), t in interval(0, 1)],
                           [u(0, t) = 0, u(1, t) = 0,
                            u(x, 0) = x*(1 - x), subst(diff(u(x, t), t), t = 0) = 0])
            """
        )
        self.assertEqual(s4.submit("solve(ambig)")["termination"], "unsupported")
        self.assertEqual(s4.submit("exact(solve(plucked))")["termination"], "unsupported")
        self.assertEqual(
            s4.submit('solve(plucked, backend: "sympy")')["termination"], "unsupported"
        )
        self.assertEqual(
            s4.submit('solve(plucked, method: "leapfrog", backend: "sympy")')["termination"],
            "unsupported",
        )
        auto_w = s4.submit("w := solve(plucked); w")
        self.assertEqual(auto_w["termination"], "completed")
        self.assertEqual(auto_w["trace"]["method"], "leapfrog")
        # At t=1 (half period for c=1, L=1), odd extension gives u(x, 1) = -u(x, 0) = -x*(1-x).
        self.assertAlmostEqual(float(s4.submit("w.solution(1/2, 1)").term), -0.25, delta=3e-3)
        # A stable step can be larger than the automatic step.
        short_w = s4.submit('ws := solve(plucked, method: "leapfrog", step: 1/70); ws')
        self.assertEqual(short_w["termination"], "completed")
        self.assertAlmostEqual(float(s4.submit("ws.solution(1/2, 1)").term), -0.25, delta=3e-3)

    def test_pde_coefficient_bounds_between_samples(self):
        s = Session()
        s.submit("symbol x: Real, t: Real; unknown u(x: Real, t: Real): Real")

        def problem(coefficient, order=2):
            velocity = ", subst(diff(u(x,t),t),t=0)=0" if order == 2 else ""
            return f"""pde(diff(u(x,t),t,{order})=({coefficient})*diff(u(x,t),x,2),u,
                [x in interval(0,1), t in interval(0,1)],
                [u(0,t)=0, u(1,t)=0, u(x,0)=sin(pi*x){velocity}])"""

        # At every grid time k/100 the speed is 1, but halfway between times it is 3.
        s.submit("w := " + problem("1+8*sin(100*pi*t)^2"))
        rejected = s.submit('solve(w, method:"leapfrog", step:1/100)')
        self.assertEqual(rejected["termination"], "unsupported")
        self.assertIn("CFL", rejected["diagnostics"])
        trace = s.submit('solve(w, method:"leapfrog")')["trace"]
        self.assertGreaterEqual(trace["nt"], 384)
        self.assertLessEqual(trace["cfl"], 0.5 + 1e-12)
        mixed = s.submit(f'solve({problem("1+x*t")}, method:"leapfrog", step:1/100)')
        self.assertAlmostEqual(mixed["trace"]["cfl"], math.sqrt(2) * 64 / 100)

        for order, coefficient, method in (
            (2, "1-2*sin(100*pi*t)^2", "leapfrog"),
            (1, "1-2*cos(100*pi*t)^2", "crank_nicolson"),
        ):
            with self.subTest(method=method):
                result = s.submit(
                    f'solve({problem(coefficient, order)},method:"{method}",step:1/100)'
                )
                self.assertEqual(result["termination"], "unsupported")
                self.assertIn("nonnegative", result["diagnostics"])

    def test_wave_boundary_slopes_and_shortened_step(self):
        # u = x + 2*t has zero second derivatives. Both slopes are in the +x direction.
        s = Session()
        s.submit("""
            symbol x: Real, t: Real
            unknown u(x: Real, t: Real): Real
            w := pde(diff(u(x,t),t,2)=diff(u(x,t),x,2), u,
                     [x in interval(0,1), t in interval(0,1)],
                     [subst(diff(u(x,t),x),x=0)=1, subst(diff(u(x,t),x),x=1)=1,
                      u(x,0)=x, subst(diff(u(x,t),t),t=0)=2])
            a := solve(w)
            b := solve(w, method:"leapfrog", step:3/400)
        """)
        self.assertEqual(s.submit("b.trace.lastStep").term, sp.Rational(1, 400))
        for x in (0, 1):
            self.assertEqual(s.submit(f"a.solution({x},1)").term, x + 2)
            self.assertAlmostEqual(float(s.submit(f"b.solution({x},1)").term), x + 2)

    def test_pde_data_and_mesh_validation(self):
        s = Session()
        s.submit("symbol x: Real, t: Real; unknown u(x: Real, t: Real): Real")
        wave = """pde(diff(u(x,t),t,2)=numeric(1)*diff(u(x,t),x,2),u,
                     [x in interval(0,1),t in interval(0,1)],
                     [u(0,t)=0,u(1,t)=0,u(x,0)=sin(pi*x),subst(diff(u(x,t),t),t=0)=0])"""
        s.submit("w := " + wave)
        self.assertEqual(s.submit("solve(w)")["trace"]["kind"], "approximate")
        self.assertEqual(s.submit('solve(w,backend:"sympy")')["termination"], "unsupported")
        exact_wave = wave.replace("numeric(1)", "1")
        for bad in (
            exact_wave.replace("u(0,t)", "t*u(0,t)"),
            exact_wave.replace("t=0)=0", "t=0)=1"),
        ):
            self.assertEqual(s.submit(f"solve({bad})")["termination"], "unsupported")
        for order, method in ((1, "crank_nicolson"), (2, "leapfrog")):
            velocity = ", subst(diff(u(x,t),t),t=0)=0" if order == 2 else ""
            # The interval is nonempty but its 65 nodes round to only two binary64 values.
            result = s.submit(f"""solve(pde(diff(u(x,t),t,{order})=diff(u(x,t),x,2),u,
                     [x in interval(1e16,1e16+2), t in interval(0,1)],
                     [u(1e16,t)=0, u(1e16+2,t)=0, u(x,0)=0{velocity}]),method:"{method}")""")
            self.assertEqual(result["termination"], "unsupported")
            self.assertIn("binary64", result["diagnostics"])

    def test_laplace_equation_rectangle(self):
        # 1. Classic Laplace rectangle: u(x, 1) = sin(pi*x), other three sides 0.
        s = Session()
        s.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            lap := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = 0, u,
                       [x in interval(0, 1), y in interval(0, 1)],
                       [u(0, y) = 0, u(1, y) = 0, u(x, 0) = 0, u(x, 1) = sin(pi*x)])
            a := solve(lap)
            """
        )
        self.assertEqual(s.submit("a.trace.method"), "separation of variables")
        self.assertEqual(
            sp.simplify(
                s.submit("a.solution(1/2, 1/2)").term - sp.sinh(sp.pi / 2) / sp.sinh(sp.pi)
            ),
            0,
        )
        # Time-stepping methods rejected on Laplace.
        self.assertEqual(
            s.submit('solve(lap, method: "crank_nicolson")')["termination"], "unsupported"
        )
        self.assertEqual(s.submit('solve(lap, method: "leapfrog")')["termination"], "unsupported")

        # 2. Bilinear harmonic corner lifting + eigenmode superposition.
        s2 = Session()
        s2.submit(
            """
            symbol x: Real, y: Real
            unknown u(x: Real, y: Real): Real
            lifted := pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = 0, u,
                          [x in interval(0, 1), y in interval(0, 1)],
                          [u(0, y) = 1, u(1, y) = 1 + y,
                           u(x, 0) = 1, u(x, 1) = 1 + x + sin(pi*x)])
            a := solve(lifted)
            """
        )
        # Solution is 1 + x*y + sin(pi*x)*sinh(pi*y)/sinh(pi).
        self.assertEqual(
            sp.simplify(
                s2.submit("a.solution(1/2, 1/2)").term
                - (sp.Rational(5, 4) + sp.sinh(sp.pi / 2) / sp.sinh(sp.pi))
            ),
            0,
        )
        # Incompatible corner rejected.
        bad = s2.submit(
            """
            solve(pde(diff(u(x, y), x, 2) + diff(u(x, y), y, 2) = 0, u,
                      [x in interval(0, 1), y in interval(0, 1)],
                      [u(0, y) = 0, u(1, y) = 0, u(x, 0) = 1, u(x, 1) = 0]))
            """
        )
        self.assertEqual(bad["termination"], "unsupported")

    def test_ode_adaptive_rk45_scalar_higher_order_and_system(self):
        # 1. Scalar decay at high precision with cubic Hermite dense interpolation.
        s = Session()
        s.submit(
            DECAY
            + 'a := numeric(solve(decay, method: "rk45", atol: 1e-18, rtol: 1e-18), digits: 24)'
        )
        self.assertEqual(s.submit("a.trace.method"), "rk45")
        self.assertEqual(s.submit("a.trace.backend"), "forma")
        self.assertEqual(s.submit("a.trace.interpolant"), "cubic_hermite")
        self.assertEqual(s.submit("a.trace.precision"), 24)
        self.assertIsNone(s.submit("a.trace.error"))
        self.assertEqual(s.submit("info(a.solution(0)).sample"), "node")
        self.assertEqual(s.submit("info(a.solution(4)).sample"), "node")
        self.assertEqual(s.submit("info(a.solution(1)).sample"), "interpolated")
        exact_end = 3 * sp.exp(-8)
        exact_mid = 3 * sp.exp(-2)
        self.assertLess(abs(float(s.submit("a.solution(4)").term - exact_end)), 1e-15)
        self.assertLess(abs(float(s.submit("a.solution(1)").term - exact_mid)), 1e-12)

        # 2. Second-order harmonic oscillator y'' + y = 0 => cos(t).
        s2 = Session()
        s2.submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            osc := ode(diff(y(t), t, 2) + y(t) = 0, y, t in interval(0, pi),
                       [y(0) = 1, subst(diff(y(t), t), t = 0) = 0])
            b := numeric(solve(osc, method: "rk45", atol: 1e-11, rtol: 1e-11))
            """
        )
        self.assertEqual(s2.submit("b.trace.order"), 2)
        self.assertAlmostEqual(float(s2.submit("b.solution(pi)").term), -1.0, delta=1e-9)
        self.assertAlmostEqual(float(s2.submit("b.solution(1)").term), math.cos(1.0), delta=1e-9)

        # 3. Nonlinear Lotka-Volterra coupled system preserves Hamiltonian invariant H(x,y).
        lv = Session()
        lv.submit(
            """
            symbol t: Real
            unknown x(t: Real): Real
            unknown y(t: Real): Real
            prey := ode([diff(x(t), t) = x(t)*(1 - y(t)),
                         diff(y(t), t) = y(t)*(x(t) - 1)],
                        [x, y], t in interval(0, 4), [x(0) = 2, y(0) = 1])
            r := numeric(solve(prey, method: "rk45", atol: 1e-11, rtol: 1e-11))
            """
        )
        self.assertEqual(lv.submit("r.trace.systemSize"), 2)
        x4 = float(lv.submit("r.solutions.x(4)").term)
        y4 = float(lv.submit("r.solutions.y(4)").term)
        h0 = 2.0 - math.log(2.0) + 1.0 - math.log(1.0)
        h4 = x4 - math.log(x4) + y4 - math.log(y4)
        self.assertAlmostEqual(h4, h0, delta=1e-9)

        # 4. Blowup ODE y' = y^2, y(0) = 1 (pole at t = 1) does not return a bogus solution.
        blowup = Session().submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            p := ode(diff(y(t), t) = y(t)^2, y, t in interval(0, 2), [y(0) = 1])
            solve(p, method: "rk45", steps: 200)
            """
        )
        self.assertIn(blowup["termination"], ("unsupported", "limit"))
        self.assertNotIn("solution", blowup)

    def test_ode_implicit_trapezoidal_stiff_scalar_and_system(self):
        # 1. Stiff scalar ODE y' = -1000*(y - cos(t)) - sin(t), y(0) = 1 => y(t) = cos(t).
        # At step 1/20, h*lambda = -50 is far outside RK4 stability; trapezoidal is A-stable.
        s = Session()
        s.submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            stiff := ode(diff(y(t), t) = -1000*(y(t) - cos(t)) - sin(t), y,
                         t in interval(0, 1), [y(0) = 1])
            tr := numeric(solve(stiff, method: "trapezoidal", step: 1/20))
            tr2 := numeric(solve(stiff, method: "trapezoidal", step: 1/40))
            """
        )
        self.assertEqual(s.submit("tr.trace.method"), "trapezoidal")
        self.assertEqual(s.submit("tr.trace.interpolant"), "cubic_hermite")
        self.assertEqual(s.submit("tr.trace.nodes"), 21)
        self.assertEqual(s.submit("info(tr.solution(1)).sample"), "node")
        self.assertEqual(s.submit("info(tr.solution(1/3)).sample"), "interpolated")
        err1 = abs(float(s.submit("tr.solution(1)").term) - math.cos(1.0))
        err2 = abs(float(s.submit("tr2.solution(1)").term) - math.cos(1.0))
        self.assertLess(err1, 5e-4)
        self.assertLess(err2, err1 / 3.0)  # O(h^2) convergence

        # 2. Stiff coupled 2D linear system: y' = -y + 999*z, z' = -1000*z, y(0)=2, z(0)=1.
        # Exact solution: y(t) = 3*exp(-t) - exp(-1000*t), z(t) = exp(-1000*t).
        s2 = Session()
        s2.submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            unknown z(t: Real): Real
            stiffSys := ode([diff(y(t), t) = -y(t) + 999*z(t),
                             diff(z(t), t) = -1000*z(t)],
                            [y, z], t in interval(0, 1), [y(0) = 2, z(0) = 1])
            r := numeric(solve(stiffSys, method: "trapezoidal", step: 1/40))
            """
        )
        self.assertEqual(s2.submit("r.trace.systemSize"), 2)
        self.assertAlmostEqual(
            float(s2.submit("r.solutions.y(1)").term), 3.0 * math.exp(-1.0), delta=2e-3
        )
        self.assertLess(abs(float(s2.submit("r.solutions.z(1)").term)), 1e-2)

        # 3. Nonlinear stiff Riccati ODE y' = -50*(y^2 - 1), y(0) = 2 => coth(50*t + acoth(2)).
        ric = Session().submit(
            """
            symbol t: Real
            unknown y(t: Real): Real
            p := ode(diff(y(t), t) = -50*(y(t)^2 - 1), y, t in interval(0, 1), [y(0) = 2])
            r := numeric(solve(p, method: "trapezoidal", step: 1/40))
            r.solution(1)
            """
        )
        self.assertAlmostEqual(float(ric.term), 1.0, delta=1e-6)

    def test_ode_stepper_limits_validation_and_conflicts(self):
        s = Session()
        s.submit(DECAY)
        # Step limit termination returns limit without partial solution.
        for method, extra in (
            ("rk4", "step: 1/20, steps: 2"),
            ("rk45", "step: 1/100, steps: 2"),
            ("trapezoidal", "step: 1/20, steps: 2"),
        ):
            with self.subTest(method=method):
                r = s.submit(f'solve(decay, method: "{method}", {extra})')
                self.assertEqual(r["termination"], "limit")
                self.assertEqual(r["status"], "unknown")
                self.assertNotIn("solution", r)

        # Exact mode rejects numerical steppers.
        for method in ("rk45", "trapezoidal"):
            with self.subTest(method=method), self.assertRaisesRegex(FormaError, "E_MODE"):
                s.submit(f'exact(solve(decay, method: "{method}"))')

        # Invalid tolerances, step, and steps raise E_ARG.
        for bad in (
            'solve(decay, method: "rk45", atol: -1)',
            'solve(decay, method: "rk45", atol: 0, rtol: 0)',
            'solve(decay, method: "rk45", step: 0)',
            'solve(decay, method: "rk45", steps: 0)',
            'solve(decay, method: "trapezoidal", step: -1)',
            'solve(decay, method: "trapezoidal", atol: -1)',
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(FormaError, "E_ARG"):
                s.submit(bad)

        # Incompatible options, backend, singular leading coefficient and BVP stay unsupported.
        for src in (
            DECAY + 'solve(decay, method: "rk4", atol: 1e-6)',
            DECAY + 'solve(decay, method: "rk45", backend: "sympy")',
            DECAY + 'solve(decay, method: "trapezoidal", backend: "sympy")',
            (
                "symbol t: Real; unknown y(t: Real): Real; "
                "solve(ode((2*t - 1)*diff(y(t), t) = 2*t - 1, y, t in interval(0, 1), [y(0) = 0]), "
                'method: "rk45")'
            ),
            (
                "symbol t: Real; unknown y(t: Real): Real; "
                "solve(ode(diff(y(t), t, 2) + y(t) = 0, y, t in interval(0, 1), "
                '[y(0) = 0, y(1) = 1]), method: "rk45")'
            ),
        ):
            with self.subTest(src=src):
                r = Session().submit(src)
                self.assertEqual(r["termination"], "unsupported")
                self.assertNotIn("solution", r)
