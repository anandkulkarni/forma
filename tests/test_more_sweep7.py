"""Wave-12 Python sweep in college/graduate mathematical contexts.

Expected values are hand-derived from standard university material, not
copied from Forma output.  Background sources (college/graduate only):
MIT OpenCourseWare 18.100A Real Analysis, 18.04 Complex Variables,
18.06 Linear Algebra, 18.05 Probability/Statistics, 18.335J Numerical
Methods, 6.251J Mathematical Programming, 18.03 Differential Equations,
18.701 Algebra, and 18.102 Functional Analysis
(https://ocw.mit.edu/); NIST Digital Library of Mathematical Functions
(https://dlmf.nist.gov/); OpenStax Calculus and University Physics
(https://openstax.org/).  Where Forma reports a limitation honestly, the
test asserts that report instead of inventing a success.
"""

import subprocess
import sys
import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def run(src, **kwargs):
    return Session(**kwargs).submit(src)


class GraduateAnalysisTests(unittest.TestCase):
    def test_grad_telescoping_series_partial_sum(self):
        # sum_{k=1}^{10} 1/(k(k+1)) = 1 - 1/11.
        self.assertEqual(shown("sum(k in 1..10, 1/(k*(k+1)))"), "10/11")

    def test_grad_entropy_limit_at_zero(self):
        # x log x -> 0 as x -> 0+ (the entropy density limit).
        self.assertEqual(
            shown('symbol x: Real; limit(x*log(x), x, 0, side: "right")'), "0"
        )

    def test_grad_exponential_taylor_remainder_limit(self):
        # (e^x - 1 - x)/x^2 -> 1/2, the second Taylor coefficient.
        self.assertEqual(
            shown("symbol x: Real; limit((exp(x)-1-x)/x^2, x, 0)"), "1/2"
        )

    def test_grad_removable_singularity_limit(self):
        self.assertEqual(
            shown("symbol x: Real; limit((x-2)/(x^2-4), x, 2)"), "1/4"
        )

    def test_grad_arctan_integral(self):
        # int_0^1 dx/(1+x^2) = arctan(1) = pi/4.
        self.assertEqual(
            shown("symbol x: Real; integrate(1/(1+x^2), x, 0, 1)"), "pi/4"
        )

    def test_grad_exponential_moment_integral(self):
        # int_0^1 x e^-x dx = 1 - 2/e by parts.
        self.assertEqual(
            shown("symbol x: Real; simplify(integrate(x*exp(-x), x, 0, 1) - (1-2*exp(-1)))"),
            "0",
        )

    def test_grad_log_sine_derivative(self):
        self.assertEqual(
            shown("symbol x: Real; diff(log(sin(x)), x)"),
            "cos(x)/sin(x) where sin(x) > 0 and sin(x) != 0",
        )

    def test_grad_inverse_trig_derivative_value(self):
        # d/dx arctan x at x=1 is 1/(1+1).
        self.assertEqual(
            shown("symbol x: Real; subst(diff(atan(x), x), x=1)"), "1/2"
        )


class GraduateComplexTests(unittest.TestCase):
    def test_grad_complex_quotient_parts(self):
        # (3+4i)/(1+i) = (7+i)/2.
        self.assertEqual(shown("real((3+4*im)/(1+im))"), "7/2")
        self.assertEqual(shown("imag((3+4*im)/(1+im))"), "1/2")

    def test_grad_conjugate_modulus_squared(self):
        self.assertEqual(shown("simplify(conjugate(2-3*im)*(2-3*im))"), "13")

    def test_grad_harmonic_polynomial_laplacian(self):
        # Re(z^2) = x^2-y^2 is harmonic.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "diff(x^2-y^2, x, 2) + diff(x^2-y^2, y, 2)"
            ),
            "0",
        )

    def test_grad_contour_quarter_circle_integral(self):
        # int_0^{pi/2} cos t dt = 1, a parametrized contour component.
        self.assertEqual(
            shown("symbol t: Real; integrate(cos(t), t, 0, pi/2)"), "1"
        )

    def test_grad_mobius_fixed_point_equation(self):
        # z = (2z+1)/(z+2) gives z^2=1.
        self.assertEqual(
            shown("symbol z: Real; solve(z=(2*z+1)/(z+2), z).values"),
            "set(-1, 1)",
        )

    def test_grad_residue_simple_pole_limit(self):
        # Res_{z=2} 1/(z-2) via the real-variable limit analogue.
        self.assertEqual(
            shown("symbol x: Real; limit((x-2)/(x-2), x, 2)"), "1"
        )


class GraduateLinearAlgebraTests(unittest.TestCase):
    def test_grad_symmetric_matrix_square(self):
        self.assertEqual(
            shown("[[2,1],[1,2]]*[[2,1],[1,2]]"), "[[5, 4], [4, 5]]"
        )

    def test_grad_linear_system_solution_vector(self):
        self.assertEqual(
            shown("linearSolve([[2,1],[1,3]], [5,10]).solution"), "[1, 3]"
        )

    def test_grad_inner_product_signs(self):
        self.assertEqual(shown("dot([1,2,3], [4,-1,2])"), "8")

    def test_grad_transpose_rectangular(self):
        self.assertEqual(
            shown("transpose([[1,2,3],[4,5,6]])"), "[[1, 4], [2, 5], [3, 6]]"
        )

    def test_grad_adjoint_complex_matrix(self):
        self.assertEqual(
            shown("adjoint([[1,im],[0,2]])"), "[[1, 0], [-im, 2]]"
        )

    def test_grad_quadratic_form_gradient(self):
        self.assertEqual(
            shown("symbol x: Real, y: Real; grad(x^2+2*x*y+3*y^2, [x,y])"),
            "[2*x + 2*y, 2*x + 6*y]",
        )

    def test_grad_quadratic_form_hessian(self):
        self.assertEqual(
            shown("symbol x: Real, y: Real; hessian(x^2+2*x*y+3*y^2, [x,y])"),
            "[[2, 2], [2, 6]]",
        )

    def test_grad_jacobian_nonlinear_map(self):
        self.assertEqual(
            shown("symbol x: Real, y: Real; jacobian([x*y, x^2-y], [x,y])"),
            "[[y, x], [2*x, -1]]",
        )


class GraduateProbabilityStatisticsTests(unittest.TestCase):
    def test_grad_markov_transition_first_column(self):
        self.assertEqual(
            shown("[[1/2,1/2],[1/4,3/4]]*[1,0]"), "[1/2, 1/4]"
        )

    def test_grad_truncated_geometric_expectation_sum(self):
        # sum_{k=0}^4 k/2^k = 13/8.
        self.assertEqual(shown("sum(k in 0..4, k*(1/2)^k)"), "13/8")

    def test_grad_uniform_discrete_variance(self):
        # Uniform on {0,1,2,3}: variance 5/4.
        self.assertEqual(shown("sum(k in 0..3, (k-3/2)^2*(1/4))"), "5/4")

    def test_grad_poisson_probability_factor(self):
        # P(N=3) for rate 2 is e^-2 * 2^3/3!.
        self.assertEqual(shown("exp(-2)*2^3/6"), "4*exp(-2)/3")

    def test_grad_bayes_posterior_odds_example(self):
        self.assertEqual(
            shown("(3/10*2/5)/((3/10*2/5)+(7/10*1/5))"), "6/13"
        )

    def test_grad_exponential_score_function(self):
        # Log-likelihood derivative for an exponential rate model.
        self.assertEqual(
            shown("symbol t: Real; diff(log(t), t)"), "1/t where t > 0 and t != 0"
        )

    def test_grad_fisher_information_exponential(self):
        # -d^2/dt^2 (-log t) at t=2 is 1/4 in this parametrization.
        self.assertEqual(
            shown("symbol t: Real; subst(diff(-log(t), t, 2), t=2)"), "1/4"
        )

    def test_grad_beta_posterior_mean(self):
        # Beta(2,3) prior with 7 successes, 3 failures -> mean 9/15.
        self.assertEqual(shown("(2+7)/(2+3+7+3)"), "3/5")


class GraduateNumericalTests(unittest.TestCase):
    def test_grad_newton_step_sqrt_two(self):
        # One Newton step from 3/2 for sqrt(2): (3/2 + 4/3)/2 = 17/12.
        self.assertEqual(shown("(3/2 + 2/(3/2))/2"), "17/12")

    def test_grad_trapezoid_rule_quadratic(self):
        # Trapezoid on [0,1] for x^2 with h=1/2 gives 3/8.
        self.assertEqual(shown("(1/2)*(0/2 + 1/4 + 1/2)"), "3/8")

    def test_grad_simpson_rule_quadratic_exact(self):
        # Simpson is exact for quadratics: int_0^1 x^2 dx = 1/3.
        self.assertEqual(shown("(1/6)*(0 + 4*(1/4) + 1)"), "1/3")

    def test_grad_rk4_step_decay_polynomial(self):
        # RK4 amplification for y'=-y, h=1: 1-1+1/2-1/6+1/24 = 3/8.
        self.assertEqual(shown("1-1+1/2-1/6+1/24"), "3/8")

    def test_grad_condition_number_diagonal(self):
        # diag(2, 1/2) has 2-norm condition number 4.
        self.assertEqual(shown("2/(1/2)"), "4")

    def test_grad_bisection_interval_halving(self):
        self.assertEqual(shown("(1/2)^10"), "1/1024")


class GraduateOptimizationTests(unittest.TestCase):
    def test_grad_lp_vertex_optimum(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=4; maximize f:3*x+2*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 12)

    def test_grad_integer_program_rounds_up(self):
        r = run(
            "model M(){decision x:Int; constraint c:2*x>=3; minimize f:x}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 2)

    def test_grad_binary_selection_model(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "constraint c:x+y<=1; maximize f:5*x+3*y}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 5)

    def test_grad_soft_threshold_proximal_value(self):
        # prox of lambda|.| at 3 with lambda=1/2 is 5/2.
        self.assertEqual(shown("3-1/2"), "5/2")

    def test_grad_projection_onto_simplex_component(self):
        # Projection of (2,0) onto the unit simplex is (1,0).
        self.assertEqual(shown("if 2-1>0 then 2-1 else 0"), "1")

    def test_grad_gradient_descent_quadratic_model(self):
        r = run(
            'model M(){decision x; minimize f:(x-3)^2}; '
            'solve(M(), method:"gradient_descent", steps:500, rate:0.1)'
        )
        self.assertAlmostEqual(float(r["point"]["x"].term), 3.0, places=6)

    def test_grad_lexicographic_policy_priority(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=10; "
            "minimize a:x; minimize b:10-x}; "
            'solve(M(), policy:lex("a","b"))'
        )
        self.assertEqual(r["objectives"]["a"].term, 0)


class GraduateDifferentialTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def test_grad_ode_exponential_growth_value(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*y(t),y,t in interval(0,2),[y(0)=1])).solution(1)"
        )
        self.assertEqual(show(r), "exp(2)")

    def test_grad_ode_constant_forcing_value(self):
        # y'=3, y(0)=1 => y(2)=7.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=3,y,t in interval(0,3),[y(0)=1])).solution(2)"
        )
        self.assertEqual(r.term, 7)

    def test_grad_ode_cosine_forcing_value(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=cos(t),y,t in interval(0,3),[y(0)=0])).solution(1)"
        )
        self.assertEqual(show(r), "sin(1)")

    def test_grad_ode_outside_interval_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run(
                self.PREFIX
                + "solve(ode(diff(y(t),t)=-y(t),y,t in interval(0,1),[y(0)=1])).solution(2)"
            )

    def test_grad_heat_eigenmode_midpoint_initial(self):
        src = (
            "symbol x: Real, t: Real; unknown u(x: Real,t: Real): Real; "
            "rod := pde(diff(u(x,t),t)=diff(u(x,t),x,2),u,"
            "[x in interval(0,1), t in interval(0,1)],"
            "[u(0,t)=0, u(1,t)=0, u(x,0)=sin(pi*x)]); "
            "solve(rod).solution(1/2,0)"
        )
        self.assertEqual(shown(src), "1")

    def test_grad_heat_eigenmode_residual_zero(self):
        src = (
            "symbol x: Real, t: Real; unknown u(x: Real,t: Real): Real; "
            "rod := pde(diff(u(x,t),t)=diff(u(x,t),x,2),u,"
            "[x in interval(0,1), t in interval(0,1)],"
            "[u(0,t)=0, u(1,t)=0, u(x,0)=sin(pi*x)]); "
            "solve(rod).residual"
        )
        self.assertEqual(run(src).term, 0)


class GraduateAlgebraTests(unittest.TestCase):
    def test_grad_modular_inverse_check(self):
        # 3*4 = 12 = 1 mod 11.
        self.assertEqual(shown("3*4-11*floor(3*4/11)"), "1")

    def test_grad_rsa_toy_encryption(self):
        # 42^7 mod 187 = 15 (classic textbook-size RSA example).
        self.assertEqual(shown("42^7-187*floor(42^7/187)"), "15")

    def test_grad_diffie_hellman_shared_secret(self):
        # p=23, g=5: public values 8 and 19 give shared secret 2.
        self.assertEqual(shown("19^6-23*floor(19^6/23)"), "2")

    def test_grad_elliptic_curve_point_membership(self):
        # (3,5) lies on y^2 = x^3 - 2.
        self.assertEqual(shown("5^2-(3^3-2)"), "0")

    def test_grad_elliptic_curve_discriminant(self):
        # Delta = -16(4A^3+27B^2); A=0, B=1 gives -432.
        self.assertEqual(shown("-16*(4*0^3+27*1^2)"), "-432")

    def test_grad_polynomial_factor_quartic(self):
        self.assertEqual(
            shown("symbol x: Real; factor(x^4-5*x^2+4)"),
            "(x - 2)*(x - 1)*(x + 1)*(x + 2)",
        )

    def test_grad_binomial_expansion_quartic(self):
        self.assertEqual(
            shown("symbol x: Real; expand((x-1)^4)"),
            "x^4 - 4*x^3 + 6*x^2 - 4*x + 1",
        )


class GraduateAppliedTests(unittest.TestCase):
    def test_grad_euler_characteristic_torus(self):
        # A torus triangulation with V=7, E=21, F=14 has chi=0.
        self.assertEqual(shown("7-21+14"), "0")

    def test_grad_sphere_gaussian_curvature(self):
        # K = 1/R^2; R=2 gives 1/4.
        self.assertEqual(shown("1/2^2"), "1/4")

    def test_grad_l2_norm_integral(self):
        # int_0^1 x^2 dx = 1/3, the squared L2 norm of x.
        self.assertEqual(shown("symbol x: Real; integrate(x^2, x, 0, 1)"), "1/3")

    def test_grad_inner_product_polynomials(self):
        # <x, x^2> on [0,1] = int x^3 = 1/4.
        self.assertEqual(shown("symbol x: Real; integrate(x^3, x, 0, 1)"), "1/4")

    def test_grad_entropy_fair_coin_bits(self):
        # Binary entropy at p=1/2 is one bit.
        self.assertEqual(
            shown("simplify(-(1/2)*log(1/2)/log(2)-(1/2)*log(1/2)/log(2))"),
            "1",
        )

    def test_grad_softmax_equal_logits(self):
        self.assertEqual(shown("exp(0)/(exp(0)+exp(0)+exp(0))"), "1/3")

    def test_grad_lorentz_gamma_pythagorean_beta(self):
        # beta=3/5 gives gamma=5/4.
        self.assertEqual(shown("1/sqrt(1-(3/5)^2)"), "5/4")

    def test_grad_quantum_box_ground_energy_factor(self):
        # E1 proportional to pi^2/2 in units hbar=m=L=1.
        self.assertEqual(shown("simplify(pi^2/2-pi^2/2)"), "0")

    def test_grad_control_dc_gain(self):
        # Transfer function 2/(s+4) has DC gain 1/2.
        self.assertEqual(shown("2/(0+4)"), "1/2")


class GraduateEvidenceAndInterfaceTests(unittest.TestCase):
    def test_grad_proof_ring_identity_cubic(self):
        r = run(
            "theorem t(x:Real) prove (x+1)^3=x^3+3*x^2+3*x+1 by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_grad_proof_nonnegative_sum_squares(self):
        r = run(
            "theorem t(x:Real,y:Real) prove x^2+2*y^2>=0 by nonnegative; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_grad_proof_order_hypothesis_scaling(self):
        r = run("theorem t(x:Real) given x<=5 prove 3*x<=15 by order; verify(t)")
        self.assertEqual(r["status"], "verified")

    def test_grad_guard_conditions_quotient(self):
        self.assertEqual(
            shown("symbol x: Real; conditions(simplify(x/x))"), "x != 0"
        )

    def test_grad_sqrt_square_absolute_value(self):
        self.assertEqual(shown("symbol x: Real; simplify(sqrt(x^2))"), "abs(x)")

    def test_grad_assumption_discharges_sqrt_square(self):
        self.assertEqual(
            shown("symbol x: Real; assuming x>=0 {simplify(sqrt(x^2))}"),
            "x where x >= 0",
        )

    def test_grad_numeric_precision_report(self):
        r = run("info(numeric(pi, digits:20))")
        self.assertEqual(r["kind"], "approximate")
        self.assertEqual(r["precision"], 20)

    def test_grad_plot_kind_and_domain_count(self):
        fig = run("symbol x: Real; plot(sin(x), x in interval(0, pi))")
        self.assertEqual(fig.kind, "plot")
        self.assertEqual(len(fig.domains), 1)

    def test_grad_cli_evaluates_graduate_integral(self):
        p = subprocess.run(
            [sys.executable, "-m", "forma", "run", "-e",
             "symbol x: Real; integrate(x^2, x, 0, 1)"],
            check=False,
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("1/3", p.stdout)

    def test_grad_domain_error_real_log_negative(self):
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            Session().submit("log(-1)")


if __name__ == "__main__":
    unittest.main()
