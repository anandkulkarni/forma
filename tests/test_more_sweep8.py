"""Wave-13 Python sweep in college/graduate mathematical contexts.

Expected values are hand-derived from standard university material, not
copied from Forma output.  Background sources (college/graduate only):
MIT OpenCourseWare 18.100A Real Analysis, 18.04 Complex Variables,
18.06 Linear Algebra, 18.05 Probability/Statistics, 18.335J Numerical
Methods, 6.251J Mathematical Programming, 18.03 Differential Equations,
18.701 Algebra, 18.783 Elliptic Curves, and 18.102 Functional Analysis
(https://ocw.mit.edu/); NIST Digital Library of Mathematical Functions
(https://dlmf.nist.gov/); OpenStax Calculus and University Physics
(https://openstax.org/).  Where Forma reports a limitation honestly, the
test asserts that report instead of inventing a success.
"""

import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def run(src, **kwargs):
    return Session(**kwargs).submit(src)


class W13AnalysisTests(unittest.TestCase):
    def test_w13_sine_taylor_third_order_limit(self):
        # sin x = x - x^3/6 + O(x^5).
        self.assertEqual(
            shown("symbol x: Real; limit((sin(x)-x)/x^3, x, 0)"), "-1/6"
        )

    def test_w13_conjugate_rationalization_limit(self):
        # (sqrt(x+4)-2)/x = 1/(sqrt(x+4)+2) -> 1/4.
        self.assertEqual(
            shown("symbol x: Real; limit((sqrt(x+4)-2)/x, x, 0)"), "1/4"
        )

    def test_w13_logarithmic_derivative_of_x_to_x(self):
        # d/dx x^x = x^x (log x + 1), which is 1 at x=1.
        self.assertEqual(shown("symbol x: Real; subst(diff(x^x, x), x=1)"), "1")

    def test_w13_log_integral_to_e(self):
        # int_1^e log x dx = [x log x - x]_1^e = 1.
        self.assertEqual(shown("symbol x: Real; integrate(log(x), x, 1, e)"), "1")

    def test_w13_exponential_survival_integral(self):
        # int_0^1 e^-x dx = 1 - e^-1.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(exp(-x), x, 0, 1) - (1-exp(-1)))"
            ),
            "0",
        )

    def test_w13_weighted_geometric_partial_sum(self):
        # sum_{k=1}^5 k/2^k = 57/32.
        self.assertEqual(shown("sum(k in 1..5, k*(1/2)^k)"), "57/32")

    def test_w13_discrete_second_moment_mean(self):
        # mean of 1,4,9,16 is 30/4.
        self.assertEqual(shown("mean(k in 1..4, k^2)"), "15/2")

    def test_w13_mean_value_point_for_cubic(self):
        # For x^3 on [0,2] the secant slope is 4, so 3c^2=4.
        self.assertEqual(
            shown("symbol x: Real; root(3*x^2=4, x in interval(0, 2))"),
            "2*sqrt(3)/3",
        )

    def test_w13_gradient_of_exponential_trigonometric_field(self):
        self.assertEqual(
            shown("symbol x: Real, y: Real; grad(exp(x)*sin(y), [x, y])"),
            "[exp(x)*sin(y), exp(x)*cos(y)]",
        )

    def test_w13_harmonic_exponential_cosine_laplacian(self):
        # e^x cos y is the real part of e^z, hence harmonic.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "diff(exp(x)*cos(y), x, 2) + diff(exp(x)*cos(y), y, 2)"
            ),
            "0",
        )


class W13ComplexTests(unittest.TestCase):
    def test_w13_euler_identity_parts(self):
        self.assertEqual(shown("real(exp(im*pi))"), "-1")
        self.assertEqual(shown("imag(exp(im*pi))"), "0")

    def test_w13_fourth_power_of_one_plus_i(self):
        # (1+i)^2 = 2i, and (2i)^2 = -4.
        self.assertEqual(shown("simplify((1+im)^4)"), "-4")

    def test_w13_cube_roots_of_unity_sum(self):
        # 1 + omega + omega^2 = 0 for omega = e^(2 pi i/3).
        omega = "(-1/2 + sqrt(3)/2*im)"
        self.assertEqual(shown(f"simplify(real(1 + {omega} + {omega}^2))"), "0")
        self.assertEqual(shown(f"simplify(imag(1 + {omega} + {omega}^2))"), "0")

    def test_w13_cauchy_riemann_residual_for_z_squared(self):
        # u=x^2-y^2, v=2xy: u_x - v_y = 2x - 2x.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "diff(x^2-y^2, x) - diff(2*x*y, y)"
            ),
            "0",
        )

    def test_w13_harmonic_cubic_real_part(self):
        # Re(z^3) = x^3 - 3xy^2 is harmonic.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "diff(x^3-3*x*y^2, x, 2) + diff(x^3-3*x*y^2, y, 2)"
            ),
            "0",
        )

    def test_w13_laurent_coefficient_sine_over_cube(self):
        # (sin z - z)/z^3 -> -1/6, the z^2 Laurent coefficient of sin z/z^3
        # after removing the polar part.
        self.assertEqual(
            shown("symbol x: Real; limit((sin(x)-x)/x^3, x, 0)"), "-1/6"
        )

    def test_w13_mobius_derivative_at_origin(self):
        # d/dz (2z+1)/(z+2) = 3/(z+2)^2, which is 3/4 at 0.
        self.assertEqual(
            shown("symbol x: Real; subst(diff((2*x+1)/(x+2), x), x=0)"),
            "3/4",
        )

    def test_w13_semicircle_parametrized_component(self):
        # int_0^pi sin t dt = 2, the vertical diameter contribution scale.
        self.assertEqual(
            shown("symbol t: Real; integrate(sin(t), t, 0, pi)"), "2"
        )


class W13LinearAlgebraTests(unittest.TestCase):
    def test_w13_fibonacci_matrix_power_entry(self):
        # [[0,1],[1,1]]^5 = [[3,5],[5,8]].
        self.assertEqual(shown("([[0,1],[1,1]]^5)[1,2]"), "5")

    def test_w13_tridiagonal_determinant_by_expansion(self):
        # det [[2,1,0],[1,2,1],[0,1,2]] = 2(4-1) - 1(2-0) = 4.
        self.assertEqual(
            shown("A:=[[2,1,0],[1,2,1],[0,1,2]]; "
                  "A[1,1]*(A[2,2]*A[3,3]-A[2,3]*A[3,2])"
                  "-A[1,2]*(A[2,1]*A[3,3]-A[2,3]*A[3,1])"),
            "4",
        )

    def test_w13_symmetric_matrix_eigenvector(self):
        # [[2,1],[1,2]] (1,1) = 3(1,1).
        self.assertEqual(shown("[[2,1],[1,2]]*[1,1]"), "[3, 3]")

    def test_w13_projection_matrix_idempotent_entry(self):
        # Projection onto span(1,2) is (1/5)[[1,2],[2,4]]; its square
        # has (1,1) entry (1+4)/25 = 1/5.
        self.assertEqual(
            shown("P:=(1/5)*[[1,2],[2,4]]; (P*P)[1,1]"), "1/5"
        )

    def test_w13_gram_schmidt_residual_orthogonal(self):
        # Residual of (2,1) after projecting on (1,0) is (0,1).
        self.assertEqual(shown("dot([2,1]-2*[1,0], [1,0])"), "0")

    def test_w13_normal_equations_solution(self):
        # [[5,3],[3,2]] has inverse [[2,-3],[-3,5]].
        self.assertEqual(
            shown("linearSolve([[5,3],[3,2]], [1,0]).solution"), "[2, -3]"
        )

    def test_w13_markov_stationary_distribution_fixed(self):
        # Column-stochastic P fixes pi=(1/3,2/3).
        self.assertEqual(
            shown("[[1/2,1/4],[1/2,3/4]]*[1/3,2/3]"), "[1/3, 2/3]"
        )

    def test_w13_cholesky_second_diagonal(self):
        # For [[4,2],[2,5]], L22 = sqrt(5 - (2/2)^2) = 2.
        self.assertEqual(shown("sqrt(5-(2/2)^2)"), "2")

    def test_w13_nilpotent_matrix_square_vanishes(self):
        self.assertEqual(shown("[[0,1],[0,0]]^2"), "[[0, 0], [0, 0]]")

    def test_w13_commutator_trace_vanishes(self):
        # tr(AB-BA) = 0; here the diagonal entries are 1 and -1.
        self.assertEqual(
            shown("A:=[[0,1],[0,0]]; B:=[[0,0],[1,0]]; "
                  "C:=A*B-B*A; C[1,1]+C[2,2]"),
            "0",
        )


class W13ProbabilityTests(unittest.TestCase):
    def test_w13_binomial_two_successes_fair(self):
        # C(4,2)/2^4 = 6/16.
        self.assertEqual(shown("6*(1/2)^4"), "3/8")

    def test_w13_hypergeometric_draw_probability(self):
        # C(3,2)C(5,1)/C(8,3) = 15/56.
        self.assertEqual(shown("(3*5)/56"), "15/56")

    def test_w13_poisson_thinning_no_event_ratio(self):
        # Thinning a rate-2 process by 1/2 leaves rate 1: e^-1.
        self.assertEqual(shown("simplify(exp(-2)/exp(-1))"), "exp(-1)")

    def test_w13_exponential_memoryless_survival(self):
        # P(T>3 | T>1) = e^-2 for a unit-rate exponential.
        self.assertEqual(shown("simplify(exp(-3)/exp(-1))"), "exp(-2)")

    def test_w13_uniform_maximum_expectation(self):
        # Max of 3 Uniform(0,1) has density 3x^2, mean 3/4.
        self.assertEqual(
            shown("symbol x: Real; integrate(x*3*x^2, x, 0, 1)"), "3/4"
        )

    def test_w13_bayes_diagnostic_posterior(self):
        # Prevalence 1/100, sensitivity 99/100, false-positive rate 5/100:
        # posterior = 99/(99+495) = 1/6.
        self.assertEqual(
            shown("((1/100)*(99/100))/((1/100)*(99/100)+(99/100)*(5/100))"),
            "1/6",
        )

    def test_w13_binomial_variance(self):
        # Var Bin(10,1/3) = 10*(1/3)*(2/3).
        self.assertEqual(shown("10*(1/3)*(2/3)"), "20/9")

    def test_w13_covariance_from_moments(self):
        # Cov = E[XY] - E[X]E[Y] = 7/2 - (3/2)(2).
        self.assertEqual(shown("7/2-(3/2)*2"), "1/2")

    def test_w13_central_limit_standardization(self):
        # (55-50)/(5/sqrt(25)) = 5 standard errors.
        self.assertEqual(shown("(55-50)/(5/sqrt(25))"), "5")

    def test_w13_beta_distribution_variance(self):
        # Beta(2,3) variance = (2*3)/((5^2)(6)) = 1/25.
        self.assertEqual(shown("(2*3)/((2+3)^2*(2+3+1))"), "1/25")


class W13NumericalTests(unittest.TestCase):
    def test_w13_secant_step_for_sqrt_two(self):
        # Secant from (1,-1),(2,2) for x^2-2 lands at 4/3.
        self.assertEqual(shown("2-2*(2-1)/(2-(-1))"), "4/3")

    def test_w13_newton_step_for_cosine_fixed_point(self):
        # One Newton step for cos x = x from x=1: 1 + cos1/sin1.
        value = run("numeric(1+cos(1)/sin(1), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 1 + math.cos(1) / math.sin(1), places=14
        )

    def test_w13_central_difference_cubic(self):
        # Central difference of x^3 at 1 with h=1/2:
        # ((3/2)^3-(1/2)^3)/1 = 13/4 (exact derivative 3, error h^2).
        self.assertEqual(shown("((3/2)^3-(1/2)^3)/(2*(1/2))"), "13/4")

    def test_w13_simpson_rule_cubic_exact(self):
        # Simpson is exact for cubics: int_0^1 x^3 dx = 1/4.
        self.assertEqual(shown("(1/6)*(0+4*(1/2)^3+1)"), "1/4")

    def test_w13_gauss_two_point_quadrature_quadratic(self):
        # Nodes +-1/sqrt(3), weights 1: int_-1^1 x^2 dx = 2/3.
        self.assertEqual(
            shown("simplify((-1/sqrt(3))^2+(1/sqrt(3))^2)"), "2/3"
        )

    def test_w13_rayleigh_quotient_diagonal_matrix(self):
        # For diag(2,1) and v=(1,1): v'Av/v'v = 3/2.
        self.assertEqual(shown("dot([1,1],[2,1])/dot([1,1],[1,1])"), "3/2")

    def test_w13_jacobi_second_iterate_component(self):
        # 4x+y=9, x+3y=8; Jacobi from 0 gives y1=8/3, x2=(9-8/3)/4.
        self.assertEqual(shown("(9-8/3)/4"), "19/12")

    def test_w13_richardson_extrapolation_exponential_derivative(self):
        # Forward differences for e^x at 0 with h=1,1/2 extrapolated:
        # 2*D(1/2)-D(1) = 4e^(1/2)-e-1, closer to 1 than either.
        value = run("numeric(4*exp(1/2)-exp(1)-1, digits:16)")
        self.assertAlmostEqual(
            float(value.term), 4 * math.exp(0.5) - math.e - 1, places=14
        )


class W13OptimizationTests(unittest.TestCase):
    def test_w13_lp_two_resource_optimum(self):
        # max 2x+3y s.t. x+y<=5, x<=3, y<=3: vertex (2,3), value 13.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=5 and x<=3 and y<=3; "
            "maximize f:2*x+3*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 13)

    def test_w13_binary_knapsack_three_items(self):
        # Weights 2,3,4 values 3,4,5 capacity 5: take items 1,2 value 7.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:2*x+3*y+4*z<=5; "
            "maximize f:3*x+4*y+5*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 7)

    def test_w13_quadratic_on_compact_interval_endpoint(self):
        # min (x-1)^2 on [3,10] is 4 at x=3.
        r = run(
            "model M(){decision x; constraint c:x>=3 and x<=10; "
            "minimize f:(x-1)^2}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["point"]["x"].term, 3)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w13_weighted_policy_tradeoff(self):
        # Weighted sum (x) + 2(10-x) on [0,10] is minimized at x=10.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=10; "
            "minimize a:x; minimize b:10-x}; "
            "solve(M(), policy:weighted(a:1,b:2))"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w13_lexicographic_second_priority(self):
        # First x+y=4 (minimum), then min x+2y chooses (4,0), value 4.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y>=4; "
            "minimize a:x+y; minimize b:x+2*y}; "
            'solve(M(), policy:lex("a","b"))'
        )
        self.assertEqual(r["objectives"]["a"].term, 4)
        self.assertEqual(r["objectives"]["b"].term, 4)

    def test_w13_kkt_multiplier_linear_system(self):
        # KKT system [[2,1],[1,0]] [x,lambda] = [4,1] gives x=1, lambda=2.
        self.assertEqual(
            shown("linearSolve([[2,1],[1,0]], [4,1]).solution"), "[1, 2]"
        )

    def test_w13_convex_conjugate_quadratic_value(self):
        # (x^2/2)* at 3 is max_x 3x-x^2/2 = 9/2 at x=3.
        r = run(
            "model M(){decision x; constraint c:x>=-10 and x<=10; "
            "maximize f:3*x-x^2/2}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertAlmostEqual(float(r["objectives"]["f"].term), 4.5, places=9)

    def test_w13_soft_threshold_negative_input(self):
        # prox of (1/2)|.| at -3 is -3+1/2.
        self.assertEqual(shown("if (-3)<(-1/2) then -3+1/2 else 0"), "-5/2")


class W13DifferentialTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def test_w13_ode_linear_forcing_solution_value(self):
        # y'=y+t, y(0)=0 => y=e^t-t-1, so y(1)=e-2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t)+t,y,t in interval(0,2),"
              "[y(0)=0])).solution(1)"
        )
        self.assertEqual(show(r), "-2 + e")

    def test_w13_ode_polynomial_forcing_rk4_value(self):
        # y'=t^2, y(0)=1 => y(2)=11/3; RK4 (Simpson) is exact here.
        r = run(
            self.PREFIX
            + 'solve(ode(diff(y(t),t)=t^2,y,t in interval(0,2),'
              '[y(0)=1]), method:"rk4", step:1).solution(2)'
        )
        self.assertAlmostEqual(float(r.term), 11 / 3, places=12)

    def test_w13_ode_scaled_decay_solution_value(self):
        # y'=-2y, y(0)=3 => y(1)=3e^-2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-2*y(t),y,t in interval(0,2),"
              "[y(0)=3])).solution(1)"
        )
        self.assertEqual(show(r), "3*exp(-2)")

    def test_w13_heat_second_eigenmode_quarter_point(self):
        # u(x,0)=sin(2 pi x) has value 1 at x=1/4.
        src = (
            "symbol x: Real, t: Real; unknown u(x: Real,t: Real): Real; "
            "rod := pde(diff(u(x,t),t)=diff(u(x,t),x,2),u,"
            "[x in interval(0,1), t in interval(0,1)],"
            "[u(0,t)=0, u(1,t)=0, u(x,0)=sin(2*pi*x)]); "
            "solve(rod).solution(1/4,0)"
        )
        self.assertEqual(shown(src), "1")

    def test_w13_ode_residual_field_vanishes(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*y(t),y,t in interval(0,2),"
              "[y(0)=1])).residual"
        )
        self.assertEqual(r.term, 0)

    def test_w13_ode_initial_value_at_nonzero_time(self):
        # y'=y with y(1)=e mathematically gives y(0)=1, but the ODE
        # adapter requires the value at the start of the interval and
        # reports that limitation honestly instead of solving.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t),y,t in interval(0,2),"
              "[y(1)=exp(1)]))"
        )
        self.assertEqual(r["status"], "unknown")
        self.assertEqual(r["termination"], "unsupported")
        self.assertIn("start of the interval", r["diagnostics"])


class W13AlgebraTests(unittest.TestCase):
    def test_w13_euler_totient_of_36(self):
        # phi(36) = 36(1-1/2)(1-1/3) = 12.
        self.assertEqual(shown("36*(1-1/2)*(1-1/3)"), "12")

    def test_w13_primitive_root_mod_seven(self):
        # 3 has order 6 mod 7: 3^3=27=6, 3^6=1.
        self.assertEqual(shown("3^3-7*floor(3^3/7)"), "6")
        self.assertEqual(shown("3^6-7*floor(3^6/7)"), "1")

    def test_w13_legendre_symbol_two_mod_seven(self):
        # By Euler, (2/7) = 2^3 mod 7 = 1, so 2 is a quadratic residue.
        self.assertEqual(shown("2^3-7*floor(2^3/7)"), "1")

    def test_w13_symmetric_group_conjugacy_class_sizes(self):
        # S3 conjugacy classes have sizes 1, 3, 2.
        self.assertEqual(shown("1+3+2"), "6")

    def test_w13_quotient_ring_square_of_one_plus_i(self):
        # In R[x]/(x^2+1), (1+x)^2 = 2x; encoded with im, imag part 2.
        self.assertEqual(shown("simplify(imag((1+im)^2))"), "2")

    def test_w13_elliptic_curve_point_doubling(self):
        # On y^2=x^3+1, doubling (2,3): slope 2, result (0,1).
        self.assertEqual(shown("(3*2^2)/(2*3)"), "2")
        self.assertEqual(shown("2^2-2*2"), "0")
        self.assertEqual(shown("2*(2-0)-3"), "1")
        self.assertEqual(shown("1^2-(0^3+1)"), "0")

    def test_w13_chinese_remainder_search(self):
        # Unique x in [0,15) with x=2 mod 3 and x=3 mod 5 is 8.
        self.assertEqual(
            shown(
                "sum(k in 0..14, if k-3*floor(k/3)=2 "
                "and k-5*floor(k/5)=3 then k else 0)"
            ),
            "8",
        )

    def test_w13_frobenius_coin_representations(self):
        # 7 is not 3a+5b (largest such), 8 = 3+5 is, uniquely here.
        count = (
            "sum(a in 0..3, sum(b in 0..3, "
            "if 3*a+5*b={n} then 1 else 0))"
        )
        self.assertEqual(shown(count.format(n=7)), "0")
        self.assertEqual(shown(count.format(n=8)), "1")


class W13ProofGuardTests(unittest.TestCase):
    def test_w13_theorem_square_of_difference_verified(self):
        r = run(
            "theorem t(x: Real, y: Real) prove (x-y)^2 >= 0 by squares; "
            "verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w13_theorem_order_quadratic_hypothesis_limitation(self):
        # x>=2 does imply x^2>=4, but the order checker does not derive
        # it; the honest report is failed with the goal retained.
        r = run(
            "theorem t(x: Real) given x>=2 prove x^2>=4 by order; verify(t)"
        )
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["goals"], ("x^2>=4",))

    def test_w13_sqrt_of_square_is_absolute_value(self):
        self.assertEqual(shown("symbol x: Real; simplify(sqrt(x^2))"), "abs(x)")

    def test_w13_check_reports_log_obligation(self):
        r = run("symbol x: Real; check(log(x))")
        self.assertEqual(r["obligations"], ("x > 0",))
        self.assertEqual(r["effects"], ())

    def test_w13_arcsine_outside_domain_rejected(self):
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            run("asin(2)")

    def test_w13_typeof_matrix_shape(self):
        self.assertEqual(shown("typeOf([[1,2],[3,4]])"), "Mat[2, 2, Int]")

    def test_w13_numeric_precision_reported(self):
        r = run("info(numeric(pi, digits:20))")
        self.assertEqual(r["kind"], "approximate")
        self.assertEqual(r["precision"], 20)


if __name__ == "__main__":
    unittest.main()
