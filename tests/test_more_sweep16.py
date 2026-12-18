"""Wave-21 Python sweep in college/graduate mathematical contexts.

Expected values are hand-derived from standard university material, not
copied from Forma output.  Background sources (college/graduate only):
MIT OpenCourseWare 18.100A Real Analysis, 18.04 Complex Variables,
18.06 Linear Algebra, 18.05/18.443 Probability and Statistics,
6.441 Information Theory, 18.335J Numerical Methods, 6.251J
Mathematical Programming, 18.03 Differential Equations, 18.701
Algebra, and 18.783 Elliptic Curves (https://ocw.mit.edu/); NIST
Digital Library of Mathematical Functions (https://dlmf.nist.gov/).
"""

import math
import unittest

from forma.runtime import Session
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def run(src, **kwargs):
    return Session(**kwargs).submit(src)


class W21AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w21_cosine_taylor_sixth_order_limit(self):
        # cos x = 1 - x^2/2 + x^4/24 - x^6/720 + O(x^8).
        self.assertShown(
            "symbol x: Real; "
            "limit((cos(x)-1+x^2/2-x^4/24)/x^6, x, 0)",
            "-1/720",
        )

    def test_w21_quadruple_rate_exponential_taylor_limit(self):
        # e^(4x) = 1 + 4x + 8x^2 + 32x^3/3 + O(x^4).
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(4*x)-1-4*x-8*x^2)/x^3, x, 0)",
            "32/3",
        )

    def test_w21_quadratic_exponential_moment_unit_interval(self):
        # int_0^1 x^2 e^-x dx = 2 - 5/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^2*exp(-x), x, 0, 1)-(2-5/e))",
            "0",
        )

    def test_w21_sine_fourth_half_period_integral(self):
        # Mean of sin^4 over [0,pi] is 3/8.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^4, x, 0, pi)-3*pi/8)",
            "0",
        )

    def test_w21_cosine_squared_quarter_period_integral(self):
        # Mean of cos^2 over [0,pi/2] is 1/2.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^2, x, 0, pi/2)-pi/4)",
            "0",
        )

    def test_w21_arctangent_integral_sqrt_three(self):
        # int_0^sqrt(3) dx/(1+x^2) = atan(sqrt(3)) = pi/3.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(1+x^2), x, 0, sqrt(3))-pi/3)",
            "0",
        )

    def test_w21_triple_arctangent_derivative_at_third(self):
        # d/dx atan(3x) = 3/(1+9x^2), hence 3/2 at x=1/3.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(3*x), x), x=1/3)",
            "3/2",
        )

    def test_w21_quadruple_angle_sine_second_derivative(self):
        # (sin 4x)'' = -16 sin 4x, which is -16 at x=pi/8.
        self.assertShown(
            "symbol x: Real; subst(diff(sin(4*x), x, 2), x=pi/8)",
            "-16",
        )

    def test_w21_shifted_square_root_difference_quotient_sixteen(self):
        # Derivative of sqrt(16+x) at 0 is 1/(2 sqrt(16)) = 1/8.
        self.assertShown(
            "symbol x: Real; limit((sqrt(16+x)-4)/x, x, 0)", "1/8"
        )

    def test_w21_gradient_cubic_square_point(self):
        # grad(x^3 y^2) = (3x^2 y^2, 2x^3 y), which is
        # (12,16) at (2,1).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^3*y^2,[x,y])[1], x=2, y=1)",
            "12",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^3*y^2,[x,y])[2], x=2, y=1)",
            "16",
        )

    def test_w21_hessian_square_mixed_cubic(self):
        # Hessian of x^2 y + y^3.
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^2*y+y^3,[x,y])",
            "[[2*y, 2*x], [2*x, 6*y]]",
        )

    def test_w21_complex_square_four_plus_i(self):
        # (4+i)^2 = 16 + 8i + i^2 = 15 + 8i.
        self.assertShown("expand((4+im)^2)", "15 + 8*im")

    def test_w21_exponential_pi_over_six_components(self):
        # e^(i pi/6) = sqrt(3)/2 + i/2.
        self.assertShown(
            "simplify(real(exp(im*pi/6))-sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(im*pi/6))-1/2)", "0"
        )

    def test_w21_complex_quotient_conjugate_pair_three(self):
        # (3+i)/(3-i) = (8+6i)/10 = (4+3i)/5.
        self.assertShown(
            "simplify((3+im)/(3-im)-(4+3*im)/5)", "0"
        )

    def test_w21_sum_of_first_ten_cubes(self):
        # (10*11/2)^2 = 55^2 = 3025.
        self.assertShown("sum(i in 1..10, i^3)", "3025")


class W21LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w21_matrix_vector_product_signed_rows_two(self):
        # (12-2, 6+6) = (10,12).
        self.assertShown("[[4,-1],[2,3]]*[3,2]", "[10, 12]")

    def test_w21_transpose_gram_triangular_factor_three(self):
        # For A=[[3,1],[0,2]], A^T A=[[9,3],[3,5]].
        self.assertShown(
            "transpose([[3,1],[0,2]])*[[3,1],[0,2]]",
            "[[9, 3], [3, 5]]",
        )

    def test_w21_dot_product_three_dimensions_mixed_signs_two(self):
        # 10 - 3 - 8 = -1.
        self.assertShown("dot([2,-3,4],[5,1,-2])", "-1")

    def test_w21_two_by_two_linear_system_solution_five(self):
        # (2,1): 10+2=12 and 2+3=5.
        self.assertShown(
            "linearSolve([[5,2],[1,3]],[12,5]).solution",
            "[2, 1]",
        )

    def test_w21_unimodular_inverse_product_identity_four(self):
        # [[4,3],[1,1]]^-1 = [[1,-3],[-1,4]] (determinant 1).
        self.assertShown(
            "[[4,3],[1,1]]*[[1,-3],[-1,4]]", "[[1, 0], [0, 1]]"
        )

    def test_w21_three_by_three_determinant_tridiagonal_three(self):
        # det [[3,1,0],[1,3,1],[0,1,3]]
        # = 3*(3*3-1*1) - 1*(1*3-1*0) = 24 - 3 = 21.
        self.assertShown("3*(3*3-1*1)-1*(1*3-1*0)", "21")

    def test_w21_trace_from_diagonal_entries_nine(self):
        # Trace of [[9,1],[2,-4]] is 9 + (-4) = 5.
        self.assertShown(
            "[[9,1],[2,-4]][1,1]+[[9,1],[2,-4]][2,2]", "5"
        )

    def test_w21_projection_onto_one_three_direction(self):
        # Coefficient (4,2).(1,3)/10 = 1; projection (1,3).
        self.assertShown("dot([4,2],[1,3])/dot([1,3],[1,3])", "1")
        self.assertShown("1*1", "1")
        self.assertShown("1*3", "3")

    def test_w21_gram_matrix_skewed_columns_two(self):
        # Columns (2,2),(3,1): Gram [[8,8],[8,10]].
        self.assertShown("dot([2,2],[2,2])", "8")
        self.assertShown("dot([2,2],[3,1])", "8")
        self.assertShown("dot([3,1],[3,1])", "10")

    def test_w21_shear_transformation_horizontal_vector(self):
        self.assertShown("[[1,4],[0,1]]*[2,3]", "[14, 3]")

    def test_w21_rotation_thirty_degrees_of_double_unit(self):
        # R(pi/6)(2,0) = (sqrt(3),1).
        self.assertShown("simplify(2*cos(pi/6)-sqrt(3))", "0")
        self.assertShown("simplify(2*sin(pi/6))", "1")

    def test_w21_eigenvector_symmetric_mode(self):
        # [[6,2],[2,6]](1,1) = (8,8), eigenvalue 8.
        self.assertShown("[[6,2],[2,6]]*[1,1]", "[8, 8]")

    def test_w21_quadratic_form_weighted_diagonal_four_three(self):
        # 4*1^2 + 3*2^2 = 16.
        self.assertShown("dot([1,2],[[4,0],[0,3]]*[1,2])", "16")

    def test_w21_normal_equations_gram_system_one_two_two(self):
        # Gram [[10,3],[3,5]] times (1,2) is (16,13).
        self.assertShown(
            "linearSolve([[10,3],[3,5]],[16,13]).solution",
            "[1, 2]",
        )

    def test_w21_adjoint_complex_matrix_mixed_entries_two(self):
        # Conjugate transpose of [[2+i,5],[2i,3-i]].
        self.assertShown(
            "adjoint([[2+im,5],[2*im,3-im]])",
            "[[2 - im, -2*im], [5, 3 + im]]",
        )


class W21ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w21_binomial_four_successes_twelve_fair_trials(self):
        # C(12,4)/2^12 = 495/4096.
        self.assertShown("495*(1/2)^12", "495/4096")

    def test_w21_poisson_three_events_rate_three(self):
        # P(X=3) = e^-3 3^3/3! = (9/2)e^-3.
        value = run("numeric((9/2)*exp(-3), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 4.5 * math.exp(-3), places=14
        )

    def test_w21_geometric_fifth_mean_and_variance(self):
        # Mean 1/p = 5; variance (1-p)/p^2 = 20 for p=1/5.
        self.assertShown("1/(1/5)", "5")
        self.assertShown("(1-1/5)/(1/5)^2", "20")

    def test_w21_exponential_rate_three_variance_median(self):
        # Variance 1/9; median log(2)/3.
        self.assertShown("1/3^2", "1/9")
        value = run("numeric(log(2)/3, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 3, places=14
        )

    def test_w21_normal_posterior_precision_twelve_observations(self):
        # Prior precision 1/9 plus 12/4 = 3 gives 28/9.
        self.assertShown("1/9+12/4", "28/9")

    def test_w21_beta_posterior_mean_five_successes(self):
        # Beta(3,4) with 5 successes, 3 failures -> Beta(8,7),
        # mean 8/15.
        self.assertShown("(3+5)/(3+4+5+3)", "8/15")

    def test_w21_entropy_uniform_eight_outcomes(self):
        # H = -8*(1/8)log2(1/8) = 3 bits.
        self.assertShown(
            "simplify(-8*(1/8)*log(1/8)/log(2))", "3"
        )

    def test_w21_binary_entropy_one_eighth(self):
        value = run(
            "numeric(-((1/8)*log(1/8)+(7/8)*log(7/8))/log(2), "
            "digits:16)"
        )
        expected = -(
            (1 / 8) * math.log2(1 / 8)
            + (7 / 8) * math.log2(7 / 8)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w21_kl_bernoulli_eighth_against_half(self):
        # (1/8)ln(1/4) + (7/8)ln(7/4) nats.
        value = run(
            "numeric((1/8)*log(1/4)+(7/8)*log(7/4), digits:16)"
        )
        expected = (1 / 8) * math.log(1 / 4) + (7 / 8) * math.log(
            7 / 4
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w21_fisher_information_bernoulli_fifth(self):
        # I(p) = 1/(p(1-p)) = 25/4 at p=1/5.
        self.assertShown("1/((1/5)*(4/5))", "25/4")

    def test_w21_normal_mean_mle_four_observations_two(self):
        # Sample mean (4+9+11+16)/4 = 10.
        self.assertShown("(4+9+11+16)/4", "10")

    def test_w21_hoeffding_bound_two_hundred_samples_tenth(self):
        # 2 exp(-2*200*(1/10)^2) = 2e^-4.
        value = run("numeric(2*exp(-4), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-4), places=14
        )

    def test_w21_chebyshev_bound_variance_sixteen_eight(self):
        # P(|X-mu|>=8) <= 16/64 = 1/4.
        self.assertShown("16/8^2", "1/4")

    def test_w21_markov_stationary_distribution_fifths_two(self):
        # (4/5,1/5) is stationary for P=[[.9,.1],[.4,.6]].
        self.assertShown("(4/5)*(9/10)+(1/5)*(4/10)", "4/5")
        self.assertShown("(4/5)*(1/10)+(1/5)*(6/10)", "1/5")

    def test_w21_covariance_and_sum_variance_two(self):
        # sd 2 and 5 with correlation 1/2: cov = 5, and
        # Var(X+Y) = 4 + 25 + 2*5 = 39.
        self.assertShown("(1/2)*2*5", "5")
        self.assertShown("4+25+2*5", "39")


class W21NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w21_newton_step_for_sqrt_nineteen(self):
        # From 4: 4-(16-19)/8 = 35/8.
        self.assertShown("4-(4^2-19)/(2*4)", "35/8")

    def test_w21_secant_step_for_sqrt_nineteen(self):
        # Secant through (4,-3),(5,6): 5-6/9 = 13/3.
        self.assertShown(
            "5-(5^2-19)*(5-4)/((5^2-19)-(4^2-19))", "13/3"
        )

    def test_w21_bisection_midpoint_sqrt_nineteen_bracket(self):
        # Midpoint of [4,5] is 9/2, with f=81/4-19=5/4>0.
        self.assertShown("(4+5)/2", "9/2")
        self.assertShown("(9/2)^2-19", "5/4")

    def test_w21_simpson_rule_cubic_double_interval(self):
        # Simpson h=1 on [0,2]: (0+4*1+8)/3 = 4.
        self.assertShown("(0+4*1^3+2^3)/3", "4")

    def test_w21_trapezoid_rule_exponential_double_interval(self):
        # (e^0 + e^2)/2 on [0,2] with one panel of width 2
        # would be 1+e^2; the unit-width average is (1+e^2)/2.
        value = run("numeric((1+exp(2))/2, digits:16)")
        self.assertAlmostEqual(
            float(value.term), (1 + math.e**2) / 2, places=14
        )

    def test_w21_conjugate_gradient_step_diagonal_six_three(self):
        # A=diag(6,3), b=(12,9): alpha=225/1107=25/123.
        self.assertShown(
            "dot([12,9],[12,9])/dot([12,9],[[6,0],[0,3]]*[12,9])",
            "25/123",
        )

    def test_w21_jacobi_first_sweep_seven_four_system(self):
        # 7x+y=15, x+4y=13 from zero: (15/7,13/4).
        self.assertShown("15/7", "15/7")
        self.assertShown("13/4", "13/4")

    def test_w21_gauss_seidel_first_sweep_seven_four_system(self):
        # x=15/7, then y=(13-15/7)/4 = 19/7.
        self.assertShown("(13-15/7)/4", "19/7")

    def test_w21_contraction_quarter_after_five_iterations(self):
        # 1024*(1/4)^5 = 1.
        self.assertShown("1024*(1/4)^5", "1")

    def test_w21_gradient_descent_step_shifted_quadratic_five(self):
        # f=(x-5)^2, x0=1, step 1/8: 1-(1/8)*2*(-4) = 2.
        self.assertShown("1-(1/8)*2*(1-5)", "2")

    def test_w21_lp_capacity_vertex_weighted_values_five(self):
        # Maximize 5x+4y, x+y<=12, x<=7, y<=8: vertex (7,5), 55.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=12 and x<=7 "
            "and y<=8; maximize f:5*x+4*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 55)
        self.assertEqual(r["point"]["x"].term, 7)
        self.assertEqual(r["point"]["y"].term, 5)

    def test_w21_binary_knapsack_capacity_ten(self):
        # Weights 3,4,7; values 4,5,11; capacity 10: items
        # one and three give 15.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:3*x+4*y+7*z<=10; "
            "maximize f:4*x+5*y+11*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 15)

    def test_w21_integer_minimum_six_times_bound(self):
        # 6x>=50 forces integer x>=9.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:6*x>=50 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 9)

    def test_w21_quadratic_projection_onto_lower_interval(self):
        # Minimizer of (x-6)^2 on [1,4] is x=4, value 4.
        r = run(
            "model M(){decision x; constraint c:x>=1 and x<=4; "
            "minimize f:(x-6)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 4)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w21_weighted_policy_favors_first_objective(self):
        # Minimize 3a+b = 3x+(12-x) = 12+2x on [0,12]: x=0.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=12; "
            "minimize a:x; minimize b:12-x}; "
            "solve(M(), policy:weighted(a:3,b:1))"
        )
        self.assertEqual(r["point"]["x"].term, 0)


class W21DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w21_affine_ode_quadruple_rate_endpoint(self):
        # y'=4y-8, y(0)=3 gives y=2+e^(4t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=4*y(t)-8, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(4)))"
        )
        self.assertEqual(show(r), "0")

    def test_w21_separable_triple_quadratic_ode(self):
        # y'=3y^2, y(0)=1 gives y=1/(1-3t), so y(1/6)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=3*y(t)^2, y, "
              "t in interval(0,1/6), [y(0)=1])).solution(1/6)"
        )
        self.assertEqual(show(r), "2")

    def test_w21_logistic_ode_capacity_six_double_initial(self):
        # y'=y(1-y/6), y(0)=2 gives y=6/(1+2e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/6), "
              "y, t in interval(0,1), [y(0)=2])).solution(1)"
              "-6/(1+2*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w21_sine_forcing_ode_quarter_point(self):
        # y'=sin(4t), y(0)=0 gives y=(1-cos(4t))/4;
        # at t=pi/4 this is 1/2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(4*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/4)"
        )
        self.assertEqual(show(r), "1/2")

    def test_w21_heat_eigenmode_length_five_midpoint(self):
        # sin(pi x/5) on [0,5] decays as exp(-pi^2 t/25);
        # midpoint x=5/2 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,5), t in interval(0,1)], "
            "[u(0,t)=0, u(5,t)=0, u(x,0)=sin(pi*x/5)]); "
            "solve(rod).solution(5/2,1)"
        )
        self.assertShown(src, "exp(-pi^2/25)")

    def test_w21_rk4_triple_decay_half_step(self):
        # y'=-3y, y(0)=1: y(1)=e^-3; RK4 step 1/2 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-3*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/2).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-3), delta=0.03
        )

    def test_w21_rsa_mod_one_hundred_nineteen_round_trip(self):
        # p=7,q=17,e=5,d=77 (5*77=1 mod 96); 2^5=32 and
        # decrypting 32 returns 2 mod 119.
        self.assertShown("2^5-119*floor(2^5/119)", "32")
        self.assertShown("32^77-119*floor(32^77/119)", "2")

    def test_w21_order_of_two_mod_fifteen(self):
        # 2^2=4 and 2^4=16=1 mod 15, so the order is 4.
        self.assertShown("2^2-15*floor(2^2/15)", "4")
        self.assertShown("2^4-15*floor(2^4/15)", "1")

    def test_w21_legendre_symbol_three_mod_thirteen(self):
        # Euler criterion: 3^6=729=1 mod 13, so (3/13)=1.
        self.assertShown("3^6-13*floor(3^6/13)", "1")

    def test_w21_elliptic_curve_doubling_point_zero_three(self):
        # On y^2=x^3+9, doubling (0,3): slope 0,
        # point (0,-3).
        self.assertShown("(3*0^2)/(2*3)", "0")
        self.assertShown("0^2-2*0", "0")
        self.assertShown("0*(0-0)-3", "-3")

    def test_w21_three_cycle_conjugacy_class_size_s9(self):
        # C(9,3)*2 = 168.
        self.assertShown("9*8*7/3", "168")

    def test_w21_ring_proof_difference_of_squares_shift_five(self):
        r = run(
            "theorem t(x:Real) prove (x-5)*(x+5)=x^2-25 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w21_order_proof_from_lower_bound_hypothesis_six(self):
        r = run(
            "theorem t(x:Real) given x>=6 prove 4*x-5>=19 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w21_squares_proof_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (2*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w21_check_shifted_logarithm_obligation_three(self):
        r = run("symbol x: Real; check(log(x+3))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+3 > 0",))


if __name__ == "__main__":
    unittest.main()
