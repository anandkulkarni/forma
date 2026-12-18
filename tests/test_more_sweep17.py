"""Wave-22 Python sweep in college/graduate mathematical contexts.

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


class W22AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w22_log_taylor_fourth_order_limit(self):
        # log(1+x) = x - x^2/2 + x^3/3 - x^4/4 + O(x^5).
        self.assertShown(
            "symbol x: Real; "
            "limit((log(1+x)-x+x^2/2-x^3/3)/x^4, x, 0)",
            "-1/4",
        )

    def test_w22_quintuple_rate_exponential_taylor_limit(self):
        # e^(5x) = 1 + 5x + 25x^2/2 + 125x^3/6 + O(x^4).
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(5*x)-1-5*x-25*x^2/2)/x^3, x, 0)",
            "125/6",
        )

    def test_w22_cubic_exponential_moment_unit_interval(self):
        # int_0^1 x^3 e^-x dx = 6 - 16/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^3*exp(-x), x, 0, 1)-(6-16/e))",
            "0",
        )

    def test_w22_sine_sixth_half_period_integral(self):
        # Mean of sin^6 over [0,pi] is 5/16.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^6, x, 0, pi)-5*pi/16)",
            "0",
        )

    def test_w22_cosine_fourth_quarter_period_integral(self):
        # Mean of cos^4 over [0,pi/2] is 3/8.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^4, x, 0, pi/2)-3*pi/16)",
            "0",
        )

    def test_w22_scaled_arctangent_integral_to_two(self):
        # int_0^2 dx/(4+x^2) = (1/2) atan(1) = pi/8.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(4+x^2), x, 0, 2)-pi/8)",
            "0",
        )

    def test_w22_quadruple_arctangent_derivative_at_quarter(self):
        # d/dx atan(4x) = 4/(1+16x^2), hence 2 at x=1/4.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(4*x), x), x=1/4)",
            "2",
        )

    def test_w22_quintuple_angle_sine_second_derivative(self):
        # (sin 5x)'' = -25 sin 5x, which is -25 at x=pi/10.
        self.assertShown(
            "symbol x: Real; subst(diff(sin(5*x), x, 2), x=pi/10)",
            "-25",
        )

    def test_w22_shifted_square_root_difference_quotient_twenty_five(self):
        # Derivative of sqrt(25+x) at 0 is 1/(2 sqrt(25)) = 1/10.
        self.assertShown(
            "symbol x: Real; limit((sqrt(25+x)-5)/x, x, 0)", "1/10"
        )

    def test_w22_gradient_square_cubic_point(self):
        # grad(x^2 y^3) = (2x y^3, 3x^2 y^2), which is
        # (4,12) at (2,1).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^2*y^3,[x,y])[1], x=2, y=1)",
            "4",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^2*y^3,[x,y])[2], x=2, y=1)",
            "12",
        )

    def test_w22_hessian_cubic_mixed_quartic(self):
        # Hessian of x^3 y + y^4.
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^3*y+y^4,[x,y])",
            "[[6*x*y, 3*x^2], [3*x^2, 12*y^2]]",
        )

    def test_w22_complex_square_five_plus_i(self):
        # (5+i)^2 = 25 + 10i + i^2 = 24 + 10i.
        self.assertShown("expand((5+im)^2)", "24 + 10*im")

    def test_w22_exponential_pi_over_four_components(self):
        # e^(i pi/4) = sqrt(2)/2 + i sqrt(2)/2.
        self.assertShown(
            "simplify(real(exp(im*pi/4))-sqrt(2)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(im*pi/4))-sqrt(2)/2)", "0"
        )

    def test_w22_complex_quotient_conjugate_pair_four(self):
        # (4+i)/(4-i) = (15+8i)/17.
        self.assertShown(
            "simplify((4+im)/(4-im)-(15+8*im)/17)", "0"
        )

    def test_w22_sum_of_first_fifteen_squares(self):
        # 15*16*31/6 = 1240.
        self.assertShown("sum(i in 1..15, i^2)", "1240")


class W22LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w22_matrix_vector_product_signed_rows_three(self):
        # (10-6, 6+12) = (4,18).
        self.assertShown("[[5,-2],[3,4]]*[2,3]", "[4, 18]")

    def test_w22_transpose_gram_triangular_factor_four(self):
        # For A=[[4,1],[0,3]], A^T A=[[16,4],[4,10]].
        self.assertShown(
            "transpose([[4,1],[0,3]])*[[4,1],[0,3]]",
            "[[16, 4], [4, 10]]",
        )

    def test_w22_dot_product_three_dimensions_orthogonal(self):
        # 12 - 2 - 10 = 0.
        self.assertShown("dot([3,-2,5],[4,1,-2])", "0")

    def test_w22_two_by_two_linear_system_solution_six(self):
        # (2,1): 12+2=14 and 2+4=6.
        self.assertShown(
            "linearSolve([[6,2],[1,4]],[14,6]).solution",
            "[2, 1]",
        )

    def test_w22_unimodular_inverse_product_identity_five(self):
        # [[5,4],[1,1]]^-1 = [[1,-4],[-1,5]] (determinant 1).
        self.assertShown(
            "[[5,4],[1,1]]*[[1,-4],[-1,5]]", "[[1, 0], [0, 1]]"
        )

    def test_w22_three_by_three_determinant_tridiagonal_four(self):
        # det [[4,1,0],[1,4,1],[0,1,4]]
        # = 4*(4*4-1*1) - 1*(1*4-1*0) = 60 - 4 = 56.
        self.assertShown("4*(4*4-1*1)-1*(1*4-1*0)", "56")

    def test_w22_trace_from_diagonal_entries_eleven(self):
        # Trace of [[11,2],[3,-5]] is 11 + (-5) = 6.
        self.assertShown(
            "[[11,2],[3,-5]][1,1]+[[11,2],[3,-5]][2,2]", "6"
        )

    def test_w22_projection_onto_two_three_direction(self):
        # Coefficient (5,1).(2,3)/13 = 1; projection (2,3).
        self.assertShown("dot([5,1],[2,3])/dot([2,3],[2,3])", "1")
        self.assertShown("1*2", "2")
        self.assertShown("1*3", "3")

    def test_w22_gram_matrix_skewed_columns_three(self):
        # Columns (3,1),(2,2): Gram [[10,8],[8,8]].
        self.assertShown("dot([3,1],[3,1])", "10")
        self.assertShown("dot([3,1],[2,2])", "8")
        self.assertShown("dot([2,2],[2,2])", "8")

    def test_w22_shear_transformation_vertical_vector(self):
        self.assertShown("[[1,0],[5,1]]*[2,3]", "[2, 13]")

    def test_w22_rotation_forty_five_degrees_of_double_unit(self):
        # R(pi/4)(2,0) = (sqrt(2),sqrt(2)).
        self.assertShown("simplify(2*cos(pi/4)-sqrt(2))", "0")
        self.assertShown("simplify(2*sin(pi/4)-sqrt(2))", "0")

    def test_w22_eigenvector_antisymmetric_mode(self):
        # [[7,3],[3,7]](1,-1) = (4,-4), eigenvalue 4.
        self.assertShown("[[7,3],[3,7]]*[1,-1]", "[4, -4]")

    def test_w22_quadratic_form_weighted_diagonal_five_two(self):
        # 5*2^2 + 2*2^2 = 28.
        self.assertShown("dot([2,2],[[5,0],[0,2]]*[2,2])", "28")

    def test_w22_normal_equations_gram_system_one_two_three(self):
        # Gram [[13,5],[5,10]] times (1,2) is (23,25).
        self.assertShown(
            "linearSolve([[13,5],[5,10]],[23,25]).solution",
            "[1, 2]",
        )

    def test_w22_adjoint_complex_matrix_mixed_entries_three(self):
        # Conjugate transpose of [[3+i,4],[3i,2-i]].
        self.assertShown(
            "adjoint([[3+im,4],[3*im,2-im]])",
            "[[3 - im, -3*im], [4, 2 + im]]",
        )


class W22ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w22_binomial_five_successes_fourteen_fair_trials(self):
        # C(14,5)/2^14 = 2002/16384 = 1001/8192.
        self.assertShown("2002*(1/2)^14", "1001/8192")

    def test_w22_poisson_four_events_rate_four(self):
        # P(X=4) = e^-4 4^4/4! = (32/3)e^-4.
        value = run("numeric((32/3)*exp(-4), digits:16)")
        self.assertAlmostEqual(
            float(value.term), (32 / 3) * math.exp(-4), places=14
        )

    def test_w22_geometric_sixth_mean_and_variance(self):
        # Mean 1/p = 6; variance (1-p)/p^2 = 30 for p=1/6.
        self.assertShown("1/(1/6)", "6")
        self.assertShown("(1-1/6)/(1/6)^2", "30")

    def test_w22_exponential_rate_four_variance_median(self):
        # Variance 1/16; median log(2)/4.
        self.assertShown("1/4^2", "1/16")
        value = run("numeric(log(2)/4, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 4, places=14
        )

    def test_w22_normal_posterior_precision_sixteen_observations(self):
        # Prior precision 1/16 plus 16/4 = 4 gives 65/16.
        self.assertShown("1/16+16/4", "65/16")

    def test_w22_beta_posterior_mean_six_successes(self):
        # Beta(4,5) with 6 successes, 4 failures -> Beta(10,9),
        # mean 10/19.
        self.assertShown("(4+6)/(4+5+6+4)", "10/19")

    def test_w22_entropy_uniform_sixteen_outcomes(self):
        # H = -16*(1/16)log2(1/16) = 4 bits.
        self.assertShown(
            "simplify(-16*(1/16)*log(1/16)/log(2))", "4"
        )

    def test_w22_binary_entropy_one_sixteenth(self):
        value = run(
            "numeric(-((1/16)*log(1/16)+(15/16)*log(15/16))/log(2), "
            "digits:16)"
        )
        expected = -(
            (1 / 16) * math.log2(1 / 16)
            + (15 / 16) * math.log2(15 / 16)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w22_kl_bernoulli_sixteenth_against_half(self):
        # (1/16)ln(1/8) + (15/16)ln(15/8) nats.
        value = run(
            "numeric((1/16)*log(1/8)+(15/16)*log(15/8), digits:16)"
        )
        expected = (1 / 16) * math.log(1 / 8) + (15 / 16) * math.log(
            15 / 8
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w22_fisher_information_bernoulli_sixth(self):
        # I(p) = 1/(p(1-p)) = 36/5 at p=1/6.
        self.assertShown("1/((1/6)*(5/6))", "36/5")

    def test_w22_normal_mean_mle_four_observations_three(self):
        # Sample mean (5+10+15+22)/4 = 13.
        self.assertShown("(5+10+15+22)/4", "13")

    def test_w22_hoeffding_bound_three_hundred_samples_tenth(self):
        # 2 exp(-2*300*(1/10)^2) = 2e^-6.
        value = run("numeric(2*exp(-6), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-6), places=14
        )

    def test_w22_chebyshev_bound_variance_twenty_five_ten(self):
        # P(|X-mu|>=10) <= 25/100 = 1/4.
        self.assertShown("25/10^2", "1/4")

    def test_w22_markov_stationary_distribution_sixths(self):
        # (5/6,1/6) is stationary for P=[[.95,.05],[.25,.75]].
        self.assertShown("(5/6)*(19/20)+(1/6)*(1/4)", "5/6")
        self.assertShown("(5/6)*(1/20)+(1/6)*(3/4)", "1/6")

    def test_w22_covariance_and_sum_variance_three(self):
        # sd 3 and 6 with correlation 1/3: cov = 6, and
        # Var(X+Y) = 9 + 36 + 2*6 = 57.
        self.assertShown("(1/3)*3*6", "6")
        self.assertShown("9+36+2*6", "57")


class W22NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w22_newton_step_for_sqrt_twenty_three(self):
        # From 5: 5-(25-23)/10 = 24/5.
        self.assertShown("5-(5^2-23)/(2*5)", "24/5")

    def test_w22_secant_step_for_sqrt_twenty_three(self):
        # Secant through (4,-7),(5,2): 5-2/9 = 43/9.
        self.assertShown(
            "5-(5^2-23)*(5-4)/((5^2-23)-(4^2-23))", "43/9"
        )

    def test_w22_bisection_midpoint_sqrt_twenty_three_bracket(self):
        # Midpoint of [4,5] is 9/2, with f=81/4-23=-11/4<0.
        self.assertShown("(4+5)/2", "9/2")
        self.assertShown("(9/2)^2-23", "-11/4")

    def test_w22_simpson_rule_quartic_double_interval(self):
        # Simpson h=1 on [0,2]: (0+4*1+16)/3 = 20/3.
        self.assertShown("(0+4*1^4+2^4)/3", "20/3")

    def test_w22_composite_trapezoid_exponential_double_interval(self):
        # Two unit panels: (e^0 + 2e^1 + e^2)/2.
        value = run("numeric((1+2*exp(1)+exp(2))/2, digits:16)")
        self.assertAlmostEqual(
            float(value.term), (1 + 2 * math.e + math.e**2) / 2,
            places=14,
        )

    def test_w22_conjugate_gradient_step_diagonal_seven_four(self):
        # A=diag(7,4), b=(14,12): alpha=340/1948=85/487.
        self.assertShown(
            "dot([14,12],[14,12])/dot([14,12],[[7,0],[0,4]]*[14,12])",
            "85/487",
        )

    def test_w22_jacobi_first_sweep_eight_five_system(self):
        # 8x+y=18, x+5y=17 from zero: (9/4,17/5).
        self.assertShown("18/8", "9/4")
        self.assertShown("17/5", "17/5")

    def test_w22_gauss_seidel_first_sweep_eight_five_system(self):
        # x=9/4, then y=(17-9/4)/5 = 59/20.
        self.assertShown("(17-9/4)/5", "59/20")

    def test_w22_contraction_fifth_after_five_iterations(self):
        # 3125*(1/5)^5 = 1.
        self.assertShown("3125*(1/5)^5", "1")

    def test_w22_gradient_descent_step_shifted_quadratic_six(self):
        # f=(x-6)^2, x0=2, step 1/8: 2-(1/8)*2*(-4) = 3.
        self.assertShown("2-(1/8)*2*(2-6)", "3")

    def test_w22_lp_capacity_vertex_weighted_values_six(self):
        # Maximize 6x+5y, x+y<=14, x<=8, y<=9: vertex (8,6), 78.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=14 and x<=8 "
            "and y<=9; maximize f:6*x+5*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 78)
        self.assertEqual(r["point"]["x"].term, 8)
        self.assertEqual(r["point"]["y"].term, 6)

    def test_w22_binary_knapsack_capacity_twelve(self):
        # Weights 4,5,8; values 5,7,13; capacity 12: items
        # one and three give 18.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:4*x+5*y+8*z<=12; "
            "maximize f:5*x+7*y+13*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 18)

    def test_w22_integer_minimum_seven_times_bound(self):
        # 7x>=60 forces integer x>=9.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:7*x>=60 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 9)

    def test_w22_quadratic_projection_onto_upper_interval(self):
        # Minimizer of (x-7)^2 on [2,5] is x=5, value 4.
        r = run(
            "model M(){decision x; constraint c:x>=2 and x<=5; "
            "minimize f:(x-7)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 5)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w22_weighted_policy_favors_second_objective(self):
        # Minimize a+3b = x+3(14-x) = 42-2x on [0,14]: x=14.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=14; "
            "minimize a:x; minimize b:14-x}; "
            "solve(M(), policy:weighted(a:1,b:3))"
        )
        self.assertEqual(r["point"]["x"].term, 14)


class W22DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w22_affine_ode_quintuple_rate_endpoint(self):
        # y'=5y-10, y(0)=3 gives y=2+e^(5t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=5*y(t)-10, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(5)))"
        )
        self.assertEqual(show(r), "0")

    def test_w22_separable_quadruple_quadratic_ode(self):
        # y'=4y^2, y(0)=1 gives y=1/(1-4t), so y(1/8)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=4*y(t)^2, y, "
              "t in interval(0,1/8), [y(0)=1])).solution(1/8)"
        )
        self.assertEqual(show(r), "2")

    def test_w22_logistic_ode_capacity_eight_double_initial(self):
        # y'=y(1-y/8), y(0)=2 gives y=8/(1+3e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/8), "
              "y, t in interval(0,1), [y(0)=2])).solution(1)"
              "-8/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w22_sine_forcing_ode_fifth_point(self):
        # y'=sin(5t), y(0)=0 gives y=(1-cos(5t))/5;
        # at t=pi/5 this is 2/5.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(5*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/5)"
        )
        self.assertEqual(show(r), "2/5")

    def test_w22_heat_eigenmode_length_six_midpoint(self):
        # sin(pi x/6) on [0,6] decays as exp(-pi^2 t/36);
        # midpoint x=3 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,6), t in interval(0,1)], "
            "[u(0,t)=0, u(6,t)=0, u(x,0)=sin(pi*x/6)]); "
            "solve(rod).solution(3,1)"
        )
        self.assertShown(src, "exp(-pi^2/36)")

    def test_w22_rk4_quadruple_decay_quarter_step(self):
        # y'=-4y, y(0)=1: y(1)=e^-4; RK4 step 1/4 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-4*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/4).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-4), delta=0.01
        )

    def test_w22_rsa_mod_one_hundred_forty_three_round_trip(self):
        # p=11,q=13,e=7,d=103 (7*103=1 mod 120); 2^7=128 and
        # decrypting 128 returns 2 mod 143.
        self.assertShown("2^7-143*floor(2^7/143)", "128")
        self.assertShown("128^103-143*floor(128^103/143)", "2")

    def test_w22_order_of_two_mod_seventeen(self):
        # 2^4=16 and 2^8=256=1 mod 17, so the order is 8.
        self.assertShown("2^4-17*floor(2^4/17)", "16")
        self.assertShown("2^8-17*floor(2^8/17)", "1")

    def test_w22_legendre_symbol_five_mod_eleven(self):
        # Euler criterion: 5^5=3125=1 mod 11, so (5/11)=1.
        self.assertShown("5^5-11*floor(5^5/11)", "1")

    def test_w22_elliptic_curve_doubling_point_zero_four(self):
        # On y^2=x^3+16, doubling (0,4): slope 0,
        # point (0,-4).
        self.assertShown("(3*0^2)/(2*4)", "0")
        self.assertShown("0^2-2*0", "0")
        self.assertShown("0*(0-0)-4", "-4")

    def test_w22_three_cycle_conjugacy_class_size_s10(self):
        # C(10,3)*2 = 240.
        self.assertShown("10*9*8/3", "240")

    def test_w22_ring_proof_difference_of_squares_shift_six(self):
        r = run(
            "theorem t(x:Real) prove (x-6)*(x+6)=x^2-36 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w22_order_proof_from_lower_bound_hypothesis_seven(self):
        r = run(
            "theorem t(x:Real) given x>=7 prove 5*x-6>=29 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w22_squares_proof_triple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (3*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w22_check_shifted_logarithm_obligation_four(self):
        r = run("symbol x: Real; check(log(x+4))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+4 > 0",))


if __name__ == "__main__":
    unittest.main()
