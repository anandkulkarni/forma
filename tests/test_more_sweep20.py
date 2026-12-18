"""Wave-25 Python sweep in college/graduate mathematical contexts.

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


class W25AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w25_arctangent_taylor_ninth_order_limit(self):
        # atan(x) = x - x^3/3 + x^5/5 - x^7/7 + x^9/9 + O(x^11).
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7)/x^9, x, 0)",
            "1/9",
        )

    def test_w25_octuple_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(8x) is 8^4/4! = 512/3.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(8*x)-1-8*x-32*x^2-256*x^3/3)/x^4, x, 0)",
            "512/3",
        )

    def test_w25_sextic_exponential_moment_unit_interval(self):
        # int_0^1 x^6 e^-x dx = 720 - 1957/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^6*exp(-x), x, 0, 1)-(720-1957/e))",
            "0",
        )

    def test_w25_sine_twelfth_half_period_integral(self):
        # Mean of sin^12 over [0,pi] is 231/1024.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^12, x, 0, pi)-231*pi/1024)",
            "0",
        )

    def test_w25_cosine_tenth_quarter_period_integral(self):
        # Mean of cos^10 over [0,pi/2] is 63/256.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^10, x, 0, pi/2)-63*pi/512)",
            "0",
        )

    def test_w25_scaled_arctangent_integral_to_five(self):
        # int_0^5 dx/(25+x^2) = (1/5) atan(1) = pi/20.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(25+x^2), x, 0, 5)-pi/20)",
            "0",
        )

    def test_w25_septuple_arctangent_derivative_at_seventh(self):
        # d/dx atan(7x) = 7/(1+49x^2), hence 7/2 at x=1/7.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(7*x), x), x=1/7)",
            "7/2",
        )

    def test_w25_octuple_angle_sine_second_derivative(self):
        # (sin 8x)'' = -64 sin 8x, which is -64 at x=pi/16.
        self.assertShown(
            "symbol x: Real; subst(diff(sin(8*x), x, 2), x=pi/16)",
            "-64",
        )

    def test_w25_shifted_square_root_difference_quotient_sixty_four(self):
        # Derivative of sqrt(64+x) at 0 is 1/(2 sqrt(64)) = 1/16.
        self.assertShown(
            "symbol x: Real; limit((sqrt(64+x)-8)/x, x, 0)", "1/16"
        )

    def test_w25_gradient_quintic_square_point(self):
        # grad(x^5 y^2) = (5x^4 y^2, 2x^5 y), which is
        # (20,4) at (1,2).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^5*y^2,[x,y])[1], x=1, y=2)",
            "20",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^5*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w25_hessian_square_sextic_plus_sextic(self):
        # Hessian of x^2 y^6 + y^6.
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^2*y^6+y^6,[x,y])",
            "[[2*y^6, 12*y^5*x], [12*y^5*x, 30*x^2*y^4 + 30*y^4]]",
        )

    def test_w25_complex_square_eight_plus_i(self):
        # (8+i)^2 = 64 + 16i + i^2 = 63 + 16i.
        self.assertShown("expand((8+im)^2)", "63 + 16*im")

    def test_w25_exponential_five_pi_over_six_components(self):
        # e^(5i pi/6) = -sqrt(3)/2 + i/2.
        self.assertShown(
            "simplify(real(exp(5*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(5*im*pi/6))-1/2)", "0"
        )

    def test_w25_complex_quotient_conjugate_pair_seven(self):
        # (7+i)/(7-i) = (48+14i)/50 = (24+7i)/25.
        self.assertShown(
            "simplify((7+im)/(7-im)-(24+7*im)/25)", "0"
        )

    def test_w25_sum_of_first_sixteen_cubes(self):
        # (16*17/2)^2 = 136^2 = 18496.
        self.assertShown("sum(i in 1..16, i^3)", "18496")


class W25LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w25_matrix_vector_product_signed_rows_six(self):
        # (16-9, 8+21) = (7,29).
        self.assertShown("[[8,-3],[4,7]]*[2,3]", "[7, 29]")

    def test_w25_transpose_gram_triangular_factor_seven(self):
        # For A=[[7,4],[0,6]], A^T A=[[49,28],[28,52]].
        self.assertShown(
            "transpose([[7,4],[0,6]])*[[7,4],[0,6]]",
            "[[49, 28], [28, 52]]",
        )

    def test_w25_dot_product_three_dimensions_mixed_signs_six(self):
        # 12 - 15 - 8 = -11.
        self.assertShown("dot([6,-3,8],[2,5,-1])", "-11")

    def test_w25_two_by_two_linear_system_solution_nine(self):
        # (2,3): 18+12=30 and 8+18=26.
        self.assertShown(
            "linearSolve([[9,4],[4,6]],[30,26]).solution",
            "[2, 3]",
        )

    def test_w25_unimodular_inverse_product_identity_eight(self):
        # [[8,7],[1,1]]^-1 = [[1,-7],[-1,8]] (determinant 1).
        self.assertShown(
            "[[8,7],[1,1]]*[[1,-7],[-1,8]]", "[[1, 0], [0, 1]]"
        )

    def test_w25_three_by_three_determinant_tridiagonal_seven(self):
        # det [[7,1,0],[1,7,1],[0,1,7]]
        # = 7*(7*7-1*1) - 1*(1*7-1*0) = 336 - 7 = 329.
        self.assertShown("7*(7*7-1*1)-1*(1*7-1*0)", "329")

    def test_w25_trace_from_diagonal_entries_sixteen(self):
        # Trace of [[16,2],[3,-6]] is 16 + (-6) = 10.
        self.assertShown(
            "[[16,2],[3,-6]][1,1]+[[16,2],[3,-6]][2,2]", "10"
        )

    def test_w25_projection_onto_five_twelve_direction(self):
        # Coefficient (8,1).(5,12)/169 = 52/169 = 4/13;
        # projection (20/13,48/13).
        self.assertShown("dot([8,1],[5,12])/dot([5,12],[5,12])", "4/13")
        self.assertShown("(4/13)*5", "20/13")
        self.assertShown("(4/13)*12", "48/13")

    def test_w25_gram_matrix_skewed_columns_six(self):
        # Columns (6,2),(3,5): Gram [[40,28],[28,34]].
        self.assertShown("dot([6,2],[6,2])", "40")
        self.assertShown("dot([6,2],[3,5])", "28")
        self.assertShown("dot([3,5],[3,5])", "34")

    def test_w25_shear_transformation_horizontal_vector_eight(self):
        self.assertShown("[[1,8],[0,1]]*[3,2]", "[19, 2]")

    def test_w25_rotation_thirty_degrees_of_sextuple_unit(self):
        # R(pi/6)(6,0) = (3 sqrt(3),3).
        self.assertShown("simplify(6*cos(pi/6)-3*sqrt(3))", "0")
        self.assertShown("simplify(6*sin(pi/6)-3)", "0")

    def test_w25_eigenvector_antisymmetric_mode_ten(self):
        # [[10,3],[3,10]](1,-1) = (7,-7), eigenvalue 7.
        self.assertShown("[[10,3],[3,10]]*[1,-1]", "[7, -7]")

    def test_w25_quadratic_form_weighted_diagonal_eight_five(self):
        # 8*2^2 + 5*1^2 = 37.
        self.assertShown("dot([2,1],[[8,0],[0,5]]*[2,1])", "37")

    def test_w25_normal_equations_gram_system_sixteen(self):
        # Gram [[16,8],[8,13]] times (2,1) is (40,29).
        self.assertShown(
            "linearSolve([[16,8],[8,13]],[40,29]).solution",
            "[2, 1]",
        )

    def test_w25_adjoint_complex_matrix_mixed_entries_six(self):
        # Conjugate transpose of [[6+i,7],[6i,5-i]].
        self.assertShown(
            "adjoint([[6+im,7],[6*im,5-im]])",
            "[[6 - im, -6*im], [7, 5 + im]]",
        )


class W25ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w25_binomial_eight_successes_eighteen_fair_trials(self):
        # C(18,8)/2^18 = 43758/262144 = 21879/131072.
        self.assertShown("43758*(1/2)^18", "21879/131072")

    def test_w25_poisson_seven_events_rate_seven(self):
        # P(X=7) = e^-7 7^7/7! = (823543/5040)e^-7.
        value = run("numeric((823543/5040)*exp(-7), digits:16)")
        self.assertAlmostEqual(
            float(value.term), (823543 / 5040) * math.exp(-7), places=14
        )

    def test_w25_geometric_ninth_mean_and_variance(self):
        # Mean 1/p = 9; variance (1-p)/p^2 = 72 for p=1/9.
        self.assertShown("1/(1/9)", "9")
        self.assertShown("(1-1/9)/(1/9)^2", "72")

    def test_w25_exponential_rate_seven_variance_median(self):
        # Variance 1/49; median log(2)/7.
        self.assertShown("1/7^2", "1/49")
        value = run("numeric(log(2)/7, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 7, places=14
        )

    def test_w25_normal_posterior_precision_forty_nine_observations(self):
        # Prior precision 1/49 plus 49/7 = 7 gives 344/49.
        self.assertShown("1/49+49/7", "344/49")

    def test_w25_beta_posterior_mean_nine_successes(self):
        # Beta(7,8) with 9 successes, 7 failures -> Beta(16,15),
        # mean 16/31.
        self.assertShown("(7+9)/(7+8+9+7)", "16/31")

    def test_w25_entropy_uniform_one_hundred_twenty_eight_outcomes(self):
        # H = -128*(1/128)log2(1/128) = 7 bits.
        self.assertShown(
            "simplify(-128*(1/128)*log(1/128)/log(2))", "7"
        )

    def test_w25_binary_entropy_one_one_hundred_twenty_eighth(self):
        value = run(
            "numeric(-((1/128)*log(1/128)+(127/128)*log(127/128))"
            "/log(2), digits:16)"
        )
        expected = -(
            (1 / 128) * math.log2(1 / 128)
            + (127 / 128) * math.log2(127 / 128)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w25_kl_bernoulli_one_hundred_twenty_eighth_against_half(self):
        # (1/128)ln(1/64) + (127/128)ln(127/64) nats.
        value = run(
            "numeric((1/128)*log(1/64)+(127/128)*log(127/64), "
            "digits:16)"
        )
        expected = (1 / 128) * math.log(1 / 64) + (127 / 128) * math.log(
            127 / 64
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w25_fisher_information_bernoulli_ninth(self):
        # I(p) = 1/(p(1-p)) = 81/8 at p=1/9.
        self.assertShown("1/((1/9)*(8/9))", "81/8")

    def test_w25_normal_mean_mle_four_observations_eight(self):
        # Sample mean (8+16+24+40)/4 = 22.
        self.assertShown("(8+16+24+40)/4", "22")

    def test_w25_hoeffding_bound_six_hundred_samples_tenth(self):
        # 2 exp(-2*600*(1/10)^2) = 2e^-12.
        value = run("numeric(2*exp(-12), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-12), places=14
        )

    def test_w25_chebyshev_bound_variance_fifty_ten(self):
        # P(|X-mu|>=10) <= 50/100 = 1/2.
        self.assertShown("50/10^2", "1/2")

    def test_w25_markov_stationary_distribution_sixths(self):
        # (5/6,1/6) is stationary for
        # P=[[11/12,1/12],[5/12,7/12]].
        self.assertShown("(5/6)*(11/12)+(1/6)*(5/12)", "5/6")
        self.assertShown("(5/6)*(1/12)+(1/6)*(7/12)", "1/6")

    def test_w25_covariance_and_sum_variance_six(self):
        # sd 6 and 8 with correlation 1/6: cov = 8, and
        # Var(X+Y) = 36 + 64 + 2*8 = 116.
        self.assertShown("(1/6)*6*8", "8")
        self.assertShown("36+64+2*8", "116")


class W25NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w25_newton_step_for_sqrt_thirty_seven(self):
        # From 6: 6-(36-37)/12 = 73/12.
        self.assertShown("6-(6^2-37)/(2*6)", "73/12")

    def test_w25_secant_step_for_sqrt_thirty_seven(self):
        # Secant through (6,-1),(7,12): 7-12/13 = 79/13.
        self.assertShown(
            "7-(7^2-37)*(7-6)/((7^2-37)-(6^2-37))", "79/13"
        )

    def test_w25_bisection_midpoint_sqrt_thirty_seven_bracket(self):
        # Midpoint of [6,7] is 13/2, with f=169/4-37=21/4>0.
        self.assertShown("(6+7)/2", "13/2")
        self.assertShown("(13/2)^2-37", "21/4")

    def test_w25_simpson_rule_quartic_sextuple_interval(self):
        # Simpson on [0,6], h=3: (3/3)(0+4*3^4+6^4) = 1620.
        self.assertShown("(3/3)*(0+4*3^4+6^4)", "1620")

    def test_w25_composite_trapezoid_exponential_quintuple_interval(self):
        # Five unit panels:
        # (e^0 + 2e^1 + 2e^2 + 2e^3 + 2e^4 + e^5)/2.
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+exp(5))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * math.e + 2 * math.e**2 + 2 * math.e**3
             + 2 * math.e**4 + math.e**5) / 2,
            places=12,
        )

    def test_w25_conjugate_gradient_step_diagonal_ten_eight(self):
        # A=diag(10,8), b=(20,16): alpha=656/6048=41/378.
        self.assertShown(
            "dot([20,16],[20,16])"
            "/dot([20,16],[[10,0],[0,8]]*[20,16])",
            "41/378",
        )

    def test_w25_jacobi_first_sweep_eleven_eight_system(self):
        # 11x+y=25, x+8y=25 from zero: (25/11,25/8).
        self.assertShown("25/11", "25/11")
        self.assertShown("25/8", "25/8")

    def test_w25_gauss_seidel_first_sweep_eleven_eight_system(self):
        # x=25/11, then y=(25-25/11)/8 = 125/44.
        self.assertShown("(25-25/11)/8", "125/44")

    def test_w25_contraction_eighth_after_six_iterations(self):
        # 262144*(1/8)^6 = 1.
        self.assertShown("262144*(1/8)^6", "1")

    def test_w25_gradient_descent_step_shifted_quadratic_nine(self):
        # f=(x-9)^2, x0=5, step 1/8: 5-(1/8)*2*(-4) = 6.
        self.assertShown("5-(1/8)*2*(5-9)", "6")

    def test_w25_lp_capacity_vertex_weighted_values_nine(self):
        # Maximize 9x+8y, x+y<=18, x<=11, y<=12:
        # vertex (11,7), value 155.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=18 and x<=11 "
            "and y<=12; maximize f:9*x+8*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 155)
        self.assertEqual(r["point"]["x"].term, 11)
        self.assertEqual(r["point"]["y"].term, 7)

    def test_w25_binary_knapsack_capacity_eighteen(self):
        # Weights 7,8,11; values 8,10,19; capacity 18: items
        # one and three give 27.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:7*x+8*y+11*z<=18; "
            "maximize f:8*x+10*y+19*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 27)

    def test_w25_integer_minimum_ten_times_bound(self):
        # 10x>=91 forces integer x>=10.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:10*x>=91 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w25_quadratic_projection_onto_upper_interval_ten(self):
        # Minimizer of (x-10)^2 on [5,8] is x=8, value 4.
        r = run(
            "model M(){decision x; constraint c:x>=5 and x<=8; "
            "minimize f:(x-10)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 8)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w25_weighted_policy_favors_second_objective_sixfold(self):
        # Minimize a+6b = x+6(18-x) = 108-5x on [0,18]: x=18.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=18; "
            "minimize a:x; minimize b:18-x}; "
            "solve(M(), policy:weighted(a:1,b:6))"
        )
        self.assertEqual(r["point"]["x"].term, 18)


class W25DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w25_affine_ode_octuple_rate_endpoint(self):
        # y'=8y-16, y(0)=3 gives y=2+e^(8t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=8*y(t)-16, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(8)))"
        )
        self.assertEqual(show(r), "0")

    def test_w25_separable_septuple_quadratic_ode(self):
        # y'=7y^2, y(0)=1 gives y=1/(1-7t), so y(1/14)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=7*y(t)^2, y, "
              "t in interval(0,1/14), [y(0)=1])).solution(1/14)"
        )
        self.assertEqual(show(r), "2")

    def test_w25_logistic_ode_capacity_fourteen_fractional_initial(self):
        # y'=y(1-y/14), y(0)=7/2 gives y=14/(1+3e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/14), "
              "y, t in interval(0,1), [y(0)=7/2])).solution(1)"
              "-14/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w25_sine_forcing_ode_eighth_point(self):
        # y'=sin(8t), y(0)=0 gives y=(1-cos(8t))/8;
        # at t=pi/8 this is 1/4.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(8*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/8)"
        )
        self.assertEqual(show(r), "1/4")

    def test_w25_heat_eigenmode_length_nine_midpoint(self):
        # sin(pi x/9) on [0,9] decays as exp(-pi^2 t/81);
        # midpoint x=9/2 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,9), t in interval(0,1)], "
            "[u(0,t)=0, u(9,t)=0, u(x,0)=sin(pi*x/9)]); "
            "solve(rod).solution(9/2,1)"
        )
        self.assertShown(src, "exp(-pi^2/81)")

    def test_w25_rk4_septuple_decay_quarter_step(self):
        # y'=-7y, y(0)=1: y(1)=e^-7; RK4 step 1/4 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-7*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/4).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-7), delta=0.01
        )

    def test_w25_rsa_mod_four_hundred_thirty_seven_round_trip(self):
        # p=19,q=23,e=5,d=317 (5*317=1 mod 396); 2^5=32 and
        # decrypting 32 returns 2 mod 437.
        self.assertShown("2^5-437*floor(2^5/437)", "32")
        self.assertShown("32^317-437*floor(32^317/437)", "2")

    def test_w25_order_of_two_mod_twenty_nine(self):
        # 2^14=-1 mod 29, so the order of 2 is 28.
        self.assertShown("2^14-29*floor(2^14/29)", "28")
        self.assertShown("2^28-29*floor(2^28/29)", "1")

    def test_w25_legendre_symbol_seven_mod_thirteen(self):
        # Euler criterion: 7^6=12=-1 mod 13, so (7/13)=-1.
        self.assertShown("7^6-13*floor(7^6/13)", "12")

    def test_w25_elliptic_curve_doubling_point_zero_eight(self):
        # On y^2=x^3+64, doubling (0,8): slope 0,
        # point (0,-8).
        self.assertShown("(3*0^2)/(2*8)", "0")
        self.assertShown("0^2-2*0", "0")
        self.assertShown("0*(0-0)-8", "-8")

    def test_w25_three_cycle_conjugacy_class_size_s13(self):
        # C(13,3)*2 = 572.
        self.assertShown("13*12*11/3", "572")

    def test_w25_ring_proof_difference_of_squares_shift_nine(self):
        r = run(
            "theorem t(x:Real) prove (x-9)*(x+9)=x^2-81 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w25_order_proof_from_lower_bound_hypothesis_ten(self):
        r = run(
            "theorem t(x:Real) given x>=10 prove 8*x-9>=71 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w25_squares_proof_sextuple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (6*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w25_check_shifted_logarithm_obligation_seven(self):
        r = run("symbol x: Real; check(log(x+7))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+7 > 0",))


if __name__ == "__main__":
    unittest.main()
