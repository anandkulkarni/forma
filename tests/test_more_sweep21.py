"""Wave-26 Python sweep in college/graduate mathematical contexts.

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


class W26AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w26_arctangent_taylor_eleventh_order_limit(self):
        # atan(x) = x - x^3/3 + x^5/5 - x^7/7 + x^9/9
        #           - x^11/11 + O(x^13).
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9)/x^11, x, 0)",
            "-1/11",
        )

    def test_w26_nonuple_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(9x) is 9^4/4! = 2187/8.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(9*x)-1-9*x-81*x^2/2-243*x^3/2)/x^4, x, 0)",
            "2187/8",
        )

    def test_w26_septic_exponential_moment_unit_interval(self):
        # int_0^1 x^7 e^-x dx = 5040 - 13700/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^7*exp(-x), x, 0, 1)-(5040-13700/e))",
            "0",
        )

    def test_w26_sine_fourteenth_half_period_integral(self):
        # Mean of sin^14 over [0,pi] is 429/2048.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^14, x, 0, pi)-429*pi/2048)",
            "0",
        )

    def test_w26_cosine_twelfth_quarter_period_integral(self):
        # Mean of cos^12 over [0,pi/2] is 231/1024.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^12, x, 0, pi/2)-231*pi/2048)",
            "0",
        )

    def test_w26_scaled_arctangent_integral_to_six(self):
        # int_0^6 dx/(36+x^2) = (1/6) atan(1) = pi/24.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(36+x^2), x, 0, 6)-pi/24)",
            "0",
        )

    def test_w26_octuple_arctangent_derivative_at_eighth(self):
        # d/dx atan(8x) = 8/(1+64x^2), hence 4 at x=1/8.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(8*x), x), x=1/8)",
            "4",
        )

    def test_w26_nonuple_angle_sine_second_derivative(self):
        # (sin 9x)'' = -81 sin 9x, which is -81 at x=pi/18.
        self.assertShown(
            "symbol x: Real; subst(diff(sin(9*x), x, 2), x=pi/18)",
            "-81",
        )

    def test_w26_shifted_square_root_difference_quotient_eighty_one(self):
        # Derivative of sqrt(81+x) at 0 is 1/(2 sqrt(81)) = 1/18.
        self.assertShown(
            "symbol x: Real; limit((sqrt(81+x)-9)/x, x, 0)", "1/18"
        )

    def test_w26_gradient_sextic_cube_point(self):
        # grad(x^6 y^3) = (6x^5 y^3, 3x^6 y^2), which is
        # (48,12) at (1,2).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^6*y^3,[x,y])[1], x=1, y=2)",
            "48",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^6*y^3,[x,y])[2], x=1, y=2)",
            "12",
        )

    def test_w26_hessian_square_septic_plus_septic(self):
        # Hessian of x^2 y^7 + y^7.
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^2*y^7+y^7,[x,y])",
            "[[2*y^7, 14*y^6*x], [14*y^6*x, 42*x^2*y^5 + 42*y^5]]",
        )

    def test_w26_complex_square_nine_plus_i(self):
        # (9+i)^2 = 81 + 18i + i^2 = 80 + 18i.
        self.assertShown("expand((9+im)^2)", "80 + 18*im")

    def test_w26_exponential_seven_pi_over_six_components(self):
        # e^(7i pi/6) = -sqrt(3)/2 - i/2.
        self.assertShown(
            "simplify(real(exp(7*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(7*im*pi/6))+1/2)", "0"
        )

    def test_w26_complex_quotient_conjugate_pair_eight(self):
        # (8+i)/(8-i) = (63+16i)/65.
        self.assertShown(
            "simplify((8+im)/(8-im)-(63+16*im)/65)", "0"
        )

    def test_w26_sum_of_first_seventeen_cubes(self):
        # (17*18/2)^2 = 153^2 = 23409.
        self.assertShown("sum(i in 1..17, i^3)", "23409")


class W26LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w26_matrix_vector_product_signed_rows_seven(self):
        # (18-12, 10+24) = (6,34).
        self.assertShown("[[9,-4],[5,8]]*[2,3]", "[6, 34]")

    def test_w26_transpose_gram_triangular_factor_eight(self):
        # For A=[[8,5],[0,7]], A^T A=[[64,40],[40,74]].
        self.assertShown(
            "transpose([[8,5],[0,7]])*[[8,5],[0,7]]",
            "[[64, 40], [40, 74]]",
        )

    def test_w26_dot_product_three_dimensions_mixed_signs_seven(self):
        # 21 - 20 - 18 = -17.
        self.assertShown("dot([7,-4,9],[3,5,-2])", "-17")

    def test_w26_two_by_two_linear_system_solution_ten(self):
        # (2,3): 20+15=35 and 10+21=31.
        self.assertShown(
            "linearSolve([[10,5],[5,7]],[35,31]).solution",
            "[2, 3]",
        )

    def test_w26_unimodular_inverse_product_identity_nine(self):
        # [[9,8],[1,1]]^-1 = [[1,-8],[-1,9]] (determinant 1).
        self.assertShown(
            "[[9,8],[1,1]]*[[1,-8],[-1,9]]", "[[1, 0], [0, 1]]"
        )

    def test_w26_three_by_three_determinant_tridiagonal_eight(self):
        # det [[8,1,0],[1,8,1],[0,1,8]]
        # = 8*(8*8-1*1) - 1*(1*8-1*0) = 504 - 8 = 496.
        self.assertShown("8*(8*8-1*1)-1*(1*8-1*0)", "496")

    def test_w26_trace_from_diagonal_entries_seventeen(self):
        # Trace of [[17,3],[4,-7]] is 17 + (-7) = 10.
        self.assertShown(
            "[[17,3],[4,-7]][1,1]+[[17,3],[4,-7]][2,2]", "10"
        )

    def test_w26_projection_onto_six_eight_direction(self):
        # Coefficient (9,2).(6,8)/100 = 70/100 = 7/10;
        # projection (21/5,28/5).
        self.assertShown("dot([9,2],[6,8])/dot([6,8],[6,8])", "7/10")
        self.assertShown("(7/10)*6", "21/5")
        self.assertShown("(7/10)*8", "28/5")

    def test_w26_gram_matrix_skewed_columns_seven(self):
        # Columns (7,3),(4,6): Gram [[58,46],[46,52]].
        self.assertShown("dot([7,3],[7,3])", "58")
        self.assertShown("dot([7,3],[4,6])", "46")
        self.assertShown("dot([4,6],[4,6])", "52")

    def test_w26_shear_transformation_horizontal_vector_nine(self):
        self.assertShown("[[1,9],[0,1]]*[4,2]", "[22, 2]")

    def test_w26_rotation_sixty_degrees_of_octuple_unit(self):
        # R(pi/3)(8,0) = (4,4 sqrt(3)).
        self.assertShown("simplify(8*cos(pi/3)-4)", "0")
        self.assertShown("simplify(8*sin(pi/3)-4*sqrt(3))", "0")

    def test_w26_eigenvector_antisymmetric_mode_eleven(self):
        # [[11,4],[4,11]](1,-1) = (7,-7), eigenvalue 7.
        self.assertShown("[[11,4],[4,11]]*[1,-1]", "[7, -7]")

    def test_w26_quadratic_form_weighted_diagonal_nine_six(self):
        # 9*2^2 + 6*1^2 = 42.
        self.assertShown("dot([2,1],[[9,0],[0,6]]*[2,1])", "42")

    def test_w26_normal_equations_gram_system_seventeen(self):
        # Gram [[17,9],[9,14]] times (2,1) is (43,32).
        self.assertShown(
            "linearSolve([[17,9],[9,14]],[43,32]).solution",
            "[2, 1]",
        )

    def test_w26_adjoint_complex_matrix_mixed_entries_seven(self):
        # Conjugate transpose of [[7+i,8],[7i,6-i]].
        self.assertShown(
            "adjoint([[7+im,8],[7*im,6-im]])",
            "[[7 - im, -7*im], [8, 6 + im]]",
        )


class W26ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w26_binomial_nine_successes_twenty_fair_trials(self):
        # C(20,9)/2^20 = 167960/1048576 = 20995/131072.
        self.assertShown("167960*(1/2)^20", "20995/131072")

    def test_w26_poisson_eight_events_rate_eight(self):
        # P(X=8) = e^-8 8^8/8! = (131072/315)e^-8.
        value = run("numeric((131072/315)*exp(-8), digits:16)")
        self.assertAlmostEqual(
            float(value.term), (131072 / 315) * math.exp(-8), places=14
        )

    def test_w26_geometric_tenth_mean_and_variance(self):
        # Mean 1/p = 10; variance (1-p)/p^2 = 90 for p=1/10.
        self.assertShown("1/(1/10)", "10")
        self.assertShown("(1-1/10)/(1/10)^2", "90")

    def test_w26_exponential_rate_eight_variance_median(self):
        # Variance 1/64; median log(2)/8.
        self.assertShown("1/8^2", "1/64")
        value = run("numeric(log(2)/8, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 8, places=14
        )

    def test_w26_normal_posterior_precision_sixty_four_observations(self):
        # Prior precision 1/64 plus 64/8 = 8 gives 513/64.
        self.assertShown("1/64+64/8", "513/64")

    def test_w26_beta_posterior_mean_eleven_successes(self):
        # Beta(8,9) with 11 successes, 8 failures -> Beta(19,17),
        # mean 19/36.
        self.assertShown("(8+11)/(8+9+11+8)", "19/36")

    def test_w26_entropy_uniform_two_hundred_fifty_six_outcomes(self):
        # H = -256*(1/256)log2(1/256) = 8 bits.
        self.assertShown(
            "simplify(-256*(1/256)*log(1/256)/log(2))", "8"
        )

    def test_w26_binary_entropy_one_two_hundred_fifty_sixth(self):
        value = run(
            "numeric(-((1/256)*log(1/256)+(255/256)*log(255/256))"
            "/log(2), digits:16)"
        )
        expected = -(
            (1 / 256) * math.log2(1 / 256)
            + (255 / 256) * math.log2(255 / 256)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w26_kl_bernoulli_two_hundred_fifty_sixth_against_half(self):
        # (1/256)ln(1/128) + (255/256)ln(255/128) nats.
        value = run(
            "numeric((1/256)*log(1/128)+(255/256)*log(255/128), "
            "digits:16)"
        )
        expected = (1 / 256) * math.log(1 / 128) + (255 / 256) * math.log(
            255 / 128
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w26_fisher_information_bernoulli_tenth(self):
        # I(p) = 1/(p(1-p)) = 100/9 at p=1/10.
        self.assertShown("1/((1/10)*(9/10))", "100/9")

    def test_w26_normal_mean_mle_four_observations_nine(self):
        # Sample mean (9+18+27+45)/4 = 99/4.
        self.assertShown("(9+18+27+45)/4", "99/4")

    def test_w26_hoeffding_bound_seven_hundred_samples_tenth(self):
        # 2 exp(-2*700*(1/10)^2) = 2e^-14.
        value = run("numeric(2*exp(-14), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-14), places=14
        )

    def test_w26_chebyshev_bound_variance_sixty_ten(self):
        # P(|X-mu|>=10) <= 60/100 = 3/5.
        self.assertShown("60/10^2", "3/5")

    def test_w26_markov_stationary_distribution_fifths(self):
        # (4/5,1/5) is stationary for
        # P=[[9/10,1/10],[2/5,3/5]].
        self.assertShown("(4/5)*(9/10)+(1/5)*(2/5)", "4/5")
        self.assertShown("(4/5)*(1/10)+(1/5)*(3/5)", "1/5")

    def test_w26_covariance_and_sum_variance_seven(self):
        # sd 7 and 14 with correlation 1/7: cov = 14, and
        # Var(X+Y) = 49 + 196 + 2*14 = 273.
        self.assertShown("(1/7)*7*14", "14")
        self.assertShown("49+196+2*14", "273")


class W26NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w26_newton_step_for_sqrt_forty_three(self):
        # From 7: 7-(49-43)/14 = 46/7.
        self.assertShown("7-(7^2-43)/(2*7)", "46/7")

    def test_w26_secant_step_for_sqrt_forty_three(self):
        # Secant through (6,-7),(7,6): 7-6/13 = 85/13.
        self.assertShown(
            "7-(7^2-43)*(7-6)/((7^2-43)-(6^2-43))", "85/13"
        )

    def test_w26_bisection_midpoint_sqrt_forty_three_bracket(self):
        # Midpoint of [6,7] is 13/2, with f=169/4-43=-3/4.
        self.assertShown("(6+7)/2", "13/2")
        self.assertShown("(13/2)^2-43", "-3/4")

    def test_w26_simpson_rule_quartic_octuple_interval(self):
        # Simpson on [0,8], h=4: (4/3)(0+4*4^4+8^4) = 20480/3.
        self.assertShown("(4/3)*(0+4*4^4+8^4)", "20480/3")

    def test_w26_composite_trapezoid_exponential_sextuple_interval(self):
        # Six unit panels:
        # (e^0 + 2e^1 + ... + 2e^5 + e^6)/2.
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+exp(6))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 6))
             + math.e**6) / 2,
            places=12,
        )

    def test_w26_conjugate_gradient_step_diagonal_nine_twelve(self):
        # A=diag(9,12), b=(18,24): alpha=900/9828=25/273.
        self.assertShown(
            "dot([18,24],[18,24])"
            "/dot([18,24],[[9,0],[0,12]]*[18,24])",
            "25/273",
        )

    def test_w26_jacobi_first_sweep_twelve_nine_system(self):
        # 12x+y=29, x+9y=29 from zero: (29/12,29/9).
        self.assertShown("29/12", "29/12")
        self.assertShown("29/9", "29/9")

    def test_w26_gauss_seidel_first_sweep_twelve_nine_system(self):
        # x=29/12, then y=(29-29/12)/9 = 319/108.
        self.assertShown("(29-29/12)/9", "319/108")

    def test_w26_contraction_ninth_after_six_iterations(self):
        # 531441*(1/9)^6 = 1.
        self.assertShown("531441*(1/9)^6", "1")

    def test_w26_gradient_descent_step_shifted_quadratic_ten(self):
        # f=(x-10)^2, x0=6, step 1/8: 6-(1/8)*2*(-4) = 7.
        self.assertShown("6-(1/8)*2*(6-10)", "7")

    def test_w26_lp_capacity_vertex_weighted_values_ten(self):
        # Maximize 10x+9y, x+y<=20, x<=12, y<=13:
        # vertex (12,8), value 192.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=20 and x<=12 "
            "and y<=13; maximize f:10*x+9*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 192)
        self.assertEqual(r["point"]["x"].term, 12)
        self.assertEqual(r["point"]["y"].term, 8)

    def test_w26_binary_knapsack_capacity_twenty(self):
        # Weights 8,9,12; values 9,11,21; capacity 20: items
        # one and three give 30.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:8*x+9*y+12*z<=20; "
            "maximize f:9*x+11*y+21*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 30)

    def test_w26_integer_minimum_eleven_times_bound(self):
        # 11x>=101 forces integer x>=10.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:11*x>=101 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w26_quadratic_projection_onto_upper_interval_eleven(self):
        # Minimizer of (x-11)^2 on [6,9] is x=9, value 4.
        r = run(
            "model M(){decision x; constraint c:x>=6 and x<=9; "
            "minimize f:(x-11)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 9)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w26_weighted_policy_favors_second_objective_sevenfold(self):
        # Minimize a+7b = x+7(20-x) = 140-6x on [0,20]: x=20.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=20; "
            "minimize a:x; minimize b:20-x}; "
            "solve(M(), policy:weighted(a:1,b:7))"
        )
        self.assertEqual(r["point"]["x"].term, 20)


class W26DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w26_affine_ode_nonuple_rate_endpoint(self):
        # y'=9y-18, y(0)=3 gives y=2+e^(9t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=9*y(t)-18, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(9)))"
        )
        self.assertEqual(show(r), "0")

    def test_w26_separable_octuple_quadratic_ode(self):
        # y'=8y^2, y(0)=1 gives y=1/(1-8t), so y(1/16)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=8*y(t)^2, y, "
              "t in interval(0,1/16), [y(0)=1])).solution(1/16)"
        )
        self.assertEqual(show(r), "2")

    def test_w26_logistic_ode_capacity_sixteen_fractional_initial(self):
        # y'=y(1-y/16), y(0)=4 gives y=16/(1+3e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/16), "
              "y, t in interval(0,1), [y(0)=4])).solution(1)"
              "-16/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w26_sine_forcing_ode_nonuple_point(self):
        # y'=sin(9t), y(0)=0 gives y=(1-cos(9t))/9;
        # at t=pi/9 this is 2/9.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(9*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/9)"
        )
        self.assertEqual(show(r), "2/9")

    def test_w26_heat_eigenmode_length_ten_midpoint(self):
        # sin(pi x/10) on [0,10] decays as exp(-pi^2 t/100);
        # midpoint x=5 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,10), t in interval(0,1)], "
            "[u(0,t)=0, u(10,t)=0, u(x,0)=sin(pi*x/10)]); "
            "solve(rod).solution(5,1)"
        )
        self.assertShown(src, "exp(-pi^2/100)")

    def test_w26_rk4_octuple_decay_eighth_step(self):
        # y'=-8y, y(0)=1: y(1)=e^-8; RK4 step 1/8 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-8*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/8).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-8), delta=0.001
        )

    def test_w26_rsa_mod_three_hundred_ninety_one_round_trip(self):
        # p=17,q=23,e=5,d=141 (5*141=1 mod 352); 3^5=243 and
        # decrypting 243 returns 3 mod 391.
        self.assertShown("3^5-391*floor(3^5/391)", "243")
        self.assertShown("243^141-391*floor(243^141/391)", "3")

    def test_w26_order_of_two_mod_thirty_seven(self):
        # 2^18=-1 mod 37, so the order of 2 is 36.
        self.assertShown("2^18-37*floor(2^18/37)", "36")
        self.assertShown("2^36-37*floor(2^36/37)", "1")

    def test_w26_legendre_symbol_five_mod_twenty_three(self):
        # Euler criterion: 5^11=22=-1 mod 23, so (5/23)=-1.
        self.assertShown("5^11-23*floor(5^11/23)", "22")

    def test_w26_elliptic_curve_doubling_point_zero_nine(self):
        # On y^2=x^3+81, doubling (0,9): slope 0,
        # point (0,-9).
        self.assertShown("(3*0^2)/(2*9)", "0")
        self.assertShown("0^2-2*0", "0")
        self.assertShown("0*(0-0)-9", "-9")

    def test_w26_three_cycle_conjugacy_class_size_s14(self):
        # C(14,3)*2 = 728.
        self.assertShown("14*13*12/3", "728")

    def test_w26_ring_proof_difference_of_squares_shift_ten(self):
        r = run(
            "theorem t(x:Real) prove (x-10)*(x+10)=x^2-100 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w26_order_proof_from_lower_bound_hypothesis_eleven(self):
        r = run(
            "theorem t(x:Real) given x>=11 prove 9*x-10>=89 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w26_squares_proof_septuple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (7*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w26_check_shifted_logarithm_obligation_eight(self):
        r = run("symbol x: Real; check(log(x+8))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+8 > 0",))


if __name__ == "__main__":
    unittest.main()
