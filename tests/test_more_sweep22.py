"""Wave-27 Python sweep in college/graduate mathematical contexts.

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


class W27AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w27_arctangent_taylor_thirteenth_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11)/x^13, x, 0)",
            "1/13",
        )

    def test_w27_decuple_rate_exponential_taylor_limit(self):
        # x^4 coefficient of e^(10x) is 10^4/4! = 1250/3.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(10*x)-1-10*x-50*x^2-500*x^3/3)/x^4, x, 0)",
            "1250/3",
        )

    def test_w27_octic_exponential_moment_unit_interval(self):
        # int_0^1 x^8 e^-x dx = 40320 - 109601/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^8*exp(-x), x, 0, 1)-(40320-109601/e))",
            "0",
        )

    def test_w27_sine_sixteenth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^16, x, 0, pi)-6435*pi/32768)",
            "0",
        )

    def test_w27_cosine_fourteenth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^14, x, 0, pi/2)-429*pi/4096)",
            "0",
        )

    def test_w27_scaled_arctangent_integral_to_seven(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(49+x^2), x, 0, 7)-pi/28)",
            "0",
        )

    def test_w27_nonuple_arctangent_derivative_at_ninth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(9*x), x), x=1/9)",
            "9/2",
        )

    def test_w27_decuple_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(10*x), x, 2), x=pi/20)",
            "-100",
        )

    def test_w27_shifted_square_root_difference_quotient_hundred(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(100+x)-10)/x, x, 0)", "1/20"
        )

    def test_w27_gradient_septic_square_point(self):
        # grad(x^7 y^2) = (7x^6 y^2, 2x^7 y) = (63,6) at (1,3).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^7*y^2,[x,y])[1], x=1, y=3)",
            "63",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^7*y^2,[x,y])[2], x=1, y=3)",
            "6",
        )

    def test_w27_hessian_cubic_sextic_plus_sextic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^3*y^6+x^6,[x,y])",
            "[[30*x^4 + 6*y^6*x, 18*x^2*y^5], "
            "[18*x^2*y^5, 30*x^3*y^4]]",
        )

    def test_w27_complex_square_ten_plus_i(self):
        self.assertShown("expand((10+im)^2)", "99 + 20*im")

    def test_w27_exponential_five_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(5*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(5*im*pi/6))-1/2)", "0"
        )

    def test_w27_complex_quotient_conjugate_pair_nine(self):
        self.assertShown(
            "simplify((9+im)/(9-im)-(40+9*im)/41)", "0"
        )

    def test_w27_sum_of_first_eighteen_cubes(self):
        self.assertShown("sum(i in 1..18, i^3)", "29241")


class W27LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w27_matrix_vector_product_signed_rows_eight(self):
        self.assertShown("[[10,-3],[6,9]]*[2,3]", "[11, 39]")

    def test_w27_transpose_gram_triangular_factor_nine(self):
        self.assertShown(
            "transpose([[9,6],[0,8]])*[[9,6],[0,8]]",
            "[[81, 54], [54, 100]]",
        )

    def test_w27_dot_product_three_dimensions_mixed_signs_eight(self):
        self.assertShown("dot([8,-5,10],[3,5,-2])", "-21")

    def test_w27_two_by_two_linear_system_solution_eleven(self):
        self.assertShown(
            "linearSolve([[11,5],[5,8]],[37,34]).solution",
            "[2, 3]",
        )

    def test_w27_unimodular_inverse_product_identity_ten(self):
        self.assertShown(
            "[[10,9],[1,1]]*[[1,-9],[-1,10]]", "[[1, 0], [0, 1]]"
        )

    def test_w27_three_by_three_determinant_tridiagonal_nine(self):
        self.assertShown("9*(9*9-1*1)-1*(1*9-1*0)", "711")

    def test_w27_trace_from_diagonal_entries_eighteen(self):
        self.assertShown(
            "[[18,3],[4,-8]][1,1]+[[18,3],[4,-8]][2,2]", "10"
        )

    def test_w27_projection_onto_nine_twelve_direction(self):
        self.assertShown("dot([10,2],[9,12])/dot([9,12],[9,12])", "38/75")
        self.assertShown("(38/75)*9", "114/25")
        self.assertShown("(38/75)*12", "152/25")

    def test_w27_gram_matrix_skewed_columns_eight(self):
        self.assertShown("dot([8,4],[8,4])", "80")
        self.assertShown("dot([8,4],[5,7])", "68")
        self.assertShown("dot([5,7],[5,7])", "74")

    def test_w27_shear_transformation_horizontal_vector_ten(self):
        self.assertShown("[[1,10],[0,1]]*[5,2]", "[25, 2]")

    def test_w27_rotation_thirty_degrees_of_twelvefold_unit(self):
        self.assertShown("simplify(12*cos(pi/6)-6*sqrt(3))", "0")
        self.assertShown("simplify(12*sin(pi/6)-6)", "0")

    def test_w27_eigenvector_antisymmetric_mode_twelve(self):
        self.assertShown("[[12,5],[5,12]]*[1,-1]", "[7, -7]")

    def test_w27_quadratic_form_weighted_diagonal_ten_seven(self):
        self.assertShown("dot([2,1],[[10,0],[0,7]]*[2,1])", "47")

    def test_w27_normal_equations_gram_system_eighteen(self):
        self.assertShown(
            "linearSolve([[18,10],[10,15]],[46,35]).solution",
            "[2, 1]",
        )

    def test_w27_adjoint_complex_matrix_mixed_entries_eight(self):
        self.assertShown(
            "adjoint([[8+im,9],[8*im,7-im]])",
            "[[8 - im, -8*im], [9, 7 + im]]",
        )


class W27ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w27_binomial_ten_successes_twenty_two_fair_trials(self):
        self.assertShown("646646*(1/2)^22", "323323/2097152")

    def test_w27_poisson_nine_events_rate_nine(self):
        value = run("numeric((4782969/4480)*exp(-9), digits:16)")
        self.assertAlmostEqual(
            float(value.term), (4782969 / 4480) * math.exp(-9), places=14
        )

    def test_w27_geometric_eleventh_mean_and_variance(self):
        self.assertShown("1/(1/11)", "11")
        self.assertShown("(1-1/11)/(1/11)^2", "110")

    def test_w27_exponential_rate_nine_variance_median(self):
        self.assertShown("1/9^2", "1/81")
        value = run("numeric(log(2)/9, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 9, places=14
        )

    def test_w27_normal_posterior_precision_eighty_one_observations(self):
        self.assertShown("1/81+81/9", "730/81")

    def test_w27_beta_posterior_mean_twelve_successes(self):
        self.assertShown("(9+12)/(9+10+12+9)", "21/40")

    def test_w27_entropy_uniform_five_hundred_twelve_outcomes(self):
        self.assertShown(
            "simplify(-512*(1/512)*log(1/512)/log(2))", "9"
        )

    def test_w27_binary_entropy_one_five_hundred_twelfth(self):
        value = run(
            "numeric(-((1/512)*log(1/512)+(511/512)*log(511/512))"
            "/log(2), digits:16)"
        )
        expected = -(
            (1 / 512) * math.log2(1 / 512)
            + (511 / 512) * math.log2(511 / 512)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w27_kl_bernoulli_five_hundred_twelfth_against_half(self):
        value = run(
            "numeric((1/512)*log(1/256)+(511/512)*log(511/256), "
            "digits:16)"
        )
        expected = (1 / 512) * math.log(1 / 256) + (511 / 512) * math.log(
            511 / 256
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w27_fisher_information_bernoulli_eleventh(self):
        self.assertShown("1/((1/11)*(10/11))", "121/10")

    def test_w27_normal_mean_mle_four_observations_ten(self):
        self.assertShown("(10+20+30+50)/4", "55/2")

    def test_w27_hoeffding_bound_eight_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-16), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-16), places=14
        )

    def test_w27_chebyshev_bound_variance_seventy_ten(self):
        self.assertShown("70/10^2", "7/10")

    def test_w27_markov_stationary_distribution_quarters(self):
        self.assertShown("(3/4)*(9/10)+(1/4)*(3/10)", "3/4")
        self.assertShown("(3/4)*(1/10)+(1/4)*(7/10)", "1/4")

    def test_w27_covariance_and_sum_variance_eight(self):
        self.assertShown("(1/8)*8*16", "16")
        self.assertShown("64+256+2*16", "352")


class W27NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w27_newton_step_for_sqrt_forty_seven(self):
        self.assertShown("7-(7^2-47)/(2*7)", "48/7")

    def test_w27_secant_step_for_sqrt_forty_seven(self):
        self.assertShown(
            "7-(7^2-47)*(7-6)/((7^2-47)-(6^2-47))", "89/13"
        )

    def test_w27_bisection_midpoint_sqrt_forty_seven_bracket(self):
        self.assertShown("(6+7)/2", "13/2")
        self.assertShown("(13/2)^2-47", "-19/4")

    def test_w27_simpson_rule_quartic_decuple_interval(self):
        self.assertShown("(5/3)*(0+4*5^4+10^4)", "62500/3")

    def test_w27_composite_trapezoid_exponential_septuple_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+exp(7))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 7))
             + math.e**7) / 2,
            places=12,
        )

    def test_w27_conjugate_gradient_step_diagonal_ten_thirteen(self):
        self.assertShown(
            "dot([20,26],[20,26])"
            "/dot([20,26],[[10,0],[0,13]]*[20,26])",
            "269/3197",
        )

    def test_w27_jacobi_first_sweep_thirteen_ten_system(self):
        self.assertShown("31/13", "31/13")
        self.assertShown("31/10", "31/10")

    def test_w27_gauss_seidel_first_sweep_thirteen_ten_system(self):
        self.assertShown("(31-31/13)/10", "186/65")

    def test_w27_contraction_tenth_after_six_iterations(self):
        self.assertShown("1000000*(1/10)^6", "1")

    def test_w27_gradient_descent_step_shifted_quadratic_eleven(self):
        self.assertShown("7-(1/8)*2*(7-11)", "8")

    def test_w27_lp_capacity_vertex_weighted_values_eleven(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=22 and x<=13 "
            "and y<=14; maximize f:11*x+10*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 233)
        self.assertEqual(r["point"]["x"].term, 13)
        self.assertEqual(r["point"]["y"].term, 9)

    def test_w27_binary_knapsack_capacity_twenty_two(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:9*x+10*y+13*z<=22; "
            "maximize f:10*x+12*y+23*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 33)

    def test_w27_integer_minimum_twelve_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:12*x>=111 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w27_quadratic_projection_onto_upper_interval_twelve(self):
        r = run(
            "model M(){decision x; constraint c:x>=7 and x<=10; "
            "minimize f:(x-12)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w27_weighted_policy_favors_second_objective_eightfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=22; "
            "minimize a:x; minimize b:22-x}; "
            "solve(M(), policy:weighted(a:1,b:8))"
        )
        self.assertEqual(r["point"]["x"].term, 22)


class W27DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w27_affine_ode_decuple_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=10*y(t)-20, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(10)))"
        )
        self.assertEqual(show(r), "0")

    def test_w27_separable_nonuple_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=9*y(t)^2, y, "
              "t in interval(0,1/18), [y(0)=1])).solution(1/18)"
        )
        self.assertEqual(show(r), "2")

    def test_w27_logistic_ode_capacity_eighteen_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/18), "
              "y, t in interval(0,1), [y(0)=6])).solution(1)"
              "-18/(1+2*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w27_sine_forcing_ode_decuple_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(10*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/10)"
        )
        self.assertEqual(show(r), "1/5")

    def test_w27_heat_eigenmode_length_eleven_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,11), t in interval(0,1)], "
            "[u(0,t)=0, u(11,t)=0, u(x,0)=sin(pi*x/11)]); "
            "solve(rod).solution(11/2,1)"
        )
        self.assertShown(src, "exp(-pi^2/121)")

    def test_w27_rk4_nonuple_decay_ninth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-9*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/9).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-9), delta=0.001
        )

    def test_w27_rsa_mod_five_hundred_fifty_one_round_trip(self):
        # p=19,q=29,e=5,d=101; 3^5=243 decrypts to 3 mod 551.
        self.assertShown("3^5-551*floor(3^5/551)", "243")
        self.assertShown("243^101-551*floor(243^101/551)", "3")

    def test_w27_order_of_two_mod_forty_one(self):
        self.assertShown("2^10-41*floor(2^10/41)", "40")
        self.assertShown("2^20-41*floor(2^20/41)", "1")

    def test_w27_legendre_symbol_six_mod_twenty_three(self):
        # Euler criterion: 6^11=1 mod 23, so (6/23)=1.
        self.assertShown("6^11-23*floor(6^11/23)", "1")

    def test_w27_elliptic_curve_doubling_point_zero_ten(self):
        self.assertShown("(3*0^2)/(2*10)", "0")
        self.assertShown("0^2-2*0", "0")
        self.assertShown("0*(0-0)-10", "-10")

    def test_w27_three_cycle_conjugacy_class_size_s15(self):
        self.assertShown("15*14*13/3", "910")

    def test_w27_ring_proof_difference_of_squares_shift_eleven(self):
        r = run(
            "theorem t(x:Real) prove (x-11)*(x+11)=x^2-121 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w27_order_proof_from_lower_bound_hypothesis_twelve(self):
        r = run(
            "theorem t(x:Real) given x>=12 prove 10*x-11>=109 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w27_squares_proof_octuple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (8*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w27_check_shifted_logarithm_obligation_nine(self):
        r = run("symbol x: Real; check(log(x+9))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+9 > 0",))


if __name__ == "__main__":
    unittest.main()
