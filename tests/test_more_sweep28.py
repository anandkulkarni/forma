"""Wave-33 Python sweep in college/graduate mathematical contexts.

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


class W33AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w33_arctangent_taylor_twenty_fifth_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21+x^23/23)/x^25, x, 0)",
            "1/25",
        )

    def test_w33_sixteenfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(16x) is 16^4/4! = 8192/3.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(16*x)-1-16*x-128*x^2-2048*x^3/3)/x^4, x, 0)",
            "8192/3",
        )

    def test_w33_quattuordecic_exponential_moment_unit_interval(self):
        # int_0^1 x^14 e^-x dx = 87178291200 - 236975164805/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^14*exp(-x), x, 0, 1)"
            "-(87178291200-236975164805/e))",
            "0",
        )

    def test_w33_sine_twenty_eighth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^28, x, 0, pi)"
            "-5014575*pi/33554432)",
            "0",
        )

    def test_w33_cosine_twenty_sixth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^26, x, 0, pi/2)"
            "-1300075*pi/16777216)",
            "0",
        )

    def test_w33_scaled_arctangent_integral_to_thirteen(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(169+x^2), x, 0, 13)-pi/52)",
            "0",
        )

    def test_w33_fifteenfold_arctangent_derivative_at_fifteenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(15*x), x), x=1/15)",
            "15/2",
        )

    def test_w33_sixteenfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(16*x), x, 2), x=pi/32)",
            "-256",
        )

    def test_w33_shifted_square_root_difference_quotient_256(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(256+x)-16)/x, x, 0)",
            "1/32",
        )

    def test_w33_gradient_tridecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^13*y^2,[x,y])[1], x=1, y=2)",
            "52",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^13*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w33_hessian_octic_septic_plus_duodecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^8*y^7+x^12,[x,y])",
            "[[132*x^10 + 56*x^6*y^7, 56*x^7*y^6], "
            "[56*x^7*y^6, 42*x^8*y^5]]",
        )

    def test_w33_complex_square_sixteen_plus_i(self):
        self.assertShown("expand((16+im)^2)", "255 + 32*im")

    def test_w33_exponential_four_pi_over_three_components(self):
        self.assertShown(
            "simplify(real(exp(4*im*pi/3))+1/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(4*im*pi/3))+sqrt(3)/2)", "0"
        )

    def test_w33_complex_quotient_conjugate_pair_fifteen(self):
        self.assertShown(
            "simplify((15+im)/(15-im)-(112+15*im)/113)", "0"
        )

    def test_w33_sum_of_first_twenty_four_cubes(self):
        self.assertShown("sum(i in 1..24, i^3)", "90000")


class W33LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w33_matrix_vector_product_signed_rows_fourteen(self):
        self.assertShown("[[16,-6],[9,15]]*[2,3]", "[14, 63]")

    def test_w33_transpose_gram_triangular_factor_fifteen(self):
        self.assertShown(
            "transpose([[15,9],[0,14]])*[[15,9],[0,14]]",
            "[[225, 135], [135, 277]]",
        )

    def test_w33_dot_product_three_dimensions_mixed_signs_fourteen(self):
        self.assertShown("dot([14,-8,16],[3,5,-2])", "-30")

    def test_w33_two_by_two_linear_system_solution_seventeen(self):
        self.assertShown(
            "linearSolve([[17,8],[8,14]],[58,58]).solution",
            "[2, 3]",
        )

    def test_w33_unimodular_inverse_product_identity_sixteen(self):
        self.assertShown(
            "[[16,15],[1,1]]*[[1,-15],[-1,16]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w33_three_by_three_determinant_tridiagonal_fifteen(self):
        self.assertShown("15*(15*15-1)-1*(1*15-1*0)", "3345")

    def test_w33_trace_from_diagonal_entries_twenty_five(self):
        self.assertShown(
            "[[25,3],[4,-11]][1,1]+[[25,3],[4,-11]][2,2]", "14"
        )

    def test_w33_projection_onto_twelve_sixteen_direction_fourteen(self):
        self.assertShown("dot([14,8],[12,16])/dot([12,16],[12,16])", "37/50")
        self.assertShown("(37/50)*12", "222/25")
        self.assertShown("(37/50)*16", "296/25")

    def test_w33_gram_matrix_skewed_columns_fourteen(self):
        self.assertShown("dot([14,7],[14,7])", "245")
        self.assertShown("dot([14,7],[9,12])", "210")
        self.assertShown("dot([9,12],[9,12])", "225")

    def test_w33_shear_transformation_horizontal_vector_sixteen(self):
        self.assertShown("[[1,16],[0,1]]*[5,2]", "[37, 2]")

    def test_w33_rotation_sixty_degrees_of_twentytwofold_unit(self):
        self.assertShown("simplify(22*cos(pi/3)-11)", "0")
        self.assertShown("simplify(22*sin(pi/3)-11*sqrt(3))", "0")

    def test_w33_eigenvector_antisymmetric_mode_eighteen(self):
        self.assertShown("[[18,8],[8,18]]*[1,-1]", "[10, -10]")

    def test_w33_quadratic_form_weighted_diagonal_sixteen_twelve(self):
        self.assertShown("dot([2,1],[[16,0],[0,12]]*[2,1])", "76")

    def test_w33_normal_equations_gram_system_twenty_six(self):
        self.assertShown(
            "linearSolve([[26,13],[13,22]],[65,48]).solution",
            "[2, 1]",
        )

    def test_w33_adjoint_complex_matrix_mixed_entries_fourteen(self):
        self.assertShown(
            "adjoint([[14+im,15],[14*im,13-im]])",
            "[[14 - im, -14*im], [15, 13 + im]]",
        )


class W33ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w33_binomial_sixteen_successes_thirty_four_fair_trials(self):
        # C(34,16) = 2203961430.
        self.assertShown("2203961430*(1/2)^34", "1101980715/8589934592")

    def test_w33_poisson_fifteen_events_rate_fifteen(self):
        value = run(
            "numeric(((15^15)/1307674368000)*exp(-15), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (15**15 / 1307674368000) * math.exp(-15),
            places=14,
        )

    def test_w33_geometric_seventeenth_mean_and_variance(self):
        self.assertShown("1/(1/17)", "17")
        self.assertShown("(1-1/17)/(1/17)^2", "272")

    def test_w33_exponential_rate_fifteen_variance_median(self):
        self.assertShown("1/15^2", "1/225")
        value = run("numeric(log(2)/15, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 15, places=14
        )

    def test_w33_normal_posterior_precision_225_observations(self):
        self.assertShown("1/225+225/15", "3376/225")

    def test_w33_beta_posterior_mean_eighteen_successes(self):
        self.assertShown("(15+18)/(15+16+18+15)", "33/64")

    def test_w33_entropy_uniform_thirty_two_thousand_768_outcomes(self):
        self.assertShown(
            "simplify(-32768*(1/32768)*log(1/32768)/log(2))", "15"
        )

    def test_w33_binary_entropy_one_thirty_two_thousand_768th(self):
        value = run(
            "numeric(-((1/32768)*log(1/32768)"
            "+(32767/32768)*log(32767/32768))/log(2), digits:16)"
        )
        expected = -(
            (1 / 32768) * math.log2(1 / 32768)
            + (32767 / 32768) * math.log2(32767 / 32768)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w33_kl_bernoulli_32768th_against_half(self):
        value = run(
            "numeric((1/32768)*log(1/16384)"
            "+(32767/32768)*log(32767/16384), digits:16)"
        )
        expected = (1 / 32768) * math.log(1 / 16384) + (
            32767 / 32768
        ) * math.log(32767 / 16384)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w33_fisher_information_bernoulli_seventeenth(self):
        self.assertShown("1/((1/17)*(16/17))", "289/16")

    def test_w33_normal_mean_mle_four_observations_forty_five(self):
        self.assertShown("(15+30+45+90)/4", "45")

    def test_w33_hoeffding_bound_fifteen_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-30), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-30), places=14
        )

    def test_w33_chebyshev_bound_variance_hundred_sixty_nine(self):
        self.assertShown("169/19^2", "169/361")

    def test_w33_markov_stationary_distribution_tenths(self):
        self.assertShown("(9/10)*(89/90)+(1/10)*(1/10)", "9/10")
        self.assertShown("(9/10)*(1/90)+(1/10)*(9/10)", "1/10")

    def test_w33_covariance_and_sum_variance_fourteen(self):
        self.assertShown("(1/10)*14*28", "196/5")
        self.assertShown("196+784+2*(196/5)", "5292/5")


class W33NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w33_newton_step_for_sqrt_seventy_three(self):
        self.assertShown("9-(9^2-73)/(2*9)", "77/9")

    def test_w33_secant_step_for_sqrt_seventy_three(self):
        self.assertShown(
            "9-(9^2-73)*(9-8)/((9^2-73)-(8^2-73))", "145/17"
        )

    def test_w33_bisection_midpoint_sqrt_seventy_three_bracket(self):
        self.assertShown("(8+9)/2", "17/2")
        self.assertShown("(17/2)^2-73", "-3/4")

    def test_w33_simpson_rule_quartic_eighteenfold_interval(self):
        self.assertShown("(9/3)*(0+4*9^4+18^4)", "393660")

    def test_w33_composite_trapezoid_exponential_thirteenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+2*exp(12)+exp(13))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 13))
             + math.e**13) / 2,
            delta=1e-5,
        )

    def test_w33_conjugate_gradient_step_diagonal_seventeen_twentyone(self):
        self.assertShown(
            "dot([34,42],[34,42])"
            "/dot([34,42],[[17,0],[0,21]]*[34,42])",
            "365/7087",
        )

    def test_w33_jacobi_first_sweep_nineteen_sixteen_system(self):
        self.assertShown("57/19", "3")
        self.assertShown("57/16", "57/16")

    def test_w33_gauss_seidel_first_sweep_nineteen_sixteen_system(self):
        self.assertShown("(57-3)/16", "27/8")

    def test_w33_contraction_ninth_after_eight_iterations(self):
        self.assertShown("43046721*(1/9)^8", "1")

    def test_w33_gradient_descent_step_shifted_quadratic_seventeen(self):
        self.assertShown("7-(1/8)*2*(7-17)", "19/2")

    def test_w33_lp_capacity_vertex_weighted_values_seventeen(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=34 and x<=19 "
            "and y<=20; maximize f:17*x+16*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 563)
        self.assertEqual(r["point"]["x"].term, 19)
        self.assertEqual(r["point"]["y"].term, 15)

    def test_w33_binary_knapsack_capacity_thirty_four(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:15*x+16*y+19*z<=34; "
            "maximize f:16*x+17*y+34*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 50)

    def test_w33_integer_minimum_eighteen_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:18*x>=171 and x<=23; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w33_quadratic_projection_onto_upper_interval_eighteen(self):
        r = run(
            "model M(){decision x; constraint c:x>=13 and x<=16; "
            "minimize f:(x-18)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 16)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w33_weighted_policy_favors_second_objective_fourteenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=34; "
            "minimize a:x; minimize b:34-x}; "
            "solve(M(), policy:weighted(a:1,b:14))"
        )
        self.assertEqual(r["point"]["x"].term, 34)


class W33DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w33_affine_ode_sixteenfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=16*y(t)-32, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(16)))"
        )
        self.assertEqual(show(r), "0")

    def test_w33_separable_fifteenfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=15*y(t)^2, y, "
              "t in interval(0,1/30), [y(0)=1])).solution(1/30)"
        )
        self.assertEqual(show(r), "2")

    def test_w33_logistic_ode_capacity_thirty_two_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/32), "
              "y, t in interval(0,1), [y(0)=8])).solution(1)"
              "-32/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w33_sine_forcing_ode_sixteenfold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(16*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/16)"
        )
        self.assertEqual(show(r), "1/8")

    def test_w33_heat_eigenmode_length_twentytwo_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,22), t in interval(0,1)], "
            "[u(0,t)=0, u(22,t)=0, u(x,0)=sin(pi*x/22)]); "
            "solve(rod).solution(11,1)"
        )
        self.assertShown(src, "exp(-pi^2/484)")

    def test_w33_rk4_fifteenfold_decay_tenth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-15*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/10).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-15), delta=0.001
        )

    def test_w33_rsa_mod_twenty_hundred_twenty_one_round_trip(self):
        # p=43,q=47,e=5,d=773; 2^5=32 mod 2021 decrypts to 2.
        self.assertShown("2^5-2021*floor(2^5/2021)", "32")
        self.assertShown("32^773-2021*floor(32^773/2021)", "2")

    def test_w33_order_of_two_mod_sixty_seven(self):
        self.assertShown("2^33-67*floor(2^33/67)", "66")
        self.assertShown("2^66-67*floor(2^66/67)", "1")

    def test_w33_legendre_symbol_twenty_three_mod_forty_seven(self):
        # Euler criterion: 23^23=-1 mod 47, so (23/47)=-1.
        self.assertShown("23^23-47*floor(23^23/47)", "46")

    def test_w33_elliptic_curve_doubling_point_six_fourteen(self):
        # On y^2=x^3-20, the tangent slope at (6,14) is 27/7.
        self.assertShown("(3*6^2)/(2*14)", "27/7")
        self.assertShown("(27/7)^2-2*6", "141/49")
        self.assertShown("(27/7)*(6-141/49)-14", "-671/343")

    def test_w33_three_cycle_conjugacy_class_size_s21(self):
        self.assertShown("21*20*19/3", "2660")

    def test_w33_ring_proof_difference_of_squares_shift_seventeen(self):
        r = run(
            "theorem t(x:Real) prove (x-17)*(x+17)=x^2-289 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w33_order_proof_from_lower_bound_hypothesis_eighteen(self):
        r = run(
            "theorem t(x:Real) given x>=18 prove 16*x-17>=271 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w33_squares_proof_fourteenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (14*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w33_check_shifted_logarithm_obligation_fifteen(self):
        r = run("symbol x: Real; check(log(x+15))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+15 > 0",))


if __name__ == "__main__":
    unittest.main()
