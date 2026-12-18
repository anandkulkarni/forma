"""Wave-32 Python sweep in college/graduate mathematical contexts.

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


class W32AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w32_arctangent_taylor_twenty_third_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21)/x^23, x, 0)",
            "-1/23",
        )

    def test_w32_fifteenfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(15x) is 15^4/4! = 16875/8.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(15*x)-1-15*x-225*x^2/2-1125*x^3/2)/x^4, x, 0)",
            "16875/8",
        )

    def test_w32_tridecic_exponential_moment_unit_interval(self):
        # int_0^1 x^13 e^-x dx = 6227020800 - 16926797486/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^13*exp(-x), x, 0, 1)"
            "-(6227020800-16926797486/e))",
            "0",
        )

    def test_w32_sine_twenty_sixth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^26, x, 0, pi)"
            "-1300075*pi/8388608)",
            "0",
        )

    def test_w32_cosine_twenty_fourth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^24, x, 0, pi/2)"
            "-676039*pi/8388608)",
            "0",
        )

    def test_w32_scaled_arctangent_integral_to_twelve(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(144+x^2), x, 0, 12)-pi/48)",
            "0",
        )

    def test_w32_fourteenfold_arctangent_derivative_at_fourteenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(14*x), x), x=1/14)",
            "7",
        )

    def test_w32_fifteenfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(15*x), x, 2), x=pi/30)",
            "-225",
        )

    def test_w32_shifted_square_root_difference_quotient_225(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(225+x)-15)/x, x, 0)",
            "1/30",
        )

    def test_w32_gradient_duodecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^12*y^2,[x,y])[1], x=1, y=2)",
            "48",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^12*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w32_hessian_septic_sextic_plus_undecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^7*y^6+x^11,[x,y])",
            "[[110*x^9 + 42*x^5*y^6, 42*x^6*y^5], "
            "[42*x^6*y^5, 30*x^7*y^4]]",
        )

    def test_w32_complex_square_fifteen_plus_i(self):
        self.assertShown("expand((15+im)^2)", "224 + 30*im")

    def test_w32_exponential_eleven_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(11*im*pi/6))-sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(11*im*pi/6))+1/2)", "0"
        )

    def test_w32_complex_quotient_conjugate_pair_fourteen(self):
        self.assertShown(
            "simplify((14+im)/(14-im)-(195+28*im)/197)", "0"
        )

    def test_w32_sum_of_first_twenty_three_cubes(self):
        self.assertShown("sum(i in 1..23, i^3)", "76176")


class W32LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w32_matrix_vector_product_signed_rows_thirteen(self):
        self.assertShown("[[15,-5],[8,14]]*[2,3]", "[15, 58]")

    def test_w32_transpose_gram_triangular_factor_fourteen(self):
        self.assertShown(
            "transpose([[14,8],[0,13]])*[[14,8],[0,13]]",
            "[[196, 112], [112, 233]]",
        )

    def test_w32_dot_product_three_dimensions_mixed_signs_thirteen(self):
        self.assertShown("dot([13,-7,15],[3,5,-2])", "-26")

    def test_w32_two_by_two_linear_system_solution_sixteen(self):
        self.assertShown(
            "linearSolve([[16,7],[7,13]],[53,53]).solution",
            "[2, 3]",
        )

    def test_w32_unimodular_inverse_product_identity_fifteen(self):
        self.assertShown(
            "[[15,14],[1,1]]*[[1,-14],[-1,15]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w32_three_by_three_determinant_tridiagonal_fourteen(self):
        self.assertShown("14*(14*14-1)-1*(1*14-1*0)", "2716")

    def test_w32_trace_from_diagonal_entries_twenty_three(self):
        self.assertShown(
            "[[23,3],[4,-12]][1,1]+[[23,3],[4,-12]][2,2]", "11"
        )

    def test_w32_projection_onto_twelve_sixteen_direction_shifted(self):
        self.assertShown("dot([13,7],[12,16])/dot([12,16],[12,16])", "67/100")
        self.assertShown("(67/100)*12", "201/25")
        self.assertShown("(67/100)*16", "268/25")

    def test_w32_gram_matrix_skewed_columns_thirteen(self):
        self.assertShown("dot([13,6],[13,6])", "205")
        self.assertShown("dot([13,6],[8,11])", "170")
        self.assertShown("dot([8,11],[8,11])", "185")

    def test_w32_shear_transformation_horizontal_vector_fifteen(self):
        self.assertShown("[[1,15],[0,1]]*[5,2]", "[35, 2]")

    def test_w32_rotation_sixty_degrees_of_twentyfold_unit(self):
        self.assertShown("simplify(20*cos(pi/3)-10)", "0")
        self.assertShown("simplify(20*sin(pi/3)-10*sqrt(3))", "0")

    def test_w32_eigenvector_antisymmetric_mode_seventeen(self):
        self.assertShown("[[17,7],[7,17]]*[1,-1]", "[10, -10]")

    def test_w32_quadratic_form_weighted_diagonal_fifteen_eleven(self):
        self.assertShown("dot([2,1],[[15,0],[0,11]]*[2,1])", "71")

    def test_w32_normal_equations_gram_system_twenty_five(self):
        self.assertShown(
            "linearSolve([[25,12],[12,21]],[62,45]).solution",
            "[2, 1]",
        )

    def test_w32_adjoint_complex_matrix_mixed_entries_thirteen(self):
        self.assertShown(
            "adjoint([[13+im,14],[13*im,12-im]])",
            "[[13 - im, -13*im], [14, 12 + im]]",
        )


class W32ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w32_binomial_fifteen_successes_thirty_two_fair_trials(self):
        # C(32,15) = 565722720.
        self.assertShown("565722720*(1/2)^32", "17678835/134217728")

    def test_w32_poisson_fourteen_events_rate_fourteen(self):
        value = run(
            "numeric(((14^14)/87178291200)*exp(-14), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (14**14 / 87178291200) * math.exp(-14),
            places=14,
        )

    def test_w32_geometric_sixteenth_mean_and_variance(self):
        self.assertShown("1/(1/16)", "16")
        self.assertShown("(1-1/16)/(1/16)^2", "240")

    def test_w32_exponential_rate_fourteen_variance_median(self):
        self.assertShown("1/14^2", "1/196")
        value = run("numeric(log(2)/14, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 14, places=14
        )

    def test_w32_normal_posterior_precision_196_observations(self):
        self.assertShown("1/196+196/14", "2745/196")

    def test_w32_beta_posterior_mean_seventeen_successes(self):
        self.assertShown("(14+17)/(14+15+17+14)", "31/60")

    def test_w32_entropy_uniform_sixteen_thousand_384_outcomes(self):
        self.assertShown(
            "simplify(-16384*(1/16384)*log(1/16384)/log(2))", "14"
        )

    def test_w32_binary_entropy_one_sixteen_thousand_384th(self):
        value = run(
            "numeric(-((1/16384)*log(1/16384)"
            "+(16383/16384)*log(16383/16384))/log(2), digits:16)"
        )
        expected = -(
            (1 / 16384) * math.log2(1 / 16384)
            + (16383 / 16384) * math.log2(16383 / 16384)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w32_kl_bernoulli_16384th_against_half(self):
        value = run(
            "numeric((1/16384)*log(1/8192)"
            "+(16383/16384)*log(16383/8192), digits:16)"
        )
        expected = (1 / 16384) * math.log(1 / 8192) + (
            16383 / 16384
        ) * math.log(16383 / 8192)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w32_fisher_information_bernoulli_sixteenth(self):
        self.assertShown("1/((1/16)*(15/16))", "256/15")

    def test_w32_normal_mean_mle_four_observations_forty_two(self):
        self.assertShown("(14+28+42+84)/4", "42")

    def test_w32_hoeffding_bound_fourteen_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-28), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-28), places=14
        )

    def test_w32_chebyshev_bound_variance_hundred_forty_four(self):
        self.assertShown("144/18^2", "4/9")

    def test_w32_markov_stationary_distribution_ninths(self):
        self.assertShown("(8/9)*(35/36)+(1/9)*(8/36)", "8/9")
        self.assertShown("(8/9)*(1/36)+(1/9)*(28/36)", "1/9")

    def test_w32_covariance_and_sum_variance_thirteen(self):
        self.assertShown("(1/10)*13*26", "169/5")
        self.assertShown("169+676+2*(169/5)", "4563/5")


class W32NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w32_newton_step_for_sqrt_seventy_one(self):
        self.assertShown("8-(8^2-71)/(2*8)", "135/16")

    def test_w32_secant_step_for_sqrt_seventy_one(self):
        self.assertShown(
            "9-(9^2-71)*(9-8)/((9^2-71)-(8^2-71))", "143/17"
        )

    def test_w32_bisection_midpoint_sqrt_seventy_one_bracket(self):
        self.assertShown("(8+9)/2", "17/2")
        self.assertShown("(17/2)^2-71", "5/4")

    def test_w32_simpson_rule_quartic_sixteenfold_interval(self):
        self.assertShown("(8/3)*(0+4*8^4+16^4)", "655360/3")

    def test_w32_composite_trapezoid_exponential_twelvefold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+exp(12))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 12))
             + math.e**12) / 2,
            delta=1e-6,
        )

    def test_w32_conjugate_gradient_step_diagonal_sixteen_twenty(self):
        self.assertShown(
            "dot([32,40],[32,40])"
            "/dot([32,40],[[16,0],[0,20]]*[32,40])",
            "41/756",
        )

    def test_w32_jacobi_first_sweep_eighteen_fifteen_system(self):
        self.assertShown("54/18", "3")
        self.assertShown("54/15", "18/5")

    def test_w32_gauss_seidel_first_sweep_eighteen_fifteen_system(self):
        self.assertShown("(54-3)/15", "17/5")

    def test_w32_contraction_eighth_after_eight_iterations(self):
        self.assertShown("16777216*(1/8)^8", "1")

    def test_w32_gradient_descent_step_shifted_quadratic_sixteen(self):
        self.assertShown("7-(1/8)*2*(7-16)", "37/4")

    def test_w32_lp_capacity_vertex_weighted_values_sixteen(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=32 and x<=18 "
            "and y<=19; maximize f:16*x+15*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 498)
        self.assertEqual(r["point"]["x"].term, 18)
        self.assertEqual(r["point"]["y"].term, 14)

    def test_w32_binary_knapsack_capacity_thirty_two(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:14*x+15*y+18*z<=32; "
            "maximize f:15*x+16*y+32*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 47)

    def test_w32_integer_minimum_seventeen_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:17*x>=161 and x<=22; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w32_quadratic_projection_onto_upper_interval_seventeen(self):
        r = run(
            "model M(){decision x; constraint c:x>=12 and x<=15; "
            "minimize f:(x-17)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 15)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w32_weighted_policy_favors_second_objective_thirteenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=32; "
            "minimize a:x; minimize b:32-x}; "
            "solve(M(), policy:weighted(a:1,b:13))"
        )
        self.assertEqual(r["point"]["x"].term, 32)


class W32DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w32_affine_ode_fifteenfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=15*y(t)-30, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(15)))"
        )
        self.assertEqual(show(r), "0")

    def test_w32_separable_fourteenfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=14*y(t)^2, y, "
              "t in interval(0,1/28), [y(0)=1])).solution(1/28)"
        )
        self.assertEqual(show(r), "2")

    def test_w32_logistic_ode_capacity_thirty_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/30), "
              "y, t in interval(0,1), [y(0)=6])).solution(1)"
              "-30/(1+4*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w32_sine_forcing_ode_fifteenfold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(15*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/15)"
        )
        self.assertEqual(show(r), "2/15")

    def test_w32_heat_eigenmode_length_twenty_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,20), t in interval(0,1)], "
            "[u(0,t)=0, u(20,t)=0, u(x,0)=sin(pi*x/20)]); "
            "solve(rod).solution(10,1)"
        )
        self.assertShown(src, "exp(-pi^2/400)")

    def test_w32_rk4_fourteenfold_decay_tenth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-14*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/10).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-14), delta=0.001
        )

    def test_w32_rsa_mod_seventeen_hundred_sixty_three_round_trip(self):
        # p=41,q=43,e=11,d=611; 2^11=285 mod 1763 decrypts to 2.
        self.assertShown("2^11-1763*floor(2^11/1763)", "285")
        self.assertShown("285^611-1763*floor(285^611/1763)", "2")

    def test_w32_order_of_two_mod_sixty_one(self):
        self.assertShown("2^30-61*floor(2^30/61)", "60")
        self.assertShown("2^60-61*floor(2^60/61)", "1")

    def test_w32_legendre_symbol_nineteen_mod_forty_three(self):
        # Euler criterion: 19^21=-1 mod 43, so (19/43)=-1.
        self.assertShown("19^21-43*floor(19^21/43)", "42")

    def test_w32_elliptic_curve_doubling_point_five_eleven(self):
        # On y^2=x^3-4, the tangent slope at (5,11) is 75/22.
        self.assertShown("(3*5^2)/(2*11)", "75/22")
        self.assertShown("(75/22)^2-2*5", "785/484")
        self.assertShown("(75/22)*(5-785/484)-11", "5497/10648")

    def test_w32_three_cycle_conjugacy_class_size_s20(self):
        self.assertShown("20*19*18/3", "2280")

    def test_w32_ring_proof_difference_of_squares_shift_sixteen(self):
        r = run(
            "theorem t(x:Real) prove (x-16)*(x+16)=x^2-256 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w32_order_proof_from_lower_bound_hypothesis_seventeen(self):
        r = run(
            "theorem t(x:Real) given x>=17 prove 15*x-16>=239 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w32_squares_proof_thirteenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (13*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w32_check_shifted_logarithm_obligation_fourteen(self):
        r = run("symbol x: Real; check(log(x+14))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+14 > 0",))


if __name__ == "__main__":
    unittest.main()
