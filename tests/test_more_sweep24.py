"""Wave-29 Python sweep in college/graduate mathematical contexts.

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


class W29AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w29_arctangent_taylor_seventeenth_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15)/x^17, x, 0)",
            "1/17",
        )

    def test_w29_twelvefold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(12x) is 12^4/4! = 864.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(12*x)-1-12*x-72*x^2-288*x^3)/x^4, x, 0)",
            "864",
        )

    def test_w29_decic_exponential_moment_unit_interval(self):
        # int_0^1 x^10 e^-x dx = 3628800 - 9864101/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^10*exp(-x), x, 0, 1)"
            "-(3628800-9864101/e))",
            "0",
        )

    def test_w29_sine_twentieth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^20, x, 0, pi)"
            "-46189*pi/262144)",
            "0",
        )

    def test_w29_cosine_eighteenth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^18, x, 0, pi/2)"
            "-12155*pi/131072)",
            "0",
        )

    def test_w29_scaled_arctangent_integral_to_nine(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(81+x^2), x, 0, 9)-pi/36)",
            "0",
        )

    def test_w29_undecuple_arctangent_derivative_at_eleventh(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(11*x), x), x=1/11)",
            "11/2",
        )

    def test_w29_twelvefold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(12*x), x, 2), x=pi/24)",
            "-144",
        )

    def test_w29_shifted_square_root_difference_quotient_144(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(144+x)-12)/x, x, 0)",
            "1/24",
        )

    def test_w29_gradient_nonic_square_point(self):
        # grad(x^9 y^2) = (9x^8 y^2, 2x^9 y) = (36,4) at (1,2).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^9*y^2,[x,y])[1], x=1, y=2)",
            "36",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^9*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w29_hessian_quartic_sextic_plus_octic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^4*y^6+x^8,[x,y])",
            "[[56*x^6 + 12*x^2*y^6, 24*x^3*y^5], "
            "[24*x^3*y^5, 30*x^4*y^4]]",
        )

    def test_w29_complex_square_twelve_plus_i(self):
        self.assertShown("expand((12+im)^2)", "143 + 24*im")

    def test_w29_exponential_seven_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(7*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(7*im*pi/6))+1/2)", "0"
        )

    def test_w29_complex_quotient_conjugate_pair_eleven(self):
        self.assertShown(
            "simplify((11+im)/(11-im)-(60+11*im)/61)", "0"
        )

    def test_w29_sum_of_first_twenty_cubes(self):
        self.assertShown("sum(i in 1..20, i^3)", "44100")


class W29LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w29_matrix_vector_product_signed_rows_ten(self):
        self.assertShown("[[12,-5],[8,11]]*[2,3]", "[9, 49]")

    def test_w29_transpose_gram_triangular_factor_eleven(self):
        self.assertShown(
            "transpose([[11,8],[0,10]])*[[11,8],[0,10]]",
            "[[121, 88], [88, 164]]",
        )

    def test_w29_dot_product_three_dimensions_mixed_signs_ten(self):
        self.assertShown("dot([10,-7,12],[3,5,-2])", "-29")

    def test_w29_two_by_two_linear_system_solution_thirteen(self):
        self.assertShown(
            "linearSolve([[13,5],[5,10]],[41,40]).solution",
            "[2, 3]",
        )

    def test_w29_unimodular_inverse_product_identity_twelve(self):
        self.assertShown(
            "[[12,11],[1,1]]*[[1,-11],[-1,12]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w29_three_by_three_determinant_tridiagonal_eleven(self):
        self.assertShown("11*(11*11-1)-1*(1*11-1*0)", "1309")

    def test_w29_trace_from_diagonal_entries_twenty(self):
        self.assertShown(
            "[[20,3],[4,-10]][1,1]+[[20,3],[4,-10]][2,2]", "10"
        )

    def test_w29_projection_onto_nine_twelve_direction(self):
        self.assertShown("dot([10,5],[9,12])/dot([9,12],[9,12])", "2/3")
        self.assertShown("(2/3)*9", "6")
        self.assertShown("(2/3)*12", "8")

    def test_w29_gram_matrix_skewed_columns_ten(self):
        self.assertShown("dot([10,4],[10,4])", "116")
        self.assertShown("dot([10,4],[6,8])", "92")
        self.assertShown("dot([6,8],[6,8])", "100")

    def test_w29_shear_transformation_horizontal_vector_twelve(self):
        self.assertShown("[[1,12],[0,1]]*[5,2]", "[29, 2]")

    def test_w29_rotation_sixty_degrees_of_fourteenfold_unit(self):
        self.assertShown("simplify(14*cos(pi/3)-7)", "0")
        self.assertShown("simplify(14*sin(pi/3)-7*sqrt(3))", "0")

    def test_w29_eigenvector_antisymmetric_mode_fourteen(self):
        self.assertShown("[[14,5],[5,14]]*[1,-1]", "[9, -9]")

    def test_w29_quadratic_form_weighted_diagonal_twelve_eight(self):
        self.assertShown("dot([2,1],[[12,0],[0,8]]*[2,1])", "56")

    def test_w29_normal_equations_gram_system_twenty(self):
        self.assertShown(
            "linearSolve([[20,10],[10,17]],[50,37]).solution",
            "[2, 1]",
        )

    def test_w29_adjoint_complex_matrix_mixed_entries_ten(self):
        self.assertShown(
            "adjoint([[10+im,11],[10*im,9-im]])",
            "[[10 - im, -10*im], [11, 9 + im]]",
        )


class W29ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w29_binomial_twelve_successes_twenty_six_fair_trials(self):
        # C(26,12) = 9657700.
        self.assertShown("9657700*(1/2)^26", "2414425/16777216")

    def test_w29_poisson_eleven_events_rate_eleven(self):
        value = run(
            "numeric(((11^11)/39916800)*exp(-11), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (11**11 / 39916800) * math.exp(-11),
            places=14,
        )

    def test_w29_geometric_thirteenth_mean_and_variance(self):
        self.assertShown("1/(1/13)", "13")
        self.assertShown("(1-1/13)/(1/13)^2", "156")

    def test_w29_exponential_rate_eleven_variance_median(self):
        self.assertShown("1/11^2", "1/121")
        value = run("numeric(log(2)/11, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 11, places=14
        )

    def test_w29_normal_posterior_precision_121_observations(self):
        self.assertShown("1/121+121/11", "1332/121")

    def test_w29_beta_posterior_mean_fourteen_successes(self):
        self.assertShown("(11+14)/(11+12+14+11)", "25/48")

    def test_w29_entropy_uniform_two_thousand_forty_eight_outcomes(self):
        self.assertShown(
            "simplify(-2048*(1/2048)*log(1/2048)/log(2))", "11"
        )

    def test_w29_binary_entropy_one_two_thousand_forty_eighth(self):
        value = run(
            "numeric(-((1/2048)*log(1/2048)"
            "+(2047/2048)*log(2047/2048))/log(2), digits:16)"
        )
        expected = -(
            (1 / 2048) * math.log2(1 / 2048)
            + (2047 / 2048) * math.log2(2047 / 2048)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w29_kl_bernoulli_2048th_against_half(self):
        value = run(
            "numeric((1/2048)*log(1/1024)"
            "+(2047/2048)*log(2047/1024), digits:16)"
        )
        expected = (1 / 2048) * math.log(1 / 1024) + (
            2047 / 2048
        ) * math.log(2047 / 1024)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w29_fisher_information_bernoulli_thirteenth(self):
        self.assertShown("1/((1/13)*(12/13))", "169/12")

    def test_w29_normal_mean_mle_four_observations_twelve(self):
        self.assertShown("(11+22+33+66)/4", "33")

    def test_w29_hoeffding_bound_eleven_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-22), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-22), places=14
        )

    def test_w29_chebyshev_bound_variance_ninety_ten(self):
        self.assertShown("90/10^2", "9/10")

    def test_w29_markov_stationary_distribution_sixths(self):
        self.assertShown("(5/6)*(29/30)+(1/6)*(5/30)", "5/6")
        self.assertShown("(5/6)*(1/30)+(1/6)*(25/30)", "1/6")

    def test_w29_covariance_and_sum_variance_ten(self):
        self.assertShown("(1/9)*10*20", "200/9")
        self.assertShown("100+400+2*(200/9)", "4900/9")


class W29NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w29_newton_step_for_sqrt_fifty_nine(self):
        self.assertShown("8-(8^2-59)/(2*8)", "123/16")

    def test_w29_secant_step_for_sqrt_fifty_nine(self):
        self.assertShown(
            "8-(8^2-59)*(8-7)/((8^2-59)-(7^2-59))", "23/3"
        )

    def test_w29_bisection_midpoint_sqrt_fifty_nine_bracket(self):
        self.assertShown("(7+8)/2", "15/2")
        self.assertShown("(15/2)^2-59", "-11/4")

    def test_w29_simpson_rule_quartic_tenfold_interval(self):
        self.assertShown("(5/3)*(0+4*5^4+10^4)", "62500/3")

    def test_w29_composite_trapezoid_exponential_ninefold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+exp(9))/2, "
            "digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 9))
             + math.e**9) / 2,
            delta=1e-9,
        )

    def test_w29_conjugate_gradient_step_diagonal_twelve_fifteen(self):
        self.assertShown(
            "dot([24,30],[24,30])"
            "/dot([24,30],[[12,0],[0,15]]*[24,30])",
            "41/567",
        )

    def test_w29_jacobi_first_sweep_fifteen_twelve_system(self):
        self.assertShown("36/15", "12/5")
        self.assertShown("36/12", "3")

    def test_w29_gauss_seidel_first_sweep_fifteen_twelve_system(self):
        self.assertShown("(36-12/5)/12", "14/5")

    def test_w29_contraction_fifth_after_six_iterations(self):
        self.assertShown("15625*(1/5)^6", "1")

    def test_w29_gradient_descent_step_shifted_quadratic_thirteen(self):
        self.assertShown("7-(1/8)*2*(7-13)", "17/2")

    def test_w29_lp_capacity_vertex_weighted_values_thirteen(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=26 and x<=15 "
            "and y<=16; maximize f:13*x+12*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 327)
        self.assertEqual(r["point"]["x"].term, 15)
        self.assertEqual(r["point"]["y"].term, 11)

    def test_w29_binary_knapsack_capacity_twenty_six(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:11*x+12*y+15*z<=26; "
            "maximize f:12*x+14*y+27*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 39)

    def test_w29_integer_minimum_fourteen_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:14*x>=131 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w29_quadratic_projection_onto_upper_interval_fourteen(self):
        r = run(
            "model M(){decision x; constraint c:x>=9 and x<=12; "
            "minimize f:(x-14)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 12)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w29_weighted_policy_favors_second_objective_tenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=26; "
            "minimize a:x; minimize b:26-x}; "
            "solve(M(), policy:weighted(a:1,b:10))"
        )
        self.assertEqual(r["point"]["x"].term, 26)


class W29DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w29_affine_ode_twelvefold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=12*y(t)-24, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(12)))"
        )
        self.assertEqual(show(r), "0")

    def test_w29_separable_undecuple_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=11*y(t)^2, y, "
              "t in interval(0,1/22), [y(0)=1])).solution(1/22)"
        )
        self.assertEqual(show(r), "2")

    def test_w29_logistic_ode_capacity_twenty_four_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/24), "
              "y, t in interval(0,1), [y(0)=6])).solution(1)"
              "-24/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w29_sine_forcing_ode_twelvefold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(12*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/12)"
        )
        self.assertEqual(show(r), "1/6")

    def test_w29_heat_eigenmode_length_fourteen_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,14), t in interval(0,1)], "
            "[u(0,t)=0, u(14,t)=0, u(x,0)=sin(pi*x/14)]); "
            "solve(rod).solution(7,1)"
        )
        self.assertShown(src, "exp(-pi^2/196)")

    def test_w29_rk4_undecuple_decay_tenth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-11*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/10).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-11), delta=0.001
        )

    def test_w29_rsa_mod_eight_hundred_fifty_one_round_trip(self):
        # p=23,q=37,e=5,d=317; 3^5=243 mod 851 decrypts to 3.
        self.assertShown("3^5-851*floor(3^5/851)", "243")
        self.assertShown("243^317-851*floor(243^317/851)", "3")

    def test_w29_order_of_two_mod_forty_seven(self):
        self.assertShown("2^11-47*floor(2^11/47)", "27")
        self.assertShown("2^23-47*floor(2^23/47)", "1")

    def test_w29_legendre_symbol_eleven_mod_thirty_one(self):
        # Euler criterion: 11^15=-1 mod 31, so (11/31)=-1.
        self.assertShown("11^15-31*floor(11^15/31)", "30")

    def test_w29_elliptic_curve_doubling_point_three_five(self):
        # On y^2=x^3-2, the tangent slope at (3,5) is 27/10.
        self.assertShown("(3*3^2)/(2*5)", "27/10")
        self.assertShown("(27/10)^2-2*3", "129/100")
        self.assertShown("(27/10)*(3-129/100)-5", "-383/1000")

    def test_w29_three_cycle_conjugacy_class_size_s17(self):
        self.assertShown("17*16*15/3", "1360")

    def test_w29_ring_proof_difference_of_squares_shift_thirteen(self):
        r = run(
            "theorem t(x:Real) prove (x-13)*(x+13)=x^2-169 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w29_order_proof_from_lower_bound_hypothesis_fourteen(self):
        r = run(
            "theorem t(x:Real) given x>=14 prove 12*x-13>=155 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w29_squares_proof_decuple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (10*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w29_check_shifted_logarithm_obligation_eleven(self):
        r = run("symbol x: Real; check(log(x+11))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+11 > 0",))


if __name__ == "__main__":
    unittest.main()
