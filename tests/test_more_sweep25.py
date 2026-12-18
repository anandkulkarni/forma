"""Wave-30 Python sweep in college/graduate mathematical contexts.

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


class W30AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w30_arctangent_taylor_nineteenth_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17)/x^19, x, 0)",
            "-1/19",
        )

    def test_w30_thirteenfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(13x) is 13^4/4! = 28561/24.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(13*x)-1-13*x-169*x^2/2-2197*x^3/6)/x^4, x, 0)",
            "28561/24",
        )

    def test_w30_undecic_exponential_moment_unit_interval(self):
        # int_0^1 x^11 e^-x dx = 39916800 - 108505112/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^11*exp(-x), x, 0, 1)"
            "-(39916800-108505112/e))",
            "0",
        )

    def test_w30_sine_twenty_second_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^22, x, 0, pi)"
            "-88179*pi/524288)",
            "0",
        )

    def test_w30_cosine_twentieth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^20, x, 0, pi/2)"
            "-46189*pi/524288)",
            "0",
        )

    def test_w30_scaled_arctangent_integral_to_ten(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(100+x^2), x, 0, 10)-pi/40)",
            "0",
        )

    def test_w30_twelvefold_arctangent_derivative_at_twelfth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(12*x), x), x=1/12)",
            "6",
        )

    def test_w30_thirteenfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(13*x), x, 2), x=pi/26)",
            "-169",
        )

    def test_w30_shifted_square_root_difference_quotient_169(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(169+x)-13)/x, x, 0)",
            "1/26",
        )

    def test_w30_gradient_decic_square_point(self):
        # grad(x^10 y^2) = (10x^9 y^2, 2x^10 y) = (40,4) at (1,2).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^10*y^2,[x,y])[1], x=1, y=2)",
            "40",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^10*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w30_hessian_quintic_sextic_plus_nonic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^5*y^6+x^9,[x,y])",
            "[[72*x^7 + 20*x^3*y^6, 30*x^4*y^5], "
            "[30*x^4*y^5, 30*x^5*y^4]]",
        )

    def test_w30_complex_square_thirteen_plus_i(self):
        self.assertShown("expand((13+im)^2)", "168 + 26*im")

    def test_w30_exponential_five_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(5*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(5*im*pi/6))-1/2)", "0"
        )

    def test_w30_complex_quotient_conjugate_pair_twelve(self):
        self.assertShown(
            "simplify((12+im)/(12-im)-(143+24*im)/145)", "0"
        )

    def test_w30_sum_of_first_twenty_one_cubes(self):
        self.assertShown("sum(i in 1..21, i^3)", "53361")


class W30LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w30_matrix_vector_product_signed_rows_eleven(self):
        self.assertShown("[[13,-6],[9,12]]*[2,3]", "[8, 54]")

    def test_w30_transpose_gram_triangular_factor_twelve(self):
        self.assertShown(
            "transpose([[12,9],[0,11]])*[[12,9],[0,11]]",
            "[[144, 108], [108, 202]]",
        )

    def test_w30_dot_product_three_dimensions_mixed_signs_eleven(self):
        self.assertShown("dot([11,-8,13],[3,5,-2])", "-33")

    def test_w30_two_by_two_linear_system_solution_fourteen(self):
        self.assertShown(
            "linearSolve([[14,6],[6,11]],[46,45]).solution",
            "[2, 3]",
        )

    def test_w30_unimodular_inverse_product_identity_thirteen(self):
        self.assertShown(
            "[[13,12],[1,1]]*[[1,-12],[-1,13]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w30_three_by_three_determinant_tridiagonal_twelve(self):
        self.assertShown("12*(12*12-1)-1*(1*12-1*0)", "1704")

    def test_w30_trace_from_diagonal_entries_twenty_one(self):
        self.assertShown(
            "[[21,3],[4,-11]][1,1]+[[21,3],[4,-11]][2,2]", "10"
        )

    def test_w30_projection_onto_ten_fifteen_direction(self):
        self.assertShown("dot([11,6],[10,15])/dot([10,15],[10,15])", "8/13")
        self.assertShown("(8/13)*10", "80/13")
        self.assertShown("(8/13)*15", "120/13")

    def test_w30_gram_matrix_skewed_columns_eleven(self):
        self.assertShown("dot([11,5],[11,5])", "146")
        self.assertShown("dot([11,5],[7,9])", "122")
        self.assertShown("dot([7,9],[7,9])", "130")

    def test_w30_shear_transformation_horizontal_vector_thirteen(self):
        self.assertShown("[[1,13],[0,1]]*[5,2]", "[31, 2]")

    def test_w30_rotation_sixty_degrees_of_sixteenfold_unit(self):
        self.assertShown("simplify(16*cos(pi/3)-8)", "0")
        self.assertShown("simplify(16*sin(pi/3)-8*sqrt(3))", "0")

    def test_w30_eigenvector_antisymmetric_mode_fifteen(self):
        self.assertShown("[[15,6],[6,15]]*[1,-1]", "[9, -9]")

    def test_w30_quadratic_form_weighted_diagonal_thirteen_nine(self):
        self.assertShown("dot([2,1],[[13,0],[0,9]]*[2,1])", "61")

    def test_w30_normal_equations_gram_system_twenty_two(self):
        self.assertShown(
            "linearSolve([[22,11],[11,18]],[55,40]).solution",
            "[2, 1]",
        )

    def test_w30_adjoint_complex_matrix_mixed_entries_eleven(self):
        self.assertShown(
            "adjoint([[11+im,12],[11*im,10-im]])",
            "[[11 - im, -11*im], [12, 10 + im]]",
        )


class W30ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w30_binomial_thirteen_successes_twenty_eight_fair_trials(self):
        # C(28,13) = 37442160.
        self.assertShown("37442160*(1/2)^28", "2340135/16777216")

    def test_w30_poisson_twelve_events_rate_twelve(self):
        value = run(
            "numeric(((12^12)/479001600)*exp(-12), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (12**12 / 479001600) * math.exp(-12),
            places=14,
        )

    def test_w30_geometric_fourteenth_mean_and_variance(self):
        self.assertShown("1/(1/14)", "14")
        self.assertShown("(1-1/14)/(1/14)^2", "182")

    def test_w30_exponential_rate_twelve_variance_median(self):
        self.assertShown("1/12^2", "1/144")
        value = run("numeric(log(2)/12, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 12, places=14
        )

    def test_w30_normal_posterior_precision_144_observations(self):
        self.assertShown("1/144+144/12", "1729/144")

    def test_w30_beta_posterior_mean_fifteen_successes(self):
        self.assertShown("(12+15)/(12+13+15+12)", "27/52")

    def test_w30_entropy_uniform_four_thousand_ninety_six_outcomes(self):
        self.assertShown(
            "simplify(-4096*(1/4096)*log(1/4096)/log(2))", "12"
        )

    def test_w30_binary_entropy_one_four_thousand_ninety_sixth(self):
        value = run(
            "numeric(-((1/4096)*log(1/4096)"
            "+(4095/4096)*log(4095/4096))/log(2), digits:16)"
        )
        expected = -(
            (1 / 4096) * math.log2(1 / 4096)
            + (4095 / 4096) * math.log2(4095 / 4096)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w30_kl_bernoulli_4096th_against_half(self):
        value = run(
            "numeric((1/4096)*log(1/2048)"
            "+(4095/4096)*log(4095/2048), digits:16)"
        )
        expected = (1 / 4096) * math.log(1 / 2048) + (
            4095 / 4096
        ) * math.log(4095 / 2048)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w30_fisher_information_bernoulli_fourteenth(self):
        self.assertShown("1/((1/14)*(13/14))", "196/13")

    def test_w30_normal_mean_mle_four_observations_thirty_six(self):
        self.assertShown("(12+24+36+72)/4", "36")

    def test_w30_hoeffding_bound_twelve_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-24), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-24), places=14
        )

    def test_w30_chebyshev_bound_variance_hundred_ten(self):
        self.assertShown("100/10^2", "1")

    def test_w30_markov_stationary_distribution_sevenths(self):
        self.assertShown("(6/7)*(19/20)+(1/7)*(3/10)", "6/7")
        self.assertShown("(6/7)*(1/20)+(1/7)*(7/10)", "1/7")

    def test_w30_covariance_and_sum_variance_eleven(self):
        self.assertShown("(1/10)*11*22", "121/5")
        self.assertShown("121+484+2*(121/5)", "3267/5")


class W30NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w30_newton_step_for_sqrt_sixty_one(self):
        self.assertShown("8-(8^2-61)/(2*8)", "125/16")

    def test_w30_secant_step_for_sqrt_sixty_one(self):
        self.assertShown(
            "8-(8^2-61)*(8-7)/((8^2-61)-(7^2-61))", "39/5"
        )

    def test_w30_bisection_midpoint_sqrt_sixty_one_bracket(self):
        self.assertShown("(7+8)/2", "15/2")
        self.assertShown("(15/2)^2-61", "-19/4")

    def test_w30_simpson_rule_quartic_twelvefold_interval(self):
        self.assertShown("(6/3)*(0+4*6^4+12^4)", "51840")

    def test_w30_composite_trapezoid_exponential_tenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+exp(10))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 10))
             + math.e**10) / 2,
            delta=1e-9,
        )

    def test_w30_conjugate_gradient_step_diagonal_thirteen_sixteen(self):
        self.assertShown(
            "dot([26,32],[26,32])"
            "/dot([26,32],[[13,0],[0,16]]*[26,32])",
            "425/6293",
        )

    def test_w30_jacobi_first_sweep_sixteen_thirteen_system(self):
        self.assertShown("48/16", "3")
        self.assertShown("48/13", "48/13")

    def test_w30_gauss_seidel_first_sweep_sixteen_thirteen_system(self):
        self.assertShown("(48-3)/13", "45/13")

    def test_w30_contraction_sixth_after_six_iterations(self):
        self.assertShown("46656*(1/6)^6", "1")

    def test_w30_gradient_descent_step_shifted_quadratic_fourteen(self):
        self.assertShown("7-(1/8)*2*(7-14)", "35/4")

    def test_w30_lp_capacity_vertex_weighted_values_fourteen(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=28 and x<=16 "
            "and y<=17; maximize f:14*x+13*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 380)
        self.assertEqual(r["point"]["x"].term, 16)
        self.assertEqual(r["point"]["y"].term, 12)

    def test_w30_binary_knapsack_capacity_twenty_eight(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:12*x+13*y+16*z<=28; "
            "maximize f:13*x+15*y+29*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 42)

    def test_w30_integer_minimum_fifteen_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:15*x>=141 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w30_quadratic_projection_onto_upper_interval_fifteen(self):
        r = run(
            "model M(){decision x; constraint c:x>=10 and x<=13; "
            "minimize f:(x-15)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 13)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w30_weighted_policy_favors_second_objective_elevenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=28; "
            "minimize a:x; minimize b:28-x}; "
            "solve(M(), policy:weighted(a:1,b:11))"
        )
        self.assertEqual(r["point"]["x"].term, 28)


class W30DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w30_affine_ode_thirteenfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=13*y(t)-26, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(13)))"
        )
        self.assertEqual(show(r), "0")

    def test_w30_separable_twelvefold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=12*y(t)^2, y, "
              "t in interval(0,1/24), [y(0)=1])).solution(1/24)"
        )
        self.assertEqual(show(r), "2")

    def test_w30_logistic_ode_capacity_twenty_six_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/26), "
              "y, t in interval(0,1), [y(0)=13/2])).solution(1)"
              "-26/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w30_sine_forcing_ode_thirteenfold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(13*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/13)"
        )
        self.assertEqual(show(r), "2/13")

    def test_w30_heat_eigenmode_length_sixteen_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,16), t in interval(0,1)], "
            "[u(0,t)=0, u(16,t)=0, u(x,0)=sin(pi*x/16)]); "
            "solve(rod).solution(8,1)"
        )
        self.assertShown(src, "exp(-pi^2/256)")

    def test_w30_rk4_twelvefold_decay_tenth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-12*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/10).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-12), delta=0.001
        )

    def test_w30_rsa_mod_eleven_hundred_eighty_nine_round_trip(self):
        # p=29,q=41,e=3,d=747; 2^3=8 mod 1189 decrypts to 2.
        self.assertShown("2^3-1189*floor(2^3/1189)", "8")
        self.assertShown("8^747-1189*floor(8^747/1189)", "2")

    def test_w30_order_of_two_mod_fifty_three(self):
        self.assertShown("2^26-53*floor(2^26/53)", "52")
        self.assertShown("2^52-53*floor(2^52/53)", "1")

    def test_w30_legendre_symbol_thirteen_mod_thirty_seven(self):
        # Euler criterion: 13^18=-1 mod 37, so (13/37)=-1.
        self.assertShown("13^18-37*floor(13^18/37)", "36")

    def test_w30_elliptic_curve_doubling_point_two_three(self):
        # On y^2=x^3+1, the tangent slope at (2,3) is 2.
        self.assertShown("(3*2^2)/(2*3)", "2")
        self.assertShown("2^2-2*2", "0")
        self.assertShown("2*(2-0)-3", "1")

    def test_w30_three_cycle_conjugacy_class_size_s18(self):
        self.assertShown("18*17*16/3", "1632")

    def test_w30_ring_proof_difference_of_squares_shift_fourteen(self):
        r = run(
            "theorem t(x:Real) prove (x-14)*(x+14)=x^2-196 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w30_order_proof_from_lower_bound_hypothesis_fifteen(self):
        r = run(
            "theorem t(x:Real) given x>=15 prove 13*x-14>=181 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w30_squares_proof_elevenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (11*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w30_check_shifted_logarithm_obligation_twelve(self):
        r = run("symbol x: Real; check(log(x+12))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+12 > 0",))


if __name__ == "__main__":
    unittest.main()
