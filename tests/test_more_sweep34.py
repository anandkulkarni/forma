"""Wave-39 Python sweep in college/graduate mathematical contexts.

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


class W39AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w39_arctangent_taylor_thirty_seventh_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21+x^23/23"
            "-x^25/25+x^27/27-x^29/29+x^31/31-x^33/33+x^35/35)"
            "/x^37, x, 0)",
            "1/37",
        )

    def test_w39_twentyninefold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(29x) is 29^4/4! = 707281/24.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(29*x)-1-29*x-(841/2)*x^2-(24389/6)*x^3)"
            "/x^4, x, 0)",
            "707281/24",
        )

    def test_w39_vigesic_exponential_moment_unit_interval(self):
        # int_0^1 x^20 e^-x dx = 20! - (sum_{k=0}^{20} 20!/k!)/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^20*exp(-x), x, 0, 1)"
            "-(2432902008176640000-6613313319248080001/e))",
            "0",
        )

    def test_w39_sine_fortieth_half_period_integral(self):
        # Wallis: pi * 39!!/40!!.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^40, x, 0, pi)"
            "-34461632205*pi/274877906944)",
            "0",
        )

    def test_w39_cosine_thirty_eighth_quarter_period_integral(self):
        # Wallis: (pi/2) * 37!!/38!!.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^38, x, 0, pi/2)"
            "-4418157975*pi/68719476736)",
            "0",
        )

    def test_w39_scaled_arctangent_integral_to_nineteen(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(361+x^2), x, 0, 19)-pi/76)",
            "0",
        )

    def test_w39_twentytwofold_arctangent_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(22*x), x), x=1/22)",
            "11",
        )

    def test_w39_twentythreefold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(23*x), x, 2), x=pi/46)",
            "-529",
        )

    def test_w39_shifted_square_root_difference_quotient_484(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(484+x)-22)/x, x, 0)",
            "1/44",
        )

    def test_w39_gradient_nonadecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^19*y^2,[x,y])[1], x=1, y=2)",
            "76",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^19*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w39_hessian_tetradecic_undecic_plus_octodecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^14*y^11+x^18,[x,y])",
            "[[306*x^16 + 182*x^12*y^11, 154*x^13*y^10], "
            "[154*x^13*y^10, 110*x^14*y^9]]",
        )

    def test_w39_complex_square_twentytwo_plus_i(self):
        self.assertShown("expand((22+im)^2)", "483 + 44*im")

    def test_w39_exponential_three_pi_over_four_components(self):
        self.assertShown(
            "simplify(real(exp(3*im*pi/4))+sqrt(2)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(3*im*pi/4))-sqrt(2)/2)", "0"
        )

    def test_w39_complex_quotient_conjugate_pair_twentyone(self):
        self.assertShown(
            "simplify((21+im)/(21-im)-(440+42*im)/442)", "0"
        )

    def test_w39_sum_of_first_thirty_cubes(self):
        self.assertShown("sum(i in 1..30, i^3)", "216225")


class W39LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w39_matrix_vector_product_signed_rows_twenty(self):
        self.assertShown("[[22,-7],[10,21]]*[2,3]", "[23, 83]")

    def test_w39_transpose_gram_triangular_factor_twentyone(self):
        self.assertShown(
            "transpose([[21,10],[0,20]])*[[21,10],[0,20]]",
            "[[441, 210], [210, 500]]",
        )

    def test_w39_dot_product_three_dimensions_mixed_signs_twenty(self):
        self.assertShown("dot([20,-9,21],[3,5,-2])", "-27")

    def test_w39_two_by_two_linear_system_solution_twentythree(self):
        self.assertShown(
            "linearSolve([[23,9],[9,20]],[73,78]).solution",
            "[2, 3]",
        )

    def test_w39_unimodular_inverse_product_identity_twentytwo(self):
        self.assertShown(
            "[[22,21],[1,1]]*[[1,-21],[-1,22]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w39_three_by_three_determinant_tridiagonal_twentyone(self):
        self.assertShown("21*(21*21-1)-1*(1*21-1*0)", "9219")

    def test_w39_trace_from_diagonal_entries_thirtyone(self):
        self.assertShown(
            "[[31,3],[4,-12]][1,1]+[[31,3],[4,-12]][2,2]", "19"
        )

    def test_w39_projection_onto_twelve_sixteen_direction_twenty(self):
        self.assertShown("dot([20,9],[12,16])/dot([12,16],[12,16])", "24/25")
        self.assertShown("(24/25)*12", "288/25")
        self.assertShown("(24/25)*16", "384/25")

    def test_w39_gram_matrix_skewed_columns_twenty(self):
        self.assertShown("dot([20,8],[20,8])", "464")
        self.assertShown("dot([20,8],[10,13])", "304")
        self.assertShown("dot([10,13],[10,13])", "269")

    def test_w39_shear_transformation_horizontal_vector_twentytwo(self):
        self.assertShown("[[1,22],[0,1]]*[5,2]", "[49, 2]")

    def test_w39_rotation_sixty_degrees_of_thirtytwofold_unit(self):
        self.assertShown("simplify(32*cos(pi/3)-16)", "0")
        self.assertShown("simplify(32*sin(pi/3)-16*sqrt(3))", "0")

    def test_w39_eigenvector_antisymmetric_mode_twentyfour(self):
        self.assertShown("[[24,9],[9,24]]*[1,-1]", "[15, -15]")

    def test_w39_quadratic_form_weighted_diagonal_twentytwo_thirteen(self):
        self.assertShown("dot([2,1],[[22,0],[0,13]]*[2,1])", "101")

    def test_w39_normal_equations_gram_system_thirtytwo(self):
        self.assertShown(
            "linearSolve([[32,14],[14,23]],[78,51]).solution",
            "[2, 1]",
        )

    def test_w39_adjoint_complex_matrix_mixed_entries_twenty(self):
        self.assertShown(
            "adjoint([[20+im,21],[20*im,18-im]])",
            "[[20 - im, -20*im], [21, 18 + im]]",
        )


class W39ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w39_binomial_twentytwo_successes_forty_six_fair_trials(self):
        # C(46,22) = 7890371113950.
        self.assertShown(
            "7890371113950*(1/2)^46", "3945185556975/35184372088832"
        )

    def test_w39_poisson_twentyone_events_rate_twentyone(self):
        value = run(
            "numeric(((21^21)/51090942171709440000)*exp(-21), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (21**21 / 51090942171709440000) * math.exp(-21),
            places=14,
        )

    def test_w39_geometric_twenty_third_mean_and_variance(self):
        self.assertShown("1/(1/23)", "23")
        self.assertShown("(1-1/23)/(1/23)^2", "506")

    def test_w39_exponential_rate_twentyone_variance_median(self):
        self.assertShown("1/21^2", "1/441")
        value = run("numeric(log(2)/21, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 21, places=14
        )

    def test_w39_normal_posterior_precision_441_observations(self):
        self.assertShown("1/441+441/21", "9262/441")

    def test_w39_beta_posterior_mean_twenty_three_successes(self):
        self.assertShown("(21+23)/(21+22+23+20)", "22/43")

    def test_w39_entropy_uniform_2097152_outcomes(self):
        self.assertShown(
            "simplify(-2097152*(1/2097152)*log(1/2097152)/log(2))", "21"
        )

    def test_w39_binary_entropy_one_2097152nd(self):
        value = run(
            "numeric(-((1/2097152)*log(1/2097152)"
            "+(2097151/2097152)*log(2097151/2097152))/log(2), digits:16)"
        )
        expected = -(
            (1 / 2097152) * math.log2(1 / 2097152)
            + (2097151 / 2097152) * math.log2(2097151 / 2097152)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w39_kl_bernoulli_2097152nd_against_half(self):
        value = run(
            "numeric((1/2097152)*log(1/1048576)"
            "+(2097151/2097152)*log(2097151/1048576), digits:16)"
        )
        expected = (1 / 2097152) * math.log(1 / 1048576) + (
            2097151 / 2097152
        ) * math.log(2097151 / 1048576)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w39_fisher_information_bernoulli_twenty_third(self):
        self.assertShown("1/((1/23)*(22/23))", "529/22")

    def test_w39_normal_mean_mle_four_observations_sixtythree(self):
        self.assertShown("(21+42+63+126)/4", "63")

    def test_w39_hoeffding_bound_twenty_two_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-44), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-44), places=14
        )

    def test_w39_chebyshev_bound_variance_four_hundred_twentythree(self):
        self.assertShown("400/23^2", "400/529")

    def test_w39_markov_stationary_distribution_twentyseconds(self):
        self.assertShown("(21/22)*(41/42)+(1/22)*(1/2)", "21/22")
        self.assertShown("(21/22)*(1/42)+(1/22)*(1/2)", "1/22")

    def test_w39_covariance_and_sum_variance_twenty(self):
        self.assertShown("(1/10)*20*40", "80")
        self.assertShown("400+1600+2*80", "2160")


class W39NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w39_newton_step_for_sqrt_ninety_three(self):
        self.assertShown("10-(10^2-93)/(2*10)", "193/20")

    def test_w39_secant_step_for_sqrt_ninety_three(self):
        self.assertShown(
            "10-(10^2-93)*(10-9)/((10^2-93)-(9^2-93))", "183/19"
        )

    def test_w39_bisection_midpoint_sqrt_ninety_three_bracket(self):
        self.assertShown("(9+10)/2", "19/2")
        self.assertShown("(19/2)^2-93", "-11/4")

    def test_w39_simpson_rule_quartic_thirtyfold_interval(self):
        self.assertShown("(30/6)*(0+4*15^4+30^4)", "5062500")

    def test_w39_composite_trapezoid_exponential_nineteenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+2*exp(12)+2*exp(13)"
            "+2*exp(14)+2*exp(15)+2*exp(16)+2*exp(17)"
            "+2*exp(18)+exp(19))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 19))
             + math.e**19) / 2,
            delta=5,
        )

    def test_w39_conjugate_gradient_step_diagonal_twentythree_twentyseven(self):
        self.assertShown(
            "dot([46,54],[46,54])"
            "/dot([46,54],[[23,0],[0,27]]*[46,54])",
            "629/15925",
        )

    def test_w39_jacobi_first_sweep_twentyfive_twentytwo_system(self):
        self.assertShown("75/25", "3")
        self.assertShown("66/22", "3")

    def test_w39_gauss_seidel_first_sweep_twentyfive_twentytwo_system(self):
        self.assertShown("(66-3)/22", "63/22")

    def test_w39_contraction_tenth_after_thirteen_iterations(self):
        self.assertShown("10000000000000*(1/10)^13", "1")

    def test_w39_gradient_descent_step_shifted_quadratic_twentythree(self):
        self.assertShown("8-(1/8)*2*(8-23)", "47/4")

    def test_w39_lp_capacity_vertex_weighted_values_twentythree(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=44 and x<=25 "
            "and y<=25; maximize f:23*x+22*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 993)
        self.assertEqual(r["point"]["x"].term, 25)
        self.assertEqual(r["point"]["y"].term, 19)

    def test_w39_binary_knapsack_capacity_forty_four(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:21*x+22*y+24*z<=44; "
            "maximize f:22*x+23*y+42*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 45)

    def test_w39_integer_minimum_twentythree_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:23*x>=253 and x<=29; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 11)

    def test_w39_quadratic_projection_onto_upper_interval_twentyfour(self):
        r = run(
            "model M(){decision x; constraint c:x>=19 and x<=22; "
            "minimize f:(x-24)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 22)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w39_weighted_policy_favors_second_objective_twentyfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=44; "
            "minimize a:x; minimize b:44-x}; "
            "solve(M(), policy:weighted(a:1,b:20))"
        )
        self.assertEqual(r["point"]["x"].term, 44)


class W39DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w39_affine_ode_twentytwofold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=22*y(t)-44, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(22)))"
        )
        self.assertEqual(show(r), "0")

    def test_w39_separable_twentyonefold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=21*y(t)^2, y, "
              "t in interval(0,1/42), [y(0)=1])).solution(1/42)"
        )
        self.assertEqual(show(r), "2")

    def test_w39_logistic_ode_capacity_forty_six_quarter_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/46), "
              "y, t in interval(0,1), [y(0)=23/2])).solution(1)"
              "-46/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w39_sine_forcing_ode_twentythreefold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(23*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/23)"
        )
        self.assertEqual(show(r), "2/23")

    def test_w39_heat_eigenmode_length_thirtyfour_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,34), t in interval(0,1)], "
            "[u(0,t)=0, u(34,t)=0, u(x,0)=sin(pi*x/34)]); "
            "solve(rod).solution(17,1)"
        )
        self.assertShown(src, "exp(-pi^2/1156)")

    def test_w39_rk4_twentyonefold_decay_twenty_seventh_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-21*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/27).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-21), delta=0.0000001
        )

    def test_w39_rsa_mod_fifty_one_eighty_three_round_trip(self):
        # p=71,q=73,e=13,d=3877; 2^13=3009 mod 5183 decrypts to 2.
        self.assertShown("2^13-5183*floor(2^13/5183)", "3009")
        self.assertShown("3009^3877-5183*floor(3009^3877/5183)", "2")

    def test_w39_order_of_two_mod_ninety_seven(self):
        # 2^48=1 mod 97, while 2^24 and 2^16 are not 1, so order 48.
        self.assertShown("2^48-97*floor(2^48/97)", "1")
        self.assertShown("2^24-97*floor(2^24/97)", "96")
        self.assertShown("2^16-97*floor(2^16/97)", "61")

    def test_w39_legendre_symbol_fifty_three_mod_seventy_nine(self):
        # Euler criterion: 53^39=-1 mod 79, so (53/79)=-1.
        self.assertShown("53^39-79*floor(53^39/79)", "78")

    def test_w39_elliptic_curve_doubling_point_twelve_thirtythree(self):
        # On y^2=x^3-639, the tangent slope at (12,33) is 72/11.
        self.assertShown("(3*12^2)/(2*33)", "72/11")
        self.assertShown("(72/11)^2-2*12", "2280/121")
        self.assertShown("(72/11)*(12-2280/121)-33", "-103539/1331")

    def test_w39_three_cycle_conjugacy_class_size_s27(self):
        self.assertShown("27*26*25/3", "5850")

    def test_w39_ring_proof_difference_of_squares_shift_twentythree(self):
        r = run(
            "theorem t(x:Real) prove (x-23)*(x+23)=x^2-529 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w39_order_proof_from_lower_bound_hypothesis_twentyfour(self):
        r = run(
            "theorem t(x:Real) given x>=24 prove 20*x-20>=460 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w39_squares_proof_twentyfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (20*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w39_check_shifted_logarithm_obligation_twentyone(self):
        r = run("symbol x: Real; check(log(x+21))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+21 > 0",))


if __name__ == "__main__":
    unittest.main()
