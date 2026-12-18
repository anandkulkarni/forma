"""Wave-36 Python sweep in college/graduate mathematical contexts.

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


class W36AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w36_arctangent_taylor_thirty_first_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21+x^23/23"
            "-x^25/25+x^27/27-x^29/29)/x^31, x, 0)",
            "-1/31",
        )

    def test_w36_twentyfourfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(24x) is 24^4/4! = 13824.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(24*x)-1-24*x-288*x^2-2304*x^3)/x^4, x, 0)",
            "13824",
        )

    def test_w36_septendecic_exponential_moment_unit_interval(self):
        # int_0^1 x^17 e^-x dx = 17! - (sum_{k=0}^{17} 17!/k!)/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^17*exp(-x), x, 0, 1)"
            "-(355687428096000-966858672404690/e))",
            "0",
        )

    def test_w36_sine_thirty_fourth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^34, x, 0, pi)"
            "-583401555*pi/4294967296)",
            "0",
        )

    def test_w36_cosine_thirty_second_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^32, x, 0, pi/2)"
            "-300540195*pi/4294967296)",
            "0",
        )

    def test_w36_scaled_arctangent_integral_to_sixteen(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(256+x^2), x, 0, 16)-pi/64)",
            "0",
        )

    def test_w36_eighteenfold_arctangent_derivative_at_eighteenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(18*x), x), x=1/18)",
            "9",
        )

    def test_w36_nineteenfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(19*x), x, 2), x=pi/38)",
            "-361",
        )

    def test_w36_shifted_square_root_difference_quotient_361(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(361+x)-19)/x, x, 0)",
            "1/38",
        )

    def test_w36_gradient_sexdecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^16*y^2,[x,y])[1], x=1, y=2)",
            "64",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^16*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w36_hessian_undecic_octic_plus_quindecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^11*y^8+x^15,[x,y])",
            "[[210*x^13 + 110*x^9*y^8, 88*x^10*y^7], "
            "[88*x^10*y^7, 56*x^11*y^6]]",
        )

    def test_w36_complex_square_nineteen_plus_i(self):
        self.assertShown("expand((19+im)^2)", "360 + 38*im")

    def test_w36_exponential_five_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(5*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(5*im*pi/6))-1/2)", "0"
        )

    def test_w36_complex_quotient_conjugate_pair_eighteen(self):
        self.assertShown(
            "simplify((18+im)/(18-im)-(323+36*im)/325)", "0"
        )

    def test_w36_sum_of_first_twenty_seven_cubes(self):
        self.assertShown("sum(i in 1..27, i^3)", "142884")


class W36LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w36_matrix_vector_product_signed_rows_seventeen(self):
        self.assertShown("[[19,-7],[10,18]]*[2,3]", "[17, 74]")

    def test_w36_transpose_gram_triangular_factor_eighteen(self):
        self.assertShown(
            "transpose([[18,10],[0,17]])*[[18,10],[0,17]]",
            "[[324, 180], [180, 389]]",
        )

    def test_w36_dot_product_three_dimensions_mixed_signs_seventeen(self):
        self.assertShown("dot([17,-9,18],[3,5,-2])", "-30")

    def test_w36_two_by_two_linear_system_solution_twenty(self):
        self.assertShown(
            "linearSolve([[20,9],[9,17]],[67,69]).solution",
            "[2, 3]",
        )

    def test_w36_unimodular_inverse_product_identity_nineteen(self):
        self.assertShown(
            "[[19,18],[1,1]]*[[1,-18],[-1,19]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w36_three_by_three_determinant_tridiagonal_eighteen(self):
        self.assertShown("18*(18*18-1)-1*(1*18-1*0)", "5796")

    def test_w36_trace_from_diagonal_entries_twenty_eight(self):
        self.assertShown(
            "[[28,3],[4,-12]][1,1]+[[28,3],[4,-12]][2,2]", "16"
        )

    def test_w36_projection_onto_twelve_sixteen_direction_seventeen(self):
        self.assertShown("dot([17,9],[12,16])/dot([12,16],[12,16])", "87/100")
        self.assertShown("(87/100)*12", "261/25")
        self.assertShown("(87/100)*16", "348/25")

    def test_w36_gram_matrix_skewed_columns_seventeen(self):
        self.assertShown("dot([17,8],[17,8])", "353")
        self.assertShown("dot([17,8],[10,13])", "274")
        self.assertShown("dot([10,13],[10,13])", "269")

    def test_w36_shear_transformation_horizontal_vector_nineteen(self):
        self.assertShown("[[1,19],[0,1]]*[5,2]", "[43, 2]")

    def test_w36_rotation_sixty_degrees_of_twentysixfold_unit(self):
        self.assertShown("simplify(26*cos(pi/3)-13)", "0")
        self.assertShown("simplify(26*sin(pi/3)-13*sqrt(3))", "0")

    def test_w36_eigenvector_antisymmetric_mode_twentyone(self):
        self.assertShown("[[21,9],[9,21]]*[1,-1]", "[12, -12]")

    def test_w36_quadratic_form_weighted_diagonal_nineteen_thirteen(self):
        self.assertShown("dot([2,1],[[19,0],[0,13]]*[2,1])", "89")

    def test_w36_normal_equations_gram_system_twenty_nine(self):
        self.assertShown(
            "linearSolve([[29,14],[14,23]],[72,51]).solution",
            "[2, 1]",
        )

    def test_w36_adjoint_complex_matrix_mixed_entries_seventeen(self):
        self.assertShown(
            "adjoint([[17+im,18],[17*im,16-im]])",
            "[[17 - im, -17*im], [18, 16 + im]]",
        )


class W36ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w36_binomial_nineteen_successes_forty_fair_trials(self):
        # C(40,19) = 131282408400.
        self.assertShown(
            "131282408400*(1/2)^40", "8205150525/68719476736"
        )

    def test_w36_poisson_eighteen_events_rate_eighteen(self):
        value = run(
            "numeric(((18^18)/6402373705728000)*exp(-18), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (18**18 / 6402373705728000) * math.exp(-18),
            places=14,
        )

    def test_w36_geometric_twentieth_mean_and_variance(self):
        self.assertShown("1/(1/20)", "20")
        self.assertShown("(1-1/20)/(1/20)^2", "380")

    def test_w36_exponential_rate_eighteen_variance_median(self):
        self.assertShown("1/18^2", "1/324")
        value = run("numeric(log(2)/18, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 18, places=14
        )

    def test_w36_normal_posterior_precision_324_observations(self):
        self.assertShown("1/324+324/18", "5833/324")

    def test_w36_beta_posterior_mean_twenty_successes(self):
        self.assertShown("(18+20)/(18+19+20+17)", "19/37")

    def test_w36_entropy_uniform_262144_outcomes(self):
        self.assertShown(
            "simplify(-262144*(1/262144)*log(1/262144)/log(2))", "18"
        )

    def test_w36_binary_entropy_one_262144th(self):
        value = run(
            "numeric(-((1/262144)*log(1/262144)"
            "+(262143/262144)*log(262143/262144))/log(2), digits:16)"
        )
        expected = -(
            (1 / 262144) * math.log2(1 / 262144)
            + (262143 / 262144) * math.log2(262143 / 262144)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w36_kl_bernoulli_262144th_against_half(self):
        value = run(
            "numeric((1/262144)*log(1/131072)"
            "+(262143/262144)*log(262143/131072), digits:16)"
        )
        expected = (1 / 262144) * math.log(1 / 131072) + (
            262143 / 262144
        ) * math.log(262143 / 131072)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w36_fisher_information_bernoulli_twentieth(self):
        self.assertShown("1/((1/20)*(19/20))", "400/19")

    def test_w36_normal_mean_mle_four_observations_fifty_four(self):
        self.assertShown("(18+36+54+108)/4", "54")

    def test_w36_hoeffding_bound_eighteen_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-36), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-36), places=14
        )

    def test_w36_chebyshev_bound_variance_two_hundred_fifty_six(self):
        self.assertShown("256/20^2", "16/25")

    def test_w36_markov_stationary_distribution_nineteenths(self):
        self.assertShown("(18/19)*(35/36)+(1/19)*(1/2)", "18/19")
        self.assertShown("(18/19)*(1/36)+(1/19)*(1/2)", "1/19")

    def test_w36_covariance_and_sum_variance_seventeen(self):
        self.assertShown("(1/10)*17*34", "289/5")
        self.assertShown("289+1156+2*(289/5)", "7803/5")


class W36NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w36_newton_step_for_sqrt_eighty_seven(self):
        self.assertShown("9-(9^2-87)/(2*9)", "28/3")

    def test_w36_secant_step_for_sqrt_eighty_seven(self):
        self.assertShown(
            "9-(9^2-87)*(9-8)/((9^2-87)-(8^2-87))", "159/17"
        )

    def test_w36_bisection_midpoint_sqrt_eighty_seven_bracket(self):
        self.assertShown("(8+9)/2", "17/2")
        self.assertShown("(17/2)^2-87", "-59/4")

    def test_w36_simpson_rule_quartic_twentyfourfold_interval(self):
        self.assertShown("(24/6)*(0+4*12^4+24^4)", "1658880")

    def test_w36_composite_trapezoid_exponential_sixteenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+2*exp(12)+2*exp(13)"
            "+2*exp(14)+2*exp(15)+exp(16))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 16))
             + math.e**16) / 2,
            delta=0.01,
        )

    def test_w36_conjugate_gradient_step_diagonal_twenty_twentyfour(self):
        self.assertShown(
            "dot([40,48],[40,48])"
            "/dot([40,48],[[20,0],[0,24]]*[40,48])",
            "61/1364",
        )

    def test_w36_jacobi_first_sweep_twentytwo_nineteen_system(self):
        self.assertShown("66/22", "3")
        self.assertShown("57/19", "3")

    def test_w36_gauss_seidel_first_sweep_twentytwo_nineteen_system(self):
        self.assertShown("(57-3)/19", "54/19")

    def test_w36_contraction_tenth_after_ten_iterations(self):
        self.assertShown("10000000000*(1/10)^10", "1")

    def test_w36_gradient_descent_step_shifted_quadratic_twenty(self):
        self.assertShown("8-(1/8)*2*(8-20)", "11")

    def test_w36_lp_capacity_vertex_weighted_values_twenty(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=39 and x<=22 "
            "and y<=22; maximize f:20*x+19*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 763)
        self.assertEqual(r["point"]["x"].term, 22)
        self.assertEqual(r["point"]["y"].term, 17)

    def test_w36_binary_knapsack_capacity_thirty_nine(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:18*x+19*y+21*z<=39; "
            "maximize f:19*x+20*y+39*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 58)

    def test_w36_integer_minimum_twentyone_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:21*x>=210 and x<=26; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w36_quadratic_projection_onto_upper_interval_twentyone(self):
        r = run(
            "model M(){decision x; constraint c:x>=16 and x<=19; "
            "minimize f:(x-21)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 19)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w36_weighted_policy_favors_second_objective_seventeenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=39; "
            "minimize a:x; minimize b:39-x}; "
            "solve(M(), policy:weighted(a:1,b:17))"
        )
        self.assertEqual(r["point"]["x"].term, 39)


class W36DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w36_affine_ode_nineteenfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=19*y(t)-38, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(19)))"
        )
        self.assertEqual(show(r), "0")

    def test_w36_separable_eighteenfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=18*y(t)^2, y, "
              "t in interval(0,1/36), [y(0)=1])).solution(1/36)"
        )
        self.assertEqual(show(r), "2")

    def test_w36_logistic_ode_capacity_forty_quarter_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/40), "
              "y, t in interval(0,1), [y(0)=10])).solution(1)"
              "-40/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w36_sine_forcing_ode_twentyfold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(20*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/20)"
        )
        self.assertEqual(show(r), "1/10")

    def test_w36_heat_eigenmode_length_twentyeight_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,28), t in interval(0,1)], "
            "[u(0,t)=0, u(28,t)=0, u(x,0)=sin(pi*x/28)]); "
            "solve(rod).solution(14,1)"
        )
        self.assertShown(src, "exp(-pi^2/784)")

    def test_w36_rk4_eighteenfold_decay_twentieth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-18*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/20).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-18), delta=0.0000001
        )

    def test_w36_rsa_mod_thirty_five_hundred_ninety_nine_round_trip(self):
        # p=59,q=61,e=11,d=2531; 2^11=2048 mod 3599 decrypts to 2.
        self.assertShown("2^11-3599*floor(2^11/3599)", "2048")
        self.assertShown("2048^2531-3599*floor(2048^2531/3599)", "2")

    def test_w36_order_of_two_mod_seventy_nine(self):
        self.assertShown("2^3-79*floor(2^3/79)", "8")
        self.assertShown("2^13-79*floor(2^13/79)", "55")
        self.assertShown("2^39-79*floor(2^39/79)", "1")

    def test_w36_legendre_symbol_thirty_seven_mod_sixty_one(self):
        # Euler criterion: 37^30=-1 mod 61, so (37/61)=-1.
        self.assertShown("37^30-61*floor(37^30/61)", "60")

    def test_w36_elliptic_curve_doubling_point_nine_twentysix(self):
        # On y^2=x^3-53, the tangent slope at (9,26) is 243/52.
        self.assertShown("(3*9^2)/(2*26)", "243/52")
        self.assertShown("(243/52)^2-2*9", "10377/2704")
        self.assertShown("(243/52)*(9-10377/2704)-26", "-263771/140608")

    def test_w36_three_cycle_conjugacy_class_size_s24(self):
        self.assertShown("24*23*22/3", "4048")

    def test_w36_ring_proof_difference_of_squares_shift_twenty(self):
        r = run(
            "theorem t(x:Real) prove (x-20)*(x+20)=x^2-400 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w36_order_proof_from_lower_bound_hypothesis_twentyone(self):
        r = run(
            "theorem t(x:Real) given x>=21 prove 19*x-20>=379 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w36_squares_proof_seventeenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (17*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w36_check_shifted_logarithm_obligation_eighteen(self):
        r = run("symbol x: Real; check(log(x+18))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+18 > 0",))


if __name__ == "__main__":
    unittest.main()
