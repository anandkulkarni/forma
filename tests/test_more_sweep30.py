"""Wave-35 Python sweep in college/graduate mathematical contexts.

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


class W35AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w35_arctangent_taylor_twenty_ninth_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21+x^23/23"
            "-x^25/25+x^27/27)/x^29, x, 0)",
            "1/29",
        )

    def test_w35_eighteenfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(18x) is 18^4/4! = 4374.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(18*x)-1-18*x-162*x^2-972*x^3)/x^4, x, 0)",
            "4374",
        )

    def test_w35_hexadecic_exponential_moment_unit_interval(self):
        # int_0^1 x^16 e^-x dx = 20922789888000 - 56874039553217/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^16*exp(-x), x, 0, 1)"
            "-(20922789888000-56874039553217/e))",
            "0",
        )

    def test_w35_sine_thirty_second_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^32, x, 0, pi)"
            "-300540195*pi/2147483648)",
            "0",
        )

    def test_w35_cosine_thirtieth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^30, x, 0, pi/2)"
            "-9694845*pi/134217728)",
            "0",
        )

    def test_w35_scaled_arctangent_integral_to_fifteen(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(225+x^2), x, 0, 15)-pi/60)",
            "0",
        )

    def test_w35_seventeenfold_arctangent_derivative_at_seventeenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(17*x), x), x=1/17)",
            "17/2",
        )

    def test_w35_eighteenfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(18*x), x, 2), x=pi/36)",
            "-324",
        )

    def test_w35_shifted_square_root_difference_quotient_324(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(324+x)-18)/x, x, 0)",
            "1/36",
        )

    def test_w35_gradient_quindecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^15*y^2,[x,y])[1], x=1, y=2)",
            "60",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^15*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w35_hessian_decic_octic_plus_quartuordecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^10*y^8+x^14,[x,y])",
            "[[182*x^12 + 90*x^8*y^8, 80*x^9*y^7], "
            "[80*x^9*y^7, 56*x^10*y^6]]",
        )

    def test_w35_complex_square_eighteen_plus_i(self):
        self.assertShown("expand((18+im)^2)", "323 + 36*im")

    def test_w35_exponential_negative_five_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(-5*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(-5*im*pi/6))+1/2)", "0"
        )

    def test_w35_complex_quotient_conjugate_pair_seventeen(self):
        self.assertShown(
            "simplify((17+im)/(17-im)-(144+17*im)/145)", "0"
        )

    def test_w35_sum_of_first_twenty_six_cubes(self):
        self.assertShown("sum(i in 1..26, i^3)", "123201")


class W35LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w35_matrix_vector_product_signed_rows_sixteen(self):
        self.assertShown("[[18,-7],[10,17]]*[2,3]", "[15, 71]")

    def test_w35_transpose_gram_triangular_factor_seventeen(self):
        self.assertShown(
            "transpose([[17,10],[0,16]])*[[17,10],[0,16]]",
            "[[289, 170], [170, 356]]",
        )

    def test_w35_dot_product_three_dimensions_mixed_signs_sixteen(self):
        self.assertShown("dot([16,-9,18],[3,5,-2])", "-33")

    def test_w35_two_by_two_linear_system_solution_nineteen(self):
        self.assertShown(
            "linearSolve([[19,9],[9,16]],[65,66]).solution",
            "[2, 3]",
        )

    def test_w35_unimodular_inverse_product_identity_eighteen(self):
        self.assertShown(
            "[[18,17],[1,1]]*[[1,-17],[-1,18]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w35_three_by_three_determinant_tridiagonal_seventeen(self):
        self.assertShown("17*(17*17-1)-1*(1*17-1*0)", "4879")

    def test_w35_trace_from_diagonal_entries_twenty_seven(self):
        self.assertShown(
            "[[27,3],[4,-12]][1,1]+[[27,3],[4,-12]][2,2]", "15"
        )

    def test_w35_projection_onto_twelve_sixteen_direction_sixteen(self):
        self.assertShown("dot([16,9],[12,16])/dot([12,16],[12,16])", "21/25")
        self.assertShown("(21/25)*12", "252/25")
        self.assertShown("(21/25)*16", "336/25")

    def test_w35_gram_matrix_skewed_columns_sixteen(self):
        self.assertShown("dot([16,8],[16,8])", "320")
        self.assertShown("dot([16,8],[10,13])", "264")
        self.assertShown("dot([10,13],[10,13])", "269")

    def test_w35_shear_transformation_horizontal_vector_eighteen(self):
        self.assertShown("[[1,18],[0,1]]*[5,2]", "[41, 2]")

    def test_w35_rotation_sixty_degrees_of_twentyfourfold_unit(self):
        self.assertShown("simplify(24*cos(pi/3)-12)", "0")
        self.assertShown("simplify(24*sin(pi/3)-12*sqrt(3))", "0")

    def test_w35_eigenvector_antisymmetric_mode_twenty(self):
        self.assertShown("[[20,9],[9,20]]*[1,-1]", "[11, -11]")

    def test_w35_quadratic_form_weighted_diagonal_eighteen_thirteen(self):
        self.assertShown("dot([2,1],[[18,0],[0,13]]*[2,1])", "85")

    def test_w35_normal_equations_gram_system_twenty_eight(self):
        self.assertShown(
            "linearSolve([[28,14],[14,23]],[70,51]).solution",
            "[2, 1]",
        )

    def test_w35_adjoint_complex_matrix_mixed_entries_sixteen(self):
        self.assertShown(
            "adjoint([[16+im,17],[16*im,15-im]])",
            "[[16 - im, -16*im], [17, 15 + im]]",
        )


class W35ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w35_binomial_eighteen_successes_thirty_eight_fair_trials(self):
        # C(38,18) = 33578000610.
        self.assertShown(
            "33578000610*(1/2)^38", "16789000305/137438953472"
        )

    def test_w35_poisson_seventeen_events_rate_seventeen(self):
        value = run(
            "numeric(((17^17)/355687428096000)*exp(-17), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (17**17 / 355687428096000) * math.exp(-17),
            places=14,
        )

    def test_w35_geometric_nineteenth_mean_and_variance(self):
        self.assertShown("1/(1/19)", "19")
        self.assertShown("(1-1/19)/(1/19)^2", "342")

    def test_w35_exponential_rate_seventeen_variance_median(self):
        self.assertShown("1/17^2", "1/289")
        value = run("numeric(log(2)/17, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 17, places=14
        )

    def test_w35_normal_posterior_precision_289_observations(self):
        self.assertShown("1/289+289/17", "4914/289")

    def test_w35_beta_posterior_mean_twenty_successes(self):
        self.assertShown("(17+20)/(17+18+20+17)", "37/72")

    def test_w35_entropy_uniform_131072_outcomes(self):
        self.assertShown(
            "simplify(-131072*(1/131072)*log(1/131072)/log(2))", "17"
        )

    def test_w35_binary_entropy_one_131072nd(self):
        value = run(
            "numeric(-((1/131072)*log(1/131072)"
            "+(131071/131072)*log(131071/131072))/log(2), digits:16)"
        )
        expected = -(
            (1 / 131072) * math.log2(1 / 131072)
            + (131071 / 131072) * math.log2(131071 / 131072)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w35_kl_bernoulli_131072nd_against_half(self):
        value = run(
            "numeric((1/131072)*log(1/65536)"
            "+(131071/131072)*log(131071/65536), digits:16)"
        )
        expected = (1 / 131072) * math.log(1 / 65536) + (
            131071 / 131072
        ) * math.log(131071 / 65536)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w35_fisher_information_bernoulli_nineteenth(self):
        self.assertShown("1/((1/19)*(18/19))", "361/18")

    def test_w35_normal_mean_mle_four_observations_fifty_one(self):
        self.assertShown("(17+34+51+102)/4", "51")

    def test_w35_hoeffding_bound_seventeen_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-34), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-34), places=14
        )

    def test_w35_chebyshev_bound_variance_two_hundred_twenty_five(self):
        self.assertShown("225/25^2", "9/25")

    def test_w35_markov_stationary_distribution_eighteenths(self):
        self.assertShown("(17/18)*(33/34)+(1/18)*(1/2)", "17/18")
        self.assertShown("(17/18)*(1/34)+(1/18)*(1/2)", "1/18")

    def test_w35_covariance_and_sum_variance_sixteen(self):
        self.assertShown("(1/10)*16*32", "256/5")
        self.assertShown("256+1024+2*(256/5)", "6912/5")


class W35NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w35_newton_step_for_sqrt_eighty_three(self):
        self.assertShown("9-(9^2-83)/(2*9)", "82/9")

    def test_w35_secant_step_for_sqrt_eighty_three(self):
        self.assertShown(
            "9-(9^2-83)*(9-8)/((9^2-83)-(8^2-83))", "155/17"
        )

    def test_w35_bisection_midpoint_sqrt_eighty_three_bracket(self):
        self.assertShown("(8+9)/2", "17/2")
        self.assertShown("(17/2)^2-83", "-43/4")

    def test_w35_simpson_rule_quartic_twentytwofold_interval(self):
        self.assertShown("(11/3)*(0+4*11^4+22^4)", "3221020/3")

    def test_w35_composite_trapezoid_exponential_fifteenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+2*exp(12)+2*exp(13)"
            "+2*exp(14)+exp(15))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 15))
             + math.e**15) / 2,
            delta=0.01,
        )

    def test_w35_conjugate_gradient_step_diagonal_nineteen_twentythree(self):
        self.assertShown(
            "dot([38,46],[38,46])"
            "/dot([38,46],[[19,0],[0,23]]*[38,46])",
            "445/9513",
        )

    def test_w35_jacobi_first_sweep_twentyone_eighteen_system(self):
        self.assertShown("63/21", "3")
        self.assertShown("63/18", "7/2")

    def test_w35_gauss_seidel_first_sweep_twentyone_eighteen_system(self):
        self.assertShown("(63-3)/18", "10/3")

    def test_w35_contraction_tenth_after_nine_iterations(self):
        self.assertShown("1000000000*(1/10)^9", "1")

    def test_w35_gradient_descent_step_shifted_quadratic_nineteen(self):
        self.assertShown("8-(1/8)*2*(8-19)", "43/4")

    def test_w35_lp_capacity_vertex_weighted_values_nineteen(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=38 and x<=21 "
            "and y<=22; maximize f:19*x+18*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 705)
        self.assertEqual(r["point"]["x"].term, 21)
        self.assertEqual(r["point"]["y"].term, 17)

    def test_w35_binary_knapsack_capacity_thirty_eight(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:17*x+18*y+21*z<=38; "
            "maximize f:18*x+19*y+38*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 56)

    def test_w35_integer_minimum_twenty_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:20*x>=190 and x<=25; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w35_quadratic_projection_onto_upper_interval_twenty(self):
        r = run(
            "model M(){decision x; constraint c:x>=15 and x<=18; "
            "minimize f:(x-20)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 18)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w35_weighted_policy_favors_second_objective_sixteenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=38; "
            "minimize a:x; minimize b:38-x}; "
            "solve(M(), policy:weighted(a:1,b:16))"
        )
        self.assertEqual(r["point"]["x"].term, 38)


class W35DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w35_affine_ode_eighteenfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=18*y(t)-36, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(18)))"
        )
        self.assertEqual(show(r), "0")

    def test_w35_separable_seventeenfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=17*y(t)^2, y, "
              "t in interval(0,1/34), [y(0)=1])).solution(1/34)"
        )
        self.assertEqual(show(r), "2")

    def test_w35_logistic_ode_capacity_thirty_eight_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/38), "
              "y, t in interval(0,1), [y(0)=19/2])).solution(1)"
              "-38/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w35_sine_forcing_ode_nineteenfold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(19*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/19)"
        )
        self.assertEqual(show(r), "2/19")

    def test_w35_heat_eigenmode_length_twentysix_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,26), t in interval(0,1)], "
            "[u(0,t)=0, u(26,t)=0, u(x,0)=sin(pi*x/26)]); "
            "solve(rod).solution(13,1)"
        )
        self.assertShown(src, "exp(-pi^2/676)")

    def test_w35_rk4_seventeenfold_decay_twentieth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-17*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/20).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-17), delta=0.0000001
        )

    def test_w35_rsa_mod_thirty_one_hundred_twenty_seven_round_trip(self):
        # p=53,q=59,e=5,d=2413; 2^5=32 mod 3127 decrypts to 2.
        self.assertShown("2^5-3127*floor(2^5/3127)", "32")
        self.assertShown("32^2413-3127*floor(32^2413/3127)", "2")

    def test_w35_order_of_two_mod_seventy_three(self):
        self.assertShown("2^3-73*floor(2^3/73)", "8")
        self.assertShown("2^9-73*floor(2^9/73)", "1")

    def test_w35_legendre_symbol_thirty_one_mod_fifty_nine(self):
        # Euler criterion: 31^29=-1 mod 59, so (31/59)=-1.
        self.assertShown("31^29-59*floor(31^29/59)", "58")

    def test_w35_elliptic_curve_doubling_point_eight_twentytwo(self):
        # On y^2=x^3-28, the tangent slope at (8,22) is 48/11.
        self.assertShown("(3*8^2)/(2*22)", "48/11")
        self.assertShown("(48/11)^2-2*8", "368/121")
        self.assertShown("(48/11)*(8-368/121)-22", "-482/1331")

    def test_w35_three_cycle_conjugacy_class_size_s23(self):
        self.assertShown("23*22*21/3", "3542")

    def test_w35_ring_proof_difference_of_squares_shift_nineteen(self):
        r = run(
            "theorem t(x:Real) prove (x-19)*(x+19)=x^2-361 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w35_order_proof_from_lower_bound_hypothesis_twenty(self):
        r = run(
            "theorem t(x:Real) given x>=20 prove 18*x-19>=341 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w35_squares_proof_sixteenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (16*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w35_check_shifted_logarithm_obligation_seventeen(self):
        r = run("symbol x: Real; check(log(x+17))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+17 > 0",))


if __name__ == "__main__":
    unittest.main()
