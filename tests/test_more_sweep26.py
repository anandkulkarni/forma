"""Wave-31 Python sweep in college/graduate mathematical contexts.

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


class W31AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w31_arctangent_taylor_twenty_first_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19)/x^21, x, 0)",
            "1/21",
        )

    def test_w31_fourteenfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(14x) is 14^4/4! = 4802/3.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(14*x)-1-14*x-98*x^2-1372*x^3/3)/x^4, x, 0)",
            "4802/3",
        )

    def test_w31_duodecic_exponential_moment_unit_interval(self):
        # int_0^1 x^12 e^-x dx = 479001600 - 1302061345/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^12*exp(-x), x, 0, 1)"
            "-(479001600-1302061345/e))",
            "0",
        )

    def test_w31_sine_twenty_fourth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^24, x, 0, pi)"
            "-676039*pi/4194304)",
            "0",
        )

    def test_w31_cosine_twenty_second_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^22, x, 0, pi/2)"
            "-88179*pi/1048576)",
            "0",
        )

    def test_w31_scaled_arctangent_integral_to_eleven(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(121+x^2), x, 0, 11)-pi/44)",
            "0",
        )

    def test_w31_thirteenfold_arctangent_derivative_at_thirteenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(13*x), x), x=1/13)",
            "13/2",
        )

    def test_w31_fourteenfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(14*x), x, 2), x=pi/28)",
            "-196",
        )

    def test_w31_shifted_square_root_difference_quotient_196(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(196+x)-14)/x, x, 0)",
            "1/28",
        )

    def test_w31_gradient_undecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^11*y^2,[x,y])[1], x=1, y=2)",
            "44",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^11*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w31_hessian_sextic_quintic_plus_decic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^6*y^5+x^10,[x,y])",
            "[[90*x^8 + 30*x^4*y^5, 30*x^5*y^4], "
            "[30*x^5*y^4, 20*x^6*y^3]]",
        )

    def test_w31_complex_square_fourteen_plus_i(self):
        self.assertShown("expand((14+im)^2)", "195 + 28*im")

    def test_w31_exponential_seven_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(7*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(7*im*pi/6))+1/2)", "0"
        )

    def test_w31_complex_quotient_conjugate_pair_thirteen(self):
        self.assertShown(
            "simplify((13+im)/(13-im)-(84+13*im)/85)", "0"
        )

    def test_w31_sum_of_first_twenty_two_cubes(self):
        self.assertShown("sum(i in 1..22, i^3)", "64009")


class W31LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w31_matrix_vector_product_signed_rows_twelve(self):
        self.assertShown("[[14,-5],[8,13]]*[2,3]", "[13, 55]")

    def test_w31_transpose_gram_triangular_factor_thirteen(self):
        self.assertShown(
            "transpose([[13,8],[0,12]])*[[13,8],[0,12]]",
            "[[169, 104], [104, 208]]",
        )

    def test_w31_dot_product_three_dimensions_mixed_signs_twelve(self):
        self.assertShown("dot([12,-7,14],[3,5,-2])", "-27")

    def test_w31_two_by_two_linear_system_solution_fifteen(self):
        self.assertShown(
            "linearSolve([[15,7],[7,12]],[51,50]).solution",
            "[2, 3]",
        )

    def test_w31_unimodular_inverse_product_identity_fourteen(self):
        self.assertShown(
            "[[14,13],[1,1]]*[[1,-13],[-1,14]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w31_three_by_three_determinant_tridiagonal_thirteen(self):
        self.assertShown("13*(13*13-1)-1*(1*13-1*0)", "2171")

    def test_w31_trace_from_diagonal_entries_twenty_two(self):
        self.assertShown(
            "[[22,3],[4,-12]][1,1]+[[22,3],[4,-12]][2,2]", "10"
        )

    def test_w31_projection_onto_twelve_sixteen_direction(self):
        self.assertShown("dot([12,7],[12,16])/dot([12,16],[12,16])", "16/25")
        self.assertShown("(16/25)*12", "192/25")
        self.assertShown("(16/25)*16", "256/25")

    def test_w31_gram_matrix_skewed_columns_twelve(self):
        self.assertShown("dot([12,6],[12,6])", "180")
        self.assertShown("dot([12,6],[8,10])", "156")
        self.assertShown("dot([8,10],[8,10])", "164")

    def test_w31_shear_transformation_horizontal_vector_fourteen(self):
        self.assertShown("[[1,14],[0,1]]*[5,2]", "[33, 2]")

    def test_w31_rotation_sixty_degrees_of_eighteenfold_unit(self):
        self.assertShown("simplify(18*cos(pi/3)-9)", "0")
        self.assertShown("simplify(18*sin(pi/3)-9*sqrt(3))", "0")

    def test_w31_eigenvector_antisymmetric_mode_sixteen(self):
        self.assertShown("[[16,7],[7,16]]*[1,-1]", "[9, -9]")

    def test_w31_quadratic_form_weighted_diagonal_fourteen_ten(self):
        self.assertShown("dot([2,1],[[14,0],[0,10]]*[2,1])", "66")

    def test_w31_normal_equations_gram_system_twenty_four(self):
        self.assertShown(
            "linearSolve([[24,12],[12,20]],[60,44]).solution",
            "[2, 1]",
        )

    def test_w31_adjoint_complex_matrix_mixed_entries_twelve(self):
        self.assertShown(
            "adjoint([[12+im,13],[12*im,11-im]])",
            "[[12 - im, -12*im], [13, 11 + im]]",
        )


class W31ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w31_binomial_fourteen_successes_thirty_fair_trials(self):
        # C(30,14) = 145422675.
        self.assertShown("145422675*(1/2)^30", "145422675/1073741824")

    def test_w31_poisson_thirteen_events_rate_thirteen(self):
        value = run(
            "numeric(((13^13)/6227020800)*exp(-13), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (13**13 / 6227020800) * math.exp(-13),
            places=14,
        )

    def test_w31_geometric_fifteenth_mean_and_variance(self):
        self.assertShown("1/(1/15)", "15")
        self.assertShown("(1-1/15)/(1/15)^2", "210")

    def test_w31_exponential_rate_thirteen_variance_median(self):
        self.assertShown("1/13^2", "1/169")
        value = run("numeric(log(2)/13, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 13, places=14
        )

    def test_w31_normal_posterior_precision_169_observations(self):
        self.assertShown("1/169+169/13", "2198/169")

    def test_w31_beta_posterior_mean_sixteen_successes(self):
        self.assertShown("(13+16)/(13+14+16+13)", "29/56")

    def test_w31_entropy_uniform_eight_thousand_192_outcomes(self):
        self.assertShown(
            "simplify(-8192*(1/8192)*log(1/8192)/log(2))", "13"
        )

    def test_w31_binary_entropy_one_eight_thousand_192nd(self):
        value = run(
            "numeric(-((1/8192)*log(1/8192)"
            "+(8191/8192)*log(8191/8192))/log(2), digits:16)"
        )
        expected = -(
            (1 / 8192) * math.log2(1 / 8192)
            + (8191 / 8192) * math.log2(8191 / 8192)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w31_kl_bernoulli_8192nd_against_half(self):
        value = run(
            "numeric((1/8192)*log(1/4096)"
            "+(8191/8192)*log(8191/4096), digits:16)"
        )
        expected = (1 / 8192) * math.log(1 / 4096) + (
            8191 / 8192
        ) * math.log(8191 / 4096)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w31_fisher_information_bernoulli_fifteenth(self):
        self.assertShown("1/((1/15)*(14/15))", "225/14")

    def test_w31_normal_mean_mle_four_observations_thirty_nine(self):
        self.assertShown("(13+26+39+78)/4", "39")

    def test_w31_hoeffding_bound_thirteen_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-26), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-26), places=14
        )

    def test_w31_chebyshev_bound_variance_hundred_twenty_one(self):
        self.assertShown("121/11^2", "1")

    def test_w31_markov_stationary_distribution_eighths(self):
        self.assertShown("(7/8)*(39/40)+(1/8)*(7/40)", "7/8")
        self.assertShown("(7/8)*(1/40)+(1/8)*(33/40)", "1/8")

    def test_w31_covariance_and_sum_variance_twelve(self):
        self.assertShown("(1/10)*12*24", "144/5")
        self.assertShown("144+576+2*(144/5)", "3888/5")


class W31NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w31_newton_step_for_sqrt_sixty_seven(self):
        self.assertShown("8-(8^2-67)/(2*8)", "131/16")

    def test_w31_secant_step_for_sqrt_sixty_seven(self):
        self.assertShown(
            "8-(8^2-67)*(8-7)/((8^2-67)-(7^2-67))", "41/5"
        )

    def test_w31_bisection_midpoint_sqrt_sixty_seven_bracket(self):
        self.assertShown("(7+8)/2", "15/2")
        self.assertShown("(15/2)^2-67", "-43/4")

    def test_w31_simpson_rule_quartic_fourteenfold_interval(self):
        self.assertShown("(7/3)*(0+4*7^4+14^4)", "336140/3")

    def test_w31_composite_trapezoid_exponential_elevenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+exp(11))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 11))
             + math.e**11) / 2,
            delta=1e-8,
        )

    def test_w31_conjugate_gradient_step_diagonal_fifteen_eighteen(self):
        self.assertShown(
            "dot([30,36],[30,36])"
            "/dot([30,36],[[15,0],[0,18]]*[30,36])",
            "61/1023",
        )

    def test_w31_jacobi_first_sweep_seventeen_fourteen_system(self):
        self.assertShown("51/17", "3")
        self.assertShown("51/14", "51/14")

    def test_w31_gauss_seidel_first_sweep_seventeen_fourteen_system(self):
        self.assertShown("(51-3)/14", "24/7")

    def test_w31_contraction_seventh_after_seven_iterations(self):
        self.assertShown("823543*(1/7)^7", "1")

    def test_w31_gradient_descent_step_shifted_quadratic_fifteen(self):
        self.assertShown("7-(1/8)*2*(7-15)", "9")

    def test_w31_lp_capacity_vertex_weighted_values_fifteen(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=30 and x<=17 "
            "and y<=18; maximize f:15*x+14*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 437)
        self.assertEqual(r["point"]["x"].term, 17)
        self.assertEqual(r["point"]["y"].term, 13)

    def test_w31_binary_knapsack_capacity_thirty(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:13*x+14*y+17*z<=30; "
            "maximize f:14*x+15*y+30*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 44)

    def test_w31_integer_minimum_sixteen_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:16*x>=151 and x<=21; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w31_quadratic_projection_onto_upper_interval_sixteen(self):
        r = run(
            "model M(){decision x; constraint c:x>=11 and x<=14; "
            "minimize f:(x-16)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 14)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w31_weighted_policy_favors_second_objective_twelvefold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=30; "
            "minimize a:x; minimize b:30-x}; "
            "solve(M(), policy:weighted(a:1,b:12))"
        )
        self.assertEqual(r["point"]["x"].term, 30)


class W31DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w31_affine_ode_fourteenfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=14*y(t)-28, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(14)))"
        )
        self.assertEqual(show(r), "0")

    def test_w31_separable_thirteenfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=13*y(t)^2, y, "
              "t in interval(0,1/26), [y(0)=1])).solution(1/26)"
        )
        self.assertEqual(show(r), "2")

    def test_w31_logistic_ode_capacity_twenty_eight_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/28), "
              "y, t in interval(0,1), [y(0)=7])).solution(1)"
              "-28/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w31_sine_forcing_ode_fourteenfold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(14*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/14)"
        )
        self.assertEqual(show(r), "1/7")

    def test_w31_heat_eigenmode_length_eighteen_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,18), t in interval(0,1)], "
            "[u(0,t)=0, u(18,t)=0, u(x,0)=sin(pi*x/18)]); "
            "solve(rod).solution(9,1)"
        )
        self.assertShown(src, "exp(-pi^2/324)")

    def test_w31_rk4_thirteenfold_decay_tenth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-13*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/10).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-13), delta=0.001
        )

    def test_w31_rsa_mod_fifteen_hundred_ninety_one_round_trip(self):
        # p=37,q=43,e=5,d=605; 2^5=32 mod 1591 decrypts to 2.
        self.assertShown("2^5-1591*floor(2^5/1591)", "32")
        self.assertShown("32^605-1591*floor(32^605/1591)", "2")

    def test_w31_order_of_two_mod_fifty_nine(self):
        self.assertShown("2^29-59*floor(2^29/59)", "58")
        self.assertShown("2^58-59*floor(2^58/59)", "1")

    def test_w31_legendre_symbol_seventeen_mod_forty_one(self):
        # Euler criterion: 17^20=-1 mod 41, so (17/41)=-1.
        self.assertShown("17^20-41*floor(17^20/41)", "40")

    def test_w31_elliptic_curve_doubling_point_two_two(self):
        # On y^2=x^3-4, the tangent slope at (2,2) is 3.
        self.assertShown("(3*2^2)/(2*2)", "3")
        self.assertShown("3^2-2*2", "5")
        self.assertShown("3*(2-5)-2", "-11")

    def test_w31_three_cycle_conjugacy_class_size_s19(self):
        self.assertShown("19*18*17/3", "1938")

    def test_w31_ring_proof_difference_of_squares_shift_fifteen(self):
        r = run(
            "theorem t(x:Real) prove (x-15)*(x+15)=x^2-225 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w31_order_proof_from_lower_bound_hypothesis_sixteen(self):
        r = run(
            "theorem t(x:Real) given x>=16 prove 14*x-15>=209 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w31_squares_proof_twelvefold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (12*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w31_check_shifted_logarithm_obligation_thirteen(self):
        r = run("symbol x: Real; check(log(x+13))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+13 > 0",))


if __name__ == "__main__":
    unittest.main()
