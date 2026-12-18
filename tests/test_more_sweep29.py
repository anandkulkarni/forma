"""Wave-34 Python sweep in college/graduate mathematical contexts.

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


class W34AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w34_arctangent_taylor_twenty_seventh_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21+x^23/23"
            "-x^25/25)/x^27, x, 0)",
            "-1/27",
        )

    def test_w34_seventeenfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(17x) is 17^4/4! = 83521/24.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(17*x)-1-17*x-289*x^2/2-4913*x^3/6)/x^4, x, 0)",
            "83521/24",
        )

    def test_w34_quindecic_exponential_moment_unit_interval(self):
        # int_0^1 x^15 e^-x dx = 1307674368000 - 3554627472076/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^15*exp(-x), x, 0, 1)"
            "-(1307674368000-3554627472076/e))",
            "0",
        )

    def test_w34_sine_thirtieth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^30, x, 0, pi)"
            "-9694845*pi/67108864)",
            "0",
        )

    def test_w34_cosine_twenty_eighth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^28, x, 0, pi/2)"
            "-5014575*pi/67108864)",
            "0",
        )

    def test_w34_scaled_arctangent_integral_to_fourteen(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(196+x^2), x, 0, 14)-pi/56)",
            "0",
        )

    def test_w34_sixteenfold_arctangent_derivative_at_sixteenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(16*x), x), x=1/16)",
            "8",
        )

    def test_w34_seventeenfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(17*x), x, 2), x=pi/34)",
            "-289",
        )

    def test_w34_shifted_square_root_difference_quotient_289(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(289+x)-17)/x, x, 0)",
            "1/34",
        )

    def test_w34_gradient_quattuordecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^14*y^2,[x,y])[1], x=1, y=2)",
            "56",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^14*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w34_hessian_nonic_septic_plus_tridecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^9*y^7+x^13,[x,y])",
            "[[156*x^11 + 72*x^7*y^7, 63*x^8*y^6], "
            "[63*x^8*y^6, 42*x^9*y^5]]",
        )

    def test_w34_complex_square_seventeen_plus_i(self):
        self.assertShown("expand((17+im)^2)", "288 + 34*im")

    def test_w34_exponential_five_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(5*im*pi/6))+sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(5*im*pi/6))-1/2)", "0"
        )

    def test_w34_complex_quotient_conjugate_pair_sixteen(self):
        self.assertShown(
            "simplify((16+im)/(16-im)-(255+32*im)/257)", "0"
        )

    def test_w34_sum_of_first_twenty_five_cubes(self):
        self.assertShown("sum(i in 1..25, i^3)", "105625")


class W34LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w34_matrix_vector_product_signed_rows_fifteen(self):
        self.assertShown("[[17,-6],[9,16]]*[2,3]", "[16, 66]")

    def test_w34_transpose_gram_triangular_factor_sixteen(self):
        self.assertShown(
            "transpose([[16,9],[0,15]])*[[16,9],[0,15]]",
            "[[256, 144], [144, 306]]",
        )

    def test_w34_dot_product_three_dimensions_mixed_signs_fifteen(self):
        self.assertShown("dot([15,-8,17],[3,5,-2])", "-29")

    def test_w34_two_by_two_linear_system_solution_eighteen(self):
        self.assertShown(
            "linearSolve([[18,8],[8,15]],[60,61]).solution",
            "[2, 3]",
        )

    def test_w34_unimodular_inverse_product_identity_seventeen(self):
        self.assertShown(
            "[[17,16],[1,1]]*[[1,-16],[-1,17]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w34_three_by_three_determinant_tridiagonal_sixteen(self):
        self.assertShown("16*(16*16-1)-1*(1*16-1*0)", "4064")

    def test_w34_trace_from_diagonal_entries_twenty_six(self):
        self.assertShown(
            "[[26,3],[4,-11]][1,1]+[[26,3],[4,-11]][2,2]", "15"
        )

    def test_w34_projection_onto_twelve_sixteen_direction_fifteen(self):
        self.assertShown("dot([15,8],[12,16])/dot([12,16],[12,16])", "77/100")
        self.assertShown("(77/100)*12", "231/25")
        self.assertShown("(77/100)*16", "308/25")

    def test_w34_gram_matrix_skewed_columns_fifteen(self):
        self.assertShown("dot([15,7],[15,7])", "274")
        self.assertShown("dot([15,7],[9,12])", "219")
        self.assertShown("dot([9,12],[9,12])", "225")

    def test_w34_shear_transformation_horizontal_vector_seventeen(self):
        self.assertShown("[[1,17],[0,1]]*[5,2]", "[39, 2]")

    def test_w34_rotation_sixty_degrees_of_twentythreefold_unit(self):
        self.assertShown("simplify(23*cos(pi/3)-23/2)", "0")
        self.assertShown("simplify(23*sin(pi/3)-23*sqrt(3)/2)", "0")

    def test_w34_eigenvector_antisymmetric_mode_nineteen(self):
        self.assertShown("[[19,8],[8,19]]*[1,-1]", "[11, -11]")

    def test_w34_quadratic_form_weighted_diagonal_seventeen_twelve(self):
        self.assertShown("dot([2,1],[[17,0],[0,12]]*[2,1])", "80")

    def test_w34_normal_equations_gram_system_twenty_seven(self):
        self.assertShown(
            "linearSolve([[27,13],[13,22]],[67,48]).solution",
            "[2, 1]",
        )

    def test_w34_adjoint_complex_matrix_mixed_entries_fifteen(self):
        self.assertShown(
            "adjoint([[15+im,16],[15*im,14-im]])",
            "[[15 - im, -15*im], [16, 14 + im]]",
        )


class W34ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w34_binomial_seventeen_successes_thirty_six_fair_trials(self):
        # C(36,17) = 8597496600.
        self.assertShown("8597496600*(1/2)^36", "1074687075/8589934592")

    def test_w34_poisson_sixteen_events_rate_sixteen(self):
        value = run(
            "numeric(((16^16)/20922789888000)*exp(-16), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (16**16 / 20922789888000) * math.exp(-16),
            places=14,
        )

    def test_w34_geometric_eighteenth_mean_and_variance(self):
        self.assertShown("1/(1/18)", "18")
        self.assertShown("(1-1/18)/(1/18)^2", "306")

    def test_w34_exponential_rate_sixteen_variance_median(self):
        self.assertShown("1/16^2", "1/256")
        value = run("numeric(log(2)/16, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 16, places=14
        )

    def test_w34_normal_posterior_precision_256_observations(self):
        self.assertShown("1/256+256/16", "4097/256")

    def test_w34_beta_posterior_mean_nineteen_successes(self):
        self.assertShown("(16+19)/(16+17+19+16)", "35/68")

    def test_w34_entropy_uniform_sixty_five_thousand_536_outcomes(self):
        self.assertShown(
            "simplify(-65536*(1/65536)*log(1/65536)/log(2))", "16"
        )

    def test_w34_binary_entropy_one_sixty_five_thousand_536th(self):
        value = run(
            "numeric(-((1/65536)*log(1/65536)"
            "+(65535/65536)*log(65535/65536))/log(2), digits:16)"
        )
        expected = -(
            (1 / 65536) * math.log2(1 / 65536)
            + (65535 / 65536) * math.log2(65535 / 65536)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w34_kl_bernoulli_65536th_against_half(self):
        value = run(
            "numeric((1/65536)*log(1/32768)"
            "+(65535/65536)*log(65535/32768), digits:16)"
        )
        expected = (1 / 65536) * math.log(1 / 32768) + (
            65535 / 65536
        ) * math.log(65535 / 32768)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w34_fisher_information_bernoulli_eighteenth(self):
        self.assertShown("1/((1/18)*(17/18))", "324/17")

    def test_w34_normal_mean_mle_four_observations_forty_eight(self):
        self.assertShown("(16+32+48+96)/4", "48")

    def test_w34_hoeffding_bound_sixteen_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-32), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-32), places=14
        )

    def test_w34_chebyshev_bound_variance_hundred_ninety_six(self):
        self.assertShown("196/20^2", "49/100")

    def test_w34_markov_stationary_distribution_seventeenths(self):
        self.assertShown("(16/17)*(31/32)+(1/17)*(1/2)", "16/17")
        self.assertShown("(16/17)*(1/32)+(1/17)*(1/2)", "1/17")

    def test_w34_covariance_and_sum_variance_fifteen(self):
        self.assertShown("(1/10)*15*30", "45")
        self.assertShown("225+900+2*45", "1215")


class W34NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w34_newton_step_for_sqrt_seventy_nine(self):
        self.assertShown("9-(9^2-79)/(2*9)", "80/9")

    def test_w34_secant_step_for_sqrt_seventy_nine(self):
        self.assertShown(
            "9-(9^2-79)*(9-8)/((9^2-79)-(8^2-79))", "151/17"
        )

    def test_w34_bisection_midpoint_sqrt_seventy_nine_bracket(self):
        self.assertShown("(8+9)/2", "17/2")
        self.assertShown("(17/2)^2-79", "-27/4")

    def test_w34_simpson_rule_quartic_twentyfold_interval(self):
        self.assertShown("(10/3)*(0+4*10^4+20^4)", "2000000/3")

    def test_w34_composite_trapezoid_exponential_fourteenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+2*exp(12)+2*exp(13)"
            "+exp(14))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 14))
             + math.e**14) / 2,
            delta=1e-4,
        )

    def test_w34_conjugate_gradient_step_diagonal_eighteen_twentytwo(self):
        self.assertShown(
            "dot([36,44],[36,44])"
            "/dot([36,44],[[18,0],[0,22]]*[36,44])",
            "101/2060",
        )

    def test_w34_jacobi_first_sweep_twenty_seventeen_system(self):
        self.assertShown("60/20", "3")
        self.assertShown("60/17", "60/17")

    def test_w34_gauss_seidel_first_sweep_twenty_seventeen_system(self):
        self.assertShown("(60-3)/17", "57/17")

    def test_w34_contraction_tenth_after_eight_iterations(self):
        self.assertShown("100000000*(1/10)^8", "1")

    def test_w34_gradient_descent_step_shifted_quadratic_eighteen(self):
        self.assertShown("7-(1/8)*2*(7-18)", "39/4")

    def test_w34_lp_capacity_vertex_weighted_values_eighteen(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=36 and x<=20 "
            "and y<=21; maximize f:18*x+17*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 632)
        self.assertEqual(r["point"]["x"].term, 20)
        self.assertEqual(r["point"]["y"].term, 16)

    def test_w34_binary_knapsack_capacity_thirty_six(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:16*x+17*y+20*z<=36; "
            "maximize f:17*x+18*y+36*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 53)

    def test_w34_integer_minimum_nineteen_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:19*x>=180 and x<=24; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w34_quadratic_projection_onto_upper_interval_nineteen(self):
        r = run(
            "model M(){decision x; constraint c:x>=14 and x<=17; "
            "minimize f:(x-19)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 17)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w34_weighted_policy_favors_second_objective_fifteenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=36; "
            "minimize a:x; minimize b:36-x}; "
            "solve(M(), policy:weighted(a:1,b:15))"
        )
        self.assertEqual(r["point"]["x"].term, 36)


class W34DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w34_affine_ode_seventeenfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=17*y(t)-34, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(17)))"
        )
        self.assertEqual(show(r), "0")

    def test_w34_separable_sixteenfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=16*y(t)^2, y, "
              "t in interval(0,1/32), [y(0)=1])).solution(1/32)"
        )
        self.assertEqual(show(r), "2")

    def test_w34_logistic_ode_capacity_thirty_six_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/36), "
              "y, t in interval(0,1), [y(0)=9])).solution(1)"
              "-36/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w34_sine_forcing_ode_seventeenfold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(17*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/17)"
        )
        self.assertEqual(show(r), "2/17")

    def test_w34_heat_eigenmode_length_twentyfour_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,24), t in interval(0,1)], "
            "[u(0,t)=0, u(24,t)=0, u(x,0)=sin(pi*x/24)]); "
            "solve(rod).solution(12,1)"
        )
        self.assertShown(src, "exp(-pi^2/576)")

    def test_w34_rk4_sixteenfold_decay_tenth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-16*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/10).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-16), delta=0.0001
        )

    def test_w34_rsa_mod_twenty_four_hundred_ninety_one_round_trip(self):
        # p=47,q=53,e=5,d=957; 2^5=32 mod 2491 decrypts to 2.
        self.assertShown("2^5-2491*floor(2^5/2491)", "32")
        self.assertShown("32^957-2491*floor(32^957/2491)", "2")

    def test_w34_order_of_two_mod_seventy_one(self):
        self.assertShown("2^7-71*floor(2^7/71)", "57")
        self.assertShown("2^35-71*floor(2^35/71)", "1")

    def test_w34_legendre_symbol_twenty_nine_mod_fifty_three(self):
        # Euler criterion: 29^26=1 mod 53, so (29/53)=1.
        self.assertShown("29^26-53*floor(29^26/53)", "1")

    def test_w34_elliptic_curve_doubling_point_seven_eighteen(self):
        # On y^2=x^3-19, the tangent slope at (7,18) is 49/12.
        self.assertShown("(3*7^2)/(2*18)", "49/12")
        self.assertShown("(49/12)^2-2*7", "385/144")
        self.assertShown("(49/12)*(7-385/144)-18", "-577/1728")

    def test_w34_three_cycle_conjugacy_class_size_s22(self):
        self.assertShown("22*21*20/3", "3080")

    def test_w34_ring_proof_difference_of_squares_shift_eighteen(self):
        r = run(
            "theorem t(x:Real) prove (x-18)*(x+18)=x^2-324 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w34_order_proof_from_lower_bound_hypothesis_nineteen(self):
        r = run(
            "theorem t(x:Real) given x>=19 prove 17*x-18>=305 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w34_squares_proof_fifteenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (15*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w34_check_shifted_logarithm_obligation_sixteen(self):
        r = run("symbol x: Real; check(log(x+16))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+16 > 0",))


if __name__ == "__main__":
    unittest.main()
