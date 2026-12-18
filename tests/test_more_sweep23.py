"""Wave-28 Python sweep in college/graduate mathematical contexts.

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


class W28AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w28_arctangent_taylor_fifteenth_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13)/x^15, x, 0)",
            "-1/15",
        )

    def test_w28_undecuple_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(11x) is 11^4/4! = 14641/24.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(11*x)-1-11*x-121*x^2/2-1331*x^3/6)/x^4, x, 0)",
            "14641/24",
        )

    def test_w28_nonic_exponential_moment_unit_interval(self):
        # int_0^1 x^9 e^-x dx = 362880 - 986410/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^9*exp(-x), x, 0, 1)"
            "-(362880-986410/e))",
            "0",
        )

    def test_w28_sine_eighteenth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^18, x, 0, pi)-12155*pi/65536)",
            "0",
        )

    def test_w28_cosine_sixteenth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^16, x, 0, pi/2)"
            "-6435*pi/65536)",
            "0",
        )

    def test_w28_scaled_arctangent_integral_to_eight(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(64+x^2), x, 0, 8)-pi/32)",
            "0",
        )

    def test_w28_decuple_arctangent_derivative_at_tenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(10*x), x), x=1/10)",
            "5",
        )

    def test_w28_undecuple_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(11*x), x, 2), x=pi/22)",
            "-121",
        )

    def test_w28_shifted_square_root_difference_quotient_121(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(121+x)-11)/x, x, 0)", "1/22"
        )

    def test_w28_gradient_octic_square_point(self):
        # grad(x^8 y^2) = (8x^7 y^2, 2x^8 y) = (72,6) at (1,3).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^8*y^2,[x,y])[1], x=1, y=3)",
            "72",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^8*y^2,[x,y])[2], x=1, y=3)",
            "6",
        )

    def test_w28_hessian_cubic_septic_plus_septic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^3*y^7+x^7,[x,y])",
            "[[42*x^5 + 6*y^7*x, 21*x^2*y^6], "
            "[21*x^2*y^6, 42*x^3*y^5]]",
        )

    def test_w28_complex_square_eleven_plus_i(self):
        self.assertShown("expand((11+im)^2)", "120 + 22*im")

    def test_w28_exponential_eleven_pi_over_six_components(self):
        self.assertShown(
            "simplify(real(exp(11*im*pi/6))-sqrt(3)/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(11*im*pi/6))+1/2)", "0"
        )

    def test_w28_complex_quotient_conjugate_pair_ten(self):
        self.assertShown(
            "simplify((10+im)/(10-im)-(99+20*im)/101)", "0"
        )

    def test_w28_sum_of_first_nineteen_cubes(self):
        self.assertShown("sum(i in 1..19, i^3)", "36100")


class W28LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w28_matrix_vector_product_signed_rows_nine(self):
        self.assertShown("[[11,-4],[7,10]]*[2,3]", "[10, 44]")

    def test_w28_transpose_gram_triangular_factor_ten(self):
        self.assertShown(
            "transpose([[10,7],[0,9]])*[[10,7],[0,9]]",
            "[[100, 70], [70, 130]]",
        )

    def test_w28_dot_product_three_dimensions_mixed_signs_nine(self):
        self.assertShown("dot([9,-6,11],[3,5,-2])", "-25")

    def test_w28_two_by_two_linear_system_solution_twelve(self):
        self.assertShown(
            "linearSolve([[12,5],[5,9]],[39,37]).solution",
            "[2, 3]",
        )

    def test_w28_unimodular_inverse_product_identity_eleven(self):
        self.assertShown(
            "[[11,10],[1,1]]*[[1,-10],[-1,11]]", "[[1, 0], [0, 1]]"
        )

    def test_w28_three_by_three_determinant_tridiagonal_ten(self):
        self.assertShown("10*(10*10-1*1)-1*(1*10-1*0)", "980")

    def test_w28_trace_from_diagonal_entries_nineteen(self):
        self.assertShown(
            "[[19,3],[4,-9]][1,1]+[[19,3],[4,-9]][2,2]", "10"
        )

    def test_w28_projection_onto_twelve_sixteen_direction(self):
        self.assertShown("dot([11,2],[12,16])/dot([12,16],[12,16])", "41/100")
        self.assertShown("(41/100)*12", "123/25")
        self.assertShown("(41/100)*16", "164/25")

    def test_w28_gram_matrix_skewed_columns_nine(self):
        self.assertShown("dot([9,4],[9,4])", "97")
        self.assertShown("dot([9,4],[6,7])", "82")
        self.assertShown("dot([6,7],[6,7])", "85")

    def test_w28_shear_transformation_horizontal_vector_eleven(self):
        self.assertShown("[[1,11],[0,1]]*[5,2]", "[27, 2]")

    def test_w28_rotation_sixty_degrees_of_twelvefold_unit(self):
        self.assertShown("simplify(12*cos(pi/3)-6)", "0")
        self.assertShown("simplify(12*sin(pi/3)-6*sqrt(3))", "0")

    def test_w28_eigenvector_antisymmetric_mode_thirteen(self):
        self.assertShown("[[13,5],[5,13]]*[1,-1]", "[8, -8]")

    def test_w28_quadratic_form_weighted_diagonal_eleven_seven(self):
        self.assertShown("dot([2,1],[[11,0],[0,7]]*[2,1])", "51")

    def test_w28_normal_equations_gram_system_nineteen(self):
        self.assertShown(
            "linearSolve([[19,10],[10,16]],[48,36]).solution",
            "[2, 1]",
        )

    def test_w28_adjoint_complex_matrix_mixed_entries_nine(self):
        self.assertShown(
            "adjoint([[9+im,10],[9*im,8-im]])",
            "[[9 - im, -9*im], [10, 8 + im]]",
        )


class W28ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w28_binomial_eleven_successes_twenty_four_fair_trials(self):
        self.assertShown("2496144*(1/2)^24", "156009/1048576")

    def test_w28_poisson_ten_events_rate_ten(self):
        value = run("numeric((1562500/567)*exp(-10), digits:16)")
        self.assertAlmostEqual(
            float(value.term), (1562500 / 567) * math.exp(-10), places=14
        )

    def test_w28_geometric_twelfth_mean_and_variance(self):
        self.assertShown("1/(1/12)", "12")
        self.assertShown("(1-1/12)/(1/12)^2", "132")

    def test_w28_exponential_rate_ten_variance_median(self):
        self.assertShown("1/10^2", "1/100")
        value = run("numeric(log(2)/10, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 10, places=14
        )

    def test_w28_normal_posterior_precision_hundred_observations(self):
        self.assertShown("1/100+100/10", "1001/100")

    def test_w28_beta_posterior_mean_thirteen_successes(self):
        self.assertShown("(10+13)/(10+11+13+10)", "23/44")

    def test_w28_entropy_uniform_ten_twenty_four_outcomes(self):
        self.assertShown(
            "simplify(-1024*(1/1024)*log(1/1024)/log(2))", "10"
        )

    def test_w28_binary_entropy_one_ten_twenty_fourth(self):
        value = run(
            "numeric(-((1/1024)*log(1/1024)"
            "+(1023/1024)*log(1023/1024))/log(2), digits:16)"
        )
        expected = -(
            (1 / 1024) * math.log2(1 / 1024)
            + (1023 / 1024) * math.log2(1023 / 1024)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w28_kl_bernoulli_ten_twenty_fourth_against_half(self):
        value = run(
            "numeric((1/1024)*log(1/512)"
            "+(1023/1024)*log(1023/512), digits:16)"
        )
        expected = (1 / 1024) * math.log(1 / 512) + (
            1023 / 1024
        ) * math.log(1023 / 512)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w28_fisher_information_bernoulli_twelfth(self):
        self.assertShown("1/((1/12)*(11/12))", "144/11")

    def test_w28_normal_mean_mle_four_observations_eleven(self):
        self.assertShown("(10+20+30+60)/4", "30")

    def test_w28_hoeffding_bound_thousand_samples_tenth(self):
        value = run("numeric(2*exp(-20), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-20), places=14
        )

    def test_w28_chebyshev_bound_variance_eighty_ten(self):
        self.assertShown("80/10^2", "4/5")

    def test_w28_markov_stationary_distribution_fifths(self):
        self.assertShown("(4/5)*(19/20)+(1/5)*(4/20)", "4/5")
        self.assertShown("(4/5)*(1/20)+(1/5)*(16/20)", "1/5")

    def test_w28_covariance_and_sum_variance_nine(self):
        self.assertShown("(1/8)*9*18", "81/4")
        self.assertShown("81+324+2*(81/4)", "891/2")


class W28NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w28_newton_step_for_sqrt_fifty_three(self):
        self.assertShown("7-(7^2-53)/(2*7)", "51/7")

    def test_w28_secant_step_for_sqrt_fifty_three(self):
        self.assertShown(
            "7-(7^2-53)*(7-6)/((7^2-53)-(6^2-53))", "95/13"
        )

    def test_w28_bisection_midpoint_sqrt_fifty_three_bracket(self):
        self.assertShown("(7+8)/2", "15/2")
        self.assertShown("(15/2)^2-53", "13/4")

    def test_w28_simpson_rule_quartic_twelvefold_interval(self):
        self.assertShown("(6/3)*(0+4*6^4+12^4)", "51840")

    def test_w28_composite_trapezoid_exponential_eightfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+exp(8))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 8))
             + math.e**8) / 2,
            delta=1e-9,
        )

    def test_w28_conjugate_gradient_step_diagonal_eleven_fourteen(self):
        self.assertShown(
            "dot([22,28],[22,28])"
            "/dot([22,28],[[11,0],[0,14]]*[22,28])",
            "317/4075",
        )

    def test_w28_jacobi_first_sweep_fourteen_eleven_system(self):
        self.assertShown("32/14", "16/7")
        self.assertShown("32/11", "32/11")

    def test_w28_gauss_seidel_first_sweep_fourteen_eleven_system(self):
        self.assertShown("(32-16/7)/11", "208/77")

    def test_w28_contraction_tenth_after_seven_iterations(self):
        self.assertShown("10000000*(1/10)^7", "1")

    def test_w28_gradient_descent_step_shifted_quadratic_twelve(self):
        self.assertShown("7-(1/8)*2*(7-12)", "33/4")

    def test_w28_lp_capacity_vertex_weighted_values_twelve(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=24 and x<=14 "
            "and y<=15; maximize f:12*x+11*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 278)
        self.assertEqual(r["point"]["x"].term, 14)
        self.assertEqual(r["point"]["y"].term, 10)

    def test_w28_binary_knapsack_capacity_twenty_four(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:10*x+11*y+14*z<=24; "
            "maximize f:11*x+13*y+25*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 36)

    def test_w28_integer_minimum_thirteen_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:13*x>=121 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w28_quadratic_projection_onto_upper_interval_thirteen(self):
        r = run(
            "model M(){decision x; constraint c:x>=8 and x<=11; "
            "minimize f:(x-13)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 11)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w28_weighted_policy_favors_second_objective_ninefold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=24; "
            "minimize a:x; minimize b:24-x}; "
            "solve(M(), policy:weighted(a:1,b:9))"
        )
        self.assertEqual(r["point"]["x"].term, 24)


class W28DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w28_affine_ode_undecuple_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=11*y(t)-22, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(11)))"
        )
        self.assertEqual(show(r), "0")

    def test_w28_separable_decuple_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=10*y(t)^2, y, "
              "t in interval(0,1/20), [y(0)=1])).solution(1/20)"
        )
        self.assertEqual(show(r), "2")

    def test_w28_logistic_ode_capacity_twenty_fractional_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/20), "
              "y, t in interval(0,1), [y(0)=5])).solution(1)"
              "-20/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w28_sine_forcing_ode_undecuple_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(11*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/11)"
        )
        self.assertEqual(show(r), "2/11")

    def test_w28_heat_eigenmode_length_twelve_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,12), t in interval(0,1)], "
            "[u(0,t)=0, u(12,t)=0, u(x,0)=sin(pi*x/12)]); "
            "solve(rod).solution(6,1)"
        )
        self.assertShown(src, "exp(-pi^2/144)")

    def test_w28_rk4_decuple_decay_tenth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-10*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/10).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-10), delta=0.001
        )

    def test_w28_rsa_mod_seven_hundred_thirteen_round_trip(self):
        # p=23,q=31,e=7,d=283; 3^7=48 mod 713 decrypts to 3.
        self.assertShown("3^7-713*floor(3^7/713)", "48")
        self.assertShown("48^283-713*floor(48^283/713)", "3")

    def test_w28_order_of_two_mod_forty_three(self):
        self.assertShown("2^7-43*floor(2^7/43)", "42")
        self.assertShown("2^14-43*floor(2^14/43)", "1")

    def test_w28_legendre_symbol_seven_mod_twenty_nine(self):
        # Euler criterion: 7^14=1 mod 29, so (7/29)=1.
        self.assertShown("7^14-29*floor(7^14/29)", "1")

    def test_w28_elliptic_curve_doubling_point_two_three(self):
        # On y^2=x^3+1, the tangent slope at (2,3) is 2.
        self.assertShown("(3*2^2)/(2*3)", "2")
        self.assertShown("2^2-2*2", "0")
        self.assertShown("2*(2-0)-3", "1")

    def test_w28_three_cycle_conjugacy_class_size_s16(self):
        self.assertShown("16*15*14/3", "1120")

    def test_w28_ring_proof_difference_of_squares_shift_twelve(self):
        r = run(
            "theorem t(x:Real) prove (x-12)*(x+12)=x^2-144 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w28_order_proof_from_lower_bound_hypothesis_thirteen(self):
        r = run(
            "theorem t(x:Real) given x>=13 prove 11*x-12>=131 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w28_squares_proof_nonuple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (9*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w28_check_shifted_logarithm_obligation_ten(self):
        r = run("symbol x: Real; check(log(x+10))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+10 > 0",))


if __name__ == "__main__":
    unittest.main()
