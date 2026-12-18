"""Wave-38 Python sweep in college/graduate mathematical contexts.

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


class W38AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w38_arctangent_taylor_thirty_fifth_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21+x^23/23"
            "-x^25/25+x^27/27-x^29/29+x^31/31-x^33/33)/x^35, x, 0)",
            "-1/35",
        )

    def test_w38_twentysevenfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(27x) is 27^4/4! = 177147/8.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(27*x)-1-27*x-(729/2)*x^2-(6561/2)*x^3)/x^4, x, 0)",
            "177147/8",
        )

    def test_w38_nonadecic_exponential_moment_unit_interval(self):
        # int_0^1 x^19 e^-x dx = 19! - (sum_{k=0}^{19} 19!/k!)/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^19*exp(-x), x, 0, 1)"
            "-(121645100408832000-330665665962404000/e))",
            "0",
        )

    def test_w38_sine_thirty_eighth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^38, x, 0, pi)"
            "-4418157975*pi/34359738368)",
            "0",
        )

    def test_w38_cosine_thirty_sixth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^36, x, 0, pi/2)"
            "-2268783825*pi/34359738368)",
            "0",
        )

    def test_w38_scaled_arctangent_integral_to_eighteen(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(324+x^2), x, 0, 18)-pi/72)",
            "0",
        )

    def test_w38_twentyfold_arctangent_derivative_at_twentieth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(20*x), x), x=1/20)",
            "10",
        )

    def test_w38_twentyonefold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(21*x), x, 2), x=pi/42)",
            "-441",
        )

    def test_w38_shifted_square_root_difference_quotient_441(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(441+x)-21)/x, x, 0)",
            "1/42",
        )

    def test_w38_gradient_octodecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^18*y^2,[x,y])[1], x=1, y=2)",
            "72",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^18*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w38_hessian_tridecic_decic_plus_septendecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^13*y^10+x^17,[x,y])",
            "[[272*x^15 + 156*x^11*y^10, 130*x^12*y^9], "
            "[130*x^12*y^9, 90*x^13*y^8]]",
        )

    def test_w38_complex_square_twentyone_plus_i(self):
        self.assertShown("expand((21+im)^2)", "440 + 42*im")

    def test_w38_exponential_two_pi_over_three_components(self):
        self.assertShown(
            "simplify(real(exp(2*im*pi/3))+1/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(2*im*pi/3))-sqrt(3)/2)", "0"
        )

    def test_w38_complex_quotient_conjugate_pair_twenty(self):
        self.assertShown(
            "simplify((20+im)/(20-im)-(399+40*im)/401)", "0"
        )

    def test_w38_sum_of_first_twenty_nine_cubes(self):
        self.assertShown("sum(i in 1..29, i^3)", "189225")


class W38LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w38_matrix_vector_product_signed_rows_nineteen(self):
        self.assertShown("[[21,-7],[10,20]]*[2,3]", "[21, 80]")

    def test_w38_transpose_gram_triangular_factor_twenty(self):
        self.assertShown(
            "transpose([[20,10],[0,19]])*[[20,10],[0,19]]",
            "[[400, 200], [200, 461]]",
        )

    def test_w38_dot_product_three_dimensions_mixed_signs_nineteen(self):
        self.assertShown("dot([19,-9,20],[3,5,-2])", "-28")

    def test_w38_two_by_two_linear_system_solution_twentytwo(self):
        self.assertShown(
            "linearSolve([[22,9],[9,19]],[71,75]).solution",
            "[2, 3]",
        )

    def test_w38_unimodular_inverse_product_identity_twentyone(self):
        self.assertShown(
            "[[21,20],[1,1]]*[[1,-20],[-1,21]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w38_three_by_three_determinant_tridiagonal_twenty(self):
        self.assertShown("20*(20*20-1)-1*(1*20-1*0)", "7960")

    def test_w38_trace_from_diagonal_entries_thirty(self):
        self.assertShown(
            "[[30,3],[4,-12]][1,1]+[[30,3],[4,-12]][2,2]", "18"
        )

    def test_w38_projection_onto_twelve_sixteen_direction_nineteen(self):
        self.assertShown("dot([19,9],[12,16])/dot([12,16],[12,16])", "93/100")
        self.assertShown("(93/100)*12", "279/25")
        self.assertShown("(93/100)*16", "372/25")

    def test_w38_gram_matrix_skewed_columns_nineteen(self):
        self.assertShown("dot([19,8],[19,8])", "425")
        self.assertShown("dot([19,8],[10,13])", "294")
        self.assertShown("dot([10,13],[10,13])", "269")

    def test_w38_shear_transformation_horizontal_vector_twentyone(self):
        self.assertShown("[[1,21],[0,1]]*[5,2]", "[47, 2]")

    def test_w38_rotation_sixty_degrees_of_thirtyfold_unit(self):
        self.assertShown("simplify(30*cos(pi/3)-15)", "0")
        self.assertShown("simplify(30*sin(pi/3)-15*sqrt(3))", "0")

    def test_w38_eigenvector_antisymmetric_mode_twentythree(self):
        self.assertShown("[[23,9],[9,23]]*[1,-1]", "[14, -14]")

    def test_w38_quadratic_form_weighted_diagonal_twentyone_thirteen(self):
        self.assertShown("dot([2,1],[[21,0],[0,13]]*[2,1])", "97")

    def test_w38_normal_equations_gram_system_thirtyone(self):
        self.assertShown(
            "linearSolve([[31,14],[14,23]],[76,51]).solution",
            "[2, 1]",
        )

    def test_w38_adjoint_complex_matrix_mixed_entries_nineteen(self):
        self.assertShown(
            "adjoint([[19+im,20],[19*im,18-im]])",
            "[[19 - im, -19*im], [20, 18 + im]]",
        )


class W38ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w38_binomial_twentyone_successes_forty_four_fair_trials(self):
        # C(44,21) = 2012616400080.
        self.assertShown(
            "2012616400080*(1/2)^44", "125788525005/1099511627776"
        )

    def test_w38_poisson_twenty_events_rate_twenty(self):
        value = run(
            "numeric(((20^20)/2432902008176640000)*exp(-20), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (20**20 / 2432902008176640000) * math.exp(-20),
            places=14,
        )

    def test_w38_geometric_twenty_second_mean_and_variance(self):
        self.assertShown("1/(1/22)", "22")
        self.assertShown("(1-1/22)/(1/22)^2", "462")

    def test_w38_exponential_rate_twenty_variance_median(self):
        self.assertShown("1/20^2", "1/400")
        value = run("numeric(log(2)/20, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 20, places=14
        )

    def test_w38_normal_posterior_precision_400_observations(self):
        self.assertShown("1/400+400/20", "8001/400")

    def test_w38_beta_posterior_mean_twenty_two_successes(self):
        self.assertShown("(20+22)/(20+21+22+19)", "21/41")

    def test_w38_entropy_uniform_1048576_outcomes(self):
        self.assertShown(
            "simplify(-1048576*(1/1048576)*log(1/1048576)/log(2))", "20"
        )

    def test_w38_binary_entropy_one_1048576th(self):
        value = run(
            "numeric(-((1/1048576)*log(1/1048576)"
            "+(1048575/1048576)*log(1048575/1048576))/log(2), digits:16)"
        )
        expected = -(
            (1 / 1048576) * math.log2(1 / 1048576)
            + (1048575 / 1048576) * math.log2(1048575 / 1048576)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w38_kl_bernoulli_1048576th_against_half(self):
        value = run(
            "numeric((1/1048576)*log(1/524288)"
            "+(1048575/1048576)*log(1048575/524288), digits:16)"
        )
        expected = (1 / 1048576) * math.log(1 / 524288) + (
            1048575 / 1048576
        ) * math.log(1048575 / 524288)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w38_fisher_information_bernoulli_twenty_second(self):
        self.assertShown("1/((1/22)*(21/22))", "484/21")

    def test_w38_normal_mean_mle_four_observations_sixty(self):
        self.assertShown("(20+40+60+120)/4", "60")

    def test_w38_hoeffding_bound_two_thousand_samples_tenth(self):
        value = run("numeric(2*exp(-40), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-40), places=14
        )

    def test_w38_chebyshev_bound_variance_four_hundred(self):
        self.assertShown("400/22^2", "100/121")

    def test_w38_markov_stationary_distribution_twentyfirsts(self):
        self.assertShown("(20/21)*(39/40)+(1/21)*(1/2)", "20/21")
        self.assertShown("(20/21)*(1/40)+(1/21)*(1/2)", "1/21")

    def test_w38_covariance_and_sum_variance_nineteen(self):
        self.assertShown("(1/10)*19*38", "361/5")
        self.assertShown("361+1444+2*(361/5)", "9747/5")


class W38NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w38_newton_step_for_sqrt_ninety_one(self):
        self.assertShown("10-(10^2-91)/(2*10)", "191/20")

    def test_w38_secant_step_for_sqrt_ninety_one(self):
        self.assertShown(
            "10-(10^2-91)*(10-9)/((10^2-91)-(9^2-91))", "181/19"
        )

    def test_w38_bisection_midpoint_sqrt_ninety_one_bracket(self):
        self.assertShown("(9+10)/2", "19/2")
        self.assertShown("(19/2)^2-91", "-3/4")

    def test_w38_simpson_rule_quartic_twentyeightfold_interval(self):
        self.assertShown("(28/6)*(0+4*14^4+28^4)", "10756480/3")

    def test_w38_composite_trapezoid_exponential_eighteenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+2*exp(12)+2*exp(13)"
            "+2*exp(14)+2*exp(15)+2*exp(16)+2*exp(17)+exp(18))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 18))
             + math.e**18) / 2,
            delta=1,
        )

    def test_w38_conjugate_gradient_step_diagonal_twentytwo_twentysix(self):
        self.assertShown(
            "dot([44,52],[44,52])"
            "/dot([44,52],[[22,0],[0,26]]*[44,52])",
            "145/3528",
        )

    def test_w38_jacobi_first_sweep_twentyfour_twentyone_system(self):
        self.assertShown("72/24", "3")
        self.assertShown("63/21", "3")

    def test_w38_gauss_seidel_first_sweep_twentyfour_twentyone_system(self):
        self.assertShown("(63-3)/21", "20/7")

    def test_w38_contraction_tenth_after_twelve_iterations(self):
        self.assertShown("1000000000000*(1/10)^12", "1")

    def test_w38_gradient_descent_step_shifted_quadratic_twentytwo(self):
        self.assertShown("8-(1/8)*2*(8-22)", "23/2")

    def test_w38_lp_capacity_vertex_weighted_values_twentytwo(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=42 and x<=24 "
            "and y<=24; maximize f:22*x+21*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 906)
        self.assertEqual(r["point"]["x"].term, 24)
        self.assertEqual(r["point"]["y"].term, 18)

    def test_w38_binary_knapsack_capacity_forty_two(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:20*x+21*y+23*z<=42; "
            "maximize f:21*x+22*y+41*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 43)

    def test_w38_integer_minimum_twentytwo_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:22*x>=242 and x<=28; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 11)

    def test_w38_quadratic_projection_onto_upper_interval_twentythree(self):
        r = run(
            "model M(){decision x; constraint c:x>=18 and x<=21; "
            "minimize f:(x-23)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 21)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w38_weighted_policy_favors_second_objective_nineteenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=42; "
            "minimize a:x; minimize b:42-x}; "
            "solve(M(), policy:weighted(a:1,b:19))"
        )
        self.assertEqual(r["point"]["x"].term, 42)


class W38DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w38_affine_ode_twentyonefold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=21*y(t)-42, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(21)))"
        )
        self.assertEqual(show(r), "0")

    def test_w38_separable_twentyfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=20*y(t)^2, y, "
              "t in interval(0,1/40), [y(0)=1])).solution(1/40)"
        )
        self.assertEqual(show(r), "2")

    def test_w38_logistic_ode_capacity_forty_four_quarter_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/44), "
              "y, t in interval(0,1), [y(0)=11])).solution(1)"
              "-44/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w38_sine_forcing_ode_twentytwofold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(22*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/22)"
        )
        self.assertEqual(show(r), "1/11")

    def test_w38_heat_eigenmode_length_thirtytwo_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,32), t in interval(0,1)], "
            "[u(0,t)=0, u(32,t)=0, u(x,0)=sin(pi*x/32)]); "
            "solve(rod).solution(16,1)"
        )
        self.assertShown(src, "exp(-pi^2/1024)")

    def test_w38_rk4_twentyfold_decay_twenty_sixth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-20*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/26).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-20), delta=0.0000001
        )

    def test_w38_rsa_mod_forty_seven_fifty_seven_round_trip(self):
        # p=67,q=71,e=13,d=1777; 2^13=3435 mod 4757 decrypts to 2.
        self.assertShown("2^13-4757*floor(2^13/4757)", "3435")
        self.assertShown("3435^1777-4757*floor(3435^1777/4757)", "2")

    def test_w38_order_of_two_mod_eighty_nine(self):
        self.assertShown("2^1-89*floor(2^1/89)", "2")
        self.assertShown("2^11-89*floor(2^11/89)", "1")

    def test_w38_legendre_symbol_forty_seven_mod_seventy_three(self):
        # Euler criterion: 47^36=-1 mod 73, so (47/73)=-1.
        self.assertShown("47^36-73*floor(47^36/73)", "72")

    def test_w38_elliptic_curve_doubling_point_eleven_thirtytwo(self):
        # On y^2=x^3-307, the tangent slope at (11,32) is 363/64.
        self.assertShown("(3*11^2)/(2*32)", "363/64")
        self.assertShown("(363/64)^2-2*11", "41657/4096")
        self.assertShown("(363/64)*(11-41657/4096)-32", "-7154771/262144")

    def test_w38_three_cycle_conjugacy_class_size_s26(self):
        self.assertShown("26*25*24/3", "5200")

    def test_w38_ring_proof_difference_of_squares_shift_twentytwo(self):
        r = run(
            "theorem t(x:Real) prove (x-22)*(x+22)=x^2-484 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w38_order_proof_from_lower_bound_hypothesis_twentythree(self):
        r = run(
            "theorem t(x:Real) given x>=23 prove 20*x-20>=440 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w38_squares_proof_nineteenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (19*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w38_check_shifted_logarithm_obligation_twenty(self):
        r = run("symbol x: Real; check(log(x+20))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+20 > 0",))


if __name__ == "__main__":
    unittest.main()
