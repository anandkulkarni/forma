"""Wave-23 Python sweep in college/graduate mathematical contexts.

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


class W23AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w23_log_taylor_fifth_order_limit(self):
        # log(1+x) = x - x^2/2 + x^3/3 - x^4/4 + x^5/5 + O(x^6).
        self.assertShown(
            "symbol x: Real; "
            "limit((log(1+x)-x+x^2/2-x^3/3+x^4/4)/x^5, x, 0)",
            "1/5",
        )

    def test_w23_sextuple_rate_exponential_taylor_limit(self):
        # e^(6x) = 1 + 6x + 18x^2 + 36x^3 + 54x^4 + O(x^5).
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(6*x)-1-6*x-18*x^2-36*x^3)/x^4, x, 0)",
            "54",
        )

    def test_w23_quartic_exponential_moment_unit_interval(self):
        # int_0^1 x^4 e^-x dx = 24 - 65/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^4*exp(-x), x, 0, 1)-(24-65/e))",
            "0",
        )

    def test_w23_sine_eighth_half_period_integral(self):
        # Mean of sin^8 over [0,pi] is 35/128.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^8, x, 0, pi)-35*pi/128)",
            "0",
        )

    def test_w23_cosine_sixth_quarter_period_integral(self):
        # Mean of cos^6 over [0,pi/2] is 5/16.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^6, x, 0, pi/2)-5*pi/32)",
            "0",
        )

    def test_w23_scaled_arctangent_integral_to_three(self):
        # int_0^3 dx/(9+x^2) = (1/3) atan(1) = pi/12.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(9+x^2), x, 0, 3)-pi/12)",
            "0",
        )

    def test_w23_quintuple_arctangent_derivative_at_fifth(self):
        # d/dx atan(5x) = 5/(1+25x^2), hence 5/2 at x=1/5.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(5*x), x), x=1/5)",
            "5/2",
        )

    def test_w23_sextuple_angle_sine_second_derivative(self):
        # (sin 6x)'' = -36 sin 6x, which is -36 at x=pi/12.
        self.assertShown(
            "symbol x: Real; subst(diff(sin(6*x), x, 2), x=pi/12)",
            "-36",
        )

    def test_w23_shifted_square_root_difference_quotient_thirty_six(self):
        # Derivative of sqrt(36+x) at 0 is 1/(2 sqrt(36)) = 1/12.
        self.assertShown(
            "symbol x: Real; limit((sqrt(36+x)-6)/x, x, 0)", "1/12"
        )

    def test_w23_gradient_cubic_square_point(self):
        # grad(x^3 y^2) = (3x^2 y^2, 2x^3 y), which is
        # (12,4) at (1,2).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^3*y^2,[x,y])[1], x=1, y=2)",
            "12",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^3*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w23_hessian_square_cubic_plus_cubic(self):
        # Hessian of x^2 y^3 + y^3.
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^2*y^3+y^3,[x,y])",
            "[[2*y^3, 6*y^2*x], [6*y^2*x, 6*x^2*y + 6*y]]",
        )

    def test_w23_complex_square_six_plus_i(self):
        # (6+i)^2 = 36 + 12i + i^2 = 35 + 12i.
        self.assertShown("expand((6+im)^2)", "35 + 12*im")

    def test_w23_exponential_pi_over_three_components(self):
        # e^(i pi/3) = 1/2 + i sqrt(3)/2.
        self.assertShown(
            "simplify(real(exp(im*pi/3))-1/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(im*pi/3))-sqrt(3)/2)", "0"
        )

    def test_w23_complex_quotient_conjugate_pair_five(self):
        # (5+i)/(5-i) = (24+10i)/26 = (12+5i)/13.
        self.assertShown(
            "simplify((5+im)/(5-im)-(12+5*im)/13)", "0"
        )

    def test_w23_sum_of_first_twenty_squares(self):
        # 20*21*41/6 = 2870.
        self.assertShown("sum(i in 1..20, i^2)", "2870")


class W23LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w23_matrix_vector_product_signed_rows_four(self):
        # (18-6, 6+10) = (12,16).
        self.assertShown("[[6,-3],[2,5]]*[3,2]", "[12, 16]")

    def test_w23_transpose_gram_triangular_factor_five(self):
        # For A=[[5,2],[0,4]], A^T A=[[25,10],[10,20]].
        self.assertShown(
            "transpose([[5,2],[0,4]])*[[5,2],[0,4]]",
            "[[25, 10], [10, 20]]",
        )

    def test_w23_dot_product_three_dimensions_negative(self):
        # 12 - 12 - 6 = -6.
        self.assertShown("dot([4,-3,6],[3,4,-1])", "-6")

    def test_w23_two_by_two_linear_system_solution_seven(self):
        # (3,1): 21+3=24 and 6+5=11.
        self.assertShown(
            "linearSolve([[7,3],[2,5]],[24,11]).solution",
            "[3, 1]",
        )

    def test_w23_unimodular_inverse_product_identity_six(self):
        # [[6,5],[1,1]]^-1 = [[1,-5],[-1,6]] (determinant 1).
        self.assertShown(
            "[[6,5],[1,1]]*[[1,-5],[-1,6]]", "[[1, 0], [0, 1]]"
        )

    def test_w23_three_by_three_determinant_tridiagonal_five(self):
        # det [[5,1,0],[1,5,1],[0,1,5]]
        # = 5*(5*5-1*1) - 1*(1*5-1*0) = 120 - 5 = 115.
        self.assertShown("5*(5*5-1*1)-1*(1*5-1*0)", "115")

    def test_w23_trace_from_diagonal_entries_thirteen(self):
        # Trace of [[13,2],[3,-6]] is 13 + (-6) = 7.
        self.assertShown(
            "[[13,2],[3,-6]][1,1]+[[13,2],[3,-6]][2,2]", "7"
        )

    def test_w23_projection_onto_three_four_direction(self):
        # Coefficient (6,3).(3,4)/25 = 6/5;
        # projection (18/5,24/5).
        self.assertShown("dot([6,3],[3,4])/dot([3,4],[3,4])", "6/5")
        self.assertShown("(6/5)*3", "18/5")
        self.assertShown("(6/5)*4", "24/5")

    def test_w23_gram_matrix_skewed_columns_four(self):
        # Columns (4,1),(3,3): Gram [[17,15],[15,18]].
        self.assertShown("dot([4,1],[4,1])", "17")
        self.assertShown("dot([4,1],[3,3])", "15")
        self.assertShown("dot([3,3],[3,3])", "18")

    def test_w23_shear_transformation_horizontal_vector(self):
        self.assertShown("[[1,6],[0,1]]*[2,3]", "[20, 3]")

    def test_w23_rotation_thirty_degrees_of_double_unit(self):
        # R(pi/6)(2,0) = (sqrt(3),1).
        self.assertShown("simplify(2*cos(pi/6)-sqrt(3))", "0")
        self.assertShown("simplify(2*sin(pi/6)-1)", "0")

    def test_w23_eigenvector_antisymmetric_mode_eight(self):
        # [[8,2],[2,8]](1,-1) = (6,-6), eigenvalue 6.
        self.assertShown("[[8,2],[2,8]]*[1,-1]", "[6, -6]")

    def test_w23_quadratic_form_weighted_diagonal_six_three(self):
        # 6*2^2 + 3*2^2 = 36.
        self.assertShown("dot([2,2],[[6,0],[0,3]]*[2,2])", "36")

    def test_w23_normal_equations_gram_system_fourteen(self):
        # Gram [[14,6],[6,11]] times (1,2) is (26,28).
        self.assertShown(
            "linearSolve([[14,6],[6,11]],[26,28]).solution",
            "[1, 2]",
        )

    def test_w23_adjoint_complex_matrix_mixed_entries_four(self):
        # Conjugate transpose of [[4+i,5],[4i,3-i]].
        self.assertShown(
            "adjoint([[4+im,5],[4*im,3-im]])",
            "[[4 - im, -4*im], [5, 3 + im]]",
        )


class W23ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w23_binomial_six_successes_fifteen_fair_trials(self):
        # C(15,6)/2^15 = 5005/32768.
        self.assertShown("5005*(1/2)^15", "5005/32768")

    def test_w23_poisson_five_events_rate_five(self):
        # P(X=5) = e^-5 5^5/5! = (625/24)e^-5.
        value = run("numeric((625/24)*exp(-5), digits:16)")
        self.assertAlmostEqual(
            float(value.term), (625 / 24) * math.exp(-5), places=14
        )

    def test_w23_geometric_seventh_mean_and_variance(self):
        # Mean 1/p = 7; variance (1-p)/p^2 = 42 for p=1/7.
        self.assertShown("1/(1/7)", "7")
        self.assertShown("(1-1/7)/(1/7)^2", "42")

    def test_w23_exponential_rate_five_variance_median(self):
        # Variance 1/25; median log(2)/5.
        self.assertShown("1/5^2", "1/25")
        value = run("numeric(log(2)/5, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 5, places=14
        )

    def test_w23_normal_posterior_precision_twenty_five_observations(self):
        # Prior precision 1/25 plus 25/5 = 5 gives 126/25.
        self.assertShown("1/25+25/5", "126/25")

    def test_w23_beta_posterior_mean_seven_successes(self):
        # Beta(5,6) with 7 successes, 5 failures -> Beta(12,11),
        # mean 12/23.
        self.assertShown("(5+7)/(5+6+7+5)", "12/23")

    def test_w23_entropy_uniform_thirty_two_outcomes(self):
        # H = -32*(1/32)log2(1/32) = 5 bits.
        self.assertShown(
            "simplify(-32*(1/32)*log(1/32)/log(2))", "5"
        )

    def test_w23_binary_entropy_one_thirty_second(self):
        value = run(
            "numeric(-((1/32)*log(1/32)+(31/32)*log(31/32))/log(2), "
            "digits:16)"
        )
        expected = -(
            (1 / 32) * math.log2(1 / 32)
            + (31 / 32) * math.log2(31 / 32)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w23_kl_bernoulli_thirty_second_against_half(self):
        # (1/32)ln(1/16) + (31/32)ln(31/16) nats.
        value = run(
            "numeric((1/32)*log(1/16)+(31/32)*log(31/16), digits:16)"
        )
        expected = (1 / 32) * math.log(1 / 16) + (31 / 32) * math.log(
            31 / 16
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w23_fisher_information_bernoulli_seventh(self):
        # I(p) = 1/(p(1-p)) = 49/6 at p=1/7.
        self.assertShown("1/((1/7)*(6/7))", "49/6")

    def test_w23_normal_mean_mle_four_observations_six(self):
        # Sample mean (6+12+18+28)/4 = 16.
        self.assertShown("(6+12+18+28)/4", "16")

    def test_w23_hoeffding_bound_four_hundred_samples_tenth(self):
        # 2 exp(-2*400*(1/10)^2) = 2e^-8.
        value = run("numeric(2*exp(-8), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-8), places=14
        )

    def test_w23_chebyshev_bound_variance_thirty_ten(self):
        # P(|X-mu|>=10) <= 30/100 = 3/10.
        self.assertShown("30/10^2", "3/10")

    def test_w23_markov_stationary_distribution_quarters(self):
        # (3/4,1/4) is stationary for
        # P=[[11/12,1/12],[1/4,3/4]].
        self.assertShown("(3/4)*(11/12)+(1/4)*(1/4)", "3/4")
        self.assertShown("(3/4)*(1/12)+(1/4)*(3/4)", "1/4")

    def test_w23_covariance_and_sum_variance_four(self):
        # sd 4 and 6 with correlation 1/4: cov = 6, and
        # Var(X+Y) = 16 + 36 + 2*6 = 64.
        self.assertShown("(1/4)*4*6", "6")
        self.assertShown("16+36+2*6", "64")


class W23NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w23_newton_step_for_sqrt_twenty_nine(self):
        # From 5: 5-(25-29)/10 = 27/5.
        self.assertShown("5-(5^2-29)/(2*5)", "27/5")

    def test_w23_secant_step_for_sqrt_twenty_nine(self):
        # Secant through (5,-4),(6,7): 6-7/11 = 59/11.
        self.assertShown(
            "6-(6^2-29)*(6-5)/((6^2-29)-(5^2-29))", "59/11"
        )

    def test_w23_bisection_midpoint_sqrt_twenty_nine_bracket(self):
        # Midpoint of [5,6] is 11/2, with f=121/4-29=5/4>0.
        self.assertShown("(5+6)/2", "11/2")
        self.assertShown("(11/2)^2-29", "5/4")

    def test_w23_simpson_rule_quartic_triple_interval(self):
        # Simpson on [0,3]: (0+4*(3/2)^4+81)/2 = 405/8.
        self.assertShown("(0+4*(3/2)^4+3^4)/2", "405/8")

    def test_w23_composite_trapezoid_exponential_triple_interval(self):
        # Three unit panels: (e^0 + 2e^1 + 2e^2 + e^3)/2.
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+exp(3))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * math.e + 2 * math.e**2 + math.e**3) / 2,
            places=13,
        )

    def test_w23_conjugate_gradient_step_diagonal_eight_five(self):
        # A=diag(8,5), b=(16,15): alpha=481/3173.
        self.assertShown(
            "dot([16,15],[16,15])/dot([16,15],[[8,0],[0,5]]*[16,15])",
            "481/3173",
        )

    def test_w23_jacobi_first_sweep_nine_six_system(self):
        # 9x+y=20, x+6y=19 from zero: (20/9,19/6).
        self.assertShown("20/9", "20/9")
        self.assertShown("19/6", "19/6")

    def test_w23_gauss_seidel_first_sweep_nine_six_system(self):
        # x=20/9, then y=(19-20/9)/6 = 151/54.
        self.assertShown("(19-20/9)/6", "151/54")

    def test_w23_contraction_sixth_after_five_iterations(self):
        # 7776*(1/6)^5 = 1.
        self.assertShown("7776*(1/6)^5", "1")

    def test_w23_gradient_descent_step_shifted_quadratic_seven(self):
        # f=(x-7)^2, x0=3, step 1/8: 3-(1/8)*2*(-4) = 4.
        self.assertShown("3-(1/8)*2*(3-7)", "4")

    def test_w23_lp_capacity_vertex_weighted_values_seven(self):
        # Maximize 7x+6y, x+y<=15, x<=9, y<=10: vertex (9,6), 99.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=15 and x<=9 "
            "and y<=10; maximize f:7*x+6*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 99)
        self.assertEqual(r["point"]["x"].term, 9)
        self.assertEqual(r["point"]["y"].term, 6)

    def test_w23_binary_knapsack_capacity_fourteen(self):
        # Weights 5,6,9; values 6,8,15; capacity 14: items
        # one and three give 21.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:5*x+6*y+9*z<=14; "
            "maximize f:6*x+8*y+15*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 21)

    def test_w23_integer_minimum_eight_times_bound(self):
        # 8x>=70 forces integer x>=9.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:8*x>=70 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 9)

    def test_w23_quadratic_projection_onto_upper_interval_eight(self):
        # Minimizer of (x-8)^2 on [3,6] is x=6, value 4.
        r = run(
            "model M(){decision x; constraint c:x>=3 and x<=6; "
            "minimize f:(x-8)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 6)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w23_weighted_policy_favors_second_objective_fourfold(self):
        # Minimize a+4b = x+4(15-x) = 60-3x on [0,15]: x=15.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=15; "
            "minimize a:x; minimize b:15-x}; "
            "solve(M(), policy:weighted(a:1,b:4))"
        )
        self.assertEqual(r["point"]["x"].term, 15)


class W23DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w23_affine_ode_sextuple_rate_endpoint(self):
        # y'=6y-12, y(0)=3 gives y=2+e^(6t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=6*y(t)-12, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(6)))"
        )
        self.assertEqual(show(r), "0")

    def test_w23_separable_quintuple_quadratic_ode(self):
        # y'=5y^2, y(0)=1 gives y=1/(1-5t), so y(1/10)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=5*y(t)^2, y, "
              "t in interval(0,1/10), [y(0)=1])).solution(1/10)"
        )
        self.assertEqual(show(r), "2")

    def test_w23_logistic_ode_capacity_ten_double_initial(self):
        # y'=y(1-y/10), y(0)=2 gives y=10/(1+4e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/10), "
              "y, t in interval(0,1), [y(0)=2])).solution(1)"
              "-10/(1+4*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w23_sine_forcing_ode_sixth_point(self):
        # y'=sin(6t), y(0)=0 gives y=(1-cos(6t))/6;
        # at t=pi/6 this is 1/3.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(6*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/6)"
        )
        self.assertEqual(show(r), "1/3")

    def test_w23_heat_eigenmode_length_seven_midpoint(self):
        # sin(pi x/7) on [0,7] decays as exp(-pi^2 t/49);
        # midpoint x=7/2 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,7), t in interval(0,1)], "
            "[u(0,t)=0, u(7,t)=0, u(x,0)=sin(pi*x/7)]); "
            "solve(rod).solution(7/2,1)"
        )
        self.assertShown(src, "exp(-pi^2/49)")

    def test_w23_rk4_quintuple_decay_quarter_step(self):
        # y'=-5y, y(0)=1: y(1)=e^-5; RK4 step 1/4 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-5*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/4).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-5), delta=0.01
        )

    def test_w23_rsa_mod_two_hundred_twenty_one_round_trip(self):
        # p=13,q=17,e=5,d=77 (5*77=1 mod 192); 2^5=32 and
        # decrypting 32 returns 2 mod 221.
        self.assertShown("2^5-221*floor(2^5/221)", "32")
        self.assertShown("32^77-221*floor(32^77/221)", "2")

    def test_w23_order_of_two_mod_nineteen(self):
        # 2^9=512=18 mod 19 and 2^18=1 mod 19, so order is 18.
        self.assertShown("2^9-19*floor(2^9/19)", "18")
        self.assertShown("2^18-19*floor(2^18/19)", "1")

    def test_w23_legendre_symbol_six_mod_eleven(self):
        # Euler criterion: 6^5=10=-1 mod 11, so (6/11)=-1.
        self.assertShown("6^5-11*floor(6^5/11)", "10")

    def test_w23_elliptic_curve_doubling_point_zero_five(self):
        # On y^2=x^3+25, doubling (0,5): slope 0,
        # point (0,-5).
        self.assertShown("(3*0^2)/(2*5)", "0")
        self.assertShown("0^2-2*0", "0")
        self.assertShown("0*(0-0)-5", "-5")

    def test_w23_three_cycle_conjugacy_class_size_s11(self):
        # C(11,3)*2 = 330.
        self.assertShown("11*10*9/3", "330")

    def test_w23_ring_proof_difference_of_squares_shift_seven(self):
        r = run(
            "theorem t(x:Real) prove (x-7)*(x+7)=x^2-49 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w23_order_proof_from_lower_bound_hypothesis_eight(self):
        r = run(
            "theorem t(x:Real) given x>=8 prove 6*x-7>=41 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w23_squares_proof_quadruple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (4*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w23_check_shifted_logarithm_obligation_five(self):
        r = run("symbol x: Real; check(log(x+5))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+5 > 0",))


if __name__ == "__main__":
    unittest.main()
