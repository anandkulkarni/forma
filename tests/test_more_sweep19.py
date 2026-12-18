"""Wave-24 Python sweep in college/graduate mathematical contexts.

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


class W24AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w24_arctangent_taylor_seventh_order_limit(self):
        # atan(x) = x - x^3/3 + x^5/5 - x^7/7 + O(x^9).
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5)/x^7, x, 0)",
            "-1/7",
        )

    def test_w24_septuple_rate_exponential_taylor_limit(self):
        # e^(7x) = 1 + 7x + 49x^2/2 + 343x^3/6
        #           + 2401x^4/24 + O(x^5).
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(7*x)-1-7*x-49*x^2/2-343*x^3/6)/x^4, x, 0)",
            "2401/24",
        )

    def test_w24_quintic_exponential_moment_unit_interval(self):
        # int_0^1 x^5 e^-x dx = 120 - 326/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^5*exp(-x), x, 0, 1)-(120-326/e))",
            "0",
        )

    def test_w24_sine_tenth_half_period_integral(self):
        # Mean of sin^10 over [0,pi] is 63/256.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^10, x, 0, pi)-63*pi/256)",
            "0",
        )

    def test_w24_cosine_eighth_quarter_period_integral(self):
        # Mean of cos^8 over [0,pi/2] is 35/128.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^8, x, 0, pi/2)-35*pi/256)",
            "0",
        )

    def test_w24_scaled_arctangent_integral_to_four(self):
        # int_0^4 dx/(16+x^2) = (1/4) atan(1) = pi/16.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(16+x^2), x, 0, 4)-pi/16)",
            "0",
        )

    def test_w24_sextuple_arctangent_derivative_at_sixth(self):
        # d/dx atan(6x) = 6/(1+36x^2), hence 3 at x=1/6.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(6*x), x), x=1/6)",
            "3",
        )

    def test_w24_septuple_angle_sine_second_derivative(self):
        # (sin 7x)'' = -49 sin 7x, which is -49 at x=pi/14.
        self.assertShown(
            "symbol x: Real; subst(diff(sin(7*x), x, 2), x=pi/14)",
            "-49",
        )

    def test_w24_shifted_square_root_difference_quotient_forty_nine(self):
        # Derivative of sqrt(49+x) at 0 is 1/(2 sqrt(49)) = 1/14.
        self.assertShown(
            "symbol x: Real; limit((sqrt(49+x)-7)/x, x, 0)", "1/14"
        )

    def test_w24_gradient_quartic_square_point(self):
        # grad(x^4 y^2) = (4x^3 y^2, 2x^4 y), which is
        # (16,4) at (1,2).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^4*y^2,[x,y])[1], x=1, y=2)",
            "16",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^4*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w24_hessian_square_quartic_plus_quartic(self):
        # Hessian of x^2 y^4 + y^4.
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^2*y^4+y^4,[x,y])",
            "[[2*y^4, 8*y^3*x], [8*y^3*x, 12*x^2*y^2 + 12*y^2]]",
        )

    def test_w24_complex_square_seven_plus_i(self):
        # (7+i)^2 = 49 + 14i + i^2 = 48 + 14i.
        self.assertShown("expand((7+im)^2)", "48 + 14*im")

    def test_w24_exponential_two_pi_over_three_components(self):
        # e^(2i pi/3) = -1/2 + i sqrt(3)/2.
        self.assertShown(
            "simplify(real(exp(2*im*pi/3))+1/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(2*im*pi/3))-sqrt(3)/2)", "0"
        )

    def test_w24_complex_quotient_conjugate_pair_six(self):
        # (6+i)/(6-i) = (35+12i)/37.
        self.assertShown(
            "simplify((6+im)/(6-im)-(35+12*im)/37)", "0"
        )

    def test_w24_sum_of_first_fifteen_cubes(self):
        # (15*16/2)^2 = 120^2 = 14400.
        self.assertShown("sum(i in 1..15, i^3)", "14400")


class W24LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w24_matrix_vector_product_signed_rows_five(self):
        # (14-6, 6+18) = (8,24).
        self.assertShown("[[7,-2],[3,6]]*[2,3]", "[8, 24]")

    def test_w24_transpose_gram_triangular_factor_six(self):
        # For A=[[6,3],[0,5]], A^T A=[[36,18],[18,34]].
        self.assertShown(
            "transpose([[6,3],[0,5]])*[[6,3],[0,5]]",
            "[[36, 18], [18, 34]]",
        )

    def test_w24_dot_product_three_dimensions_mixed_signs(self):
        # 10 - 10 - 7 = -7.
        self.assertShown("dot([5,-2,7],[2,5,-1])", "-7")

    def test_w24_two_by_two_linear_system_solution_eight(self):
        # (2,3): 16+9=25 and 6+15=21.
        self.assertShown(
            "linearSolve([[8,3],[3,5]],[25,21]).solution",
            "[2, 3]",
        )

    def test_w24_unimodular_inverse_product_identity_seven(self):
        # [[7,6],[1,1]]^-1 = [[1,-6],[-1,7]] (determinant 1).
        self.assertShown(
            "[[7,6],[1,1]]*[[1,-6],[-1,7]]", "[[1, 0], [0, 1]]"
        )

    def test_w24_three_by_three_determinant_tridiagonal_six(self):
        # det [[6,1,0],[1,6,1],[0,1,6]]
        # = 6*(6*6-1*1) - 1*(1*6-1*0) = 210 - 6 = 204.
        self.assertShown("6*(6*6-1*1)-1*(1*6-1*0)", "204")

    def test_w24_trace_from_diagonal_entries_fifteen(self):
        # Trace of [[15,2],[3,-5]] is 15 + (-5) = 10.
        self.assertShown(
            "[[15,2],[3,-5]][1,1]+[[15,2],[3,-5]][2,2]", "10"
        )

    def test_w24_projection_onto_four_three_direction(self):
        # Coefficient (7,1).(4,3)/25 = 31/25;
        # projection (124/25,93/25).
        self.assertShown("dot([7,1],[4,3])/dot([4,3],[4,3])", "31/25")
        self.assertShown("(31/25)*4", "124/25")
        self.assertShown("(31/25)*3", "93/25")

    def test_w24_gram_matrix_skewed_columns_five(self):
        # Columns (5,2),(2,4): Gram [[29,18],[18,20]].
        self.assertShown("dot([5,2],[5,2])", "29")
        self.assertShown("dot([5,2],[2,4])", "18")
        self.assertShown("dot([2,4],[2,4])", "20")

    def test_w24_shear_transformation_horizontal_vector_seven(self):
        self.assertShown("[[1,7],[0,1]]*[3,2]", "[17, 2]")

    def test_w24_rotation_sixty_degrees_of_quadruple_unit(self):
        # R(pi/3)(4,0) = (2,2 sqrt(3)).
        self.assertShown("simplify(4*cos(pi/3)-2)", "0")
        self.assertShown("simplify(4*sin(pi/3)-2*sqrt(3))", "0")

    def test_w24_eigenvector_antisymmetric_mode_nine(self):
        # [[9,2],[2,9]](1,-1) = (7,-7), eigenvalue 7.
        self.assertShown("[[9,2],[2,9]]*[1,-1]", "[7, -7]")

    def test_w24_quadratic_form_weighted_diagonal_seven_four(self):
        # 7*2^2 + 4*1^2 = 32.
        self.assertShown("dot([2,1],[[7,0],[0,4]]*[2,1])", "32")

    def test_w24_normal_equations_gram_system_fifteen(self):
        # Gram [[15,7],[7,12]] times (2,1) is (37,26).
        self.assertShown(
            "linearSolve([[15,7],[7,12]],[37,26]).solution",
            "[2, 1]",
        )

    def test_w24_adjoint_complex_matrix_mixed_entries_five(self):
        # Conjugate transpose of [[5+i,6],[5i,4-i]].
        self.assertShown(
            "adjoint([[5+im,6],[5*im,4-im]])",
            "[[5 - im, -5*im], [6, 4 + im]]",
        )


class W24ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w24_binomial_seven_successes_sixteen_fair_trials(self):
        # C(16,7)/2^16 = 11440/65536 = 715/4096.
        self.assertShown("11440*(1/2)^16", "715/4096")

    def test_w24_poisson_six_events_rate_six(self):
        # P(X=6) = e^-6 6^6/6! = (324/5)e^-6.
        value = run("numeric((324/5)*exp(-6), digits:16)")
        self.assertAlmostEqual(
            float(value.term), (324 / 5) * math.exp(-6), places=14
        )

    def test_w24_geometric_eighth_mean_and_variance(self):
        # Mean 1/p = 8; variance (1-p)/p^2 = 56 for p=1/8.
        self.assertShown("1/(1/8)", "8")
        self.assertShown("(1-1/8)/(1/8)^2", "56")

    def test_w24_exponential_rate_six_variance_median(self):
        # Variance 1/36; median log(2)/6.
        self.assertShown("1/6^2", "1/36")
        value = run("numeric(log(2)/6, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 6, places=14
        )

    def test_w24_normal_posterior_precision_thirty_six_observations(self):
        # Prior precision 1/36 plus 36/6 = 6 gives 217/36.
        self.assertShown("1/36+36/6", "217/36")

    def test_w24_beta_posterior_mean_eight_successes(self):
        # Beta(6,7) with 8 successes, 6 failures -> Beta(14,13),
        # mean 14/27.
        self.assertShown("(6+8)/(6+7+8+6)", "14/27")

    def test_w24_entropy_uniform_sixty_four_outcomes(self):
        # H = -64*(1/64)log2(1/64) = 6 bits.
        self.assertShown(
            "simplify(-64*(1/64)*log(1/64)/log(2))", "6"
        )

    def test_w24_binary_entropy_one_sixty_fourth(self):
        value = run(
            "numeric(-((1/64)*log(1/64)+(63/64)*log(63/64))/log(2), "
            "digits:16)"
        )
        expected = -(
            (1 / 64) * math.log2(1 / 64)
            + (63 / 64) * math.log2(63 / 64)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w24_kl_bernoulli_sixty_fourth_against_half(self):
        # (1/64)ln(1/32) + (63/64)ln(63/32) nats.
        value = run(
            "numeric((1/64)*log(1/32)+(63/64)*log(63/32), digits:16)"
        )
        expected = (1 / 64) * math.log(1 / 32) + (63 / 64) * math.log(
            63 / 32
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w24_fisher_information_bernoulli_eighth(self):
        # I(p) = 1/(p(1-p)) = 64/7 at p=1/8.
        self.assertShown("1/((1/8)*(7/8))", "64/7")

    def test_w24_normal_mean_mle_four_observations_seven(self):
        # Sample mean (7+14+21+34)/4 = 19.
        self.assertShown("(7+14+21+34)/4", "19")

    def test_w24_hoeffding_bound_five_hundred_samples_tenth(self):
        # 2 exp(-2*500*(1/10)^2) = 2e^-10.
        value = run("numeric(2*exp(-10), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-10), places=14
        )

    def test_w24_chebyshev_bound_variance_forty_ten(self):
        # P(|X-mu|>=10) <= 40/100 = 2/5.
        self.assertShown("40/10^2", "2/5")

    def test_w24_markov_stationary_distribution_fifths(self):
        # (4/5,1/5) is stationary for
        # P=[[15/16,1/16],[1/4,3/4]].
        self.assertShown("(4/5)*(15/16)+(1/5)*(1/4)", "4/5")
        self.assertShown("(4/5)*(1/16)+(1/5)*(3/4)", "1/5")

    def test_w24_covariance_and_sum_variance_five(self):
        # sd 5 and 7 with correlation 1/5: cov = 7, and
        # Var(X+Y) = 25 + 49 + 2*7 = 88.
        self.assertShown("(1/5)*5*7", "7")
        self.assertShown("25+49+2*7", "88")


class W24NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w24_newton_step_for_sqrt_thirty_one(self):
        # From 6: 6-(36-31)/12 = 67/12.
        self.assertShown("6-(6^2-31)/(2*6)", "67/12")

    def test_w24_secant_step_for_sqrt_thirty_one(self):
        # Secant through (5,-6),(6,5): 6-5/11 = 61/11.
        self.assertShown(
            "6-(6^2-31)*(6-5)/((6^2-31)-(5^2-31))", "61/11"
        )

    def test_w24_bisection_midpoint_sqrt_thirty_one_bracket(self):
        # Midpoint of [5,6] is 11/2, with f=121/4-31=-3/4<0.
        self.assertShown("(5+6)/2", "11/2")
        self.assertShown("(11/2)^2-31", "-3/4")

    def test_w24_simpson_rule_quartic_quadruple_interval(self):
        # Simpson on [0,4], h=2: (2/3)(0+4*2^4+4^4) = 640/3.
        self.assertShown("(2/3)*(0+4*2^4+4^4)", "640/3")

    def test_w24_composite_trapezoid_exponential_quadruple_interval(self):
        # Four unit panels:
        # (e^0 + 2e^1 + 2e^2 + 2e^3 + e^4)/2.
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+exp(4))/2, "
            "digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * math.e + 2 * math.e**2 + 2 * math.e**3
             + math.e**4) / 2,
            places=13,
        )

    def test_w24_conjugate_gradient_step_diagonal_nine_six(self):
        # A=diag(9,6), b=(18,18): alpha=648/4860=2/15.
        self.assertShown(
            "dot([18,18],[18,18])/dot([18,18],[[9,0],[0,6]]*[18,18])",
            "2/15",
        )

    def test_w24_jacobi_first_sweep_ten_seven_system(self):
        # 10x+y=23, x+7y=22 from zero: (23/10,22/7).
        self.assertShown("23/10", "23/10")
        self.assertShown("22/7", "22/7")

    def test_w24_gauss_seidel_first_sweep_ten_seven_system(self):
        # x=23/10, then y=(22-23/10)/7 = 197/70.
        self.assertShown("(22-23/10)/7", "197/70")

    def test_w24_contraction_seventh_after_six_iterations(self):
        # 117649*(1/7)^6 = 1.
        self.assertShown("117649*(1/7)^6", "1")

    def test_w24_gradient_descent_step_shifted_quadratic_eight(self):
        # f=(x-8)^2, x0=4, step 1/8: 4-(1/8)*2*(-4) = 5.
        self.assertShown("4-(1/8)*2*(4-8)", "5")

    def test_w24_lp_capacity_vertex_weighted_values_eight(self):
        # Maximize 8x+7y, x+y<=16, x<=10, y<=11:
        # vertex (10,6), value 122.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=16 and x<=10 "
            "and y<=11; maximize f:8*x+7*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 122)
        self.assertEqual(r["point"]["x"].term, 10)
        self.assertEqual(r["point"]["y"].term, 6)

    def test_w24_binary_knapsack_capacity_sixteen(self):
        # Weights 6,7,10; values 7,9,17; capacity 16: items
        # one and three give 24.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:6*x+7*y+10*z<=16; "
            "maximize f:7*x+9*y+17*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 24)

    def test_w24_integer_minimum_nine_times_bound(self):
        # 9x>=80 forces integer x>=9.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:9*x>=80 and x<=20; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 9)

    def test_w24_quadratic_projection_onto_upper_interval_nine(self):
        # Minimizer of (x-9)^2 on [4,7] is x=7, value 4.
        r = run(
            "model M(){decision x; constraint c:x>=4 and x<=7; "
            "minimize f:(x-9)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 7)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w24_weighted_policy_favors_second_objective_fivefold(self):
        # Minimize a+5b = x+5(16-x) = 80-4x on [0,16]: x=16.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=16; "
            "minimize a:x; minimize b:16-x}; "
            "solve(M(), policy:weighted(a:1,b:5))"
        )
        self.assertEqual(r["point"]["x"].term, 16)


class W24DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w24_affine_ode_septuple_rate_endpoint(self):
        # y'=7y-14, y(0)=3 gives y=2+e^(7t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=7*y(t)-14, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(7)))"
        )
        self.assertEqual(show(r), "0")

    def test_w24_separable_sextuple_quadratic_ode(self):
        # y'=6y^2, y(0)=1 gives y=1/(1-6t), so y(1/12)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=6*y(t)^2, y, "
              "t in interval(0,1/12), [y(0)=1])).solution(1/12)"
        )
        self.assertEqual(show(r), "2")

    def test_w24_logistic_ode_capacity_twelve_triple_initial(self):
        # y'=y(1-y/12), y(0)=3 gives y=12/(1+3e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/12), "
              "y, t in interval(0,1), [y(0)=3])).solution(1)"
              "-12/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w24_sine_forcing_ode_seventh_point(self):
        # y'=sin(7t), y(0)=0 gives y=(1-cos(7t))/7;
        # at t=pi/7 this is 2/7.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(7*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/7)"
        )
        self.assertEqual(show(r), "2/7")

    def test_w24_heat_eigenmode_length_eight_midpoint(self):
        # sin(pi x/8) on [0,8] decays as exp(-pi^2 t/64);
        # midpoint x=4 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,8), t in interval(0,1)], "
            "[u(0,t)=0, u(8,t)=0, u(x,0)=sin(pi*x/8)]); "
            "solve(rod).solution(4,1)"
        )
        self.assertShown(src, "exp(-pi^2/64)")

    def test_w24_rk4_sextuple_decay_quarter_step(self):
        # y'=-6y, y(0)=1: y(1)=e^-6; RK4 step 1/4 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-6*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/4).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-6), delta=0.01
        )

    def test_w24_rsa_mod_three_hundred_twenty_three_round_trip(self):
        # p=17,q=19,e=5,d=173 (5*173=1 mod 288); 2^5=32 and
        # decrypting 32 returns 2 mod 323.
        self.assertShown("2^5-323*floor(2^5/323)", "32")
        self.assertShown("32^173-323*floor(32^173/323)", "2")

    def test_w24_order_of_two_mod_twenty_three(self):
        # 2^11=2048=1 mod 23 and 11 is prime, so order is 11.
        self.assertShown("2^11-23*floor(2^11/23)", "1")
        self.assertShown("2^1-23*floor(2^1/23)", "2")

    def test_w24_legendre_symbol_seven_mod_eleven(self):
        # Euler criterion: 7^5=10=-1 mod 11, so (7/11)=-1.
        self.assertShown("7^5-11*floor(7^5/11)", "10")

    def test_w24_elliptic_curve_doubling_point_zero_six(self):
        # On y^2=x^3+36, doubling (0,6): slope 0,
        # point (0,-6).
        self.assertShown("(3*0^2)/(2*6)", "0")
        self.assertShown("0^2-2*0", "0")
        self.assertShown("0*(0-0)-6", "-6")

    def test_w24_three_cycle_conjugacy_class_size_s12(self):
        # C(12,3)*2 = 440.
        self.assertShown("12*11*10/3", "440")

    def test_w24_ring_proof_difference_of_squares_shift_eight(self):
        r = run(
            "theorem t(x:Real) prove (x-8)*(x+8)=x^2-64 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w24_order_proof_from_lower_bound_hypothesis_nine(self):
        r = run(
            "theorem t(x:Real) given x>=9 prove 7*x-8>=55 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w24_squares_proof_quintuple_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (5*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w24_check_shifted_logarithm_obligation_six(self):
        r = run("symbol x: Real; check(log(x+6))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+6 > 0",))


if __name__ == "__main__":
    unittest.main()
