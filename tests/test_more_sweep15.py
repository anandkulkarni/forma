"""Wave-20 Python sweep in college/graduate mathematical contexts.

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


class W20AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w20_sine_taylor_fifth_order_limit(self):
        # sin x = x - x^3/6 + x^5/120 + O(x^7).
        self.assertShown(
            "symbol x: Real; "
            "limit((sin(x)-x+x^3/6)/x^5, x, 0)",
            "1/120",
        )

    def test_w20_triple_rate_exponential_taylor_limit(self):
        # e^(3x) = 1 + 3x + 9x^2/2 + O(x^3).
        self.assertShown(
            "symbol x: Real; limit((exp(3*x)-1-3*x)/x^2, x, 0)",
            "9/2",
        )

    def test_w20_linear_exponential_moment_unit_interval(self):
        # int_0^1 x e^-x dx = 1 - 2/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x*exp(-x), x, 0, 1)-(1-2/e))",
            "0",
        )

    def test_w20_sine_squared_half_period_integral(self):
        # Mean of sin^2 over [0,pi] is 1/2.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^2, x, 0, pi)-pi/2)",
            "0",
        )

    def test_w20_cosine_fourth_quarter_period_integral(self):
        # Mean of cos^4 over a quarter period is 3/8.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^4, x, 0, pi/2)-3*pi/16)",
            "0",
        )

    def test_w20_arctangent_integral_unit_interval(self):
        # int_0^1 dx/(1+x^2) = atan(1) = pi/4.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(1+x^2), x, 0, 1)-pi/4)",
            "0",
        )

    def test_w20_double_arctangent_derivative_at_half(self):
        # d/dx atan(2x) = 2/(1+4x^2), hence 1 at x=1/2.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(2*x), x), x=1/2)",
            "1",
        )

    def test_w20_triple_angle_sine_second_derivative(self):
        # (sin 3x)'' = -9 sin 3x, which is -9 at x=pi/6.
        self.assertShown(
            "symbol x: Real; subst(diff(sin(3*x), x, 2), x=pi/6)",
            "-9",
        )

    def test_w20_shifted_square_root_difference_quotient_nine(self):
        # Derivative of sqrt(9+x) at 0 is 1/(2 sqrt(9)) = 1/6.
        self.assertShown(
            "symbol x: Real; limit((sqrt(9+x)-3)/x, x, 0)", "1/6"
        )

    def test_w20_gradient_quartic_mixed_point(self):
        # grad(x^4 y - x y^2) = (4x^3 y - y^2, x^4 - 2xy),
        # which is (4,-3) at (1,2).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^4*y-x*y^2,[x,y])[1], x=1, y=2)",
            "4",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^4*y-x*y^2,[x,y])[2], x=1, y=2)",
            "-3",
        )

    def test_w20_hessian_cubic_mixed_quadratic(self):
        # Hessian of x^3 y + y^2.
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^3*y+y^2,[x,y])",
            "[[6*x*y, 3*x^2], [3*x^2, 2]]",
        )

    def test_w20_complex_square_three_plus_i(self):
        # (3+i)^2 = 9 + 6i + i^2 = 8 + 6i.
        self.assertShown("expand((3+im)^2)", "8 + 6*im")

    def test_w20_exponential_pi_over_three_components(self):
        # e^(i pi/3) = 1/2 + i sqrt(3)/2.
        self.assertShown(
            "simplify(real(exp(im*pi/3))-1/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(im*pi/3))-sqrt(3)/2)", "0"
        )

    def test_w20_complex_quotient_conjugate_pair_two(self):
        # (2+i)/(2-i) = (3+4i)/5.
        self.assertShown(
            "simplify((2+im)/(2-im)-(3+4*im)/5)", "0"
        )

    def test_w20_sum_of_first_twelve_squares(self):
        # 12*13*25/6 = 650.
        self.assertShown("sum(i in 1..12, i^2)", "650")


class W20LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w20_matrix_vector_product_signed_rows(self):
        # (15+8, 5-4) = (23,1).
        self.assertShown("[[3,2],[1,-1]]*[5,4]", "[23, 1]")

    def test_w20_transpose_gram_triangular_factor_two(self):
        # For A=[[2,1],[0,3]], A^T A=[[4,2],[2,10]].
        self.assertShown(
            "transpose([[2,1],[0,3]])*[[2,1],[0,3]]",
            "[[4, 2], [2, 10]]",
        )

    def test_w20_dot_product_three_dimensions_mixed_signs(self):
        # 4 - 10 - 6 = -12.
        self.assertShown("dot([4,-2,3],[1,5,-2])", "-12")

    def test_w20_two_by_two_linear_system_solution_four(self):
        # (2,3): 8+3=11 and 4+9=13.
        self.assertShown(
            "linearSolve([[4,1],[2,3]],[11,13]).solution",
            "[2, 3]",
        )

    def test_w20_unimodular_inverse_product_identity_three(self):
        # [[3,1],[2,1]]^-1 = [[1,-1],[-2,3]] (determinant 1).
        self.assertShown(
            "[[3,1],[2,1]]*[[1,-1],[-2,3]]", "[[1, 0], [0, 1]]"
        )

    def test_w20_three_by_three_determinant_tridiagonal(self):
        # det [[2,1,0],[1,3,1],[0,1,2]]
        # = 2*(3*2-1*1) - 1*(1*2-1*0) = 10 - 2 = 8.
        self.assertShown("2*(3*2-1*1)-1*(1*2-1*0)", "8")

    def test_w20_trace_from_diagonal_entries_seven(self):
        # Trace of [[7,2],[5,-3]] is 7 + (-3) = 4.
        self.assertShown(
            "[[7,2],[5,-3]][1,1]+[[7,2],[5,-3]][2,2]", "4"
        )

    def test_w20_projection_onto_one_two_direction_three(self):
        # Coefficient (5,5).(1,2)/5 = 3; projection (3,6).
        self.assertShown("dot([5,5],[1,2])/dot([1,2],[1,2])", "3")
        self.assertShown("3*1", "3")
        self.assertShown("3*2", "6")

    def test_w20_gram_matrix_skewed_columns_three(self):
        # Columns (3,1),(1,2): Gram [[10,5],[5,5]].
        self.assertShown("dot([3,1],[3,1])", "10")
        self.assertShown("dot([3,1],[1,2])", "5")
        self.assertShown("dot([1,2],[1,2])", "5")

    def test_w20_shear_transformation_vertical_vector(self):
        self.assertShown("[[1,0],[3,1]]*[4,2]", "[4, 14]")

    def test_w20_rotation_sixty_degrees_of_double_unit(self):
        # R(pi/3)(2,0) = (1,sqrt(3)).
        self.assertShown("simplify(2*cos(pi/3))", "1")
        self.assertShown("simplify(2*sin(pi/3)-sqrt(3))", "0")

    def test_w20_eigenvector_antisymmetric_mode(self):
        # [[5,2],[2,5]](1,-1) = (3,-3), eigenvalue 3.
        self.assertShown("[[5,2],[2,5]]*[1,-1]", "[3, -3]")

    def test_w20_quadratic_form_weighted_diagonal_three_five(self):
        # 3*2^2 + 5*1^2 = 17.
        self.assertShown("dot([2,1],[[3,0],[0,5]]*[2,1])", "17")

    def test_w20_normal_equations_gram_system_one_two(self):
        # Gram [[13,5],[5,10]] times (1,2) is (23,25).
        self.assertShown(
            "linearSolve([[13,5],[5,10]],[23,25]).solution",
            "[1, 2]",
        )

    def test_w20_adjoint_complex_matrix_mixed_entries(self):
        # Conjugate transpose of [[1+2i,3],[i,4-i]].
        self.assertShown(
            "adjoint([[1+2*im,3],[im,4-im]])",
            "[[1 - 2*im, -im], [3, 4 + im]]",
        )


class W20ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w20_binomial_three_successes_ten_fair_trials(self):
        # C(10,3)/2^10 = 120/1024 = 15/128.
        self.assertShown("120*(1/2)^10", "15/128")

    def test_w20_poisson_two_events_rate_two(self):
        # P(X=2) = e^-2 2^2/2! = 2e^-2.
        value = run("numeric(2*exp(-2), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-2), places=14
        )

    def test_w20_geometric_quarter_mean_and_variance(self):
        # Mean 1/p = 4; variance (1-p)/p^2 = 12 for p=1/4.
        self.assertShown("1/(1/4)", "4")
        self.assertShown("(1-1/4)/(1/4)^2", "12")

    def test_w20_exponential_rate_two_variance_median(self):
        # Variance 1/4; median log(2)/2.
        self.assertShown("1/2^2", "1/4")
        value = run("numeric(log(2)/2, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 2, places=14
        )

    def test_w20_normal_posterior_precision_ten_observations(self):
        # Prior precision 1/16 plus 10/5 = 2 gives 33/16.
        self.assertShown("1/16+10/5", "33/16")

    def test_w20_beta_posterior_mean_six_successes(self):
        # Beta(2,5) with 6 successes, 2 failures -> Beta(8,7),
        # mean 8/15.
        self.assertShown("(2+6)/(2+5+6+2)", "8/15")

    def test_w20_entropy_uniform_four_outcomes(self):
        # H = -4*(1/4)log2(1/4) = 2 bits.
        self.assertShown(
            "simplify(-4*(1/4)*log(1/4)/log(2))", "2"
        )

    def test_w20_binary_entropy_one_quarter(self):
        value = run(
            "numeric(-((1/4)*log(1/4)+(3/4)*log(3/4))/log(2), "
            "digits:16)"
        )
        expected = -(
            (1 / 4) * math.log2(1 / 4)
            + (3 / 4) * math.log2(3 / 4)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w20_kl_bernoulli_quarter_against_half(self):
        # (1/4)ln(1/2) + (3/4)ln(3/2) nats.
        value = run(
            "numeric((1/4)*log(1/2)+(3/4)*log(3/2), digits:16)"
        )
        expected = (1 / 4) * math.log(1 / 2) + (3 / 4) * math.log(
            3 / 2
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w20_fisher_information_bernoulli_quarter(self):
        # I(p) = 1/(p(1-p)) = 16/3 at p=1/4.
        self.assertShown("1/((1/4)*(3/4))", "16/3")

    def test_w20_normal_mean_mle_four_observations(self):
        # Sample mean (3+7+8+10)/4 = 7.
        self.assertShown("(3+7+8+10)/4", "7")

    def test_w20_hoeffding_bound_hundred_samples_tenth(self):
        # 2 exp(-2*100*(1/10)^2) = 2e^-2.
        value = run("numeric(2*exp(-2), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-2), places=14
        )

    def test_w20_chebyshev_bound_variance_nine_six(self):
        # P(|X-mu|>=6) <= 9/36 = 1/4.
        self.assertShown("9/6^2", "1/4")

    def test_w20_markov_stationary_distribution_fifths(self):
        # (3/5,2/5) is stationary for P=[[.8,.2],[.3,.7]].
        self.assertShown("(3/5)*(8/10)+(2/5)*(3/10)", "3/5")
        self.assertShown("(3/5)*(2/10)+(2/5)*(7/10)", "2/5")

    def test_w20_covariance_and_sum_variance(self):
        # sd 3 and 4 with correlation 1/3: cov = 4, and
        # Var(X+Y) = 9 + 16 + 2*4 = 33.
        self.assertShown("(1/3)*3*4", "4")
        self.assertShown("9+16+2*4", "33")


class W20NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w20_newton_step_for_sqrt_seventeen(self):
        # From 4: 4-(16-17)/8 = 33/8.
        self.assertShown("4-(4^2-17)/(2*4)", "33/8")

    def test_w20_secant_step_for_sqrt_seventeen(self):
        # Secant through (4,-1),(5,8): 5-8/9 = 37/9.
        self.assertShown(
            "5-(5^2-17)*(5-4)/((5^2-17)-(4^2-17))", "37/9"
        )

    def test_w20_bisection_midpoint_sqrt_seventeen_bracket(self):
        # Midpoint of [4,5] is 9/2, with f=81/4-17=13/4>0.
        self.assertShown("(4+5)/2", "9/2")
        self.assertShown("(9/2)^2-17", "13/4")

    def test_w20_simpson_rule_quartic_double_interval(self):
        # Simpson h=1 on [0,2]: (0+4*1+16)/3 = 20/3.
        self.assertShown("(0+4*1^4+2^4)/3", "20/3")

    def test_w20_trapezoid_rule_exponential_unit_interval(self):
        # (e^0 + e^1)/2 on [0,1].
        value = run("numeric((1+exp(1))/2, digits:16)")
        self.assertAlmostEqual(
            float(value.term), (1 + math.e) / 2, places=14
        )

    def test_w20_conjugate_gradient_step_diagonal_five_two(self):
        # A=diag(5,2), b=(10,6): alpha=136/572=34/143.
        self.assertShown(
            "dot([10,6],[10,6])/dot([10,6],[[5,0],[0,2]]*[10,6])",
            "34/143",
        )

    def test_w20_jacobi_first_sweep_six_five_system(self):
        # 6x+y=13, x+5y=12 from zero: (13/6,12/5).
        self.assertShown("13/6", "13/6")
        self.assertShown("12/5", "12/5")

    def test_w20_gauss_seidel_first_sweep_six_five_system(self):
        # x=13/6, then y=(12-13/6)/5 = 59/30.
        self.assertShown("(12-13/6)/5", "59/30")

    def test_w20_contraction_third_after_five_iterations(self):
        # 243*(1/3)^5 = 1.
        self.assertShown("243*(1/3)^5", "1")

    def test_w20_gradient_descent_step_shifted_quadratic_four(self):
        # f=(x-4)^2, x0=0, step 1/8: 0-(1/8)*2*(-4) = 1.
        self.assertShown("0-(1/8)*2*(0-4)", "1")

    def test_w20_lp_capacity_vertex_weighted_values_four(self):
        # Maximize 4x+3y, x+y<=10, x<=6, y<=7: vertex (6,4), 36.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=10 and x<=6 "
            "and y<=7; maximize f:4*x+3*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 36)
        self.assertEqual(r["point"]["x"].term, 6)
        self.assertEqual(r["point"]["y"].term, 4)

    def test_w20_binary_knapsack_capacity_eight(self):
        # Weights 2,3,6; values 3,4,9; capacity 8: items
        # one and three give 12.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:2*x+3*y+6*z<=8; "
            "maximize f:3*x+4*y+9*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 12)

    def test_w20_integer_minimum_five_times_bound(self):
        # 5x>=42 forces integer x>=9.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:5*x>=42 and x<=15; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 9)

    def test_w20_quadratic_projection_onto_upper_interval(self):
        # Minimizer of (x+2)^2 on [1,4] is x=1, value 9.
        r = run(
            "model M(){decision x; constraint c:x>=1 and x<=4; "
            "minimize f:(x+2)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 1)
        self.assertEqual(r["objectives"]["f"].term, 9)

    def test_w20_weighted_policy_favors_second_objective(self):
        # Minimize a+3b = x+3(10-x) = 30-2x on [0,10]: x=10.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=10; "
            "minimize a:x; minimize b:10-x}; "
            "solve(M(), policy:weighted(a:1,b:3))"
        )
        self.assertEqual(r["point"]["x"].term, 10)


class W20DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w20_affine_ode_triple_rate_endpoint(self):
        # y'=3y-6, y(0)=4 gives y=2+2e^(3t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=3*y(t)-6, y, "
              "t in interval(0,1), [y(0)=4])).solution(1)"
              "-(2+2*exp(3)))"
        )
        self.assertEqual(show(r), "0")

    def test_w20_separable_double_quadratic_ode(self):
        # y'=2y^2, y(0)=1 gives y=1/(1-2t), so y(1/4)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*y(t)^2, y, "
              "t in interval(0,1/4), [y(0)=1])).solution(1/4)"
        )
        self.assertEqual(show(r), "2")

    def test_w20_logistic_ode_capacity_four_unit_initial(self):
        # y'=y(1-y/4), y(0)=1 gives y=4/(1+3e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/4), "
              "y, t in interval(0,1), [y(0)=1])).solution(1)"
              "-4/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w20_sine_forcing_ode_third_point(self):
        # y'=sin(3t), y(0)=0 gives y=(1-cos(3t))/3;
        # at t=pi/3 this is 2/3.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(3*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/3)"
        )
        self.assertEqual(show(r), "2/3")

    def test_w20_heat_eigenmode_length_four_midpoint(self):
        # sin(pi x/4) on [0,4] decays as exp(-pi^2 t/16);
        # midpoint x=2 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,4), t in interval(0,1)], "
            "[u(0,t)=0, u(4,t)=0, u(x,0)=sin(pi*x/4)]); "
            "solve(rod).solution(2,1)"
        )
        self.assertShown(src, "exp(-pi^2/16)")

    def test_w20_rk4_double_decay_half_step(self):
        # y'=-2y, y(0)=1: y(1)=e^-2; RK4 step 1/2 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-2*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/2).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-2), delta=0.01
        )

    def test_w20_rsa_mod_ninety_one_round_trip(self):
        # p=7,q=13,e=5,d=29 (5*29=1 mod 72); 2^5=32 and
        # decrypting 32 returns 2 mod 91.
        self.assertShown("2^5-91*floor(2^5/91)", "32")
        self.assertShown("32^29-91*floor(32^29/91)", "2")

    def test_w20_order_of_three_mod_ten(self):
        # 3^2=9, 3^4=81=1 mod 10, and no smaller exponent
        # works, so the order is 4.
        self.assertShown("3^2-10*floor(3^2/10)", "9")
        self.assertShown("3^4-10*floor(3^4/10)", "1")

    def test_w20_legendre_symbol_two_mod_seventeen(self):
        # Euler criterion: 2^8=256=1 mod 17, so (2/17)=1.
        self.assertShown("2^8-17*floor(2^8/17)", "1")

    def test_w20_elliptic_curve_doubling_point_two_three(self):
        # On y^2=x^3+1, doubling (2,3): slope 2,
        # point (0,1).
        self.assertShown("(3*2^2)/(2*3)", "2")
        self.assertShown("2^2-2*2", "0")
        self.assertShown("2*(2-0)-3", "1")

    def test_w20_transposition_conjugacy_class_size_s8(self):
        # Choose the 2 moved points: C(8,2) = 28.
        self.assertShown("8*7/(2*1)", "28")

    def test_w20_ring_proof_difference_of_squares_shift_four(self):
        r = run(
            "theorem t(x:Real) prove (x-4)*(x+4)=x^2-16 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w20_order_proof_from_lower_bound_hypothesis_five(self):
        r = run(
            "theorem t(x:Real) given x>=5 prove 3*x-4>=11 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w20_squares_proof_scaled_difference_nonnegative_two(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (x-2*y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w20_check_shifted_logarithm_obligation_two(self):
        r = run("symbol x: Real; check(log(x+2))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+2 > 0",))


if __name__ == "__main__":
    unittest.main()
