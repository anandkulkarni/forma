"""Wave-19 Python sweep in college/graduate mathematical contexts.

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


class W19AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w19_tangent_taylor_third_order_limit(self):
        # tan x = x + x^3/3 + O(x^5).
        self.assertShown(
            "symbol x: Real; limit((tan(x)-x)/x^3, x, 0)", "1/3"
        )

    def test_w19_double_rate_exponential_taylor_limit(self):
        # e^(2x) = 1 + 2x + 2x^2 + O(x^3).
        self.assertShown(
            "symbol x: Real; limit((exp(2*x)-1-2*x)/x^2, x, 0)",
            "2",
        )

    def test_w19_quadratic_exponential_moment_unit_interval(self):
        # int_0^1 x^2 e^-x dx = 2 - 5/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^2*exp(-x), x, 0, 1)-(2-5/e))",
            "0",
        )

    def test_w19_cosine_squared_full_half_period_integral(self):
        # Mean of cos^2 over [0,pi] is 1/2.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^2, x, 0, pi)-pi/2)",
            "0",
        )

    def test_w19_sine_fourth_quarter_period_integral(self):
        # Mean of sin^4 over a quarter period is 3/8.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^4, x, 0, pi/2)-3*pi/16)",
            "0",
        )

    def test_w19_rational_logarithmic_integral_unit(self):
        # int_0^1 x/(1+x^2) dx = (1/2) log 2.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x/(1+x^2), x, 0, 1)-log(2)/2)",
            "0",
        )

    def test_w19_arctangent_square_derivative_at_one(self):
        # d/dx atan(x^2) = 2x/(1+x^4), hence 1 at x=1.
        self.assertShown(
            "symbol x: Real; subst(diff(atan(x^2), x), x=1)", "1"
        )

    def test_w19_double_angle_cosine_second_derivative(self):
        # (cos 2x)'' = -4 cos 2x, which vanishes at x=pi/4.
        self.assertShown(
            "symbol x: Real; subst(diff(cos(2*x), x, 2), x=pi/4)",
            "0",
        )

    def test_w19_shifted_square_root_difference_quotient(self):
        # Derivative of sqrt(4+x) at 0 is 1/(2 sqrt(4)) = 1/4.
        self.assertShown(
            "symbol x: Real; limit((sqrt(4+x)-2)/x, x, 0)", "1/4"
        )

    def test_w19_gradient_mixed_cubic_quadratic_point(self):
        # grad(x^3 y - y^2) = (3x^2 y, x^3 - 2y) = (12,6)
        # at (2,1).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^3*y-y^2,[x,y])[1], x=2, y=1)",
            "12",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^3*y-y^2,[x,y])[2], x=2, y=1)",
            "6",
        )

    def test_w19_hessian_mixed_quadratic_cubic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^2*y+y^3,[x,y])",
            "[[2*y, 2*x], [2*x, 6*y]]",
        )

    def test_w19_complex_square_two_plus_i(self):
        # (2+i)^2 = 4 + 4i + i^2 = 3 + 4i.
        self.assertShown("expand((2+im)^2)", "3 + 4*im")

    def test_w19_exponential_pi_over_six_components(self):
        # e^(i pi/6) = sqrt(3)/2 + i/2.
        self.assertShown(
            "simplify(real(exp(im*pi/6))-sqrt(3)/2)", "0"
        )
        self.assertShown("simplify(imag(exp(im*pi/6))-1/2)", "0")

    def test_w19_complex_quotient_conjugate_pair(self):
        # (1+i)/(1-i) = i.
        self.assertShown("simplify((1+im)/(1-im)-im)", "0")

    def test_w19_sum_of_first_ten_squares(self):
        # 10*11*21/6 = 385.
        self.assertShown("sum(i in 1..10, i^2)", "385")


class W19LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w19_matrix_vector_product_signed_entries(self):
        self.assertShown("[[2,-1],[1,3]]*[4,2]", "[6, 10]")

    def test_w19_transpose_gram_upper_triangular_factor(self):
        # For A=[[1,3],[0,2]], A^T A=[[1,3],[3,13]].
        self.assertShown(
            "transpose([[1,3],[0,2]])*[[1,3],[0,2]]",
            "[[1, 3], [3, 13]]",
        )

    def test_w19_dot_product_three_dimensions_mixed_signs(self):
        # 6 - 4 - 10 = -8.
        self.assertShown("dot([3,1,-2],[2,-4,5])", "-8")

    def test_w19_two_by_two_linear_system_solution(self):
        # (2,3): 6+3=9 and 2+6=8.
        self.assertShown(
            "linearSolve([[3,1],[1,2]],[9,8]).solution", "[2, 3]"
        )

    def test_w19_unimodular_inverse_product_identity(self):
        # [[2,1],[1,1]]^-1 = [[1,-1],[-1,2]] (determinant 1).
        self.assertShown(
            "[[2,1],[1,1]]*[[1,-1],[-1,2]]", "[[1, 0], [0, 1]]"
        )

    def test_w19_three_by_three_determinant_cofactor_expansion(self):
        # det [[1,2,0],[0,3,1],[2,0,1]]
        # = 1*(3*1-1*0) - 2*(0*1-1*2) = 3 + 4 = 7.
        self.assertShown("1*(3*1-1*0)-2*(0*1-1*2)", "7")

    def test_w19_trace_from_diagonal_entries(self):
        # Trace of [[4,9],[2,-1]] is 4 + (-1) = 3.
        self.assertShown(
            "[[4,9],[2,-1]][1,1]+[[4,9],[2,-1]][2,2]", "3"
        )

    def test_w19_projection_onto_one_two_direction(self):
        # Coefficient (6,2).(1,2)/5 = 2; projection (2,4).
        self.assertShown("dot([6,2],[1,2])/dot([1,2],[1,2])", "2")
        self.assertShown("2*1", "2")
        self.assertShown("2*2", "4")

    def test_w19_gram_matrix_skewed_columns(self):
        # Columns (2,1),(1,3): Gram [[5,5],[5,10]].
        self.assertShown("dot([2,1],[2,1])", "5")
        self.assertShown("dot([2,1],[1,3])", "5")
        self.assertShown("dot([1,3],[1,3])", "10")

    def test_w19_shear_transformation_of_vector(self):
        self.assertShown("[[1,2],[0,1]]*[3,4]", "[11, 4]")

    def test_w19_rotation_thirty_degrees_of_double_unit(self):
        # R(pi/6)(2,0) = (sqrt(3),1).
        self.assertShown("simplify(2*cos(pi/6)-sqrt(3))", "0")
        self.assertShown("simplify(2*sin(pi/6))", "1")

    def test_w19_eigenvector_symmetric_mode(self):
        # [[3,1],[1,3]](1,1) = (4,4), eigenvalue 4.
        self.assertShown("[[3,1],[1,3]]*[1,1]", "[4, 4]")

    def test_w19_quadratic_form_weighted_diagonal(self):
        # 2*1^2 + 3*2^2 = 14.
        self.assertShown("dot([1,2],[[2,0],[0,3]]*[1,2])", "14")

    def test_w19_normal_equations_gram_system_unit_solution(self):
        # Gram [[10,4],[4,5]] times (1,1) is (14,9).
        self.assertShown(
            "linearSolve([[10,4],[4,5]],[14,9]).solution",
            "[1, 1]",
        )

    def test_w19_adjoint_complex_matrix_mixed_entries(self):
        # Conjugate transpose of [[2-i,1],[0,3+2i]].
        self.assertShown(
            "adjoint([[2-im,1],[0,3+2*im]])",
            "[[2 + im, 0], [1, 3 - 2*im]]",
        )


class W19ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w19_binomial_two_successes_eight_trials_quarter(self):
        # C(8,2)(1/4)^2(3/4)^6 = 5103/16384.
        self.assertShown("28*(1/4)^2*(3/4)^6", "5103/16384")

    def test_w19_poisson_three_events_rate_three(self):
        # P(X=3) = e^-3 3^3/3! = (9/2)e^-3.
        value = run("numeric(9/2*exp(-3), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 4.5 * math.exp(-3), places=14
        )

    def test_w19_geometric_fifth_mean_and_variance(self):
        # Mean 1/p = 5; variance (1-p)/p^2 = 20 for p=1/5.
        self.assertShown("1/(1/5)", "5")
        self.assertShown("(1-1/5)/(1/5)^2", "20")

    def test_w19_exponential_rate_three_variance_median(self):
        # Variance 1/9; median log(2)/3.
        self.assertShown("1/3^2", "1/9")
        value = run("numeric(log(2)/3, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 3, places=14
        )

    def test_w19_normal_posterior_precision_eight_observations(self):
        # Prior precision 1/9 plus 8/4 = 2 gives 19/9.
        self.assertShown("1/9+8/4", "19/9")

    def test_w19_beta_posterior_mean_four_successes(self):
        # Beta(3,2) with 4 successes, 1 failure -> Beta(7,3),
        # mean 7/10.
        self.assertShown("(3+4)/(3+2+4+1)", "7/10")

    def test_w19_entropy_half_quarter_quarter_distribution(self):
        # H = 1/2*1 + 1/4*2 + 1/4*2 = 3/2 bits.
        self.assertShown(
            "simplify(-((1/2)*log(1/2)+(1/4)*log(1/4)"
            "+(1/4)*log(1/4))/log(2))",
            "3/2",
        )

    def test_w19_binary_entropy_one_third(self):
        value = run(
            "numeric(-((1/3)*log(1/3)+(2/3)*log(2/3))/log(2), "
            "digits:16)"
        )
        expected = -(
            (1 / 3) * math.log2(1 / 3)
            + (2 / 3) * math.log2(2 / 3)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w19_kl_bernoulli_third_against_half(self):
        # (1/3)ln(2/3) + (2/3)ln(4/3) nats.
        value = run(
            "numeric((1/3)*log(2/3)+(2/3)*log(4/3), digits:16)"
        )
        expected = (1 / 3) * math.log(2 / 3) + (2 / 3) * math.log(
            4 / 3
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w19_fisher_information_bernoulli_third(self):
        # I(p) = 1/(p(1-p)) = 9/2 at p=1/3.
        self.assertShown("1/((1/3)*(2/3))", "9/2")

    def test_w19_normal_mean_mle_three_observations(self):
        # Sample mean (2+4+9)/3 = 5.
        self.assertShown("(2+4+9)/3", "5")

    def test_w19_hoeffding_bound_fifty_samples_fifth(self):
        # 2 exp(-2*50*(1/5)^2) = 2e^-4.
        value = run("numeric(2*exp(-4), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-4), places=14
        )

    def test_w19_markov_bound_mean_three_threshold_twelve(self):
        # P(X>=12) <= E[X]/12 = 1/4 for nonnegative X.
        self.assertShown("3/12", "1/4")

    def test_w19_markov_stationary_distribution_sevenths(self):
        # (4/7,3/7) is stationary for P=[[.7,.3],[.4,.6]]:
        # .4+.4*.3/.7... check both coordinates directly.
        self.assertShown("(4/7)*(7/10)+(3/7)*(4/10)", "4/7")
        self.assertShown("(4/7)*(3/10)+(3/7)*(6/10)", "3/7")

    def test_w19_covariance_and_difference_variance(self):
        # sd 2 and 3 with correlation 1/2: cov = 3, and
        # Var(X-Y) = 4 + 9 - 2*3 = 7.
        self.assertShown("(1/2)*2*3", "3")
        self.assertShown("4+9-2*3", "7")


class W19NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w19_newton_step_for_sqrt_thirteen(self):
        # From 4: 4-(16-13)/8 = 29/8.
        self.assertShown("4-(4^2-13)/(2*4)", "29/8")

    def test_w19_secant_step_for_sqrt_thirteen(self):
        # Secant through (3,-4),(4,3): 4-3/7 = 25/7.
        self.assertShown(
            "4-(4^2-13)*(4-3)/((4^2-13)-(3^2-13))", "25/7"
        )

    def test_w19_bisection_midpoint_sqrt_thirteen_bracket(self):
        # Midpoint of [3,4] is 7/2, with f=49/4-13=-3/4<0.
        self.assertShown("(3+4)/2", "7/2")
        self.assertShown("(7/2)^2-13", "-3/4")

    def test_w19_simpson_rule_cubic_double_interval(self):
        # Simpson h=1 on [0,2]: (0+4*1+8)/3 = 4, exact here.
        self.assertShown("(0+4*1^3+2^3)/3", "4")

    def test_w19_trapezoid_rule_sine_quarter_period(self):
        # (pi/4)(sin 0 + sin(pi/2)) = pi/4.
        value = run("numeric(pi/4, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.pi / 4, places=14
        )

    def test_w19_conjugate_gradient_step_diagonal_four_one(self):
        # A=diag(4,1), b=(8,3): alpha=73/265.
        self.assertShown(
            "dot([8,3],[8,3])/dot([8,3],[[4,0],[0,1]]*[8,3])",
            "73/265",
        )

    def test_w19_jacobi_first_sweep_five_four_system(self):
        # 5x+y=11, x+4y=10 from zero: (11/5,5/2).
        self.assertShown("11/5", "11/5")
        self.assertShown("10/4", "5/2")

    def test_w19_gauss_seidel_first_sweep_five_four_system(self):
        # x=11/5, then y=(10-11/5)/4 = 39/20.
        self.assertShown("(10-11/5)/4", "39/20")

    def test_w19_contraction_half_after_seven_iterations(self):
        # 128*(1/2)^7 = 1.
        self.assertShown("128*(1/2)^7", "1")

    def test_w19_gradient_descent_step_shifted_quadratic(self):
        # f=(x+3)^2, x0=1, step 1/8: 1-(1/8)*8 = 0.
        self.assertShown("1-(1/8)*2*(1+3)", "0")

    def test_w19_lp_capacity_vertex_weighted_values(self):
        # Maximize 3x+2y, x+y<=9, x<=4, y<=6: vertex (4,5), 22.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=9 and x<=4 "
            "and y<=6; maximize f:3*x+2*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 22)
        self.assertEqual(r["point"]["x"].term, 4)
        self.assertEqual(r["point"]["y"].term, 5)

    def test_w19_binary_knapsack_capacity_nine(self):
        # Weights 3,4,5; values 4,5,9; capacity 9: items
        # two and three give 14.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:3*x+4*y+5*z<=9; "
            "maximize f:4*x+5*y+9*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 14)

    def test_w19_integer_minimum_four_times_bound(self):
        # 4x>=31 forces integer x>=8.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:4*x>=31 and x<=12; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 8)

    def test_w19_quadratic_projection_onto_lower_interval(self):
        # Minimizer of (x-5)^2 on [0,3] is x=3, value 4.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=3; "
            "minimize f:(x-5)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 3)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w19_weighted_policy_favors_first_objective(self):
        # Minimize 3a+b = 3x+(8-x) = 2x+8 on [0,8]: x=0.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=8; "
            "minimize a:x; minimize b:8-x}; "
            "solve(M(), policy:weighted(a:3,b:1))"
        )
        self.assertEqual(r["point"]["x"].term, 0)


class W19DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w19_affine_ode_double_rate_endpoint(self):
        # y'=2y+4, y(0)=1 gives y=-2+3e^(2t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=2*y(t)+4, y, "
              "t in interval(0,1), [y(0)=1])).solution(1)"
              "-(-2+3*exp(2)))"
        )
        self.assertEqual(show(r), "0")

    def test_w19_separable_triple_quadratic_ode(self):
        # y'=3y^2, y(0)=1 gives y=1/(1-3t), so y(1/6)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=3*y(t)^2, y, "
              "t in interval(0,1/6), [y(0)=1])).solution(1/6)"
        )
        self.assertEqual(show(r), "2")

    def test_w19_logistic_ode_capacity_six_third_initial(self):
        # y'=y(1-y/6), y(0)=2 gives y=6/(1+2e^-t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/6), "
              "y, t in interval(0,1), [y(0)=2])).solution(1)"
              "-6/(1+2*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w19_cosine_forcing_ode_quarter_point(self):
        # y'=cos(2t), y(0)=0 gives y=sin(2t)/2;
        # at t=pi/4 this is 1/2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=cos(2*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/4)"
        )
        self.assertEqual(show(r), "1/2")

    def test_w19_heat_eigenmode_length_two_midpoint(self):
        # sin(pi x/2) on [0,2] decays as exp(-pi^2 t/4);
        # midpoint x=1 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,2), t in interval(0,1)], "
            "[u(0,t)=0, u(2,t)=0, u(x,0)=sin(pi*x/2)]); "
            "solve(rod).solution(1,1)"
        )
        self.assertShown(src, "exp(-pi^2/4)")

    def test_w19_rk4_unit_decay_half_step(self):
        # y'=-y, y(0)=1: y(1)=e^-1; RK4 step 1/2 is close.
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/2).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-1), delta=0.01
        )

    def test_w19_rsa_mod_eighty_five_round_trip(self):
        # p=5,q=17,e=3,d=43 (3*43=1 mod 64); 2^3=8 and
        # decrypting 8 returns 2 mod 85.
        self.assertShown("2^3-85*floor(2^3/85)", "8")
        self.assertShown("8^43-85*floor(8^43/85)", "2")

    def test_w19_order_of_two_mod_nine(self):
        # 2^3=8, 2^6=64=1 mod 9, and no smaller exponent
        # works, so the order is 6.
        self.assertShown("2^3-9*floor(2^3/9)", "8")
        self.assertShown("2^6-9*floor(2^6/9)", "1")

    def test_w19_legendre_symbol_three_mod_eleven(self):
        # Euler criterion: 3^5=243=1 mod 11, so (3/11)=1.
        self.assertShown("3^5-11*floor(3^5/11)", "1")

    def test_w19_elliptic_curve_doubling_point_three_five(self):
        # On y^2=x^3-2, doubling (3,5): slope 27/10,
        # point (129/100,-383/1000).
        self.assertShown("(3*3^2)/(2*5)", "27/10")
        self.assertShown("(27/10)^2-2*3", "129/100")
        self.assertShown("(27/10)*(3-129/100)-5", "-383/1000")

    def test_w19_three_cycle_conjugacy_class_size_s7(self):
        # Choose 3 points (35) times (3-1)!=2 gives 70.
        self.assertShown("(7*6*5/(3*2*1))*2", "70")

    def test_w19_ring_proof_difference_of_squares_shift_three(self):
        r = run(
            "theorem t(x:Real) prove (x+3)*(x-3)=x^2-9 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w19_order_proof_from_lower_bound_hypothesis(self):
        r = run(
            "theorem t(x:Real) given x>=4 prove 2*x-3>=5 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w19_squares_proof_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (2*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w19_check_shifted_logarithm_obligation(self):
        r = run("symbol x: Real; check(log(x-1))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x-1 > 0",))


if __name__ == "__main__":
    unittest.main()
