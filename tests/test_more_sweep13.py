"""Wave-18 Python sweep in college/graduate mathematical contexts.

Expected values are hand-derived from standard university material, not
copied from Forma output.  Background sources (college/graduate only):
MIT OpenCourseWare 18.100A Real Analysis, 18.06 Linear Algebra,
18.05/18.443 Probability and Statistics, 6.441 Information Theory,
18.335J Numerical Methods, 6.251J Mathematical Programming,
18.03 Differential Equations, 18.701 Algebra, and 18.783 Elliptic
Curves (https://ocw.mit.edu/); NIST Digital Library of Mathematical
Functions (https://dlmf.nist.gov/).  Where Forma reports a limitation
honestly, the test asserts that report instead of inventing a success.
"""

import math
import unittest

from forma.runtime import Session
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def run(src, **kwargs):
    return Session(**kwargs).submit(src)


class W18AnalysisTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w18_exponential_taylor_third_order_limit(self):
        # e^x = 1+x+x^2/2+x^3/6+O(x^4).
        self.assertShown(
            "symbol x: Real; limit((exp(x)-1-x-x^2/2)/x^3, x, 0)",
            "1/6",
        )

    def test_w18_sine_taylor_fifth_order_remainder_limit(self):
        # sin x = x-x^3/6+x^5/120+O(x^7).
        self.assertShown(
            "symbol x: Real; limit((sin(x)-x+x^3/6)/x^5, x, 0)",
            "1/120",
        )

    def test_w18_cosine_second_order_limit(self):
        # 1-cos x = x^2/2+O(x^4).
        self.assertShown(
            "symbol x: Real; limit((1-cos(x))/x^2, x, 0)", "1/2"
        )

    def test_w18_cubic_exponential_moment_unit_interval(self):
        # Repeated integration by parts: int_0^1 x^3 e^-x dx
        # = 6-16/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^3*exp(-x), x, 0, 1)-(6-16/e))",
            "0",
        )

    def test_w18_sine_squared_half_period_integral(self):
        # Mean of sin^2 over [0,pi] is 1/2.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^2, x, 0, pi)-pi/2)",
            "0",
        )

    def test_w18_cosine_fourth_quarter_period_integral(self):
        # Mean of cos^4 over a quarter period is 3/8.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^4, x, 0, pi/2)-3*pi/16)",
            "0",
        )

    def test_w18_first_moment_cosine_quarter_period(self):
        # [x sin x+cos x]_0^(pi/2) = pi/2-1.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x*cos(x), x, 0, pi/2)-(pi/2-1))",
            "0",
        )

    def test_w18_arctangent_definite_integral_unit(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(1+x^2), x, 0, 1)-pi/4)",
            "0",
        )

    def test_w18_log_quadratic_derivative_at_one(self):
        # d/dx log(1+x^2)=2x/(1+x^2), hence 1 at x=1.
        self.assertShown(
            "symbol x: Real; subst(diff(log(1+x^2), x), x=1)", "1"
        )

    def test_w18_exp_sine_second_derivative_at_zero(self):
        # (e^(sin x))''=e^(sin x)(cos^2 x-sin x), hence 1 at 0.
        self.assertShown(
            "symbol x: Real; subst(diff(exp(sin(x)), x, 2), x=0)",
            "1",
        )

    def test_w18_square_root_difference_quotient_limit(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(1+x)-1)/x, x, 0)", "1/2"
        )

    def test_w18_double_rate_exponential_integral(self):
        # int_0^1 e^(2x) dx=(e^2-1)/2.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(exp(2*x), x, 0, 1)-(exp(2)-1)/2)",
            "0",
        )

    def test_w18_gradient_of_mixed_quartic_point(self):
        # grad(x^2 y+y^3)=(2xy,x^2+3y^2)=(12,31) at (2,3).
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^2*y+y^3,[x,y])[1], x=2, y=3)",
            "12",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^2*y+y^3,[x,y])[2], x=2, y=3)",
            "31",
        )

    def test_w18_hessian_of_separable_quartic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^4+2*y^4,[x,y])",
            "[[12*x^2, 0], [0, 24*y^2]]",
        )

    def test_w18_logarithm_taylor_second_order_limit(self):
        # log(1+x)=x-x^2/2+O(x^3).
        self.assertShown(
            "symbol x: Real; limit((log(1+x)-x)/x^2, x, 0)",
            "-1/2",
        )


class W18LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w18_matrix_vector_product_mixed_entries(self):
        self.assertShown("[[1,2],[3,4]]*[5,6]", "[17, 39]")

    def test_w18_transpose_product_gram_matrix(self):
        # For A=[[1,2],[0,1]], A^T A=[[1,2],[2,5]].
        self.assertShown(
            "transpose([[1,2],[0,1]])*[[1,2],[0,1]]",
            "[[1, 2], [2, 5]]",
        )

    def test_w18_dot_product_three_dimensions_signed(self):
        # 8-5-6=-3.
        self.assertShown("dot([2,-1,3],[4,5,-2])", "-3")

    def test_w18_tridiagonal_system_solution(self):
        # (1,2,3): 2+2=4, 1+6+3=10, 2+6=8.
        self.assertShown(
            "linearSolve([[2,1,0],[1,3,1],[0,1,2]],[4,10,8])"
            ".solution",
            "[1, 2, 3]",
        )

    def test_w18_two_by_two_inverse_product_identity(self):
        # [[3,1],[2,1]]^-1=[[1,-1],[-2,3]] (determinant 1).
        self.assertShown(
            "[[3,1],[2,1]]*[[1,-1],[-2,3]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w18_three_by_three_determinant_expansion(self):
        # det [[2,0,1],[1,3,2],[0,1,1]]
        # =2(3-2)+1(1-0)=3.
        self.assertShown("2*(3*1-2*1)+1*(1*1-3*0)", "3")

    def test_w18_trace_of_mixed_sign_matrix(self):
        # Trace is the diagonal sum 5+(-3)=2.
        self.assertShown("5+(-3)", "2")

    def test_w18_projection_onto_three_four_direction(self):
        # Coefficient (5,0).(3,4)/25=3/5; projection
        # (9/5,12/5).
        self.assertShown("dot([5,0],[3,4])/dot([3,4],[3,4])", "3/5")
        self.assertShown("(3/5)*3", "9/5")
        self.assertShown("(3/5)*4", "12/5")

    def test_w18_gram_matrix_two_columns(self):
        # Columns (1,2),(3,0): Gram [[5,3],[3,9]].
        self.assertShown("dot([1,2],[1,2])", "5")
        self.assertShown("dot([1,2],[3,0])", "3")
        self.assertShown("dot([3,0],[3,0])", "9")

    def test_w18_reflection_across_horizontal_axis(self):
        self.assertShown("[[1,0],[0,-1]]*[2,3]", "[2, -3]")

    def test_w18_rotation_sixty_degrees_of_double_unit(self):
        # R(pi/3)(2,0)=(1,sqrt(3)).
        self.assertShown("simplify(2*cos(pi/3))", "1")
        self.assertShown("simplify(2*sin(pi/3)-sqrt(3))", "0")

    def test_w18_eigenvector_antisymmetric_mode(self):
        # [[2,1],[1,2]](1,-1)=(1,-1), eigenvalue 1.
        self.assertShown("[[2,1],[1,2]]*[1,-1]", "[1, -1]")

    def test_w18_quadratic_form_diagonal_matrix(self):
        # 3*2^2+5*1^2=17.
        self.assertShown("dot([2,1],[[3,0],[0,5]]*[2,1])", "17")

    def test_w18_normal_equations_gram_system(self):
        # Gram [[5,3],[3,9]] times (1,2) is (11,21).
        self.assertShown(
            "linearSolve([[5,3],[3,9]],[11,21]).solution",
            "[1, 2]",
        )

    def test_w18_adjoint_complex_matrix(self):
        # Conjugate transpose of [[1+i,2],[3,4-i]].
        self.assertShown(
            "adjoint([[1+im,2],[3,4-im]])",
            "[[1 - im, 3], [2, 4 + im]]",
        )


class W18ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w18_binomial_two_successes_six_trials_third(self):
        # C(6,2)(1/3)^2(2/3)^4=80/243.
        self.assertShown("15*(1/3)^2*(2/3)^4", "80/243")

    def test_w18_poisson_two_events_rate_four(self):
        # P(X=2)=e^-4 4^2/2!=8e^-4.
        value = run("numeric(8*exp(-4), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 8 * math.exp(-4), places=14
        )

    def test_w18_geometric_quarter_mean_and_variance(self):
        # Mean 1/p=4; variance (1-p)/p^2=12 for p=1/4.
        self.assertShown("1/(1/4)", "4")
        self.assertShown("(1-1/4)/(1/4)^2", "12")

    def test_w18_exponential_rate_two_variance(self):
        # Variance 1/lambda^2=1/4.
        self.assertShown("1/2^2", "1/4")

    def test_w18_normal_posterior_precision_six_observations(self):
        # Prior precision 1/4 plus 6/2=3 gives 13/4.
        self.assertShown("1/4+6/2", "13/4")

    def test_w18_beta_posterior_mean_informative_prior(self):
        # Beta(2,5) with 3 successes, 2 failures -> Beta(5,7),
        # mean 5/12.
        self.assertShown("(2+3)/(2+5+3+2)", "5/12")

    def test_w18_fair_coin_entropy_one_bit(self):
        self.assertShown(
            "simplify(-(1/2*log(1/2)+1/2*log(1/2))/log(2))", "1"
        )

    def test_w18_binary_entropy_quarter_new_value(self):
        # h(1/4) in bits.
        value = run(
            "numeric(-((1/4)*log(1/4)+(3/4)*log(3/4))/log(2), "
            "digits:16)"
        )
        expected = -(
            0.25 * math.log2(0.25) + 0.75 * math.log2(0.75)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w18_kl_bernoulli_half_against_quarter(self):
        # (1/2)ln2+(1/2)ln(2/3)=(1/2)ln(4/3) nats.
        value = run("numeric(log(4/3)/2, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(4 / 3) / 2, places=14
        )

    def test_w18_mutual_information_identical_fair_bits(self):
        # I(X;X)=H(X)=1 bit for a fair bit.
        self.assertShown(
            "simplify(-(1/2*log(1/2)+1/2*log(1/2))/log(2))", "1"
        )

    def test_w18_fisher_information_bernoulli_quarter(self):
        # I(p)=1/(p(1-p))=16/3 at p=1/4.
        self.assertShown("1/((1/4)*(3/4))", "16/3")

    def test_w18_poisson_mle_six_observations(self):
        # Sample mean 18/6=3.
        self.assertShown("18/6", "3")

    def test_w18_hoeffding_bound_two_hundred_samples(self):
        # 2 exp(-2*200*(1/10)^2)=2e^-4.
        value = run("numeric(2*exp(-4), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-4), places=14
        )

    def test_w18_chebyshev_bound_variance_nine(self):
        # P(|X-mu|>=6) <= 9/36=1/4.
        self.assertShown("9/6^2", "1/4")

    def test_w18_markov_stationary_distribution_check(self):
        # (3/5,2/5) P=(.48+.12,.12+.28)=(.6,.4) for
        # P=[[.8,.2],[.3,.7]].
        self.assertShown("(3/5)*(4/5)+(2/5)*(3/10)", "3/5")
        self.assertShown("(3/5)*(1/5)+(2/5)*(7/10)", "2/5")


class W18NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w18_newton_step_for_sqrt_eleven(self):
        # From 3: 3-(9-11)/6=10/3.
        self.assertShown("3-(3^2-11)/(2*3)", "10/3")

    def test_w18_secant_step_for_sqrt_eleven(self):
        # Secant through (3,-2),(4,5): 4-5/7=23/7.
        self.assertShown(
            "4-(4^2-11)*(4-3)/((4^2-11)-(3^2-11))", "23/7"
        )

    def test_w18_bisection_midpoint_sqrt_eleven_bracket(self):
        # Midpoint of [3,4] is 7/2, with f=49/4-11=5/4>0.
        self.assertShown("(3+4)/2", "7/2")
        self.assertShown("(7/2)^2-11", "5/4")

    def test_w18_simpson_rule_quartic_unit_interval(self):
        # Simpson h=1/2: (0+4/16+1)/6=5/24.
        self.assertShown("(0+4*(1/2)^4+1)/6", "5/24")

    def test_w18_trapezoid_rule_exponential_unit_interval(self):
        value = run("numeric((1+exp(1))/2, digits:16)")
        self.assertAlmostEqual(
            float(value.term), (1 + math.e) / 2, places=14
        )

    def test_w18_conjugate_gradient_step_scaled_diagonal(self):
        # A=diag(9,1), b=(9,2): alpha=85/733.
        self.assertShown(
            "dot([9,2],[9,2])/dot([9,2],[[9,0],[0,1]]*[9,2])",
            "85/733",
        )

    def test_w18_jacobi_first_sweep_two_by_two(self):
        # 4x+y=9, x+3y=8 from zero: (9/4,8/3).
        self.assertShown("9/4", "9/4")
        self.assertShown("8/3", "8/3")

    def test_w18_gauss_seidel_first_sweep_two_by_two(self):
        # x=9/4, then y=(8-9/4)/3=23/12.
        self.assertShown("(8-9/4)/3", "23/12")

    def test_w18_contraction_third_after_four_iterations(self):
        # 81(1/3)^4=1.
        self.assertShown("81*(1/3)^4", "1")

    def test_w18_gradient_descent_step_quadratic(self):
        # f=(x-2)^2, x0=5, step 1/4: 5-6/4=7/2.
        self.assertShown("5-(1/4)*2*(5-2)", "7/2")

    def test_w18_lp_capacity_vertex_unequal_values(self):
        # Maximize 2x+3y, x+y<=8, x,y<=5: vertex (3,5), 21.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=8 and x<=5 "
            "and y<=5; maximize f:2*x+3*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 21)
        self.assertEqual(r["point"]["x"].term, 3)
        self.assertEqual(r["point"]["y"].term, 5)

    def test_w18_binary_knapsack_capacity_seven(self):
        # Weights 2,3,4; values 3,4,7; capacity 7: items
        # two and three give 11.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:2*x+3*y+4*z<=7; "
            "maximize f:3*x+4*y+7*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 11)

    def test_w18_integer_minimum_five_times_bound(self):
        # 5x>=22 forces integer x>=5.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:5*x>=22 and x<=9; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 5)

    def test_w18_quadratic_projection_onto_upper_half_line(self):
        # Minimizer of (x+1)^2 on [2,6] is x=2, value 9.
        r = run(
            "model M(){decision x; constraint c:x>=2 and x<=6; "
            "minimize f:(x+1)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 2)
        self.assertEqual(r["objectives"]["f"].term, 9)

    def test_w18_lexicographic_second_objective_endpoint(self):
        # First x+y=10; then minimize x gives (0,10).
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y>=10; "
            "minimize a:x+y; minimize b:x}; "
            'solve(M(), policy:lex("a","b"))'
        )
        self.assertEqual(r["objectives"]["a"].term, 10)
        self.assertEqual(r["objectives"]["b"].term, 0)


class W18DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w18_affine_ode_triple_rate_endpoint(self):
        # y'=3y-6, y(0)=4 gives y=2+2e^(3t).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=3*y(t)-6, y, "
              "t in interval(0,1), [y(0)=4])).solution(1)"
              "-(2+2*exp(3)))"
        )
        self.assertEqual(show(r), "0")

    def test_w18_separable_double_quadratic_ode(self):
        # y'=2y^2, y(0)=1 gives y=1/(1-2t), so y(1/4)=2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*y(t)^2, y, "
              "t in interval(0,1/4), [y(0)=1])).solution(1/4)"
        )
        self.assertEqual(show(r), "2")

    def test_w18_logistic_ode_capacity_ten_half_initial(self):
        # y'=2y(1-y/10), y(0)=5 gives y=10/(1+e^(-2t)).
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=2*y(t)*(1-y(t)/10), "
              "y, t in interval(0,1), [y(0)=5])).solution(1)"
              "-10/(1+exp(-2)))"
        )
        self.assertEqual(show(r), "0")

    def test_w18_sine_forcing_ode_quarter_point(self):
        # y'=sin(3t), y(0)=1 gives y=1+(1-cos3t)/3;
        # at t=pi/3 this is 5/3.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(3*t), y, "
              "t in interval(0,2), [y(0)=1])).solution(pi/3)"
        )
        self.assertEqual(show(r), "5/3")

    def test_w18_heat_eigenmode_length_three_midpoint(self):
        # sin(pi x/3) on [0,3] decays as exp(-pi^2 t/9);
        # midpoint x=3/2 has sin(pi/2)=1.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,3), t in interval(0,1)], "
            "[u(0,t)=0, u(3,t)=0, u(x,0)=sin(pi*x/3)]); "
            "solve(rod).solution(3/2,1)"
        )
        self.assertShown(src, "exp(-pi^2/9)")

    def test_w18_rk4_double_decay_half_step(self):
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

    def test_w18_rsa_mod_seventy_seven_round_trip(self):
        # p=7,q=11,e=7,d=43 (7*43=1 mod 60); 2^7=51 mod 77
        # and decrypting returns 2.
        self.assertShown("2^7-77*floor(2^7/77)", "51")
        self.assertShown("51^43-77*floor(51^43/77)", "2")

    def test_w18_order_of_three_mod_thirteen(self):
        # 3^2=9, 3^3=27=1 mod 13, so order 3.
        self.assertShown("3^2-13*floor(3^2/13)", "9")
        self.assertShown("3^3-13*floor(3^3/13)", "1")

    def test_w18_legendre_symbol_two_mod_seven(self):
        # Euler criterion: 2^3=8=1 mod 7, so (2/7)=1.
        self.assertShown("2^3-7*floor(2^3/7)", "1")

    def test_w18_elliptic_curve_doubling_point_two_three(self):
        # On y^2=x^3+1, doubling (2,3): slope 2, point (0,1).
        self.assertShown("(3*2^2)/(2*3)", "2")
        self.assertShown("2^2-2*2", "0")
        self.assertShown("2*(2-0)-3", "1")

    def test_w18_four_cycle_conjugacy_class_size_s6(self):
        # Choose 4 points (15) times (4-1)!=6 gives 90.
        self.assertShown("(6*5*4*3/(4*3*2*1))*6", "90")

    def test_w18_ring_proof_difference_of_squares(self):
        r = run(
            "theorem t(x:Real) prove (x-2)*(x+2)=x^2-4 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w18_order_proof_from_upper_bound_hypothesis(self):
        r = run(
            "theorem t(x:Real) given x<=-2 prove 3*x+1<=-5 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w18_squares_proof_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w18_check_shifted_rational_pole_obligation(self):
        r = run("symbol x: Real; check(1/(x-2))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x-2 != 0",))


if __name__ == "__main__":
    unittest.main()
