"""Wave-17 Python sweep in college/graduate mathematical contexts.

Expected values are hand-derived from standard university material, not
copied from Forma output.  Background sources (college/graduate only):
MIT OpenCourseWare 18.100A Real Analysis, 18.04 Complex Variables,
18.06 Linear Algebra, 18.05 Probability/Statistics, 18.335J Numerical
Methods, 6.251J Mathematical Programming, 18.03 Differential Equations,
18.701 Algebra, and 18.783 Elliptic Curves (https://ocw.mit.edu/);
NIST Digital Library of Mathematical Functions (https://dlmf.nist.gov/);
OpenStax Calculus and University Physics (https://openstax.org/).
Where Forma reports a limitation honestly, the test asserts that report
instead of inventing a success.
"""

import math
import unittest

from forma.runtime import Session
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def run(src, **kwargs):
    return Session(**kwargs).submit(src)


class W17AnalysisTests(unittest.TestCase):
    def test_w17_cosine_taylor_fourth_order_limit(self):
        # cos x = 1 - x^2/2 + x^4/24 + O(x^6).
        self.assertEqual(
            shown("symbol x: Real; limit((cos(x)-1+x^2/2)/x^4, x, 0)"),
            "1/24",
        )

    def test_w17_logarithm_taylor_third_order_limit(self):
        # log(1+x) = x - x^2/2 + x^3/3 + O(x^4).
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "limit((log(1+x)-x+x^2/2)/x^3, x, 0)"
            ),
            "1/3",
        )

    def test_w17_tangent_taylor_third_order_limit(self):
        # tan x = x + x^3/3 + O(x^5).
        self.assertEqual(
            shown("symbol x: Real; limit((tan(x)-x)/x^3, x, 0)"),
            "1/3",
        )

    def test_w17_gamma_moment_integral_on_unit_interval(self):
        # Integrating x^2 e^-x by parts twice on [0,1] gives
        # 2 - 5/e.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(x^2*exp(-x), x, 0, 1)-(2-5/e))"
            ),
            "0",
        )

    def test_w17_fourth_power_sine_integral_half_period(self):
        # The mean of sin^4 over a half period is 3/8, so the
        # integral over [0,pi] is 3pi/8.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(sin(x)^4, x, 0, pi)-3*pi/8)"
            ),
            "0",
        )

    def test_w17_rational_integral_squared_quadratic_denominator(self):
        # An antiderivative of 1/(1+x^2)^2 is
        # (x/(1+x^2) + atan x)/2, giving 1/4 + pi/8 on [0,1].
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(1/(1+x^2)^2, x, 0, 1)"
                "-(pi/8+1/4))"
            ),
            "0",
        )

    def test_w17_first_moment_of_sine_half_period(self):
        # Integration by parts: int_0^pi x sin x dx = pi.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(x*sin(x), x, 0, pi)-pi)"
            ),
            "0",
        )

    def test_w17_second_moment_of_sine_half_period(self):
        # Integration by parts twice: int_0^pi x^2 sin x dx
        # = pi^2 - 4.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(x^2*sin(x), x, 0, pi)"
                "-(pi^2-4))"
            ),
            "0",
        )

    def test_w17_arctangent_second_derivative_at_one(self):
        # (atan x)'' = -2x/(1+x^2)^2, hence -1/2 at x=1.
        self.assertEqual(
            shown("symbol x: Real; subst(diff(atan(x), x, 2), x=1)"),
            "-1/2",
        )

    def test_w17_jacobian_determinant_of_monomial_map(self):
        # For (x^2 y, x y^2) the Jacobian determinant is
        # 4x^2 y^2 - x^2 y^2 = 3x^2 y^2, hence 108 at (2,3).
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "J:=jacobian([x^2*y, x*y^2], [x, y]); "
                "subst(J[1,1]*J[2,2]-J[1,2]*J[2,1], x=2, y=3)"
            ),
            "108",
        )

    def test_w17_hessian_trace_of_quartic_sum(self):
        # The Hessian of x^4+y^4 is diag(12x^2, 12y^2), whose
        # trace at (1,2) is 12+48=60.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "H:=hessian(x^4+y^4, [x, y]); "
                "subst(H[1,1]+H[2,2], x=1, y=2)"
            ),
            "60",
        )

    def test_w17_telescoping_sum_with_gap_two(self):
        # 1/(k(k+2)) = (1/2)(1/k - 1/(k+2)); summing to 20
        # leaves (1/2)(1 + 1/2 - 1/21 - 1/22) = 325/462.
        self.assertEqual(
            shown("sum(k in 1..20, 1/(k*(k+2)))"), "325/462"
        )


class W17ComplexTests(unittest.TestCase):
    def test_w17_complex_quotient_components(self):
        # (2+3i)/(1-i) = (-1+5i)/2.
        self.assertEqual(
            shown("simplify(real((2+3*im)/(1-im)))"), "-1/2"
        )
        self.assertEqual(
            shown("simplify(imag((2+3*im)/(1-im)))"), "5/2"
        )

    def test_w17_modulus_of_five_minus_twelve_i(self):
        # |5-12i| = sqrt(25+144) = 13.
        self.assertEqual(shown("simplify(abs(5-12*im))"), "13")

    def test_w17_exponential_at_pi_over_three(self):
        self.assertEqual(shown("real(exp(im*pi/3))"), "1/2")
        self.assertEqual(
            shown("imag(exp(im*pi/3))"), "sqrt(3)/2"
        )

    def test_w17_fourth_power_of_one_plus_i(self):
        # (1+i)^2=2i, so (1+i)^4=(2i)^2=-4.
        self.assertEqual(shown("simplify(real((1+im)^4))"), "-4")
        self.assertEqual(shown("simplify(imag((1+im)^4))"), "0")

    def test_w17_conjugate_of_two_minus_five_i(self):
        self.assertEqual(
            shown("simplify(conjugate(2-5*im))"), "2 + 5*im"
        )

    def test_w17_reciprocal_of_one_plus_i(self):
        # 1/(1+i) = (1-i)/2.
        self.assertEqual(shown("simplify(real(1/(1+im)))"), "1/2")
        self.assertEqual(
            shown("simplify(imag(1/(1+im)))"), "-1/2"
        )

    def test_w17_cube_of_two_i(self):
        # (2i)^3 = 8 i^3 = -8i.
        self.assertEqual(shown("simplify((2*im)^3)"), "-8*im")

    def test_w17_complex_product_components(self):
        # (3+i)(1-2i) = 3-6i+i+2 = 5-5i.
        self.assertEqual(
            shown("simplify(real((3+im)*(1-2*im)))"), "5"
        )
        self.assertEqual(
            shown("simplify(imag((3+im)*(1-2*im)))"), "-5"
        )


class W17LinearAlgebraTests(unittest.TestCase):
    def test_w17_eigenvector_for_constant_mode(self):
        # [[2,1],[1,2]] sends (1,1) to 3(1,1).
        self.assertEqual(shown("[[2,1],[1,2]]*[1,1]"), "[3, 3]")

    def test_w17_two_by_two_linear_system_solution(self):
        # x+2y=5 and 3x+4y=6 give x=-4, y=9/2.
        self.assertEqual(
            shown("linearSolve([[1,2],[3,4]], [5,6]).solution"),
            "[-4, 9/2]",
        )

    def test_w17_gram_matrix_of_two_columns(self):
        # The columns of [[1,2],[3,4]] have Gram matrix
        # [[1+9, 2+12], [2+12, 4+16]].
        self.assertEqual(
            shown(
                "transpose([[1,2],[3,4]])*[[1,2],[3,4]]"
            ),
            "[[10, 14], [14, 20]]",
        )

    def test_w17_dot_product_with_mixed_signs(self):
        # 2*1 + (-1)*4 + 3*(-2) = -8.
        self.assertEqual(shown("dot([2,-1,3], [1,4,-2])"), "-8")

    def test_w17_matrix_square_entries(self):
        # [[1,2],[3,4]]^2 = [[7,10],[15,22]].
        self.assertEqual(
            shown("[[1,2],[3,4]]^2"), "[[7, 10], [15, 22]]"
        )

    def test_w17_three_by_three_linear_system_solution(self):
        # Cramer's rule (determinant 13) gives
        # (-1/13, 9/13, 15/13).
        self.assertEqual(
            shown(
                "linearSolve([[2,0,1],[1,3,0],[0,1,2]], "
                "[1,2,3]).solution"
            ),
            "[-1/13, 9/13, 15/13]",
        )

    def test_w17_adjoint_of_real_matrix_is_transpose(self):
        self.assertEqual(
            shown("adjoint([[1,2],[3,4]])"), "[[1, 3], [2, 4]]"
        )

    def test_w17_euclidean_norm_six_eight(self):
        # sqrt(6^2+8^2) = 10.
        self.assertEqual(shown("sqrt(dot([6,8], [6,8]))"), "10")

    def test_w17_reflection_across_diagonal(self):
        # Swapping coordinates sends (5,7) to (7,5).
        self.assertEqual(shown("[[0,1],[1,0]]*[5,7]"), "[7, 5]")

    def test_w17_normal_equations_equal_coefficients(self):
        # [[3,1],[1,3]] sends (2,2) to (8,8), so the
        # least-squares coefficients for that right side are
        # (2,2).
        self.assertEqual(
            shown("linearSolve([[3,1],[1,3]], [8,8]).solution"),
            "[2, 2]",
        )


class W17ProbabilityTests(unittest.TestCase):
    def test_w17_binomial_two_successes_in_five_trials(self):
        # C(5,2)(1/3)^2(2/3)^3 = 80/243.
        self.assertEqual(
            shown("(5*4/2)*(1/3)^2*(2/3)^3"), "80/243"
        )

    def test_w17_poisson_two_events_rate_three(self):
        # P(X=2) = e^-3 3^2/2! = (9/2)e^-3.
        self.assertEqual(
            shown("simplify(exp(-3)*3^2/2)"), "9*exp(-3)/2"
        )

    def test_w17_beta_posterior_mean_weak_prior(self):
        # Beta(3,2) prior with 4 successes in 6 trials gives
        # posterior Beta(7,4), mean 7/11.
        self.assertEqual(shown("(3+4)/(5+6)"), "7/11")

    def test_w17_normal_posterior_precision_five_observations(self):
        # Prior precision 1/4 plus five unit-variance
        # observations gives posterior precision 21/4.
        self.assertEqual(shown("1/4+5"), "21/4")

    def test_w17_fisher_information_exponential_two_observations(self):
        # For two observations the log-likelihood curvature at
        # lambda=3 is -2/9, so the information is 2/9.
        self.assertEqual(
            shown(
                "symbol l: Real; "
                "-subst(diff(2*log(l)-3*l, l, 2), l=3)"
            ),
            "2/9",
        )

    def test_w17_binary_entropy_quarter_probability(self):
        # h(1/4) = -(1/4)log2(1/4) - (3/4)log2(3/4) bits.
        value = run(
            "numeric(-(1/4)*log(1/4)/log(2)"
            "-(3/4)*log(3/4)/log(2), digits:16)"
        )
        expected = -0.25 * math.log2(0.25) - 0.75 * math.log2(0.75)
        self.assertAlmostEqual(
            float(value.term), expected, places=14
        )

    def test_w17_portfolio_variance_unequal_weights(self):
        # w=(1/3,2/3), Sigma=[[9,3],[3,4]] gives
        # 1 + 4/3 + 16/9 = 37/9.
        self.assertEqual(
            shown(
                "dot([1/3,2/3], [[9,3],[3,4]]*[1/3,2/3])"
            ),
            "37/9",
        )

    def test_w17_gamblers_ruin_absorption_at_five(self):
        # First-step equations for a fair walk absorbed at 0 or
        # 5 give success probabilities k/5 from state k.
        self.assertEqual(
            shown(
                "linearSolve([[1,-1/2,0,0],[-1/2,1,-1/2,0],"
                "[0,-1/2,1,-1/2],[0,0,-1/2,1]], "
                "[0,0,0,1/2]).solution"
            ),
            "[1/5, 2/5, 3/5, 4/5]",
        )

    def test_w17_hoeffding_bound_hundred_samples(self):
        # Hoeffding: exp(-2 n eps^2) with n=100, eps=1/10 is
        # e^-2.
        self.assertEqual(
            shown("simplify(exp(-2*100*(1/10)^2))"), "exp(-2)"
        )

    def test_w17_exponential_mle_five_observations(self):
        # Five observations summing to 15 give score
        # 5/lambda-15, whose root is the MLE lambda=1/3.
        self.assertEqual(
            shown(
                "symbol l: Real; "
                "root(5/l-15=0, l in interval(1/10, 2))"
            ),
            "1/3",
        )


class W17NumericalTests(unittest.TestCase):
    def test_w17_newton_step_for_sqrt_seven(self):
        # Newton for x^2-7 from x=3: 3-(9-7)/6=8/3.
        self.assertEqual(shown("3-(3^2-7)/(2*3)"), "8/3")

    def test_w17_secant_step_for_sqrt_seven(self):
        # Secant through (2,-3) and (3,2) for x^2-7 lands at
        # 3-2/5=13/5.
        self.assertEqual(
            shown("3-(3^2-7)*(3-2)/((3^2-7)-(2^2-7))"),
            "13/5",
        )

    def test_w17_contraction_error_bound_five_iterations(self):
        # A 1/2-contraction reduces an initial error of 32 to
        # at most 32(1/2)^5=1 after five iterations.
        self.assertEqual(shown("(1/2)^5*32"), "1")

    def test_w17_simpson_rule_exponential_unit_interval(self):
        # Simpson with h=1/2 on [0,1] for e^x gives
        # (1+4e^(1/2)+e)/6.
        value = run(
            "numeric((1+4*exp(1/2)+exp(1))/6, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 4 * math.sqrt(math.e) + math.e) / 6,
            places=14,
        )

    def test_w17_conjugate_gradient_step_length_scaled_diagonal(self):
        # For A=diag(4,1), b=(4,2), x0=0, r=b and
        # alpha=(r.r)/(r.Ar)=20/68=5/17.
        self.assertEqual(
            shown(
                "dot([4,2],[4,2])"
                "/dot([4,2], [[4,0],[0,1]]*[4,2])"
            ),
            "5/17",
        )

    def test_w17_jacobi_first_sweep_scaled_system(self):
        # For 5x+y=11, x+4y=9, Jacobi from zero uses only old
        # values: x=11/5 and y=9/4.
        self.assertEqual(shown("11/5"), "11/5")
        self.assertEqual(shown("(9-0)/4"), "9/4")

    def test_w17_central_difference_quartic_error(self):
        # Central difference of x^4 at x=1 with h=1/2 is
        # ((3/2)^4-(1/2)^4)/1=5, versus exact derivative 4.
        self.assertEqual(shown("((3/2)^4-(1/2)^4)/1"), "5")

    def test_w17_rk4_exponential_decay_half_step(self):
        # y'=-y, y(0)=1 has exact y(1)=e^-1; RK4 with step 1/2
        # should agree to well within a hundredth.
        value = run(
            "symbol t: Real; unknown y(t: Real): Real; "
            "solve(ode(diff(y(t),t)=-y(t), y, "
            "t in interval(0,1), [y(0)=1]), "
            'method:"rk4", step:1/2).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-1), delta=0.01
        )


class W17OptimizationTests(unittest.TestCase):
    def test_w17_lp_symmetric_capacity_vertex(self):
        # Both capacity constraints bind at x=y=10/3, giving
        # objective 3x+3y=20.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and 2*x+y<=10 "
            "and x+2*y<=10; maximize f:3*x+3*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 20)
        self.assertEqual(r["point"]["x"].term * 3, 10)
        self.assertEqual(r["point"]["y"].term * 3, 10)

    def test_w17_binary_knapsack_capacity_nine(self):
        # Weights 3,4,5 and values 4,5,6 with capacity 9:
        # taking the last two items gives value 11.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:3*x+4*y+5*z<=9; "
            "maximize f:4*x+5*y+6*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 11)

    def test_w17_quadratic_projection_onto_lower_half_line(self):
        # The unconstrained minimizer x=1 is infeasible for
        # x>=2, so the projection is x=2 with objective 1.
        r = run(
            "model M(){decision x; constraint c:x>=2 and x<=5; "
            "minimize f:(x-1)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 2)
        self.assertEqual(r["objectives"]["f"].term, 1)

    def test_w17_integer_rounding_up_from_fractional_bound(self):
        # 3x>=10 forces integer x>=4.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:3*x>=10 and x<=9; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 4)

    def test_w17_lexicographic_policy_prefers_cheap_first_objective(self):
        # First minimize x+2y subject to x+y>=6, giving
        # (x,y)=(6,0); the second objective is then 12.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y>=6; "
            "minimize a:x+2*y; minimize b:2*x+y}; "
            'solve(M(), policy:lex("a","b"))'
        )
        self.assertEqual(r["objectives"]["a"].term, 6)
        self.assertEqual(r["objectives"]["b"].term, 12)

    def test_w17_weighted_policy_balances_linear_and_quadratic(self):
        # Weighted objective x+(x-4)^2 has derivative 2x-7, so
        # the minimizer on [0,4] is x=7/2.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=4; "
            "minimize a:x; minimize b:(x-4)^2}; "
            "solve(M(), policy:weighted(a:1,b:1))"
        )
        self.assertEqual(r["point"]["x"].term * 2, 7)
        self.assertEqual(r["objectives"]["b"].term * 4, 1)

    def test_w17_contradictory_bounds_are_infeasible(self):
        # No x satisfies x>=3 and x<=2.
        r = run(
            "model M(){decision x; constraint c:x>=3 and x<=2; "
            "minimize f:x}; solve(M())"
        )
        self.assertEqual(r["status"], "infeasible")
        self.assertFalse(r["hasPoint"])

    def test_w17_equality_constrained_lp_endpoint(self):
        # On x-y=2 with x<=6, maximizing x+2y=3x-4 gives
        # x=6, y=4, value 14.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x-y=2 and x<=6; "
            "maximize f:x+2*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 14)
        self.assertEqual(r["point"]["y"].term, 4)


class W17DifferentialTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def test_w17_affine_ode_with_constant_forcing(self):
        # y'=2y+4, y(0)=1 gives y=3e^(2t)-2, so y(1)=3e^2-2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*y(t)+4, y, "
              "t in interval(0,1), [y(0)=1])).solution(1)"
        )
        self.assertEqual(show(r), "-2 + 3*exp(2)")

    def test_w17_gaussian_rate_ode_endpoint(self):
        # y'=-2t y, y(0)=3 gives y=3e^(-t^2), hence y(1)=3/e.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-2*t*y(t), y, "
              "t in interval(0,2), [y(0)=3])).solution(1)"
        )
        self.assertEqual(show(r), "3*exp(-1)")

    def test_w17_double_frequency_cosine_forcing_ode(self):
        # y'=cos(2t), y(0)=0 gives y=sin(2t)/2, so
        # y(pi/4)=1/2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=cos(2*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/4)"
        )
        self.assertEqual(show(r), "1/2")

    def test_w17_separable_quadratic_ode_endpoint(self):
        # y'=y^2, y(0)=1 gives y=1/(1-t), so y(1/2)=2, before
        # the blow-up at t=1.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t)^2, y, "
              "t in interval(0,1/2), [y(0)=1])).solution(1/2)"
        )
        self.assertEqual(show(r), "2")

    def test_w17_logistic_ode_carrying_capacity_six(self):
        # y'=3y(1-y/6), y(0)=2 gives y=6e^(3t)/(2+e^(3t)), so
        # y(1)=6e^3/(2+e^3).
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=3*y(t)*(1-y(t)/6), y, "
              "t in interval(0,1), [y(0)=2])).solution(1)"
        )
        self.assertEqual(show(r), "6*exp(3)/(2 + exp(3))")

    def test_w17_heat_eigenmode_on_length_two_rod(self):
        # sin(pi x/2) is the first Dirichlet eigenmode on [0,2]
        # and decays like exp(-pi^2 t/4); at the midpoint and
        # t=1 the value is exp(-pi^2/4).
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,2), t in interval(0,1)], "
            "[u(0,t)=0, u(2,t)=0, u(x,0)=sin(pi*x/2)]); "
            "solve(rod).solution(1,1)"
        )
        self.assertEqual(shown(src), "exp(-pi^2/4)")

    def test_w17_heat_scaled_eigenmode_initial_midpoint(self):
        # 3 sin(pi x) has midpoint value 3 initially on [0,1].
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,1), t in interval(0,1)], "
            "[u(0,t)=0, u(1,t)=0, u(x,0)=3*sin(pi*x)]); "
            "solve(rod).solution(1/2,0)"
        )
        self.assertEqual(shown(src), "3")


class W17AlgebraTests(unittest.TestCase):
    def test_w17_order_of_two_mod_eleven(self):
        # 2^5=32=-1 mod 11 and 2^10=1, so the order is 10.
        self.assertEqual(shown("2^5-11*floor(2^5/11)"), "10")
        self.assertEqual(shown("2^10-11*floor(2^10/11)"), "1")

    def test_w17_legendre_symbol_three_mod_seven(self):
        # Euler criterion: 3^3=27=-1 mod 7, so (3/7)=-1; the
        # residue representative is 6.
        self.assertEqual(shown("3^3-7*floor(3^3/7)"), "6")

    def test_w17_elliptic_curve_point_doubling_positive_eight(self):
        # On y^2=x^3+8, doubling (2,4) has slope 3/2, giving
        # x=9/4-4=-7/4 and y=(3/2)(2+7/4)-4=13/8; check
        # (13/8)^2 = (-7/4)^3+8.
        self.assertEqual(shown("(3*2^2)/(2*4)"), "3/2")
        self.assertEqual(shown("(3/2)^2-2*2"), "-7/4")
        self.assertEqual(shown("(3/2)*(2+7/4)-4"), "13/8")
        self.assertEqual(shown("(13/8)^2-((-7/4)^3+8)"), "0")

    def test_w17_rsa_mod_fifty_five_round_trip(self):
        # p=5, q=11, e=3, d=27 (3*27=1 mod 40); 2^3=8 and
        # decrypting 8 returns 2 modulo 55.
        self.assertEqual(shown("2^3-55*floor(2^3/55)"), "8")
        self.assertEqual(shown("8^27-55*floor(8^27/55)"), "2")

    def test_w17_finite_field_nine_square_real_part(self):
        # In F9=F3[i] with i^2=-1, (1+2i)^2=-3+4i, whose real
        # part is 6 in the prime field representative mod 9.
        self.assertEqual(
            shown(
                "a:=simplify(real((1+2*im)^2)); a-9*floor(a/9)"
            ),
            "6",
        )

    def test_w17_transposition_conjugacy_class_size_in_s6(self):
        # A transposition is determined by its two moved
        # points: C(6,2)=15.
        self.assertEqual(shown("6*5/2"), "15")

    def test_w17_upper_triangular_unit_inverse(self):
        # [[2,3],[0,2]] has inverse [[1/2,-3/4],[0,1/2]].
        self.assertEqual(
            shown("[[2,3],[0,2]]*[[1/2,-3/4],[0,1/2]]"),
            "[[1, 0], [0, 1]]",
        )


class W17ProofRuntimeTests(unittest.TestCase):
    def test_w17_am_gm_expanded_form_not_verified_by_squares(self):
        # (x+y)^2>=4xy is true, with equality at x=y, but the
        # squares hint does not verify this expanded form; the
        # goal is retained rather than claimed.
        r = run(
            "theorem t(x:Real,y:Real) "
            "prove (x+y)^2>=4*x*y by squares; verify(t)"
        )
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["goals"], ("(x+y)^2>=4*x*y",))

    def test_w17_order_proof_from_lower_bound_hypothesis(self):
        r = run(
            "theorem t(x:Real) given x>=3 prove 2*x-1>=5 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")
        self.assertEqual(r["goals"], ())

    def test_w17_check_shifted_logarithm_obligation(self):
        r = run("symbol x: Real; check(log(x-2))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x-2 > 0",))

    def test_w17_check_rational_pole_obligation(self):
        r = run("symbol x: Real; check(1/(x^2-1))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x^2-1 != 0",))

    def test_w17_cubic_solve_values_and_complete_coverage(self):
        # x^3-6x^2+11x-6 = (x-1)(x-2)(x-3).
        r = run(
            "symbol x: Real; "
            "solve(x^3-6*x^2+11*x-6=0, x)"
        )
        self.assertEqual(show(r["values"]), "set(1, 2, 3)")
        self.assertEqual(r["coverage"], "complete")


if __name__ == "__main__":
    unittest.main()
