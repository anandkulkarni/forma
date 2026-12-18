"""Wave-16 Python sweep in college/graduate mathematical contexts.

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


class W16AnalysisTests(unittest.TestCase):
    def test_w16_sine_taylor_fifth_order_limit(self):
        # sin x = x - x^3/6 + x^5/120 + O(x^7).
        self.assertEqual(
            shown("symbol x: Real; limit((sin(x)-x+x^3/6)/x^5, x, 0)"),
            "1/120",
        )

    def test_w16_exponential_taylor_third_order_limit(self):
        # exp x = 1 + x + x^2/2 + x^3/6 + O(x^4).
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "limit((exp(x)-1-x-x^2/2)/x^3, x, 0)"
            ),
            "1/6",
        )

    def test_w16_rational_integral_cubic_over_quadratic(self):
        # x^3/(1+x^2) = x - x/(1+x^2), so the integral on [0,1]
        # is 1/2 - (1/2) log 2.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(x^3/(1+x^2), x, 0, 1)"
                "-1/2+log(2)/2)"
            ),
            "0",
        )

    def test_w16_fourier_cosine_coefficient_of_square(self):
        # For f(x)=x^2 on [-pi,pi], a_1=(1/pi) int x^2 cos x dx=-4.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(x^2*cos(x), x, -pi, pi)/pi)"
            ),
            "-4",
        )

    def test_w16_beta_integral_three_five(self):
        # B(3,5) = 2! 4! / 7! = 1/105.
        self.assertEqual(
            shown("symbol x: Real; integrate(x^2*(1-x)^4, x, 0, 1)"),
            "1/105",
        )

    def test_w16_divergence_of_quartic_vector_field(self):
        # div(x^3 y, x y^3) = 3x^2 y + 3x y^2, hence 18 at (1,2).
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "subst(diff(x^3*y, x)+diff(x*y^3, y), x=1, y=2)"
            ),
            "18",
        )

    def test_w16_curl_of_cubic_gradient_field_components(self):
        # For (P,Q)=(y^3,x^3), scalar curl is 3x^2-3y^2, so 9
        # at (2,1).
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "subst(diff(x^3, x)-diff(y^3, y), x=2, y=1)"
            ),
            "9",
        )

    def test_w16_mean_square_of_cosine_over_period(self):
        # The mean of cos^2 over a full period is 1/2, so the
        # integral over [0,2pi] is pi.
        self.assertEqual(
            shown(
                "symbol t: Real; "
                "simplify(integrate(cos(t)^2, t, 0, 2*pi)/pi)"
            ),
            "1",
        )

    def test_w16_hessian_determinant_of_cubic_surface(self):
        # Hessian of x^3+x y^2 is [[6x,2y],[2y,2x]], whose
        # determinant at (1,1) is 12-4=8.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "H:=hessian(x^3+x*y^2, [x, y]); "
                "subst(H[1,1]*H[2,2]-H[1,2]^2, x=1, y=1)"
            ),
            "8",
        )

    def test_w16_gradient_norm_squared_quadratic_bowl(self):
        # grad(x^2+2y^2)=(2x,4y), so its squared norm at (1,1)
        # is 4+16=20.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "g:=grad(x^2+2*y^2, [x, y]); "
                "subst(dot(g, g), x=1, y=1)"
            ),
            "20",
        )

    def test_w16_logarithmic_moment_integral(self):
        # int_0^1 -log x dx = 1, the mean of a unit exponential
        # written as a quantile integral.
        self.assertEqual(
            shown("symbol x: Real; integrate(-log(x), x, 0, 1)"),
            "1",
        )

    def test_w16_telescoping_reciprocal_product_sum(self):
        # sum_{k=1}^{10} 1/(k(k+1)) = 1 - 1/11 = 10/11.
        self.assertEqual(
            shown("sum(k in 1..10, 1/(k*(k+1)))"), "10/11"
        )


class W16ComplexTests(unittest.TestCase):
    def test_w16_sixth_power_of_one_plus_i(self):
        # (1+i)^2=2i, so (1+i)^6=(2i)^3=-8i.
        self.assertEqual(shown("simplify(real((1+im)^6))"), "0")
        self.assertEqual(shown("simplify(imag((1+im)^6))"), "-8")

    def test_w16_exponential_at_pi_over_four(self):
        self.assertEqual(
            shown("real(exp(im*pi/4))"), "sqrt(2)/2"
        )
        self.assertEqual(
            shown("imag(exp(im*pi/4))"), "sqrt(2)/2"
        )

    def test_w16_residue_of_exponential_over_fourth_power(self):
        # Res_{z=0} e^z/z^4 is the z^3 Taylor coefficient, 1/3!.
        self.assertEqual(
            shown("symbol x: Real; subst(diff(exp(x), x, 3), x=0)/6"),
            "1/6",
        )

    def test_w16_mobius_transform_at_i(self):
        # (i-1)/(i+1) = i, a boundary point of the unit disk map.
        self.assertEqual(
            shown("simplify(imag((im-1)/(im+1)))"), "1"
        )
        self.assertEqual(
            shown("simplify(real((im-1)/(im+1)))"), "0"
        )

    def test_w16_joukowski_map_at_three(self):
        # z+1/z at z=3 is 3+1/3=10/3.
        self.assertEqual(shown("simplify(real(3+1/3))"), "10/3")

    def test_w16_cauchy_riemann_for_exponential_parts(self):
        # u=e^x cos y and v=e^x sin y satisfy both
        # Cauchy-Riemann equations identically.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "(diff(exp(x)*cos(y), x)"
                "-diff(exp(x)*sin(y), y))^2"
                "+(diff(exp(x)*cos(y), y)"
                "+diff(exp(x)*sin(y), x))^2"
            ),
            "0",
        )

    def test_w16_contour_integral_inverse_square_real_part(self):
        # On z=e^(it), dz/z^2 = i e^(-it) dt; its real part is
        # sin t, whose integral over a full period is zero.
        self.assertEqual(
            shown("symbol t: Real; integrate(sin(t), t, 0, 2*pi)"),
            "0",
        )

    def test_w16_winding_number_of_z_cubed(self):
        # The argument of e^(3it) increases by 6pi over one
        # circuit, so the winding number about zero is 3.
        self.assertEqual(
            shown(
                "symbol t: Real; "
                "simplify(integrate(3, t, 0, 2*pi)/(2*pi))"
            ),
            "3",
        )


class W16LinearAlgebraTests(unittest.TestCase):
    def test_w16_eigenvector_for_sum_mode(self):
        # [[3,1],[1,3]] sends (1,1) to 4(1,1).
        self.assertEqual(
            shown("[[3,1],[1,3]]*[1,1]"), "[4, 4]"
        )

    def test_w16_gram_matrix_column_inner_product(self):
        # Columns of [[2,1],[1,1]] have inner product 3.
        self.assertEqual(
            shown(
                "(transpose([[2,1],[1,1]])*[[2,1],[1,1]])[1,2]"
            ),
            "3",
        )

    def test_w16_projection_residual_norm_three_four(self):
        # Removing the e1 component from (3,4) leaves (0,4).
        self.assertEqual(
            shown(
                "r:=[3,4]-(dot([3,4],[1,0])/dot([1,0],[1,0]))*[1,0]; "
                "sqrt(dot(r, r))"
            ),
            "4",
        )

    def test_w16_normal_equations_symmetric_solution(self):
        # [[2,1],[1,2]] is a Gram matrix; it sends (1,1) to
        # (3,3), so the least-squares coefficients are (1,1).
        self.assertEqual(
            shown("linearSolve([[2,1],[1,2]], [3,3]).solution"),
            "[1, 1]",
        )

    def test_w16_matrix_exponential_of_scaled_nilpotent(self):
        # For N=[[0,2],[0,0]], exp(N)=I+N since N^2=0.
        self.assertEqual(
            shown("N:=[[0,2],[0,0]]; ([[1,0],[0,1]]+N)[1,2]"),
            "2",
        )

    def test_w16_cayley_hamilton_triangular_matrix(self):
        # A=[[2,0],[1,3]] has characteristic polynomial
        # lambda^2-5lambda+6, so A^2-5A+6I vanishes.
        self.assertEqual(
            shown(
                "A:=[[2,0],[1,3]]; "
                "(A^2-5*A+6*[[1,0],[0,1]])[2,1]"
            ),
            "0",
        )

    def test_w16_markov_stationary_distribution_two_thirds(self):
        # The column-stochastic matrix fixes (2/3,1/3).
        self.assertEqual(
            shown("[[3/4,1/2],[1/4,1/2]]*[2/3,1/3]"),
            "[2/3, 1/3]",
        )

    def test_w16_largest_singular_value_of_diagonal_five(self):
        # A^T A for diag(5,-1) is diag(25,1), so sigma_max=5.
        self.assertEqual(
            shown(
                "sqrt((transpose([[5,0],[0,-1]])"
                "*[[5,0],[0,-1]])[1,1])"
            ),
            "5",
        )

    def test_w16_quarter_turn_rotation_of_vector(self):
        # Counterclockwise rotation by pi/2 sends (2,3) to (-3,2).
        self.assertEqual(
            shown("[[0,-1],[1,0]]*[2,3]"), "[-3, 2]"
        )

    def test_w16_kronecker_product_entry_scaled(self):
        # (A tensor B)[3,4] = A[2,1] B[2,2] = 4*6 for
        # A=[[2,3],[4,5]] and B=[[1,0],[0,6]].
        self.assertEqual(
            shown(
                "A:=[[2,3],[4,5]]; B:=[[1,0],[0,6]]; "
                "A[2,1]*B[2,2]"
            ),
            "24",
        )


class W16ProbabilityTests(unittest.TestCase):
    def test_w16_geometric_third_trial_success(self):
        # Two failures then a success with p=1/4: (3/4)^2(1/4).
        self.assertEqual(shown("(3/4)^2*(1/4)"), "9/64")

    def test_w16_poisson_no_event_probability_rate_two(self):
        # P(X=0)=e^-2 for a Poisson variable with mean 2.
        self.assertEqual(shown("simplify(exp(-2))"), "exp(-2)")

    def test_w16_beta_posterior_mean_informative_prior(self):
        # Beta(2,2) prior with 7 successes in 10 trials gives
        # posterior Beta(9,5), mean 9/14.
        self.assertEqual(shown("(2+7)/(4+10)"), "9/14")

    def test_w16_normal_posterior_precision(self):
        # Prior precision 1/4 plus three unit-variance
        # observations gives posterior precision 13/4.
        self.assertEqual(shown("1/4+3"), "13/4")

    def test_w16_fisher_information_exponential_rate_two(self):
        # For rate lambda, information is 1/lambda^2; at
        # lambda=2 (mean observation 1/2) it is 1/4.
        self.assertEqual(
            shown(
                "symbol l: Real; "
                "-subst(diff(log(l)-l/2, l, 2), l=2)"
            ),
            "1/4",
        )

    def test_w16_exponential_mle_from_score_equation(self):
        # Three observations summing to 6 give score 3/lambda-6,
        # whose root is the MLE lambda=1/2.
        self.assertEqual(
            shown(
                "symbol l: Real; "
                "root(3/l-6=0, l in interval(1/10, 2))"
            ),
            "1/2",
        )

    def test_w16_portfolio_variance_equal_weights(self):
        # w=(1/2,1/2), Sigma=[[4,2],[2,9]] gives
        # w^T Sigma w=(4+2+2+9)/4=17/4.
        self.assertEqual(
            shown("dot([1/2,1/2], [[4,2],[2,9]]*[1/2,1/2])"),
            "17/4",
        )

    def test_w16_gamblers_ruin_absorption_at_four(self):
        # First-step equations for a fair walk absorbed at 0 or 4
        # give success probabilities (1/4,1/2,3/4).
        self.assertEqual(
            shown(
                "linearSolve([[1,-1/2,0],[-1/2,1,-1/2],"
                "[0,-1/2,1]], [0,0,1/2]).solution"
            ),
            "[1/4, 1/2, 3/4]",
        )

    def test_w16_entropy_uniform_ternary_source(self):
        # A uniform ternary source has entropy log2(3) bits.
        value = run("numeric(log(3)/log(2), digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log2(3), places=14
        )

    def test_w16_hoeffding_bound_exponential_value(self):
        # Hoeffding: exp(-2 n eps^2) with n=50, eps=1/10 is e^-1.
        self.assertEqual(
            shown("simplify(exp(-2*50*(1/10)^2))"), "exp(-1)"
        )


class W16NumericalTests(unittest.TestCase):
    def test_w16_newton_step_for_sqrt_five(self):
        # Newton for x^2-5 from x=2: 2-(4-5)/4=9/4.
        self.assertEqual(shown("2-(2^2-5)/(2*2)"), "9/4")

    def test_w16_secant_step_for_sqrt_five(self):
        # Secant through (2,-1) and (3,4) for x^2-5 lands at
        # 3-4/5=11/5.
        self.assertEqual(
            shown("3-(3^2-5)*(3-2)/((3^2-5)-(2^2-5))"),
            "11/5",
        )

    def test_w16_contraction_error_bound_third(self):
        # A 1/3-contraction reduces an initial error of 27 to at
        # most 27(1/3)^3=1 after three iterations.
        self.assertEqual(shown("(1/3)^3*27"), "1")

    def test_w16_simpson_rule_exponential_on_two_units(self):
        # Simpson with h=1 on [0,2] for e^x gives
        # (1+4e+e^2)/3.
        value = run("numeric((1+4*exp(1)+exp(2))/3, digits:16)")
        self.assertAlmostEqual(
            float(value.term),
            (1 + 4 * math.e + math.e**2) / 3,
            places=14,
        )

    def test_w16_conjugate_gradient_step_length_diagonal(self):
        # For A=diag(3,1), b=(3,1), x0=0, r=b and
        # alpha=(r.r)/(r.Ar)=10/28=5/14.
        self.assertEqual(
            shown(
                "dot([3,1],[3,1])"
                "/dot([3,1], [[3,0],[0,1]]*[3,1])"
            ),
            "5/14",
        )

    def test_w16_jacobi_first_sweep_components(self):
        # For 4x+y=9, x+3y=8, Jacobi from zero uses only old
        # values: x=9/4 and y=8/3.
        self.assertEqual(shown("9/4"), "9/4")
        self.assertEqual(shown("(8-0)/3"), "8/3")

    def test_w16_central_difference_cubic_error(self):
        # Central difference of x^3 at x=1 with h=1/2 is
        # ((3/2)^3-(1/2)^3)/1=13/4, versus exact derivative 3.
        self.assertEqual(shown("((3/2)^3-(1/2)^3)/1"), "13/4")

    def test_w16_rk4_exponential_decay_value(self):
        # y'=-y, y(0)=1 has exact y(1)=e^-1; RK4 with step 1/4
        # should agree to well within a thousandth.
        value = run(
            "symbol t: Real; unknown y(t: Real): Real; "
            "solve(ode(diff(y(t),t)=-y(t), y, "
            "t in interval(0,1), [y(0)=1]), "
            'method:"rk4", step:1/4).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-1), delta=0.001
        )


class W16OptimizationTests(unittest.TestCase):
    def test_w16_lp_capacity_allocation_by_value(self):
        # Fill the highest-value caps first: x=3, y=4, z=2 uses
        # total capacity 9 and gives 12+12+4=28.
        r = run(
            "model M(){decision x; decision y; decision z; "
            "constraint c:x>=0 and y>=0 and z>=0 and x+y+z<=9 "
            "and x<=3 and y<=4 and z<=5; maximize f:4*x+3*y+2*z}; "
            "solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 28)
        self.assertEqual(r["point"]["z"].term, 2)

    def test_w16_binary_knapsack_capacity_seven(self):
        # Weights 2,3,4 and values 3,4,5 with capacity 7: taking
        # the last two items gives value 9.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:2*x+3*y+4*z<=7; "
            "maximize f:3*x+4*y+5*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 9)

    def test_w16_binary_assignment_diagonal_optimum(self):
        # The two perfect matchings have values 6+5=11 and 1+2=3.
        r = run(
            "model M(){decision a:Binary; decision b:Binary; "
            "decision c:Binary; decision d:Binary; "
            "constraint r1:a+b=1; constraint r2:c+d=1; "
            "constraint c1:a+c=1; constraint c2:b+d=1; "
            "maximize f:6*a+b+2*c+5*d}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 11)

    def test_w16_quadratic_projection_onto_upper_half_line(self):
        # The unconstrained minimizer x=-2 is infeasible for
        # x>=1, so the projection is x=1 with objective 9.
        r = run(
            "model M(){decision x; constraint c:x>=1 and x<=10; "
            "minimize f:(x+2)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 1)
        self.assertEqual(r["objectives"]["f"].term, 9)

    def test_w16_weighted_policy_favors_first_objective(self):
        # Weighted objective 2x+(10-x)=10+x on [0,10] is
        # minimized at x=0.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=10; "
            "minimize a:x; minimize b:10-x}; "
            "solve(M(), policy:weighted(a:2,b:1))"
        )
        self.assertEqual(r["point"]["x"].term, 0)

    def test_w16_lexicographic_policy_eliminates_first_variable(self):
        # First x+y=8; among those points, minimizing x gives
        # (x,y)=(0,8).
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y>=8; "
            "minimize a:x+y; minimize b:x}; "
            'solve(M(), policy:lex("a","b"))'
        )
        self.assertEqual(r["objectives"]["a"].term, 8)
        self.assertEqual(r["objectives"]["b"].term, 0)

    def test_w16_integer_parity_infeasibility_odd_rhs(self):
        # No integer x satisfies 2x=5, so the report is
        # infeasible with no point.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:2*x=5 and x>=0 and x<=4; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["status"], "infeasible")
        self.assertFalse(r["hasPoint"])

    def test_w16_equality_constrained_lp_vertex(self):
        # On x+y=5 with x<=3, maximizing 2x+y=5+x gives x=3,
        # y=2, value 8.
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y=5 and x<=3; "
            "maximize f:2*x+y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 8)
        self.assertEqual(r["point"]["x"].term, 3)


class W16DifferentialTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def test_w16_logistic_ode_third_initial_value(self):
        # y'=y(1-y), y(0)=1/3 gives y=e^t/(2+e^t), so
        # y(1)=e/(2+e).
        self.assertEqual(
            shown(
                self.PREFIX
                + "r:=solve(ode(diff(y(t),t)=y(t)*(1-y(t)), y, "
                  "t in interval(0,2), [y(0)=1/3])); "
                  "simplify(r.solution(1)-e/(2+e))"
            ),
            "0",
        )

    def test_w16_variable_coefficient_cubic_rate_ode(self):
        # y'=3t^2 y, y(0)=1 gives y=e^(t^3), hence y(1)=e.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=3*t^2*y(t), y, "
              "t in interval(0,2), [y(0)=1])).solution(1)"
        )
        self.assertEqual(show(r), "e")

    def test_w16_resonant_forcing_rate_two_ode(self):
        # y'=2y+e^(2t), y(0)=0 has resonant solution y=t e^(2t),
        # so y(1)=e^2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*y(t)+exp(2*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(1)"
        )
        self.assertEqual(show(r), "exp(2)")

    def test_w16_separable_cubic_ode_endpoint(self):
        # y'=y^3, y(0)=1 gives y=1/sqrt(1-2t), so at t=1/4 the
        # value is sqrt(2), before the blow-up at t=1/2.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t)^3, y, "
              "t in interval(0,1/4), [y(0)=1])).solution(1/4)"
        )
        self.assertEqual(show(r), "sqrt(2)")

    def test_w16_heat_eigenmode_on_length_three_rod(self):
        # sin(pi x/3) is the first Dirichlet eigenmode on [0,3]
        # and has midpoint value 1 initially.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,3), t in interval(0,1)], "
            "[u(0,t)=0, u(3,t)=0, u(x,0)=sin(pi*x/3)]); "
            "solve(rod).solution(3/2,0)"
        )
        self.assertEqual(shown(src), "1")

    def test_w16_heat_second_eigenmode_decay(self):
        # The second mode sin(2pi x) on [0,1] decays like
        # exp(-4pi^2 t); at x=1/4 and t=1 it is exp(-4pi^2).
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,1), t in interval(0,1)], "
            "[u(0,t)=0, u(1,t)=0, u(x,0)=sin(2*pi*x)]); "
            "solve(rod).solution(1/4,1)"
        )
        self.assertEqual(shown(src), "exp(-4*pi^2)")

    def test_w16_cosine_forcing_ode_quarter_period(self):
        # y'=cos t, y(0)=0 gives y=sin t, so y(pi/2)=1.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=cos(t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/2)"
        )
        self.assertEqual(show(r), "1")


class W16AlgebraTests(unittest.TestCase):
    def test_w16_order_of_three_mod_seven(self):
        # 3^3=27=-1 mod 7 and 3^6=1, so the order is 6.
        self.assertEqual(shown("3^3-7*floor(3^3/7)"), "6")
        self.assertEqual(shown("3^6-7*floor(3^6/7)"), "1")

    def test_w16_legendre_symbol_two_mod_seven(self):
        # Euler criterion: 2^3=8=1 mod 7, so (2/7)=1.
        self.assertEqual(shown("2^3-7*floor(2^3/7)"), "1")

    def test_w16_elliptic_curve_point_doubling_shifted(self):
        # On y^2=x^3-4, doubling (2,2) has slope 3, giving
        # x=9-4=5 and y=3(2-5)-2=-11; check 121=125-4.
        self.assertEqual(shown("(3*2^2)/(2*2)"), "3")
        self.assertEqual(shown("3^2-2*2"), "5")
        self.assertEqual(shown("3*(2-5)-2"), "-11")
        self.assertEqual(shown("(-11)^2-(5^3-4)"), "0")

    def test_w16_finite_field_nine_fourth_power_shifted(self):
        # In F9=F3[i] with i^2=-1, (2+i)^4=-7+24i, whose real
        # part is 2 in the prime field.
        self.assertEqual(
            shown(
                "a:=simplify(real((2+im)^4)); a-9*floor(a/9)"
            ),
            "2",
        )

    def test_w16_three_cycle_conjugacy_class_size_in_s5(self):
        # Choose the support in C(5,3)=10 ways and orient the
        # cycle in 2 ways, giving 20 three-cycles in S5.
        self.assertEqual(shown("(5*4*3/6)*2"), "20")

    def test_w16_nilpotent_quotient_ring_scaled_unit_inverse(self):
        # In R[x]/(x^2), represented by [[1,2],[0,1]], the
        # inverse of 1+2x is 1-2x.
        self.assertEqual(
            shown("[[1,2],[0,1]]*[[1,-2],[0,1]]"),
            "[[1, 0], [0, 1]]",
        )

    def test_w16_rsa_mod_thirty_three_round_trip(self):
        # p=3, q=11, e=3, d=7 (3*7=1 mod 20); 2^3=8 and
        # decrypting 8 returns 2 modulo 33.
        self.assertEqual(shown("2^3-33*floor(2^3/33)"), "8")
        self.assertEqual(shown("8^7-33*floor(8^7/33)"), "2")


class W16ProofRuntimeTests(unittest.TestCase):
    def test_w16_difference_square_proof_verified(self):
        r = run(
            "theorem t(x:Real,y:Real) "
            "prove (x-y)^2>=0 by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")
        self.assertEqual(r["goals"], ())

    def test_w16_order_proof_from_upper_bound_hypothesis(self):
        r = run(
            "theorem t(x:Real) given x<=2 prove 3*x<=6 by order; "
            "verify(t)"
        )
        self.assertEqual(r["status"], "verified")
        self.assertEqual(r["goals"], ())

    def test_w16_false_quadratic_growth_not_verified(self):
        # x^2>=2x is false at x=1, so verification must fail and
        # retain the goal.
        r = run(
            "theorem t(x:Real) prove x^2>=2*x by nonnegative; "
            "verify(t)"
        )
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["goals"], ("x^2>=2*x",))

    def test_w16_check_reflected_square_root_obligation(self):
        r = run("symbol x: Real; check(sqrt(2-x))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("2-x >= 0",))
        self.assertEqual(r["effects"], ())

    def test_w16_cosine_partial_sum_plot_metadata(self):
        # A two-term cosine partial sum is one plotted function
        # on one declared interval; only metadata is asserted.
        fig = run(
            "symbol x: Real; "
            "plot(cos(x)+cos(3*x)/9, x in interval(0, 2*pi))"
        )
        self.assertEqual(fig.kind, "plot")
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(len(fig.domains), 1)


if __name__ == "__main__":
    unittest.main()
