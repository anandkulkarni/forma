"""Wave-15 Python sweep in college/graduate mathematical contexts.

Expected values are hand-derived from standard university material, not
copied from Forma output.  Background sources (college/graduate only):
MIT OpenCourseWare 18.100A Real Analysis, 18.04 Complex Variables,
18.06 Linear Algebra, 18.05 Probability/Statistics, 18.335J Numerical
Methods, 6.251J Mathematical Programming, 18.03 Differential Equations,
18.701 Algebra, 18.783 Elliptic Curves, and 18.102 Functional Analysis
(https://ocw.mit.edu/); NIST Digital Library of Mathematical Functions
(https://dlmf.nist.gov/); OpenStax Calculus and University Physics
(https://openstax.org/).  Where Forma reports a limitation honestly, the
test asserts that report instead of inventing a success.
"""

import math
import unittest

from forma.runtime import Session
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def run(src, **kwargs):
    return Session(**kwargs).submit(src)


class W15AnalysisTests(unittest.TestCase):
    def test_w15_cosine_taylor_fourth_order_limit(self):
        # cos x = 1 - x^2/2 + x^4/24 + O(x^6).
        self.assertEqual(
            shown("symbol x: Real; limit((cos(x)-1+x^2/2)/x^4, x, 0)"),
            "1/24",
        )

    def test_w15_logarithm_taylor_third_order_limit(self):
        # log(1+x) = x - x^2/2 + x^3/3 + O(x^4).
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "limit((log(1+x)-x+x^2/2)/x^3, x, 0)"
            ),
            "1/3",
        )

    def test_w15_inverse_hyperbolic_sine_derivative_at_zero(self):
        # arsinh x = log(x+sqrt(x^2+1)), derivative 1/sqrt(x^2+1).
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "subst(diff(log(x+sqrt(x^2+1)), x), x=0)"
            ),
            "1",
        )

    def test_w15_rational_integral_logarithmic_value(self):
        # int_0^1 x/(1+x^2) dx = (1/2) log 2.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(x/(1+x^2), x, 0, 1)-log(2)/2)"
            ),
            "0",
        )

    def test_w15_fourier_sine_coefficient_of_identity(self):
        # For f(x)=x on [-pi,pi], b_1=(1/pi) int x sin x dx = 2.
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(x*sin(x), x, -pi, pi)/pi)"
            ),
            "2",
        )

    def test_w15_beta_integral_polynomial(self):
        # B(3,3) = int_0^1 x^2(1-x)^2 dx = 2!2!/5! = 1/30.
        self.assertEqual(
            shown("symbol x: Real; integrate(x^2*(1-x)^2, x, 0, 1)"),
            "1/30",
        )

    def test_w15_divergence_of_cubic_vector_field(self):
        # div(x^2 y, x y^2) = 2xy+2xy = 4xy, hence 24 at (2,3).
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "subst(diff(x^2*y, x)+diff(x*y^2, y), x=2, y=3)"
            ),
            "24",
        )

    def test_w15_curl_of_angle_field_away_from_origin(self):
        # The angle field (-y/(x^2+y^2), x/(x^2+y^2)) is irrotational
        # away from the origin; evaluate its scalar curl at (1,0).
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "subst(diff(x/(x^2+y^2), x)"
                "-diff(-y/(x^2+y^2), y), x=1, y=0)"
            ),
            "0",
        )

    def test_w15_ellipse_area_by_greens_theorem(self):
        # For (2 cos t, 3 sin t), (1/2)(x y'-y x') = 3, so the
        # enclosed area is int_0^(2pi) 3 dt = 6pi.
        self.assertEqual(
            shown("symbol t: Real; simplify(integrate(3, t, 0, 2*pi)/pi)"),
            "6",
        )

    def test_w15_hessian_determinant_second_derivative_test(self):
        # Hessian of x^2+xy+y^2 is [[2,1],[1,2]], determinant 3.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "H:=hessian(x^2+x*y+y^2, [x, y]); "
                "H[1,1]*H[2,2]-H[1,2]^2"
            ),
            "3",
        )


class W15ComplexTests(unittest.TestCase):
    def test_w15_eighth_power_of_one_plus_i(self):
        # (1+i)^2=2i, so (1+i)^8=(2i)^4=16.
        self.assertEqual(shown("simplify(real((1+im)^8))"), "16")
        self.assertEqual(shown("simplify(imag((1+im)^8))"), "0")

    def test_w15_exponential_at_pi_over_three(self):
        self.assertEqual(shown("real(exp(im*pi/3))"), "1/2")
        self.assertEqual(shown("imag(exp(im*pi/3))"), "sqrt(3)/2")

    def test_w15_residue_of_exponential_over_cube(self):
        # Res_{z=0} e^z/z^3 is the z^2 Taylor coefficient, 1/2!.
        self.assertEqual(
            shown("symbol x: Real; subst(diff(exp(x), x, 2), x=0)/2"),
            "1/2",
        )

    def test_w15_cayley_transform_at_i(self):
        # The Cayley map (z-i)/(z+i) sends z=i to 0.
        self.assertEqual(shown("(im-im)/(im+im)"), "0")

    def test_w15_joukowski_map_at_two_i(self):
        # z+1/z at z=2i is 2i-i/2=3i/2.
        self.assertEqual(shown("simplify(imag(2*im+1/(2*im)))"), "3/2")

    def test_w15_cauchy_riemann_for_cubic_parts(self):
        # u=x^3-3xy^2 and v=3x^2y-y^3 are the parts of z^3, so both
        # Cauchy-Riemann residuals vanish identically.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "(diff(x^3-3*x*y^2, x)-diff(3*x^2*y-y^3, y))^2"
                "+(diff(x^3-3*x*y^2, y)+diff(3*x^2*y-y^3, x))^2"
            ),
            "0",
        )

    def test_w15_contour_integral_of_z_squared_real_part(self):
        # On z=e^(it), z^2 dz = i e^(3it) dt; its real part is
        # -sin(3t), whose integral over a full period is zero.
        self.assertEqual(
            shown("symbol t: Real; integrate(-sin(3*t), t, 0, 2*pi)"),
            "0",
        )

    def test_w15_winding_number_of_z_squared(self):
        # The argument of e^(2it) increases by 4pi over one circuit,
        # so the winding number about zero is 2.
        self.assertEqual(
            shown(
                "symbol t: Real; "
                "simplify(integrate(2, t, 0, 2*pi)/(2*pi))"
            ),
            "2",
        )


class W15LinearAlgebraTests(unittest.TestCase):
    def test_w15_eigenvector_residual_for_difference_mode(self):
        # [[2,1],[1,2]] fixes the difference mode (1,-1) with
        # eigenvalue 1, so A v-v is the zero vector.
        self.assertEqual(
            shown("[[2,1],[1,2]]*[1,-1]-[1,-1]"), "[0, 0]"
        )

    def test_w15_gram_matrix_off_diagonal_entry(self):
        # Columns of [[1,2],[0,1]] have inner product 2.
        self.assertEqual(
            shown(
                "(transpose([[1,2],[0,1]])*[[1,2],[0,1]])[1,2]"
            ),
            "2",
        )

    def test_w15_gram_schmidt_residual_norm(self):
        # Removing the e1 component from (1,1) leaves (0,1), norm 1;
        # this is the second diagonal entry R_22 in QR factorization.
        self.assertEqual(
            shown(
                "r:=[1,1]-(dot([1,1],[1,0])/dot([1,0],[1,0]))*[1,0]; "
                "sqrt(dot(r, r))"
            ),
            "1",
        )

    def test_w15_least_squares_normal_equations_solution(self):
        # [[5,3],[3,2]] is a Gram matrix; its inverse sends
        # (8,5) to (1,1), the least-squares coefficient vector here.
        self.assertEqual(
            shown("linearSolve([[5,3],[3,2]], [8,5]).solution"),
            "[1, 1]",
        )

    def test_w15_matrix_exponential_of_nilpotent_shift(self):
        # For the 3x3 nilpotent shift N, exp(N)=I+N+N^2/2 and the
        # (1,3) entry is 1/2.
        self.assertEqual(
            shown(
                "N:=[[0,1,0],[0,0,1],[0,0,0]]; "
                "([[1,0,0],[0,1,0],[0,0,1]]+N+(N^2)/2)[1,3]"
            ),
            "1/2",
        )

    def test_w15_cayley_hamilton_residual_entry(self):
        # A=[[1,2],[3,4]] has characteristic polynomial
        # lambda^2-5lambda-2, so A^2-5A-2I vanishes.
        self.assertEqual(
            shown(
                "A:=[[1,2],[3,4]]; "
                "(A^2-5*A-2*[[1,0],[0,1]])[1,2]"
            ),
            "0",
        )

    def test_w15_markov_chain_uniform_stationary_distribution(self):
        # The symmetric two-state transition matrix fixes (1/2,1/2).
        self.assertEqual(
            shown("[[3/4,1/4],[1/4,3/4]]*[1/2,1/2]"),
            "[1/2, 1/2]",
        )

    def test_w15_largest_singular_value_of_diagonal_matrix(self):
        # A^T A for diag(3,-2) is diag(9,4), so sigma_max=3.
        self.assertEqual(
            shown(
                "sqrt((transpose([[3,0],[0,-2]])"
                "*[[3,0],[0,-2]])[1,1])"
            ),
            "3",
        )

    def test_w15_householder_reflection_across_diagonal(self):
        # Reflection across the line y=-x sends (3,4) to (-4,-3).
        self.assertEqual(shown("[[0,-1],[-1,0]]*[3,4]"), "[-4, -3]")

    def test_w15_kronecker_product_entry(self):
        # (A tensor B)[2,4] = A[1,2] B[2,2] = 2*7 for the matrices
        # A=[[1,2],[3,4]] and B=[[0,5],[6,7]].
        self.assertEqual(
            shown(
                "A:=[[1,2],[3,4]]; B:=[[0,5],[6,7]]; A[1,2]*B[2,2]"
            ),
            "14",
        )


class W15ProbabilityTests(unittest.TestCase):
    def test_w15_negative_binomial_third_success_on_fifth_trial(self):
        # Choose which 2 of the first 4 trials succeed, then succeed:
        # C(4,2)(1/2)^5 = 3/16.
        self.assertEqual(shown("6*(1/2)^5"), "3/16")

    def test_w15_minimum_of_three_exponentials_survival(self):
        # The minimum of three unit-rate exponentials is exponential
        # with rate 3, so P(min>1)=e^-3.
        self.assertEqual(shown("simplify(exp(-3))"), "exp(-3)")

    def test_w15_fisher_information_bernoulli_quarter(self):
        # Expected negative Hessian of the Bernoulli log-likelihood
        # at p=1/4 is 1/(p(1-p))=16/3.
        self.assertEqual(
            shown(
                "symbol p: Real; "
                "-((1/4)*subst(diff(log(p), p, 2), p=1/4)"
                "+(3/4)*subst(diff(log(1-p), p, 2), p=1/4))"
            ),
            "16/3",
        )

    def test_w15_bernoulli_mle_from_score_equation(self):
        # Seven successes and three failures give score
        # 7/p-3/(1-p), whose root is the MLE p=7/10.
        self.assertEqual(
            shown(
                "symbol p: Real; "
                "root(7/p-3/(1-p)=0, p in interval(1/10, 9/10))"
            ),
            "7/10",
        )

    def test_w15_bernoulli_likelihood_ratio(self):
        # Likelihood at p=7/10 divided by likelihood at p=1/2 for
        # seven successes in ten trials.
        value = run(
            "numeric(((7/10)^7*(3/10)^3)/((1/2)^10), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (0.7**7 * 0.3**3) / 0.5**10,
            places=14,
        )

    def test_w15_portfolio_variance_quadratic_form(self):
        # w=(3/5,2/5), Sigma=[[4,1],[1,9]] gives w^T Sigma w=84/25.
        self.assertEqual(
            shown("dot([3/5,2/5], [[4,1],[1,9]]*[3/5,2/5])"),
            "84/25",
        )

    def test_w15_gamblers_ruin_absorption_probabilities(self):
        # First-step equations p1=p2/2 and p2=1/2+p1/2 for a fair
        # walk absorbed at 0 or 3 give (1/3,2/3).
        self.assertEqual(
            shown(
                "linearSolve([[1,-1/2],[-1/2,1]], [0,1/2]).solution"
            ),
            "[1/3, 2/3]",
        )

    def test_w15_binary_entropy_at_quarter(self):
        value = run(
            "numeric(-((1/4)*log(1/4)+(3/4)*log(3/4))/log(2), "
            "digits:16)"
        )
        expected = -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75))
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w15_binary_symmetric_channel_mutual_information(self):
        # With uniform input and crossover 1/4, I(X;Y)=1-H(1/4) bits.
        value = run(
            "numeric(1+((1/4)*log(1/4)+(3/4)*log(3/4))/log(2), "
            "digits:16)"
        )
        entropy = -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75))
        self.assertAlmostEqual(
            float(value.term), 1 - entropy, places=14
        )

    def test_w15_chernoff_bound_dominates_binomial_tail(self):
        # Chernoff: P(Bin(20,1/2)>=15) <= exp(-20 D(3/4||1/2)).
        value = run(
            "numeric(exp(-20*((3/4)*log(3/2)+(1/4)*log(1/2))), "
            "digits:16)"
        )
        exact_tail = (
            sum(math.comb(20, k) for k in range(15, 21)) / 2**20
        )
        bound = math.exp(
            -20 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5))
        )
        self.assertAlmostEqual(float(value.term), bound, places=14)
        self.assertGreater(float(value.term), exact_tail)


class W15NumericalTests(unittest.TestCase):
    def test_w15_newton_step_for_sqrt_three(self):
        # Newton for x^2-3 from x=2: 2-(4-3)/4=7/4.
        self.assertEqual(shown("2-(2^2-3)/(2*2)"), "7/4")

    def test_w15_secant_step_for_sqrt_three(self):
        # Secant through (1,-2) and (2,1) for x^2-3 lands at 5/3.
        self.assertEqual(
            shown("2-(2^2-3)*(2-1)/((2^2-3)-(1^2-3))"), "5/3"
        )

    def test_w15_contraction_mapping_error_bound(self):
        # A 1/2-contraction reduces an initial error of 4 to at most
        # 4(1/2)^3=1/2 after three iterations.
        self.assertEqual(shown("(1/2)^3*4"), "1/2")

    def test_w15_simpson_rule_for_exponential_integral(self):
        # Simpson on [0,1] for e^x gives (1+4e^(1/2)+e)/6.
        value = run("numeric((1+4*exp(1/2)+exp(1))/6, digits:16)")
        self.assertAlmostEqual(
            float(value.term),
            (1 + 4 * math.exp(0.5) + math.e) / 6,
            places=14,
        )

    def test_w15_rk4_for_nonlinear_blowup_equation(self):
        # y'=y^2, y(0)=1 has exact y(1/2)=2; RK4 with step 1/4
        # should already agree to within about a thousandth.
        value = run(
            "symbol t: Real; unknown y(t: Real): Real; "
            "solve(ode(diff(y(t),t)=y(t)^2, y, "
            "t in interval(0,1/2), [y(0)=1]), "
            'method:"rk4", step:1/4).solution(1/2)'
        )
        self.assertAlmostEqual(float(value.term), 2.0, delta=0.002)

    def test_w15_conjugate_gradient_first_step_length(self):
        # For A=diag(2,1), b=(2,1), x0=0, r=b and
        # alpha=(r.r)/(r.Ar)=5/9.
        self.assertEqual(
            shown(
                "dot([2,1],[2,1])"
                "/dot([2,1], [[2,0],[0,1]]*[2,1])"
            ),
            "5/9",
        )

    def test_w15_gauss_seidel_second_component_first_sweep(self):
        # For 4x+y=9, x+3y=8, Gauss-Seidel from zero gives
        # x=9/4 and then y=(8-9/4)/3=23/12.
        self.assertEqual(shown("(8-9/4)/3"), "23/12")

    def test_w15_central_second_difference_quartic_error(self):
        # Central second difference of x^4 at x=1 with h=1/2 is
        # 25/2, versus exact second derivative 12.
        self.assertEqual(
            shown("((3/2)^4-2+(1/2)^4)/(1/4)"), "25/2"
        )


class W15OptimizationTests(unittest.TestCase):
    def test_w15_lp_three_resource_allocation(self):
        # Fill the highest-value caps first: x=4, y=5, z=1 uses the
        # total capacity 10 and gives 12+10+1=23.
        r = run(
            "model M(){decision x; decision y; decision z; "
            "constraint c:x>=0 and y>=0 and z>=0 and x+y+z<=10 "
            "and x<=4 and y<=5 and z<=6; maximize f:3*x+2*y+z}; "
            "solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 23)
        self.assertEqual(r["point"]["z"].term, 1)

    def test_w15_binary_knapsack_capacity_nine(self):
        # Weights 3,4,5 and values 4,5,6 with capacity 9: taking
        # the last two items gives value 11, beating 3+4's 9.
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:3*x+4*y+5*z<=9; "
            "maximize f:4*x+5*y+6*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 11)

    def test_w15_binary_assignment_problem(self):
        # The two perfect matchings have values 5+4=9 and 1+2=3.
        r = run(
            "model M(){decision a:Binary; decision b:Binary; "
            "decision c:Binary; decision d:Binary; "
            "constraint r1:a+b=1; constraint r2:c+d=1; "
            "constraint c1:a+c=1; constraint c2:b+d=1; "
            "maximize f:5*a+b+2*c+4*d}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 9)

    def test_w15_quadratic_projection_onto_half_line(self):
        # The unconstrained minimizer x=4 is infeasible for x<=1, so
        # the projection is x=1 with objective 9.
        r = run(
            "model M(){decision x; constraint c:x<=1 and x>=-10; "
            "minimize f:(x-4)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 1)
        self.assertEqual(r["objectives"]["f"].term, 9)

    def test_w15_weighted_policy_favors_second_objective(self):
        # Weighted objective x+2(6-x)=12-x on [0,6] is minimized
        # at x=6.
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=6; "
            "minimize a:x; minimize b:6-x}; "
            "solve(M(), policy:weighted(a:1,b:2))"
        )
        self.assertEqual(r["point"]["x"].term, 6)

    def test_w15_lexicographic_policy_eliminates_second_variable(self):
        # First x+2y=6; among those points, minimizing y gives
        # (x,y)=(6,0).
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+2*y>=6; "
            "minimize a:x+2*y; minimize b:y}; "
            'solve(M(), policy:lex("a","b"))'
        )
        self.assertEqual(r["objectives"]["a"].term, 6)
        self.assertEqual(r["objectives"]["b"].term, 0)

    def test_w15_indexed_fixed_charge_production_model(self):
        # Demand 7 exceeds either single capacity (4 or 6), so both
        # lines open; use the cheaper unit-cost line as much as
        # possible: q=(1,6), cost=(5+7)+(2+6)=20.
        r = run(
            "model Supply(demand: Real) {require demand>=0; "
            "lines:=1..2; cap:=[4,6]; fixed:=[5,7]; unit:=[2,1]; "
            "decision use[i in lines]: Binary; "
            "decision q[i in lines]: Real; "
            "constraint nonnegative[i in lines]: q[i]>=0; "
            "constraint capacity[i in lines]: q[i]<=cap[i]*use[i]; "
            "constraint balance: sum(i in lines, q[i])=demand; "
            "minimize cost: sum(i in lines, "
            "fixed[i]*use[i]+unit[i]*q[i])}; solve(Supply(7))"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["cost"].term, 20)
        self.assertEqual(
            tuple(v.term for v in r["point"]["q"]), (1, 6)
        )

    def test_w15_integer_parity_infeasibility(self):
        # No integer x satisfies 2x=3, so the report is infeasible
        # with no point rather than a rounded pseudo-solution.
        r = run(
            "model M(){decision x:Int; "
            "constraint c:2*x=3 and x>=0 and x<=3; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["status"], "infeasible")
        self.assertFalse(r["hasPoint"])


class W15DifferentialTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def test_w15_logistic_ode_solution_value(self):
        # y'=y(1-y), y(0)=1/2 gives y=e^t/(1+e^t), so
        # y(1)=e/(e+1).
        self.assertEqual(
            shown(
                self.PREFIX
                + "r:=solve(ode(diff(y(t),t)=y(t)*(1-y(t)), y, "
                  "t in interval(0,2), [y(0)=1/2])); "
                  "simplify(r.solution(1)-e/(e+1))"
            ),
            "0",
        )

    def test_w15_variable_coefficient_ode_solution(self):
        # y'=2ty, y(0)=1 gives y=e^(t^2), hence y(1)=e.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2*t*y(t), y, "
              "t in interval(0,2), [y(0)=1])).solution(1)"
        )
        self.assertEqual(show(r), "e")

    def test_w15_resonant_forcing_ode_solution(self):
        # y'=y+e^t, y(0)=0 has resonant solution y=t e^t.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t)+exp(t), y, "
              "t in interval(0,2), [y(0)=0])).solution(1)"
        )
        self.assertEqual(show(r), "e")

    def test_w15_separable_ode_finite_time_blowup_endpoint(self):
        # y'=y^2, y(0)=1 gives y=1/(1-t), so y(1/2)=2 before the
        # blow-up time t=1.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t)^2, y, "
              "t in interval(0,1/2), [y(0)=1])).solution(1/2)"
        )
        self.assertEqual(show(r), "2")

    def test_w15_heat_eigenmode_on_length_two_rod(self):
        # sin(pi x/2) is the first Dirichlet eigenmode on [0,2]
        # and has midpoint value 1 initially.
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,2), t in interval(0,1)], "
            "[u(0,t)=0, u(2,t)=0, u(x,0)=sin(pi*x/2)]); "
            "solve(rod).solution(1,0)"
        )
        self.assertEqual(shown(src), "1")

    def test_w15_heat_eigenmode_exponential_decay(self):
        # The first mode on [0,1] decays like exp(-pi^2 t), so at
        # the midpoint and t=1 the value is exp(-pi^2).
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,1), t in interval(0,1)], "
            "[u(0,t)=0, u(1,t)=0, u(x,0)=sin(pi*x)]); "
            "solve(rod).solution(1/2,1)"
        )
        self.assertEqual(shown(src), "exp(-pi^2)")


class W15AlgebraTests(unittest.TestCase):
    def test_w15_order_of_two_mod_seventeen(self):
        # 2^4=16=-1 mod 17 and 2^8=1, so the order is 8.
        self.assertEqual(shown("2^4-17*floor(2^4/17)"), "16")
        self.assertEqual(shown("2^8-17*floor(2^8/17)"), "1")

    def test_w15_legendre_symbol_three_mod_eleven(self):
        # Euler criterion: 3^5=243=1 mod 11, so (3/11)=1.
        self.assertEqual(shown("3^5-11*floor(3^5/11)"), "1")

    def test_w15_elliptic_curve_point_addition(self):
        # On y^2=x^3+1, the chord through (0,1) and (2,3) has
        # slope 1; the third intersection reflects to (-1,0).
        self.assertEqual(shown("(3-1)/(2-0)"), "1")
        self.assertEqual(shown("1^2-0-2"), "-1")
        self.assertEqual(shown("1*(0-(-1))-1"), "0")
        self.assertEqual(shown("0^2-((-1)^3+1)"), "0")

    def test_w15_finite_field_nine_fourth_power(self):
        # In F9=F3[i] with i^2=-1, (1+i)^4=-4=5 in the prime field.
        self.assertEqual(
            shown(
                "a:=simplify(real((1+im)^4)); a-9*floor(a/9)"
            ),
            "5",
        )

    def test_w15_transposition_conjugacy_class_size_in_s5(self):
        # Transpositions in S5 are determined by an unordered pair:
        # C(5,2)=10.
        self.assertEqual(shown("5*4/2"), "10")

    def test_w15_nilpotent_quotient_ring_unit_inverse(self):
        # In R[x]/(x^2), represented by [[1,1],[0,1]], the inverse
        # of 1+x is 1-x.
        self.assertEqual(
            shown("[[1,1],[0,1]]*[[1,-1],[0,1]]"),
            "[[1, 0], [0, 1]]",
        )

    def test_w15_rsa_decryption_mod_fifty_five(self):
        # p=5, q=11, e=3, d=27 (3*27=1 mod 40); 7^3=13 mod 55
        # and decrypting 13 returns 7.
        self.assertEqual(shown("7^3-55*floor(7^3/55)"), "13")
        self.assertEqual(shown("13^27-55*floor(13^27/55)"), "7")

    def test_w15_biquadratic_polynomial_factorization(self):
        # x^4-5x^2+6=(x^2-2)(x^2-3), the Galois-theoretic
        # biquadratic with roots +-sqrt2 and +-sqrt3.
        self.assertEqual(
            shown("symbol x: Real; factor(x^4-5*x^2+6)"),
            "(x^2 - 3)*(x^2 - 2)",
        )


class W15ProofRuntimeTests(unittest.TestCase):
    def test_w15_expanded_square_proof_plan_limitation(self):
        # Mathematically x^2+2xy+y^2=(x+y)^2>=0, but the squares
        # plan does not factor the expanded form; it honestly
        # reports failure with the goal retained.
        r = run(
            "theorem t(x:Real,y:Real) "
            "prove x^2+2*x*y+y^2>=0 by squares; verify(t)"
        )
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["goals"], ("x^2+2*x*y+y^2>=0",))

    def test_w15_order_proof_from_lower_bound_hypothesis(self):
        r = run(
            "theorem t(x:Real) given x>=3 prove 2*x>=6 by order; "
            "verify(t)"
        )
        self.assertEqual(r["status"], "verified")
        self.assertEqual(r["goals"], ())

    def test_w15_false_quadratic_inequality_not_verified(self):
        # x^2>=x is false at x=1/2, so verification must fail and
        # retain the goal.
        r = run(
            "theorem t(x:Real) prove x^2>=x by nonnegative; verify(t)"
        )
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["goals"], ("x^2>=x",))

    def test_w15_check_shifted_square_root_obligation(self):
        r = run("symbol x: Real; check(sqrt(x-1))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x-1 >= 0",))
        self.assertEqual(r["effects"], ())

    def test_w15_record_estimate_type_and_variance_field(self):
        # A graduate statistics estimate record keeps its nominal
        # type and exposes the variance field exactly.
        self.assertEqual(
            shown(
                "record Estimate {value: Real; variance}; "
                "typeOf(Estimate(3,1/4))"
            ),
            "Estimate[Rat]",
        )
        self.assertEqual(
            shown(
                "record Estimate {value: Real; variance}; "
                "Estimate(3,1/4).variance"
            ),
            "1/4",
        )

    def test_w15_function_composition_and_map_over_samples(self):
        # compose(f,g)(2)=f(1)=2 for f=x^2+1, g=2x-3; mapping the
        # quadratic observable over samples preserves order.
        self.assertEqual(
            shown("f(x):=x^2+1; g(x):=2*x-3; compose(f,g)(2)"), "2"
        )
        self.assertEqual(
            shown("map(fn(x)=>x^2+1, [1,2,3])"), "[2, 5, 10]"
        )

    def test_w15_fourier_partial_sum_plot_metadata(self):
        # A two-term Fourier partial sum is one plotted function on
        # one declared interval; the chart itself has no proof
        # status, so only its metadata is asserted.
        fig = run(
            "symbol x: Real; "
            "plot(sin(x)+sin(3*x)/3, x in interval(0, 2*pi))"
        )
        self.assertEqual(fig.kind, "plot")
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(len(fig.domains), 1)


if __name__ == "__main__":
    unittest.main()
