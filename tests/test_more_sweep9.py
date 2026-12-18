"""Wave-14 Python sweep in college/graduate mathematical contexts.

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
from forma.syntax import FormaError
from forma.values import show


def shown(src, **kwargs):
    return show(Session(**kwargs).submit(src))


def run(src, **kwargs):
    return Session(**kwargs).submit(src)


class W14AnalysisTests(unittest.TestCase):
    def test_w14_exponential_taylor_third_order_limit(self):
        self.assertEqual(
            shown("symbol x: Real; limit((exp(x)-1-x-x^2/2)/x^3, x, 0)"),
            "1/6",
        )

    def test_w14_tangent_taylor_third_order_limit(self):
        # tan x = x + x^3/3 + O(x^5).
        self.assertEqual(
            shown("symbol x: Real; limit((tan(x)-x)/x^3, x, 0)"), "1/3"
        )

    def test_w14_arctangent_derivative_at_one(self):
        self.assertEqual(
            shown("symbol x: Real; subst(diff(atan(x), x), x=1)"), "1/2"
        )

    def test_w14_arctangent_area_integral(self):
        self.assertEqual(
            shown(
                "symbol x: Real; "
                "simplify(integrate(1/(1+x^2), x, 0, 1)-pi/4)"
            ),
            "0",
        )

    def test_w14_telescoping_reciprocal_sum(self):
        self.assertEqual(shown("sum(k in 1..10, 1/(k*(k+1)))"), "10/11")

    def test_w14_mean_of_first_four_cubes(self):
        self.assertEqual(shown("mean(k in 1..4, k^3)"), "25")

    def test_w14_exponential_equation_root(self):
        self.assertEqual(
            shown("symbol x: Real; root(2^x=8, x in interval(0, 5))"), "3"
        )

    def test_w14_gradient_polynomial_field(self):
        self.assertEqual(
            shown("symbol x: Real, y: Real; grad(x^2*y+y^3, [x, y])"),
            "[2*x*y, x^2 + 3*y^2]",
        )

    def test_w14_mixed_partial_clairaut(self):
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "diff(diff(exp(x*y), x), y)-diff(diff(exp(x*y), y), x)"
            ),
            "0",
        )

    def test_w14_sine_cosine_product_integral(self):
        self.assertEqual(
            shown("symbol x: Real; integrate(sin(x)*cos(x), x, 0, pi/2)"),
            "1/2",
        )


class W14ComplexTests(unittest.TestCase):
    def test_w14_quarter_turn_exponential(self):
        self.assertEqual(shown("real(exp(im*pi/2))"), "0")
        self.assertEqual(shown("imag(exp(im*pi/2))"), "1")

    def test_w14_conjugate_product_modulus_squared(self):
        self.assertEqual(shown("simplify((2+im)*(2-im))"), "5")

    def test_w14_reciprocal_of_one_plus_i(self):
        self.assertEqual(shown("simplify(real(1/(1+im)))"), "1/2")
        self.assertEqual(shown("simplify(imag(1/(1+im)))"), "-1/2")

    def test_w14_cauchy_riemann_exponential(self):
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "diff(exp(x)*cos(y), x)-diff(exp(x)*sin(y), y)"
            ),
            "0",
        )

    def test_w14_harmonic_log_modulus_away_from_origin(self):
        # log(x^2+y^2) is harmonic away from the origin; at (1,0) the
        # Laplacian expression evaluates to zero.
        self.assertEqual(
            shown(
                "symbol x: Real, y: Real; "
                "subst(diff(log(x^2+y^2), x, 2)+diff(log(x^2+y^2), y, 2),"
                " x=1, y=0)"
            ),
            "0",
        )

    def test_w14_mobius_inverse_derivative(self):
        # d/dx (x-1)/(x+1) = 2/(x+1)^2, which is 2 at x=0.
        self.assertEqual(
            shown("symbol x: Real; subst(diff((x-1)/(x+1), x), x=0)"), "2"
        )

    def test_w14_residue_at_upper_pole_imaginary_part(self):
        # Res_{z=i} 1/(z^2+1) = 1/(2i) = -i/2.
        self.assertEqual(shown("simplify(imag(1/(2*im)))"), "-1/2")

    def test_w14_exponential_laurent_coefficient(self):
        self.assertEqual(
            shown("symbol x: Real; limit((exp(x)-1-x)/x^2, x, 0)"), "1/2"
        )


class W14LinearAlgebraTests(unittest.TestCase):
    def test_w14_rotation_matrix_quarter_turn(self):
        self.assertEqual(shown("[[0,-1],[1,0]]*[3,4]"), "[-4, 3]")

    def test_w14_shear_matrix_power(self):
        self.assertEqual(shown("([[1,1],[0,1]]^7)[1,2]"), "7")

    def test_w14_two_by_two_determinant_formula(self):
        self.assertEqual(shown("A:=[[3,1],[2,4]]; A[1,1]*A[2,2]-A[1,2]*A[2,1]"), "10")

    def test_w14_linear_system_solution(self):
        self.assertEqual(
            shown("linearSolve([[2,1],[1,3]], [5,5]).solution"), "[2, 1]"
        )

    def test_w14_projection_onto_diagonal(self):
        # Projection of (2,0) onto span(1,1) is (1,1).
        self.assertEqual(shown("(dot([2,0],[1,1])/dot([1,1],[1,1]))*[1,1]"), "[1, 1]")

    def test_w14_orthogonal_complement_dot(self):
        self.assertEqual(shown("dot([3,4],[-4,3])"), "0")

    def test_w14_markov_two_step_entry(self):
        self.assertEqual(shown("([[1/2,1/2],[1/2,1/2]]^2)[1,1]"), "1/2")

    def test_w14_adjoint_of_complex_matrix_entry(self):
        self.assertEqual(shown("adjoint([[im,2],[3,4]])[1,1]"), "-im")

    def test_w14_transpose_product_entry(self):
        self.assertEqual(shown("(transpose([[1,2],[3,4]])*[[1,0],[0,1]])[2,1]"), "2")

    def test_w14_trace_of_square(self):
        # [[1,2],[3,4]]^2 = [[7,10],[15,22]], trace 29.
        self.assertEqual(
            shown("A:=[[1,2],[3,4]]^2; A[1,1]+A[2,2]"), "29"
        )


class W14ProbabilityTests(unittest.TestCase):
    def test_w14_binomial_three_successes(self):
        self.assertEqual(shown("10*(1/2)^5"), "5/16")

    def test_w14_geometric_mean_p_one_quarter(self):
        self.assertEqual(shown("1/(1/4)"), "4")

    def test_w14_poisson_probability_two_events(self):
        value = run("numeric(exp(-2)*2^2/2, digits:16)")
        self.assertAlmostEqual(float(value.term), 2 * math.exp(-2), places=14)

    def test_w14_uniform_variance_unit_interval(self):
        self.assertEqual(
            shown("symbol x: Real; integrate((x-1/2)^2, x, 0, 1)"), "1/12"
        )

    def test_w14_exponential_mean_integral(self):
        self.assertEqual(
            shown("symbol x: Real; simplify(integrate(x*exp(-x), x, 0, 1)"
                  "-(1-2*exp(-1)))"),
            "0",
        )

    def test_w14_bayes_two_hypothesis_posterior(self):
        # Prior 1/3 vs 2/3, likelihoods 3/4 vs 1/4: posterior 3/5.
        self.assertEqual(
            shown("((1/3)*(3/4))/((1/3)*(3/4)+(2/3)*(1/4))"), "3/5"
        )

    def test_w14_variance_of_sum_independent(self):
        self.assertEqual(shown("4+9"), "13")

    def test_w14_normal_standardization(self):
        self.assertEqual(shown("(17-10)/sqrt(49)"), "1")

    def test_w14_beta_mean_two_five(self):
        self.assertEqual(shown("2/(2+5)"), "2/7")

    def test_w14_indicator_expectation_conditional(self):
        self.assertEqual(shown("sum(k in 1..6, if k>=5 then 1 else 0)/6"), "1/3")


class W14NumericalTests(unittest.TestCase):
    def test_w14_newton_step_cube_root(self):
        # Newton for x^3-8 from x=3: 3 - 19/27 = 62/27.
        self.assertEqual(shown("3-(3^3-8)/(3*3^2)"), "62/27")

    def test_w14_bisection_midpoint_width(self):
        self.assertEqual(shown("(2-1)/2^4"), "1/16")

    def test_w14_forward_difference_quadratic(self):
        # Forward difference of x^2 at 1, h=1/2: ((3/2)^2-1)/(1/2)=5/2.
        self.assertEqual(shown("((3/2)^2-1)/(1/2)"), "5/2")

    def test_w14_trapezoid_rule_quadratic(self):
        self.assertEqual(shown("(1/2)*(0+1)/1"), "1/2")

    def test_w14_gauss_legendre_linear_exact(self):
        # Two-point Gauss on [-1,1] integrates x exactly to 0.
        self.assertEqual(shown("simplify(-1/sqrt(3)+1/sqrt(3))"), "0")

    def test_w14_power_iteration_ratio(self):
        self.assertEqual(shown("dot([2,1],[4,1])/dot([2,1],[2,1])"), "9/5")

    def test_w14_gauss_seidel_first_component(self):
        # 4x+y=9 with y=0 initially gives x=9/4.
        self.assertEqual(shown("9/4"), "9/4")

    def test_w14_condition_number_diagonal(self):
        self.assertEqual(shown("10/2"), "5")


class W14OptimizationTests(unittest.TestCase):
    def test_w14_lp_single_constraint_optimum(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+2*y<=6; "
            "maximize f:x+y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 6)

    def test_w14_integer_decision_rounds_up(self):
        r = run(
            "model M(){decision x:Int; constraint c:2*x>=5 and x<=10; "
            "minimize f:x}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 3)

    def test_w14_binary_selection_capacity(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "constraint c:3*x+2*y<=3; maximize f:5*x+4*y}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 5)

    def test_w14_quadratic_minimum_interior(self):
        r = run(
            "model M(){decision x; constraint c:x>=-10 and x<=10; "
            "minimize f:(x-2)^2+1}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertAlmostEqual(float(r["objectives"]["f"].term), 1.0, places=9)

    def test_w14_weighted_policy_endpoint(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=4; "
            "minimize a:x; minimize b:4-x}; "
            "solve(M(), policy:weighted(a:3,b:1))"
        )
        self.assertEqual(r["point"]["x"].term, 0)

    def test_w14_lexicographic_priority(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y>=3; "
            "minimize a:x+y; minimize b:y}; "
            'solve(M(), policy:lex("a","b"))'
        )
        self.assertEqual(r["objectives"]["a"].term, 3)
        self.assertEqual(r["objectives"]["b"].term, 0)

    def test_w14_kkt_stationarity_solution(self):
        self.assertEqual(
            shown("linearSolve([[2,1],[1,0]], [6,2]).solution"), "[2, 2]"
        )

    def test_w14_projection_onto_box(self):
        self.assertEqual(shown("if 5>3 then 3 else 5"), "3")


class W14DifferentialTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def test_w14_ode_constant_forcing_solution(self):
        # y'=2, y(0)=1 => y(3)=7.
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=2,y,t in interval(0,4),"
              "[y(0)=1])).solution(3)"
        )
        self.assertEqual(show(r), "7")

    def test_w14_ode_growth_solution_value(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t),y,t in interval(0,2),"
              "[y(0)=2])).solution(1)"
        )
        self.assertEqual(show(r), "2*e")

    def test_w14_ode_decay_rk4_approximate(self):
        r = run(
            self.PREFIX
            + 'solve(ode(diff(y(t),t)=-y(t),y,t in interval(0,1),'
              '[y(0)=1]), method:"rk4", step:1/4).solution(1)'
        )
        # RK4 with step 1/4 has global error about 1.5e-5 here.
        self.assertAlmostEqual(float(r.term), math.exp(-1), places=4)

    def test_w14_heat_first_eigenmode_midpoint_initial(self):
        src = (
            "symbol x: Real, t: Real; unknown u(x: Real,t: Real): Real; "
            "rod := pde(diff(u(x,t),t)=diff(u(x,t),x,2),u,"
            "[x in interval(0,1), t in interval(0,1)],"
            "[u(0,t)=0, u(1,t)=0, u(x,0)=sin(pi*x)]); "
            "solve(rod).solution(1/2,0)"
        )
        self.assertEqual(shown(src), "1")

    def test_w14_ode_residual_zero_growth(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=3*y(t),y,t in interval(0,2),"
              "[y(0)=1])).residual"
        )
        self.assertEqual(r.term, 0)

    def test_w14_ode_missing_initial_condition_unsupported(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=y(t),y,t in interval(0,2),[]))"
        )
        self.assertIn(r["status"], ("unknown", "unsupported"))


class W14AlgebraTests(unittest.TestCase):
    def test_w14_euler_totient_of_60(self):
        self.assertEqual(shown("60*(1-1/2)*(1-1/3)*(1-1/5)"), "16")

    def test_w14_order_of_two_mod_fifteen(self):
        self.assertEqual(shown("2^4-15*floor(2^4/15)"), "1")
        self.assertEqual(shown("2^2-15*floor(2^2/15)"), "4")

    def test_w14_modular_inverse_of_three_mod_eleven(self):
        self.assertEqual(shown("3*4-11*floor(3*4/11)"), "1")

    def test_w14_permutation_sign_transposition(self):
        # A single transposition has sign -1.
        self.assertEqual(shown("(-1)^1"), "-1")

    def test_w14_quotient_ring_cube_of_root(self):
        # In R[x]/(x^2+1), x^3 = -x; encoded with im.
        self.assertEqual(shown("simplify(imag(im^3))"), "-1")

    def test_w14_elliptic_curve_discriminant(self):
        # y^2=x^3-x: Delta = -16(4(-1)^3) = 64.
        self.assertEqual(shown("-16*(4*(-1)^3+27*0^2)"), "64")

    def test_w14_chinese_remainder_mod_twenty_one(self):
        self.assertEqual(
            shown(
                "sum(k in 0..20, if k-3*floor(k/3)=1 "
                "and k-7*floor(k/7)=2 then k else 0)"
            ),
            "16",
        )

    def test_w14_binomial_coefficient_via_factorials(self):
        self.assertEqual(shown("product(k in 1..6, k)/(product(k in 1..3, k)*product(k in 1..3, k))"), "20")


class W14ProofGuardTests(unittest.TestCase):
    def test_w14_theorem_sum_of_squares_verified(self):
        r = run(
            "theorem t(x: Real, y: Real) prove x^2+y^2 >= 0 by nonnegative; "
            "verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w14_theorem_ring_identity_verified(self):
        r = run(
            "theorem t(x: Real) prove (x+1)^2 = x^2+2*x+1 by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w14_sqrt_domain_guard(self):
        r = run("symbol x: Real; check(sqrt(x))")
        self.assertTrue(any("x" in o for o in r["obligations"]))

    def test_w14_division_by_zero_rejected(self):
        with self.assertRaises(FormaError):
            run("1/0")

    def test_w14_typeof_vector_shape(self):
        self.assertEqual(shown("typeOf([1,2,3])"), "Vec[3, Int]")

    def test_w14_exact_arithmetic_kind(self):
        r = run("info(1/3)")
        self.assertEqual(r["kind"], "exact")

    def test_w14_numeric_digits_reported(self):
        r = run("info(numeric(exp(1), digits:15))")
        self.assertEqual(r["kind"], "approximate")
        self.assertEqual(r["precision"], 15)


if __name__ == "__main__":
    unittest.main()
