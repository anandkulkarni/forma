"""Wave-37 Python sweep in college/graduate mathematical contexts.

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


class W37AnalysisComplexTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w37_arctangent_taylor_thirty_third_order_limit(self):
        self.assertShown(
            "symbol x: Real; "
            "limit((atan(x)-x+x^3/3-x^5/5+x^7/7-x^9/9+x^11/11"
            "-x^13/13+x^15/15-x^17/17+x^19/19-x^21/21+x^23/23"
            "-x^25/25+x^27/27-x^29/29+x^31/31)/x^33, x, 0)",
            "1/33",
        )

    def test_w37_twentysixfold_rate_exponential_taylor_limit(self):
        # The x^4 coefficient of e^(26x) is 26^4/4! = 57122/3.
        self.assertShown(
            "symbol x: Real; "
            "limit((exp(26*x)-1-26*x-338*x^2-(8788/3)*x^3)/x^4, x, 0)",
            "57122/3",
        )

    def test_w37_octodecic_exponential_moment_unit_interval(self):
        # int_0^1 x^18 e^-x dx = 18! - (sum_{k=0}^{18} 18!/k!)/e.
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(x^18*exp(-x), x, 0, 1)"
            "-(6402373705728000-17403456103284421/e))",
            "0",
        )

    def test_w37_sine_thirty_sixth_half_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(sin(x)^36, x, 0, pi)"
            "-2268783825*pi/17179869184)",
            "0",
        )

    def test_w37_cosine_thirty_fourth_quarter_period_integral(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(cos(x)^34, x, 0, pi/2)"
            "-583401555*pi/8589934592)",
            "0",
        )

    def test_w37_scaled_arctangent_integral_to_seventeen(self):
        self.assertShown(
            "symbol x: Real; "
            "simplify(integrate(1/(289+x^2), x, 0, 17)-pi/68)",
            "0",
        )

    def test_w37_nineteenfold_arctangent_derivative_at_nineteenth(self):
        self.assertShown(
            "symbol x: Real; subst(diff(atan(19*x), x), x=1/19)",
            "19/2",
        )

    def test_w37_twentyfold_angle_sine_second_derivative(self):
        self.assertShown(
            "symbol x: Real; subst(diff(sin(20*x), x, 2), x=pi/40)",
            "-400",
        )

    def test_w37_shifted_square_root_difference_quotient_400(self):
        self.assertShown(
            "symbol x: Real; limit((sqrt(400+x)-20)/x, x, 0)",
            "1/40",
        )

    def test_w37_gradient_septendecic_square_point(self):
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^17*y^2,[x,y])[1], x=1, y=2)",
            "68",
        )
        self.assertShown(
            "symbol x: Real, y: Real; "
            "subst(grad(x^17*y^2,[x,y])[2], x=1, y=2)",
            "4",
        )

    def test_w37_hessian_duodecic_nonic_plus_sexdecic(self):
        self.assertShown(
            "symbol x: Real, y: Real; hessian(x^12*y^9+x^16,[x,y])",
            "[[240*x^14 + 132*x^10*y^9, 108*x^11*y^8], "
            "[108*x^11*y^8, 72*x^12*y^7]]",
        )

    def test_w37_complex_square_twenty_plus_i(self):
        self.assertShown("expand((20+im)^2)", "399 + 40*im")

    def test_w37_exponential_negative_pi_over_three_components(self):
        self.assertShown(
            "simplify(real(exp(-im*pi/3))-1/2)", "0"
        )
        self.assertShown(
            "simplify(imag(exp(-im*pi/3))+sqrt(3)/2)", "0"
        )

    def test_w37_complex_quotient_conjugate_pair_nineteen(self):
        self.assertShown(
            "simplify((19+im)/(19-im)-(180+19*im)/181)", "0"
        )

    def test_w37_sum_of_first_twenty_eight_cubes(self):
        self.assertShown("sum(i in 1..28, i^3)", "164836")


class W37LinearAlgebraTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w37_matrix_vector_product_signed_rows_eighteen(self):
        self.assertShown("[[20,-7],[10,19]]*[2,3]", "[19, 77]")

    def test_w37_transpose_gram_triangular_factor_nineteen(self):
        self.assertShown(
            "transpose([[19,10],[0,18]])*[[19,10],[0,18]]",
            "[[361, 190], [190, 424]]",
        )

    def test_w37_dot_product_three_dimensions_mixed_signs_eighteen(self):
        self.assertShown("dot([18,-9,19],[3,5,-2])", "-29")

    def test_w37_two_by_two_linear_system_solution_twentyone(self):
        self.assertShown(
            "linearSolve([[21,9],[9,18]],[69,72]).solution",
            "[2, 3]",
        )

    def test_w37_unimodular_inverse_product_identity_twenty(self):
        self.assertShown(
            "[[20,19],[1,1]]*[[1,-19],[-1,20]]",
            "[[1, 0], [0, 1]]",
        )

    def test_w37_three_by_three_determinant_tridiagonal_nineteen(self):
        self.assertShown("19*(19*19-1)-1*(1*19-1*0)", "6821")

    def test_w37_trace_from_diagonal_entries_twenty_nine(self):
        self.assertShown(
            "[[29,3],[4,-12]][1,1]+[[29,3],[4,-12]][2,2]", "17"
        )

    def test_w37_projection_onto_twelve_sixteen_direction_eighteen(self):
        self.assertShown("dot([18,9],[12,16])/dot([12,16],[12,16])", "9/10")
        self.assertShown("(9/10)*12", "54/5")
        self.assertShown("(9/10)*16", "72/5")

    def test_w37_gram_matrix_skewed_columns_eighteen(self):
        self.assertShown("dot([18,8],[18,8])", "388")
        self.assertShown("dot([18,8],[10,13])", "284")
        self.assertShown("dot([10,13],[10,13])", "269")

    def test_w37_shear_transformation_horizontal_vector_twenty(self):
        self.assertShown("[[1,20],[0,1]]*[5,2]", "[45, 2]")

    def test_w37_rotation_sixty_degrees_of_twentyeightfold_unit(self):
        self.assertShown("simplify(28*cos(pi/3)-14)", "0")
        self.assertShown("simplify(28*sin(pi/3)-14*sqrt(3))", "0")

    def test_w37_eigenvector_antisymmetric_mode_twentytwo(self):
        self.assertShown("[[22,9],[9,22]]*[1,-1]", "[13, -13]")

    def test_w37_quadratic_form_weighted_diagonal_twenty_thirteen(self):
        self.assertShown("dot([2,1],[[20,0],[0,13]]*[2,1])", "93")

    def test_w37_normal_equations_gram_system_thirty(self):
        self.assertShown(
            "linearSolve([[30,14],[14,23]],[74,51]).solution",
            "[2, 1]",
        )

    def test_w37_adjoint_complex_matrix_mixed_entries_eighteen(self):
        self.assertShown(
            "adjoint([[18+im,19],[18*im,17-im]])",
            "[[18 - im, -18*im], [19, 17 + im]]",
        )


class W37ProbabilityTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w37_binomial_twenty_successes_forty_two_fair_trials(self):
        # C(42,20) = 513791607420.
        self.assertShown(
            "513791607420*(1/2)^42", "128447901855/1099511627776"
        )

    def test_w37_poisson_nineteen_events_rate_nineteen(self):
        value = run(
            "numeric(((19^19)/121645100408832000)*exp(-19), digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (19**19 / 121645100408832000) * math.exp(-19),
            places=14,
        )

    def test_w37_geometric_twenty_first_mean_and_variance(self):
        self.assertShown("1/(1/21)", "21")
        self.assertShown("(1-1/21)/(1/21)^2", "420")

    def test_w37_exponential_rate_nineteen_variance_median(self):
        self.assertShown("1/19^2", "1/361")
        value = run("numeric(log(2)/19, digits:16)")
        self.assertAlmostEqual(
            float(value.term), math.log(2) / 19, places=14
        )

    def test_w37_normal_posterior_precision_361_observations(self):
        self.assertShown("1/361+361/19", "6860/361")

    def test_w37_beta_posterior_mean_twenty_one_successes(self):
        self.assertShown("(19+21)/(19+20+21+18)", "20/39")

    def test_w37_entropy_uniform_524288_outcomes(self):
        self.assertShown(
            "simplify(-524288*(1/524288)*log(1/524288)/log(2))", "19"
        )

    def test_w37_binary_entropy_one_524288th(self):
        value = run(
            "numeric(-((1/524288)*log(1/524288)"
            "+(524287/524288)*log(524287/524288))/log(2), digits:16)"
        )
        expected = -(
            (1 / 524288) * math.log2(1 / 524288)
            + (524287 / 524288) * math.log2(524287 / 524288)
        )
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w37_kl_bernoulli_524288th_against_half(self):
        value = run(
            "numeric((1/524288)*log(1/262144)"
            "+(524287/524288)*log(524287/262144), digits:16)"
        )
        expected = (1 / 524288) * math.log(1 / 262144) + (
            524287 / 524288
        ) * math.log(524287 / 262144)
        self.assertAlmostEqual(float(value.term), expected, places=14)

    def test_w37_fisher_information_bernoulli_twenty_first(self):
        self.assertShown("1/((1/21)*(20/21))", "441/20")

    def test_w37_normal_mean_mle_four_observations_fifty_seven(self):
        self.assertShown("(19+38+57+114)/4", "57")

    def test_w37_hoeffding_bound_nineteen_hundred_samples_tenth(self):
        value = run("numeric(2*exp(-38), digits:16)")
        self.assertAlmostEqual(
            float(value.term), 2 * math.exp(-38), places=14
        )

    def test_w37_chebyshev_bound_variance_two_hundred_eighty_nine(self):
        self.assertShown("289/21^2", "289/441")

    def test_w37_markov_stationary_distribution_twentieths(self):
        self.assertShown("(19/20)*(37/38)+(1/20)*(1/2)", "19/20")
        self.assertShown("(19/20)*(1/38)+(1/20)*(1/2)", "1/20")

    def test_w37_covariance_and_sum_variance_eighteen(self):
        self.assertShown("(1/10)*18*36", "324/5")
        self.assertShown("324+1296+2*(324/5)", "8748/5")


class W37NumericalOptimizationTests(unittest.TestCase):
    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w37_newton_step_for_sqrt_eighty_nine(self):
        self.assertShown("9-(9^2-89)/(2*9)", "85/9")

    def test_w37_secant_step_for_sqrt_eighty_nine(self):
        self.assertShown(
            "9-(9^2-89)*(9-8)/((9^2-89)-(8^2-89))", "161/17"
        )

    def test_w37_bisection_midpoint_sqrt_eighty_nine_bracket(self):
        self.assertShown("(8+9)/2", "17/2")
        self.assertShown("(17/2)^2-89", "-67/4")

    def test_w37_simpson_rule_quartic_twentysixfold_interval(self):
        self.assertShown("(26/6)*(0+4*13^4+26^4)", "7425860/3")

    def test_w37_composite_trapezoid_exponential_seventeenfold_interval(self):
        value = run(
            "numeric((1+2*exp(1)+2*exp(2)+2*exp(3)+2*exp(4)"
            "+2*exp(5)+2*exp(6)+2*exp(7)+2*exp(8)+2*exp(9)"
            "+2*exp(10)+2*exp(11)+2*exp(12)+2*exp(13)"
            "+2*exp(14)+2*exp(15)+2*exp(16)+exp(17))/2, digits:16)"
        )
        self.assertAlmostEqual(
            float(value.term),
            (1 + 2 * sum(math.e**k for k in range(1, 17))
             + math.e**17) / 2,
            delta=1,
        )

    def test_w37_conjugate_gradient_step_diagonal_twentyone_twentyfive(self):
        self.assertShown(
            "dot([42,50],[42,50])"
            "/dot([42,50],[[21,0],[0,25]]*[42,50])",
            "533/12443",
        )

    def test_w37_jacobi_first_sweep_twentythree_twenty_system(self):
        self.assertShown("69/23", "3")
        self.assertShown("60/20", "3")

    def test_w37_gauss_seidel_first_sweep_twentythree_twenty_system(self):
        self.assertShown("(60-3)/20", "57/20")

    def test_w37_contraction_tenth_after_eleven_iterations(self):
        self.assertShown("100000000000*(1/10)^11", "1")

    def test_w37_gradient_descent_step_shifted_quadratic_twentyone(self):
        self.assertShown("8-(1/8)*2*(8-21)", "45/4")

    def test_w37_lp_capacity_vertex_weighted_values_twentyone(self):
        r = run(
            "model M(){decision x; decision y; "
            "constraint c:x>=0 and y>=0 and x+y<=40 and x<=23 "
            "and y<=23; maximize f:21*x+20*y}; solve(M())"
        )
        self.assertEqual(r["status"], "optimal")
        self.assertEqual(r["objectives"]["f"].term, 823)
        self.assertEqual(r["point"]["x"].term, 23)
        self.assertEqual(r["point"]["y"].term, 17)

    def test_w37_binary_knapsack_capacity_forty(self):
        r = run(
            "model M(){decision x:Binary; decision y:Binary; "
            "decision z:Binary; constraint c:19*x+20*y+22*z<=40; "
            "maximize f:20*x+21*y+40*z}; solve(M())"
        )
        self.assertEqual(r["objectives"]["f"].term, 41)

    def test_w37_integer_minimum_twentytwo_times_bound(self):
        r = run(
            "model M(){decision x:Int; "
            "constraint c:22*x>=220 and x<=27; minimize f:x}; "
            "solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 10)

    def test_w37_quadratic_projection_onto_upper_interval_twentytwo(self):
        r = run(
            "model M(){decision x; constraint c:x>=17 and x<=20; "
            "minimize f:(x-22)^2}; solve(M())"
        )
        self.assertEqual(r["point"]["x"].term, 20)
        self.assertEqual(r["objectives"]["f"].term, 4)

    def test_w37_weighted_policy_favors_second_objective_eighteenfold(self):
        r = run(
            "model M(){decision x; constraint c:x>=0 and x<=40; "
            "minimize a:x; minimize b:40-x}; "
            "solve(M(), policy:weighted(a:1,b:18))"
        )
        self.assertEqual(r["point"]["x"].term, 40)


class W37DifferentialAlgebraProofTests(unittest.TestCase):
    PREFIX = "symbol t: Real; unknown y(t: Real): Real; "

    def assertShown(self, src, expected):
        self.assertEqual(shown(src), expected)

    def test_w37_affine_ode_twentyfold_rate_endpoint(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=20*y(t)-40, y, "
              "t in interval(0,1), [y(0)=3])).solution(1)"
              "-(2+exp(20)))"
        )
        self.assertEqual(show(r), "0")

    def test_w37_separable_nineteenfold_quadratic_ode(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=19*y(t)^2, y, "
              "t in interval(0,1/38), [y(0)=1])).solution(1/38)"
        )
        self.assertEqual(show(r), "2")

    def test_w37_logistic_ode_capacity_forty_two_quarter_initial(self):
        r = run(
            self.PREFIX
            + "simplify(solve(ode(diff(y(t),t)=y(t)*(1-y(t)/42), "
              "y, t in interval(0,1), [y(0)=21/2])).solution(1)"
              "-42/(1+3*exp(-1)))"
        )
        self.assertEqual(show(r), "0")

    def test_w37_sine_forcing_ode_twentyonefold_point(self):
        r = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=sin(21*t), y, "
              "t in interval(0,2), [y(0)=0])).solution(pi/21)"
        )
        self.assertEqual(show(r), "2/21")

    def test_w37_heat_eigenmode_length_thirty_midpoint(self):
        src = (
            "symbol x: Real, t: Real; "
            "unknown u(x: Real,t: Real): Real; "
            "rod:=pde(diff(u(x,t),t)=diff(u(x,t),x,2), u, "
            "[x in interval(0,30), t in interval(0,1)], "
            "[u(0,t)=0, u(30,t)=0, u(x,0)=sin(pi*x/30)]); "
            "solve(rod).solution(15,1)"
        )
        self.assertShown(src, "exp(-pi^2/900)")

    def test_w37_rk4_nineteenfold_decay_twenty_fifth_step(self):
        value = run(
            self.PREFIX
            + "solve(ode(diff(y(t),t)=-19*y(t), y, "
              "t in interval(0,1), [y(0)=1]), "
              'method:"rk4", step:1/25).solution(1)'
        )
        self.assertAlmostEqual(
            float(value.term), math.exp(-19), delta=0.0000001
        )

    def test_w37_rsa_mod_forty_eighty_seven_round_trip(self):
        # p=61,q=67,e=7,d=2263; 2^7=128 mod 4087 decrypts to 2.
        self.assertShown("2^7-4087*floor(2^7/4087)", "128")
        self.assertShown("128^2263-4087*floor(128^2263/4087)", "2")

    def test_w37_order_of_two_mod_eighty_three(self):
        self.assertShown("2^2-83*floor(2^2/83)", "4")
        self.assertShown("2^41-83*floor(2^41/83)", "82")
        self.assertShown("2^82-83*floor(2^82/83)", "1")

    def test_w37_legendre_symbol_forty_one_mod_sixty_seven(self):
        # Euler criterion: 41^33=-1 mod 67, so (41/67)=-1.
        self.assertShown("41^33-67*floor(41^33/67)", "66")

    def test_w37_elliptic_curve_doubling_point_ten_thirtyone(self):
        # On y^2=x^3-39, the tangent slope at (10,31) is 150/31.
        self.assertShown("(3*10^2)/(2*31)", "150/31")
        self.assertShown("(150/31)^2-2*10", "3280/961")
        self.assertShown("(150/31)*(10-3280/961)-31", "25979/29791")

    def test_w37_three_cycle_conjugacy_class_size_s25(self):
        self.assertShown("25*24*23/3", "4600")

    def test_w37_ring_proof_difference_of_squares_shift_twentyone(self):
        r = run(
            "theorem t(x:Real) prove (x-21)*(x+21)=x^2-441 "
            "by ring; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w37_order_proof_from_lower_bound_hypothesis_twentytwo(self):
        r = run(
            "theorem t(x:Real) given x>=22 prove 20*x-20>=420 "
            "by order; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w37_squares_proof_eighteenfold_scaled_difference_nonnegative(self):
        r = run(
            "theorem t(x:Real,y:Real) prove (18*x-y)^2>=0 "
            "by squares; verify(t)"
        )
        self.assertEqual(r["status"], "verified")

    def test_w37_check_shifted_logarithm_obligation_nineteen(self):
        r = run("symbol x: Real; check(log(x+19))")
        self.assertEqual(r["type"], "Real")
        self.assertEqual(r["obligations"], ("x+19 > 0",))


if __name__ == "__main__":
    unittest.main()
