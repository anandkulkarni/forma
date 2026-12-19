import unittest

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError


class CalculusLimitsAndVectorDiffTests(unittest.TestCase):
    def test_limit_respects_real_domain_boundaries(self):
        s = Session()
        # Right-sided limits at boundary endpoints succeed.
        self.assertEqual(s.submit('symbol x: Real; limit(sqrt(x), x, 0, side: "right")').term, 0)
        self.assertEqual(s.submit('limit(x * log(x), x, 0, side: "right")').term, 0)
        self.assertEqual(
            s.submit('limit(asin(x), x, 1, side: "left")').term, sp.pi / 2
        )

        # Left-sided and two-sided limits entering outside the real domain raise E_DOMAIN.
        for expr in (
            "limit(sqrt(x), x, 0)",
            'limit(sqrt(x), x, 0, side: "left")',
            'limit(log(x), x, 0, side: "left")',
            'limit(asin(x), x, 1, side: "right")',
            "limit(asin(x), x, 1)",
        ):
            with self.subTest(expr=expr):
                with self.assertRaises(FormaError) as err:
                    s.submit(expr)
                self.assertEqual(err.exception.code, "E_DOMAIN")

    def test_oscillating_limit_raises_domain_error(self):
        s = Session()
        s.submit("symbol x: Real")
        for expr in (
            "limit(sin(1 / x), x, 0)",
            'limit(sin(1 / x), x, 0, side: "right")',
            'limit(cos(1 / x), x, 0, side: "left")',
        ):
            with self.subTest(expr=expr):
                with self.assertRaises(FormaError) as err:
                    s.submit(expr)
                self.assertEqual(err.exception.code, "E_DOMAIN")

    def test_limit_preserves_approximate_provenance_and_handles_vectors(self):
        s = Session()
        approx = s.submit("symbol x: Real; limit(numeric(1.5) * x, x, 2)")
        self.assertTrue(approx.approximate)
        self.assertAlmostEqual(float(approx.term), 3.0, places=10)

        vec_lim = s.submit("limit([sin(x) / x, (1 - cos(x)) / x^2], x, 0)")
        self.assertIsInstance(vec_lim, tuple)
        self.assertEqual([v.term for v in vec_lim], [1, sp.Rational(1, 2)])

    def test_vector_and_matrix_componentwise_diff(self):
        s = Session()
        vec_d = s.submit("symbol t: Real; diff([sin(t), cos(t), t^3], t)")
        self.assertIsInstance(vec_d, tuple)
        self.assertEqual(len(vec_d), 3)
        self.assertEqual([v.term for v in s.submit("subst(diff([sin(t), cos(t), t^3], t), t = 0)")], [1, 0, 0])

        mat_d = s.submit("diff([[t, t^2], [t^3, 1]], t, 2)")
        self.assertEqual([[c.term for c in row] for row in mat_d], [[0, 2], [6 * s.env["t"].term, 0]])

    def test_step_function_derivative_and_integer_jump_guard(self):
        trial = Session()
        trial.submit("symbol x: Real")
        self.assertEqual(trial.submit("typeOf(diff([x,x^2],x))"), "Vec[2, Real]")
        self.assertEqual(trial.submit("typeOf(limit([[x]],x,1))"), "Mat[1, 1, Real]")
        self.assertEqual(trial.submit("subst(diff(x*floor(2*x),x),x=3/4)").term, 1)
        self.assertEqual(trial.submit("subst(diff(ceil(x^2),x),x=1/2)").term, 0)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            trial.submit("subst(diff(floor(2*x),x),x=1/2)")
        s = Session()
        s.submit("symbol x: Real")
        df = s.submit("diff(floor(x), x)")
        self.assertEqual(df.term, 0)
        self.assertEqual(s.submit("subst(diff(floor(x), x), x = 1/2)").term, 0)
        with self.assertRaises(FormaError) as jump_err:
            s.submit("subst(diff(floor(x), x), x = 2)")
        self.assertEqual(jump_err.exception.code, "E_DOMAIN")

        # Product rule with floor(x): d/dx (x^2 * floor(x)) = 2*x*floor(x) away from integers.
        self.assertEqual(
            s.submit("subst(diff(x^2 * floor(x), x), x = 5/2)").term,
            10,
        )

    def test_grad_jacobian_hessian_rank_validation(self):
        s = Session()
        s.submit("symbol x: Real, y: Real")
        with self.assertRaises(FormaError) as e_grad:
            s.submit("grad([x, y], [x, y])")
        self.assertEqual(e_grad.exception.code, "E_TYPE")
        with self.assertRaises(FormaError) as e_hess:
            s.submit("hessian([x, y], [x, y])")
        self.assertEqual(e_hess.exception.code, "E_TYPE")
        with self.assertRaises(FormaError) as e_jac:
            s.submit("jacobian(x + y, [x, y])")
        self.assertEqual(e_jac.exception.code, "E_TYPE")


if __name__ == "__main__":
    unittest.main()
