import unittest

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import Interval, show


class AutodiffTests(unittest.TestCase):
    def test_pure_programs_loops_recursion_records_and_compose(self):
        s = Session()
        s.submit(
            """
            newtonSqrt(a: Real) := do {
                var x: Real := 1
                for i in 1..6 {
                    x <- (x + a / x) / 2
                }
                x
            }
            halveSq(x: Real) := do {
                var acc: Real := x
                while acc > 1 {
                    acc <- acc / 2
                }
                acc^2
            }
            powRec(x: Real, n: Int): Real := if n = 0 then 1 else x * powRec(x, n - 1)
            quartic(x: Real) := powRec(x, 4)
            record Pair { a: Real; b: Real }
            viaRecord(x: Real) := do {
                p := Pair(x^2, sin(x))
                p.a + 2 * p.b
            }
            viaSum(x: Real) := sum(i in 1..4, i * x^i)
            """
        )
        # Newton sqrt loop derivative at a = 4 matches 1/(2*sqrt(4)) = 1/4.
        d_newton = s.submit("diff(newtonSqrt, 4)")
        self.assertEqual(d_newton.trace["method"], "autodiff")
        self.assertEqual(d_newton.trace["derivativeKind"], "automatic")
        self.assertEqual(d_newton.trace["kind"], "exact")
        self.assertAlmostEqual(float(d_newton.term), 0.25, places=14)

        # While-loop program away from iteration-count boundary.
        self.assertEqual(s.submit("diff(halveSq, 3)").term, sp.Rational(3, 8))
        # Right at x = 2, iteration count jumps from 1 halving to 2 halvings (discontinuity).
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(halveSq, 2)")

        # Higher-order exact Taylor jets on recursive function.
        self.assertEqual(s.submit("diff(quartic, 2, 0)").term, 16)
        self.assertEqual(s.submit("diff(quartic, 2, 1)").term, 32)
        self.assertEqual(s.submit("diff(quartic, 2, 2)").term, 48)
        self.assertEqual(s.submit("diff(quartic, 2, 3)").term, 48)
        self.assertEqual(s.submit("diff(quartic, 2, 4)").term, 24)
        self.assertEqual(s.submit("diff(quartic, 2, 5)").term, 0)

        # Records, reductions, builtins, and compose.
        self.assertEqual(s.submit("diff(viaRecord, 0)").term, 2)
        self.assertEqual(s.submit("diff(viaSum, 1)").term, 30)  # 1 + 4 + 9 + 16
        # Nested closures and symbolic closed-over parameters.
        s.submit(
            """
            symbol k: Real
            nested(x: Real) := do {
                g(t: Real) := t^2 + x
                g(3 * x)
            }
            parametric(x: Real) := do {
                var acc: Real := 0
                for i in 1..3 {
                    acc <- acc + k * x^i
                }
                acc
            }
            """
        )
        self.assertEqual(s.submit("diff(nested, 1)").term, 19)
        dp = s.submit("diff(parametric, 2)")
        self.assertEqual(sp.simplify(dp.term - 17 * s.env["k"].term), 0)
        self.assertEqual(dp.trace["kind"], "symbolic")
        # Approximate inputs propagate approximate status through autodiff.
        da = s.submit("diff(fn(t) => 2 * t, numeric(1))")
        self.assertTrue(da.approximate)
        self.assertEqual(da.trace["method"], "autodiff")
        dn = s.submit("numeric(diff(sin, 1), digits: 20)")
        self.assertTrue(dn.approximate)
        self.assertEqual(dn.trace["precision"], 20)
        self.assertAlmostEqual(float(dn.term), float(sp.cos(1).evalf(20)), places=14)
        self.assertEqual(s.submit("diff(sin, 0)").term, 1)
        self.assertEqual(s.submit("diff(cos, pi/2)").term, -1)
        self.assertEqual(s.submit("diff(exp, 0, 5)").term, 1)
        self.assertEqual(s.submit("diff(compose(sin, exp), 0)").term, sp.cos(1))
        self.assertEqual(s.submit("diff(atan, 1)").term, sp.Rational(1, 2))
        self.assertEqual(sp.simplify(s.submit("diff(asin, 1/2)").term - 2 / sp.sqrt(3)), 0)
        self.assertEqual(s.submit("diff(sinh, 0)").term, 1)
        self.assertEqual(s.submit("diff(tanh, 0)").term, 1)
        self.assertEqual(s.submit("diff(log, 2)").term, sp.Rational(1, 2))
        self.assertEqual(s.submit("diff(sqrt, 4)").term, sp.Rational(1, 4))

    def test_branch_boundaries_kinks_and_generalized_conventions(self):
        s = Session()
        s.submit(
            """
            smooth(x: Real) := if x >= 0 then x^2 else -x^2
            jump(x: Real) := if x > 0 then x + 1 else x
            hole(x: Real) := if x = 0 then 5 else x^2
            removable(x: Real) := if x = 0 then 0 else x^2
            cubicBranch(x: Real) := if x^3 >= 0 then x else -x
            quadBranch(x: Real) := if x^2 >= 0 then x else -x
            absSq(x: Real) := abs(x)^2
            """
        )
        # abs kink at 0 raises E_DOMAIN unless generalized derivative requested.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(abs, 0)")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(fn(x) => abs(x), 0)")
        left = s.submit('diff(abs, 0, side: "left")')
        right = s.submit('diff(abs, 0, side: "right")')
        self.assertEqual(left.term, -1)
        self.assertTrue(left.trace["generalized"])
        self.assertEqual(left.trace["side"], "left")
        self.assertEqual(right.term, 1)
        self.assertEqual(
            s.submit('diff(abs, 0, convention: "clarke")'),
            Interval(sp.Integer(-1), sp.Integer(1)),
        )

        # C^1 splice: smooth at order 1, kink at order 2.
        self.assertEqual(s.submit("diff(smooth, 0)").term, 0)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(smooth, 0, 2)")
        self.assertEqual(s.submit('diff(smooth, 0, 2, side: "left")').term, -2)
        self.assertEqual(s.submit('diff(smooth, 0, 2, side: "right")').term, 2)

        # Jump discontinuity: rejected strictly, for Clarke, and for discontinuous right side;
        # left-continuous side succeeds.
        for expr in [
            "diff(jump, 0)",
            'diff(jump, 0, convention: "clarke")',
            'diff(jump, 0, side: "right")',
        ]:
            with self.subTest(expr=expr), self.assertRaisesRegex(FormaError, "E_DOMAIN"):
                s.submit(expr)
        self.assertEqual(s.submit('diff(jump, 0, side: "left")').term, 1)

        # Point branches.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(hole, 0)")
        self.assertEqual(s.submit("diff(removable, 0)").term, 0)

        # Degenerate boundaries auto-escalate jet order.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(cubicBranch, 0)")
        self.assertEqual(s.submit("diff(quadBranch, 0)").term, 1)
        self.assertEqual(s.submit("diff(absSq, 0)").term, 0)
        self.assertEqual(s.submit("diff(absSq, 0, 2)").term, 2)

        # Domain singularities and step functions.
        for expr in ["diff(sqrt, 0)", "diff(log, 0)", "diff(asin, 1)", "diff(floor, 2)"]:
            with self.subTest(expr=expr), self.assertRaisesRegex(FormaError, "E_DOMAIN"):
                s.submit(expr)
        self.assertEqual(s.submit("diff(floor, 3/2)").term, 0)

    def test_grad_jacobian_and_hessian_autodiff(self):
        s = Session()
        s.submit(
            """
            f(x: Real, y: Real) := x^2 * y + sin(y)
            g(v) := do {
                var total: Real := 0
                for i in 1..2 {
                    total <- total + v[i]^3
                }
                total + v[1] * v[2]
            }
            vecF(x: Real, y: Real) := [x * y, x^2 + sin(y)]
            crease(x: Real, y: Real) := abs(x - y)
            """
        )
        self.assertEqual(show(s.submit("grad(f, [2, 0])")), "[0, 5]")
        self.assertEqual(show(s.submit("hessian(f, [2, 0])")), "[[0, 4], [4, 0]]")
        self.assertEqual(show(s.submit("grad(g, [1, 2])")), "[5, 13]")
        self.assertEqual(show(s.submit("hessian(g, [1, 2])")), "[[6, 1], [1, 12]]")
        self.assertEqual(show(s.submit("jacobian(vecF, [2, 0])")), "[[0, 2], [4, 1]]")
        self.assertEqual(
            show(s.submit("jacobian([fn(x, y) => x * y, fn(x, y) => x^2 + sin(y)], [2, 0])")),
            "[[0, 2], [4, 1]]",
        )
        # Non-smooth crease along x = y caught in grad and hessian.
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("grad(crease, [1, 1])")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("hessian(crease, [1, 1])")

    def test_finite_difference_step_policy_and_result_kinds(self):
        s = Session()
        s.submit(
            """
            symbol x: Real
            cube(t: Real) := t^3
            f(a: Real, b: Real) := a^2 * b + sin(b)
            vecF(a: Real, b: Real) := [a * b, a^2 + sin(b)]
            """
        )
        # Distinct result kinds: formal symbolic vs exact automatic vs sampled finite difference.
        formal_info = s.submit("info(diff(x^3, x))")
        auto_info = s.submit("info(diff(cube, 2))")
        fd = s.submit('diff(cube, 2, method: "finite_difference", step: 1e-5)')
        fd_info = s.submit('info(diff(cube, 2, method: "finite_difference", step: 1e-5))')

        self.assertEqual(formal_info["kind"], "symbolic")
        self.assertEqual(auto_info["kind"], "exact")
        self.assertEqual(auto_info["method"], "autodiff")
        self.assertEqual(auto_info["derivativeKind"], "automatic")

        self.assertTrue(fd.approximate)
        self.assertAlmostEqual(float(fd.term), 12.0, delta=1e-8)
        self.assertEqual(fd_info["kind"], "approximate")
        self.assertEqual(fd_info["method"], "finite_difference")
        self.assertEqual(fd_info["derivativeKind"], "sampled")
        self.assertEqual(fd_info["scheme"], "central")
        self.assertEqual(fd_info["error"]["kind"], "estimate")
        self.assertEqual(fd_info["error"]["order"], "O(h^2)")

        # Forward / backward schemes and second-order finite differences.
        fd_fwd = s.submit(
            'diff(cube, 2, method: "finite_difference", step: 1e-6, scheme: "forward")'
        )
        self.assertAlmostEqual(float(fd_fwd.term), 12.0, delta=1e-4)
        self.assertEqual(fd_fwd.trace["error"]["order"], "O(h)")
        fd2 = s.submit('diff(cube, 2, 2, method: "finite_difference", step: 1e-4)')
        self.assertAlmostEqual(float(fd2.term), 12.0, delta=1e-5)

        # grad, jacobian, hessian finite differences.
        gf = s.submit('grad(f, [2, 0], method: "finite_difference", step: 1e-5)')
        self.assertAlmostEqual(float(gf[0].term), 0.0, delta=1e-8)
        self.assertAlmostEqual(float(gf[1].term), 5.0, delta=1e-8)
        jf = s.submit('jacobian(vecF, [2, 0], method: "finite_difference", step: 1e-5)')
        self.assertAlmostEqual(float(jf[0][1].term), 2.0, delta=1e-8)
        self.assertAlmostEqual(float(jf[1][0].term), 4.0, delta=1e-8)
        hf = s.submit('hessian(f, [2, 0], method: "finite_difference", step: 1e-4)')
        self.assertAlmostEqual(float(hf[0][1].term), 4.0, delta=1e-6)
        self.assertAlmostEqual(float(hf[1][0].term), 4.0, delta=1e-6)

    def test_real_powers_and_conditions_survive_differentiation(self):
        s = Session()
        s.submit("symbol z: Real; a := assuming z > 0 { 2 }")
        # For real cube roots the derivative at -8 is 1/(3 * (-2)^2).
        self.assertEqual(s.submit("diff(fn(x) => x^(1/3), -8)").term, sp.Rational(1, 12))
        self.assertEqual(s.submit("diff(fn(x) => x^(2/3), -8)").term, -sp.Rational(1, 3))
        for expr in ("x/x", "x^0", "x/z"):
            with self.subTest(expr=expr):
                result = s.submit(f"diff(fn(x) => {expr}, z)")
                self.assertIn(sp.Ne(s.env["z"].term, 0), result.guards)
        self.assertEqual(
            show(s.submit("diff(fn(x) => if x > 0 then 3 else 4, a)")), "0 where z > 0"
        )
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(floor, numeric(2))")
        with self.assertRaisesRegex(FormaError, "E_LIMIT"):
            s.submit("diff(sin, 0, 1000000)")

    def test_sampling_checks_center_domain_and_real_inputs(self):
        s = Session()
        s.submit("symbol z: Real; a := assuming z > 0 { 2 }; count(n: Int) := n^2")
        options = 'method: "finite_difference", step: 1'
        for code, expr in [
            ("E_TYPE", "count, 2"),
            ("E_DOMAIN", "fn(x) => 1/x, 0"),
            ("E_DOMAIN", "fn(x) => x/x, 0"),
            ("E_DOMAIN", "abs, 0"),
            ("E_UNDECIDED", "fn(x) => a*x, 2"),
        ]:
            with self.subTest(expr=expr), self.assertRaisesRegex(FormaError, code):
                s.submit(f"diff({expr}, {options})")
        self.assertEqual(s.submit(f"typeOf(diff(sin, 1, {options}))"), "Approx[Real]")
        self.assertEqual(
            s.submit(f"typeOf(grad(fn(x) => x^2, [1], {options}))"), "Vec[1, Approx[Real]]"
        )

    def test_validation_and_effect_rejection(self):
        s = Session()
        s.submit("symbol x: Real; f(t: Real) := t^2; proc noisy(t: Real) { print(t); t }")
        for code, src in [
            ("E_EFFECT", "diff(noisy, 1)"),
            ("E_TYPE", "diff(fn(t) => [t, t^2], 1)"),
            ("E_UNSUPPORTED", 'diff(f, 1, 2, convention: "clarke")'),
            ("E_ARG", 'diff(f, 1, method: "finite_difference")'),
            ("E_ARG", 'diff(f, 1, method: "finite_difference", step: 0)'),
            ("E_ARG", 'diff(f, 1, method: "finite_difference", step: -1)'),
            ("E_MODE", 'exact(diff(f, 1, method: "finite_difference", step: 1e-5))'),
            ("E_UNSUPPORTED", "diff(f, 1, step: 1e-5)"),
            ("E_UNSUPPORTED", 'diff(x^2, x, method: "autodiff")'),
            (
                "E_UNSUPPORTED",
                'hessian(fn(a, b) => a*b, [1, 2], method: "finite_difference", step: 1e-4, scheme: "forward")',
            ),
            ("E_DOMAIN", "diff(f, 1, -1)"),
        ]:
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, code):
                s.submit(src)


if __name__ == "__main__":
    unittest.main()
