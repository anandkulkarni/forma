import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


class SystemSolverTests(unittest.TestCase):
    def test_unresolved_factors_never_imply_complete_coverage(self):
        s = Session()
        s.submit("symbol x: Real, y: Real")
        # x^5 - x - 1 changes sign between 1 and 2. Multiplying by x adds
        # the easy root zero, which cannot be the whole solution set either.
        for p in ("x^5 - x - 1", "x*(x^5 - x - 1)"):
            r = s.submit(f"solve([{p}=0, y=x], [x,y])")
            self.assertEqual(r["coverage"], "unknown")

    def test_polynomial_systems_real_complex_int_and_rat(self):
        s = Session()
        s.submit("symbol x: Real, y: Real, z: Real")
        # 1. Symmetric quadratic system.
        r1 = s.submit("solve([x + y = 3, x*y = 2], [x, y])")
        self.assertEqual(r1["coverage"], "complete")
        self.assertEqual(r1["trace"]["method"], "groebner")
        self.assertEqual(show(r1["values"]), "set([1, 2], [2, 1])")

        # 2. Circle-line intersection: x^2 + y^2 = 5, x - y = 1 => (-1, -2), (2, 1).
        r2 = s.submit("solve([x^2 + y^2 = 5, x - y = 1], [x, y])")
        self.assertEqual(r2["coverage"], "complete")
        self.assertEqual(show(r2["values"]), "set([-1, -2], [2, 1])")

        # 3. 3-variable nonlinear system: x + y + z = 6, x*y + y*z + z*x = 11, x*y*z = 6
        # Permutations of (1, 2, 3) => 6 solutions.
        r3 = s.submit("solve([x + y + z = 6, x*y + y*z + z*x = 11, x*y*z = 6], [x, y, z])")
        self.assertEqual(r3["coverage"], "complete")
        self.assertEqual(len(r3["values"].items), 6)

        # 4. System with mixed real and complex roots filters strictly by Real domain.
        r4 = s.submit("solve([x^2 = y, y^2 = x], [x, y])")
        self.assertEqual(r4["coverage"], "complete")
        self.assertEqual(show(r4["values"]), "set([0, 0], [1, 1])")

        # 5. Over Complex, all 4 roots of x^2 = y, y^2 = x appear.
        s.submit("symbol u: Complex, v: Complex")
        rc = s.submit("solve([u^2 = v, v^2 = u], [u, v])")
        self.assertEqual(rc["coverage"], "complete")
        self.assertEqual(len(rc["values"].items), 4)

        # 6. Complex-only system: empty over Real, two solutions over Complex.
        self.assertEqual(
            show(s.submit("solve([x^2 + y^2 + 1 = 0, x = y], [x, y]).values")),
            "set()",
        )
        self.assertEqual(
            s.submit("solve([x^2 + y^2 + 1 = 0, x = y], [x, y]).coverage"),
            "complete",
        )
        rc2 = s.submit("solve([u^2 + v^2 + 1 = 0, u = v], [u, v])")
        self.assertEqual(rc2["coverage"], "complete")
        self.assertEqual(len(rc2["values"].items), 2)

        # 7. Int and Rat domains filter out irrational and fractional solutions.
        s.submit("symbol a: Int, b: Int, p: Rat, q: Rat")
        self.assertEqual(
            show(s.submit("solve([a^2 + b^2 = 4, a = b], [a, b]).values")),
            "set()",
        )
        self.assertEqual(
            show(s.submit("solve([p^2 + q^2 = 4, p = q], [p, q]).values")),
            "set()",
        )
        self.assertEqual(
            show(s.submit("solve([a^2 + b^2 = 2, a = b], [a, b]).values")),
            "set([-1, -1], [1, 1])",
        )
        # Linear Rat system with irrational solution pi/2 is filtered out.
        self.assertEqual(
            show(s.submit("solve([p + q = pi, p - q = 0], [p, q]).values")),
            "set()",
        )

    def test_nullstellensatz_inconsistent_and_rational_guard_preservation(self):
        s = Session()
        s.submit("symbol x: Real, y: Real")
        # Inconsistent polynomial ideal => Nullstellensatz complete empty set.
        inc = s.submit("solve([x^2 + y^2 = 1, x^2 + y^2 = 2], [x, y])")
        self.assertEqual(inc["coverage"], "complete")
        self.assertEqual(show(inc["values"]), "set()")
        self.assertEqual(inc["trace"]["evidence"], "nullstellensatz")

        # Rational system clears denominators while preserving nonzero denominator guards.
        rat = s.submit("solve([1/x + 1/y = 5/6, x + y = 5], [x, y])")
        self.assertEqual(rat["coverage"], "complete")
        self.assertEqual(show(rat["values"]), "set([2, 3], [3, 2])")

        # Cancelled pole guard x != 0 excludes (0, 0).
        guarded = s.submit("solve([x*(1/x - 1) = 0, y = x], [x, y])")
        self.assertEqual(guarded["coverage"], "complete")
        self.assertEqual(show(guarded["values"]), "set([1, 1])")

    def test_binary_systems_enumeration(self):
        s = Session()
        s.submit("symbol x: Binary, y: Binary, z: Binary")
        r = s.submit("solve([x + y + z = 2, x*y = 0], [x, y, z])")
        self.assertEqual(r["coverage"], "complete")
        self.assertEqual(r["trace"]["method"], "binary_enumeration")
        self.assertEqual(show(r["values"]), "set([0, 1, 1], [1, 0, 1])")

    def test_honest_unknown_and_unannotated_domain_checks(self):
        s = Session()
        s.submit("symbol x: Real, y: Real, k: Real")
        # Positive-dimensional variety (even x^2 + y^2 = 0) stays honestly unknown.
        self.assertEqual(s.submit("solve([x^2 + y^2 = 0], [x, y]).coverage"), "unknown")
        # Underdetermined linear family stays unknown.
        self.assertEqual(s.submit("solve([x + y = 3, 2*x + 2*y = 6], [x, y]).coverage"), "unknown")
        # Free parameter stays unknown.
        self.assertEqual(s.submit("solve([x + y = k, x*y = 1], [x, y]).coverage"), "unknown")
        # Transcendental nonlinear system stays unknown.
        self.assertEqual(s.submit("solve([sin(x) + y = 1, x + cos(y) = 2], [x, y]).coverage"), "unknown")
        # Approximate coefficients stay unknown.
        self.assertEqual(
            s.submit("solve([x + y = numeric(3), x*y = 2], [x, y]).coverage"),
            "unknown",
        )
        # Budget 0 stays unknown.
        s0 = Session(budget=0)
        s0.submit("symbol x: Real, y: Real")
        self.assertEqual(s0.submit("solve([x + y = 3, x*y = 2], [x, y]).coverage"), "unknown")

        # Unannotated symbols with nonreal roots require explicit domain annotation.
        su = Session()
        su.submit("symbol a, b")
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            su.submit("solve([a^2 + 1 = 0, b = 0], [a, b])")


if __name__ == "__main__":
    unittest.main()
