import math
import unittest

from forma.runtime import Session
from forma.values import Collection, Interval


class CertifiedIntervalSolveTests(unittest.TestCase):
    def test_rounding_must_not_move_a_solution_outside_its_domain(self):
        report = Session().submit(
            "symbol x:Real; numeric(solve(cos(x)=x, x in interval(739/1000,740/1000)),digits:1)"
        )
        self.assertNotEqual(report["coverage"], "complete")
        self.assertFalse(report["values"].items)
        self.assertIn("unresolvedIntervals", report["trace"])

    def test_single_transcendental_root_cos_x_equals_x(self):
        s = Session()
        rep = s.submit("symbol x: Real; solve(cos(x) = x, x in interval(0, 1))")
        self.assertEqual(rep["coverage"], "complete")
        self.assertEqual(rep["trace"]["method"], "interval_isolation")
        self.assertEqual(rep["trace"]["evidence"], "checked_enclosure")
        vals = rep["values"]
        self.assertIsInstance(vals, Collection)
        self.assertEqual(len(vals.items), 1)
        root = vals.items[0]
        self.assertTrue(root.approximate)
        self.assertAlmostEqual(float(root.term), 0.7390851332151607, places=12)
        self.assertIsInstance(root.trace["enclosure"], Interval)
        self.assertTrue(root.trace["error"]["unique"])

    def test_multi_root_transcendental_sin_x_equals_half_x(self):
        s = Session()
        rep = s.submit("symbol x: Real; solve(sin(x) = x / 2, x in interval(-3, 3))")
        self.assertEqual(rep["coverage"], "complete")
        self.assertEqual(rep["trace"]["evidence"], "checked_enclosure")
        items = rep["values"].items
        self.assertEqual(len(items), 3)
        r0, r1, r2 = items
        self.assertAlmostEqual(float(r0.term), -1.895494267033981, places=12)
        self.assertEqual(r1.term, 0)
        self.assertFalse(r1.approximate)
        self.assertAlmostEqual(float(r2.term), 1.895494267033981, places=12)

    def test_two_roots_exp_equals_3x_and_quintic_root(self):
        s = Session()
        rep = s.submit("symbol x: Real; solve(exp(x) = 3 * x, x in interval(0, 2))")
        self.assertEqual(rep["coverage"], "complete")
        items = rep["values"].items
        self.assertEqual(len(items), 2)
        for item in items:
            xv = float(item.term)
            self.assertAlmostEqual(math.exp(xv), 3.0 * xv, places=11)
        self.assertAlmostEqual(float(items[0].term), 0.6190612867359452, places=10)
        self.assertAlmostEqual(float(items[1].term), 1.512134551657842, places=10)

        quintic = s.submit("solve(x^5 - x - 1 = 0, x in interval(0, 2))")
        self.assertEqual(quintic["coverage"], "complete")
        self.assertEqual(len(quintic["values"].items), 1)
        qroot = float(quintic["values"].items[0].term)
        self.assertAlmostEqual(qroot**5 - qroot - 1.0, 0.0, places=11)
        self.assertAlmostEqual(qroot, 1.1673039782614187, places=12)

    def test_exact_nonexistence_and_exact_tangent_root(self):
        s = Session()
        # Strictly positive on [-1, 1]: exact nonexistence works even in exact() mode.
        empty = s.submit("symbol x: Real; exact(solve(x^2 + cos(x) = 0, x in interval(-1, 1)))")
        self.assertEqual(empty["coverage"], "complete")
        self.assertEqual(len(empty["values"].items), 0)
        self.assertEqual(empty["trace"]["evidence"], "checked_nonexistence")
        self.assertEqual(empty["trace"]["kind"], "exact")

        # Strict convexity certifies exact tangent root exp(x) - 1 - x = 0 -> {0} even in exact().
        tangent = s.submit("exact(solve(exp(x) = 1 + x, x in interval(-1, 1)))")
        self.assertEqual(tangent["coverage"], "complete")
        self.assertEqual([v.term for v in tangent["values"].items], [0])
        self.assertEqual(tangent["trace"]["kind"], "exact")

    def test_exact_mode_forbids_approximate_enclosures_and_unbounded_stays_unknown(self):
        s = Session()
        exact_trans = s.submit("symbol x: Real; exact(solve(cos(x) = x, x in interval(0, 1)))")
        self.assertEqual(exact_trans["coverage"], "unknown")
        self.assertEqual(len(exact_trans["values"].items), 0)

        # Unbounded transcendental equation remains unknown (no domain interval).
        unbounded = s.submit("solve(cos(x) = x, x)")
        self.assertEqual(unbounded["coverage"], "unknown")

    def test_irrational_double_root_does_not_falsely_claim_complete(self):
        s = Session()
        rep = s.submit("symbol x: Real; solve((cos(x) - x)^2 = 0, x in interval(0, 1))")
        self.assertNotEqual(rep["coverage"], "complete")
        self.assertIn("unresolvedIntervals", rep["trace"])

    def test_bounded_integer_and_binary_enumeration(self):
        s = Session()
        # 3^2 + 2^3 = 9 + 8 = 17; n^2 + 2^n = 12 has no integer solution in [0, 10].
        rep = s.submit("symbol n: Int; solve(n^2 + 2^n = 17, n in interval(0, 10))")
        self.assertEqual(rep["coverage"], "complete")
        self.assertEqual(rep["trace"]["method"], "integer_enumeration")
        self.assertEqual([v.term for v in rep["values"].items], [3])

        empty_int = s.submit("solve(n^2 + 2^n = 12, n in interval(0, 10))")
        self.assertEqual(empty_int["coverage"], "complete")
        self.assertEqual(list(empty_int["values"].items), [])

        trig_int = s.submit("solve(sin(pi * n / 2) = 1, n in interval(0, 6))")
        self.assertEqual(trig_int["coverage"], "complete")
        self.assertEqual([v.term for v in trig_int["values"].items], [1, 5])

        # Domain guard respected during integer enumeration: exclude n = 2 for (n-2)/(n-2) = 1.
        guarded = s.submit("solve((n - 2) / (n - 2) = 1, n in interval(0, 4))")
        self.assertEqual(guarded["coverage"], "complete")
        self.assertEqual([v.term for v in guarded["values"].items], [0, 1, 3, 4])

    def test_irrational_interval_endpoints(self):
        s = Session()
        rep = s.submit("symbol x: Real; solve(sin(x) = x / 2, x in interval(-pi, pi))")
        self.assertEqual(rep["coverage"], "complete")
        self.assertEqual(len(rep["values"].items), 3)


if __name__ == "__main__":
    unittest.main()
