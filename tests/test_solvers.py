import math
import unittest
from importlib.util import find_spec

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show
from tests.test_models import SUPPLY, WORKSHOP


class SolverTests(unittest.TestCase):
    def test_numeric_status_and_binary_values(self):
        p = Session().submit(SUPPLY + "numeric(solve(Supply(19/2)))")
        self.assertEqual(show(p["point"]["use"]), "[1, 0, 1]")
        self.assertEqual(p["status"], "optimal")
        self.assertTrue(all(v.approximate for v in p["point"]["q"]))

    def test_no_implicit_method_change(self):
        with self.assertRaisesRegex(FormaError, "E_MODE"):
            Session().submit(WORKSHOP + 'exact(solve(Workshop(10,9),method:"highs"))')
        r = Session().submit(WORKSHOP + 'solve(Workshop(10,9),method:"unknown")')
        self.assertEqual(r["termination"], "unsupported")

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_rational_cross_check(self):
        s = Session()
        s.submit(WORKSHOP + "instance:=Workshop(10,9)")
        exact = s.submit("solve(instance)")
        approx = s.submit('solve(instance,backend:"scipy")')
        self.assertEqual(exact["trace"]["digest"], approx["trace"]["digest"])
        self.assertEqual(exact["trace"]["kind"], "exact")
        self.assertEqual(approx["trace"]["kind"], "approximate")
        self.assertTrue(approx["point"]["a"].approximate)
        self.assertFalse(exact["point"]["a"].approximate)
        self.assertEqual(approx["trace"]["boundDirection"], "upper")
        for trial in (exact, approx):
            a, b = (float(trial["point"][k].term) for k in ("a", "b"))
            tol = trial["trace"].get("validationAtol", 0)
            self.assertGreaterEqual(min(a, b), 0)
            self.assertLessEqual(2 * a + b, 10 + tol)
            self.assertLessEqual(a + 2 * b, 9 + tol)
            self.assertTrue(math.isclose(3 * a + 2 * b, 49 / 3, rel_tol=1e-12))
            self.assertEqual(trial["evidence"], "solver_report")

    @unittest.skipUnless(find_spec("scipy"), "requires the solvers extra")
    def test_milp(self):
        r = Session().submit(SUPPLY + 'solve(Supply(19/2),method:"highs")')
        self.assertEqual(r["termination"], "completed")
        self.assertEqual(show(r["point"]["use"]), "[1, 0, 1]")
        self.assertTrue(all(v.approximate for v in r["point"]["q"]))
        self.assertAlmostEqual(float(r["objectives"]["cost"].term), 37.5)
        self.assertEqual(r["trace"]["boundDirection"], "lower")
