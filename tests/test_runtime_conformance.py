import unittest

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import Collection, Interval


class RuntimeConformanceTests(unittest.TestCase):
    def test_guarded_tolerance_and_eager_initializer(self):
        s = Session()
        s.submit("symbol x: Real")
        with self.assertRaisesRegex(FormaError, "E_UNDECIDED"):
            s.submit("do {var k := 1; if x > 0 then do {v := do {k <- 2; 1}; v} else 1; k}")
        result = s.submit("near([1], [1], atol: assuming x>0 {1})")
        self.assertEqual(result.guards, (s.env["x"].term > 0,))

    def test_symbolic_if_rejects_external_cell_update_but_allows_local_var(self):
        s = Session()
        with self.assertRaises(FormaError) as err:
            s.submit(
                """
                symbol x: Real
                f(t: Real) := do {
                    var c := 0
                    if t > 0 then do { c <- 1; c } else do { c <- 2; c }
                }
                f(x)
                """
            )
        self.assertEqual(err.exception.code, "E_UNDECIDED")

        # Isolated local var inside a pure symbolic branch is allowed.
        pw = s.submit(
            """
            symbol y: Real
            g(t: Real) := if t > 0 then do { var k := t; k <- k + 1; k } else do { var m := t; m <- m - 1; m }
            g(y)
            """
        )
        self.assertEqual(s.submit("subst(g(y), y = 3)").term, 4)
        self.assertEqual(s.submit("subst(g(y), y = -3)").term, -4)
        self.assertIsNotNone(pw)

    def test_symbolic_logic_rejects_rhs_external_cell_update(self):
        s = Session()
        with self.assertRaises(FormaError) as err:
            s.submit(
                """
                symbol x: Real
                h(t: Real) := do {
                    var flag := 0
                    (t > 0) and do { flag <- 1; true }
                }
                h(x)
                """
            )
        self.assertEqual(err.exception.code, "E_UNDECIDED")

        # Short-circuit on decided LHS still skips RHS safely.
        self.assertEqual(
            s.submit(
                """
                k(t: Real) := do {
                    var flag := 0
                    (t > 0) and do { flag <- 1; true }
                    flag
                }
                k(-1)
                """
            ).term,
            0,
        )

    def test_symbolic_if_arrays_and_approximate_provenance(self):
        s = Session()
        vec = s.submit(
            """
            symbol x: Real
            v := if x > 0 then [x, 1 / x] else [-x, 2]
            v
            """
        )
        self.assertIsInstance(vec, tuple)
        self.assertEqual(len(vec), 2)
        at_pos = s.submit("subst(v, x = 2)")
        self.assertEqual([e.term for e in at_pos], [2, sp.Rational(1, 2)])
        at_neg = s.submit("subst(v, x = -2)")
        self.assertEqual([e.term for e in at_neg], [2, 2])

        # Approximate provenance propagates through symbolic Piecewise.
        approx_pw = s.submit("if x > 0 then numeric(1) else 2")
        self.assertTrue(approx_pw.approximate)

        # Mismatched branch shapes raise E_SHAPE.
        with self.assertRaises(FormaError) as shape_err:
            s.submit("if x > 0 then [1, 2] else [1, 2, 3]")
        self.assertEqual(shape_err.exception.code, "E_SHAPE")

    def test_linear_assumption_entailment_in_if_while_and_interval(self):
        s = Session()
        # 1D and multivariate transitive linear entailment decide `if`.
        self.assertEqual(
            s.submit("symbol x: Real; assuming x > 2 { if x > 0 then 10 else -10 }").term, 10
        )
        self.assertEqual(
            s.submit(
                "symbol y: Real; assuming x > 0 and y > x { if y > 0 then y else -y }"
            ).term,
            s.env["y"].term,
        )
        self.assertEqual(
            s.submit("assuming x > 2 { if x <= 1 then 10 else 20 }").term, 20
        )

        # `while` with condition refuted by active assumption terminates in 0 steps.
        self.assertEqual(
            s.submit(
                """
                assuming x > 0 {
                    do {
                        var count := 0
                        while x < 0 {
                            count <- count + 1
                        }
                        count
                    }
                }
                """
            ).term,
            0,
        )

        # `interval(a, b)` succeeds under `assuming a <= b` and carries its guard.
        iv = s.submit("symbol a: Real, b: Real; assuming a < b { interval(a, b) }")
        self.assertIsInstance(iv, Interval)
        self.assertTrue(iv.guards)

        # Without the ordering assumption, symbolic `interval(a, b)` still fails E_DOMAIN.
        with self.assertRaises(FormaError) as iv_err:
            s.submit("interval(a, b)")
        self.assertEqual(iv_err.exception.code, "E_DOMAIN")

    def test_subst_preserves_approximate_and_checks_simplified_guards(self):
        s = Session()
        val = s.submit("symbol x: Real; expr := numeric(1.5) * x; subst(expr, x = 2)")
        self.assertTrue(val.approximate)
        self.assertAlmostEqual(float(val.term), 3.0, places=10)

        # Simplified guard violation: sqrt(4) = 2 violates x != 2.
        with self.assertRaises(FormaError) as err1:
            s.submit("q := 1 / (x - 2); subst(q, x = sqrt(4))")
        self.assertEqual(err1.exception.code, "E_DOMAIN")

        # Assumption-contradicted guard violation: assuming z = 2 contradicts z - 2 != 0.
        with self.assertRaises(FormaError) as err2:
            s.submit("symbol z: Real; assuming z = 2 { subst(1 / (x - 2), x = z) }")
        self.assertEqual(err2.exception.code, "E_DOMAIN")

    def test_set_dedup_seq_map_and_approximate_set_reduction_order(self):
        s = Session()
        dedup = s.submit("symbol x: Real; set((x + 1)^2, x^2 + 2*x + 1, 2/4, 1/2)")
        self.assertIsInstance(dedup, Collection)
        self.assertEqual(dedup.name, "set")
        self.assertEqual(len(dedup.items), 2)

        # map over seq preserves seq and allows variable-shape outputs.
        mapped = s.submit("map(fn(n) => [k for k in 1..n], seq(1, 2, 3))")
        self.assertIsInstance(mapped, Collection)
        self.assertEqual(mapped.name, "seq")
        self.assertEqual([len(item) for item in mapped.items], [1, 2, 3])

        # Approximate reduction over unordered set records evaluationOrder in trace.
        approx_sum = s.submit("sum(v in set(numeric(1/3), numeric(2/3), numeric(1)), v)")
        self.assertTrue(approx_sum.approximate)
        self.assertIn("evaluationOrder", approx_sum.trace)
        self.assertEqual(len(approx_sum.trace["evaluationOrder"]), 3)

    def test_near_arrays_and_floor_ceil_complex_rejection(self):
        s = Session()
        self.assertIs(s.submit("near([1, 2], [1 + 1e-12, 2 - 1e-12])").term, sp.true)
        self.assertIs(s.submit("near([[1, 2], [3, 4]], [[1, 2], [3, 5]])").term, sp.false)
        with self.assertRaises(FormaError) as shape_err:
            s.submit("near([1, 2], [1, 2, 3])")
        self.assertEqual(shape_err.exception.code, "E_SHAPE")
        with self.assertRaises(FormaError) as tol_err:
            s.submit("symbol eps: Real; near(1, 1, atol: eps)")
        self.assertEqual(tol_err.exception.code, "E_ARG")

        for fn_name in ("floor", "ceil"):
            with self.subTest(fn=fn_name):
                with self.assertRaises(FormaError) as c_err:
                    s.submit(f"{fn_name}(1 + im)")
                self.assertEqual(c_err.exception.code, "E_TYPE")


if __name__ == "__main__":
    unittest.main()
