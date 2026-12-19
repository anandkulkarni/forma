import unittest
from pathlib import Path
from unittest.mock import patch

import sympy as sp

from forma.runtime import Session


class ProofTests(unittest.TestCase):
    def test_box(self):
        source = (Path(__file__).parents[1] / "examples/box-bound.forma").read_text()
        s = Session()
        reports = s.submit(source, mode="verify")
        self.assertEqual(set(reports), {"boxBound", "feasible", "attained"})
        for r in reports.values():
            self.assertEqual(r["status"], "verified")
            self.assertFalse(r["goals"])
        s.submit(source)
        self.assertEqual(s.submit("verify(boxBound).digest"), reports["boxBound"]["digest"])

    def test_open_guards(self):
        report = Session().submit("theorem risky(x: Real) prove x/x=1 by ring; verify(risky)")
        self.assertEqual(report["status"], "open")
        self.assertIn("x != 0", report["goals"])

    def test_no_proof_from_evaluation(self):
        for status, src in [
            ("open", "theorem t(x:Real) prove x^2>=0"),
            ("failed", "theorem t(x:Real) prove x+1=x by ring"),
            ("failed", "theorem t(x:Real) prove x^2>=1 by squares"),
            ("failed", "theorem t(x:Real) given x>=0 prove x>0 by order"),
            ("failed", "theorem t(x:Real) prove x>=0 by {have bad: x=0 by ring; finish order}"),
            ("unsupported", "theorem t() prove numeric(pi)>3 by order"),
            ("unsupported", "theorem t(x:Real) prove sin(x)<=1 by order"),
            ("verified", "theorem t(x:Real) given 2*x<=8 prove x<=4 by order"),
            ("verified", "theorem t(x:Real) prove (x+1)^2=x^2+2*x+1 by ring"),
            ("verified", "theorem t(x:Real) prove 2*(x-1)^2>=0 by nonnegative"),
        ]:
            with self.subTest(src=src):
                self.assertEqual(Session().submit(src, mode="verify")["t"]["status"], status)

    def test_never_execute_effects_during_verification(self):
        out = []
        s = Session(output=out.append)
        r = s.submit("print(42); v:=1/0; theorem good() prove 1+1=2 by ring", mode="verify")
        self.assertEqual(out, [])
        self.assertEqual(r["good"]["status"], "verified")

    def test_extended_proof_fragment_and_source_cache(self):
        # Sum of squares, Int/Rat function unfolding, constant nonpositive powers, and negated comparisons.
        src = """
        sq(n: Int): Int := n^2
        half(q: Rat): Rat := q/2
        theorem sos(x: Real, y: Real) prove 4*(x - 1)^2 + y^2 >= 0 by squares
        theorem intFn(n: Int) prove sq(n) >= 0 by squares
        theorem ratFn(q: Rat) given q >= 2 prove half(q) >= 1 by order
        theorem constPow() prove 2^0 + 2^-3 = 9/8 by ring
        theorem negated(x: Real) given not (x < 0) prove x >= 0 by order
        """
        reports = Session().submit(src, file="sample.forma", mode="verify")
        for name in ("sos", "intFn", "ratFn", "constPow", "negated"):
            with self.subTest(name=name):
                self.assertEqual(reports[name]["status"], "verified")
                self.assertTrue(reports[name]["source"].startswith("sample.forma:"))
        # Non-constant zero/negative powers still generate nonzero obligations.
        r = Session().submit("theorem z(x: Real) prove x^0 = 1 by ring", mode="verify")["z"]
        self.assertEqual(r["status"], "open")
        self.assertIn("x != 0", r["goals"])
        # Negative sum-of-squares fails.
        bad = Session().submit("theorem bad(x: Real) prove -x^2 >= 0 by squares", mode="verify")[
            "bad"
        ]
        self.assertEqual(bad["status"], "failed")

    def test_negation_and_strict_hypotheses(self):
        # §13. Negating a disjunction yields both inequalities, and negating a
        # comparison chain yields the corresponding disjunction.
        for statement, status in (
            ("given not (x<0 or x>1) prove 0<=x<=1", "verified"),
            ("given not (x<=0) prove x>0", "verified"),
            ("given not (x=0) prove x!=0", "verified"),
            ("given not (x<0) prove x>0", "failed"),
            ("given not (0<x<1) prove x<=0", "failed"),
            ("given not (0<x<1) prove x<=0 or x>=1", "verified"),
        ):
            with self.subTest(statement=statement):
                src = f"theorem t(x:Real) {statement} by order"
                self.assertEqual(Session().submit(src, mode="verify")["t"]["status"], status)

    def test_proof_context_isolation(self):
        def verify(body, filename):
            src = f"f(x):={body}; theorem t(x:Real) prove f(x)=x by ring"
            return Session().submit(src, file=filename, mode="verify")["t"]

        r = verify("x", "first.forma")
        r["status"] = "failed"
        self.assertEqual(verify("x", "first.forma")["status"], "verified")
        self.assertTrue(verify("x", "second.forma")["source"].startswith("second.forma:"))
        other = verify("x+1", "first.forma")
        self.assertNotEqual(r["digest"], other["digest"])
        self.assertEqual(other["status"], "failed")

    def test_lean4_translation_preserves_obligations(self):
        from forma.compiler import Compiler
        from forma.lean import LEAN_MAPPING_VERSION, check_with_lean, translate_program

        # Translate the complete Section 13 box-bound proof without any sorry.
        box_src = (Path(__file__).parents[1] / "examples/box-bound.forma").read_text()
        prog = Compiler().compile(box_src, "box-bound.forma")
        lean_text, arts = translate_program(prog, "box-bound.forma")
        self.assertIn(LEAN_MAPPING_VERSION, lean_text)
        self.assertIn("import Mathlib.Tactic", lean_text)
        self.assertEqual(set(arts), {"boxBound", "feasible", "attained"})
        for name, art in arts.items():
            with self.subTest(name=name):
                self.assertEqual(art.status, "translated")
                self.assertEqual(art.obligations, ())
                self.assertNotIn("sorry", art.lean_source)
        self.assertIn("have identity :", arts["boxBound"].lean_source)
        self.assertIn("linarith", arts["boxBound"].lean_source)

        # Division by a variable MUST emit an explicit nonzero obligation and open status (Spec A13).
        risky_prog = Compiler().compile(
            "theorem risky(x: Real) prove x/x = 1 by ring", "risky.forma"
        )
        risky_lean, risky_arts = translate_program(risky_prog, "risky.forma")
        art = risky_arts["risky"]
        self.assertEqual(art.status, "open_obligations")
        self.assertIn("x != 0", art.obligations)
        self.assertIn("risky_obligation_1", risky_lean)
        self.assertIn("(h_def_1 : (x) ≠ 0)", risky_lean)

        # Transcendental statements are cleanly marked unsupported.
        unsup_prog = Compiler().compile("theorem t(x: Real) prove sin(x) <= 1 by order", "u.forma")
        _, unsup_arts = translate_program(unsup_prog, "u.forma")
        self.assertEqual(unsup_arts["t"].status, "unsupported")

        with patch("forma.lean.shutil.which", return_value=None):
            self.assertEqual(check_with_lean(lean_text)["status"], "unavailable")

    def test_hypothesis_cannot_justify_its_own_guard(self):
        from forma.compiler import Compiler
        from forma.lean import translate_program

        src = "theorem t(x:Real) given 1/x>0 prove x>0 by order"
        text, artifacts = translate_program(Compiler().compile(src))
        self.assertEqual(artifacts["t"].status, "open_obligations")
        lemma = next(line for line in text.splitlines() if line.startswith("lemma "))
        self.assertNotIn("h_given", lemma)
        self.assertIn("≠ 0", lemma)
        self.assertNotIn("sorry", text)

    def test_compiler_success_is_not_proof_evidence(self):
        from forma.lean import check_with_lean

        with (
            patch("forma.lean.shutil.which", return_value="lean"),
            patch("forma.lean.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            probe = check_with_lean("theorem bad : False := by sorry")
            self.assertTrue(probe["compiled"])
            self.assertEqual(probe["status"], "open")

    def test_linear_witness_with_strict_and_disequalities(self):
        from forma import linear

        # x >= 0, x <= 2, y > 0, x + y <= 3, x != 0, y != 1, x + y != 2
        weak = [
            (sp.Rational(-1), sp.Rational(0), sp.Rational(0)),
            (sp.Rational(1), sp.Rational(0), sp.Rational(2)),
            (sp.Rational(1), sp.Rational(1), sp.Rational(3)),
        ]
        strict = [(sp.Rational(0), sp.Rational(-1), sp.Rational(0))]
        neqs = [
            ((sp.Rational(1), sp.Rational(0)), sp.Rational(0)),
            ((sp.Rational(0), sp.Rational(1)), sp.Rational(1)),
            ((sp.Rational(1), sp.Rational(1)), sp.Rational(2)),
        ]
        pt = linear.witness(weak, strict, neqs)
        self.assertIsNotNone(pt)
        x, y = pt
        self.assertTrue(0 <= x <= 2 and y > 0 and x + y <= 3)
        self.assertTrue(x != 0 and y != 1 and x + y != 2)

        # Infeasible: x >= 1, x <= 1, x != 1.
        self.assertIsNone(
            linear.witness(
                [(sp.Rational(-1), sp.Rational(-1)), (sp.Rational(1), sp.Rational(1))],
                [],
                [((sp.Rational(1),), sp.Rational(1))],
            )
        )

    def test_checked_counterexample_refutation(self):
        from forma.syntax import FormaError

        # Default verify() keeps open/failed status; refute: true finds checked counterexamples.
        s = Session()
        s.submit(
            """
            theorem zeroBad() prove 1 = 2
            theorem linBad(x: Real, y: Real) given 3*x + 7*y >= 100 and x <= 10 and y <= 20 prove x + y >= 25
            theorem neqBad(x: Real) given x >= 0 and x != 0 prove x > 1
            theorem quadBad(x: Real) prove x^2 >= x by squares
            theorem shiftedQuad(x: Real) prove (x - 100/3)^2 >= 1
            theorem intTrue(n: Int) given n > 0 prove n >= 1
            theorem realFalse(x: Real) given x > 0 prove x >= 1
            theorem intFalse(n: Int) given 2*n >= 5 prove n >= 4
            theorem okOpen(x: Real) prove x^2 >= 0
            theorem risky(x: Real) prove x/x = 2
            theorem inconsistent(x: Real) given x > 1 and x < 0 prove x > 5
            theorem good(x: Real) prove (x + 1)^2 = x^2 + 2*x + 1 by ring
            """
        )
        # Constant false theorem.
        r0 = s.submit("verify(zeroBad, refute: true)")
        self.assertEqual(r0["status"], "refuted")
        self.assertEqual(r0["evidence"], "checked_counterexample")
        self.assertEqual(r0["counterexample"], {})
        self.assertEqual(r0["goals"], ())

        # Linear multivariate refutation via exact Fourier-Motzkin witness.
        r_lin = s.submit("verify(linBad, refute: true)")
        self.assertEqual(r_lin["status"], "refuted")
        cx = r_lin["counterexample"]["x"].term
        cy = r_lin["counterexample"]["y"].term
        self.assertTrue(3 * cx + 7 * cy >= 100 and cx <= 10 and cy <= 20 and cx + cy < 25)

        # Disequality hypothesis respected.
        r_neq = s.submit("verify(neqBad, refute: true)")
        self.assertEqual(r_neq["status"], "refuted")
        nx = r_neq["counterexample"]["x"].term
        self.assertTrue(nx > 0 and nx <= 1)

        # Polynomial root-midpoint counterexamples.
        r_quad = s.submit("verify(quadBad, refute: true)")
        self.assertEqual(r_quad["status"], "refuted")
        qx = r_quad["counterexample"]["x"].term
        self.assertTrue(qx**2 < qx)
        self.assertEqual(s.submit("verify(quadBad).status"), "failed")

        r_shift = s.submit("verify(shiftedQuad, refute: true)")
        self.assertEqual(r_shift["status"], "refuted")
        sx = r_shift["counterexample"]["x"].term
        self.assertTrue((sx - sp.Rational(100, 3)) ** 2 < 1)

        # Int vs Real domain soundness.
        self.assertEqual(s.submit("verify(intTrue, refute: true).status"), "open")
        r_real = s.submit("verify(realFalse, refute: true)")
        self.assertEqual(r_real["status"], "refuted")
        rx = r_real["counterexample"]["x"].term
        self.assertTrue(0 < rx < 1)

        r_int = s.submit("verify(intFalse, refute: true)")
        self.assertEqual(r_int["status"], "refuted")
        rn = r_int["counterexample"]["n"].term
        self.assertTrue(rn.is_integer and 2 * rn >= 5 and rn < 4)

        # True open, definedness obligation, contradictory hypotheses and verified stay sound.
        self.assertEqual(s.submit("verify(okOpen, refute: true).status"), "open")
        self.assertEqual(s.submit("verify(risky, refute: true).status"), "open")
        self.assertEqual(s.submit("verify(inconsistent, refute: true).status"), "open")
        self.assertEqual(s.submit("verify(good, refute: true).status"), "verified")
        self.assertEqual(
            s.submit("verify(good, refute: true).digest"), s.submit("verify(good).digest")
        )

        # Non-boolean refute argument is rejected.
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            s.submit('verify(zeroBad, refute: "yes")')

    def test_lean4_refutation_export(self):
        from fractions import Fraction

        from forma.compiler import Compiler
        from forma.lean import translate_program

        src = """
        theorem bad(x: Real, n: Int) given x >= 0 and n >= 1 prove x + n > 2
        theorem constBad() prove 1 = 2
        """
        prog = Compiler().compile(src, "refute.forma")
        lean_text, arts = translate_program(
            prog,
            "refute.forma",
            counterexamples={"bad": {"x": Fraction(0), "n": Fraction(1)}, "constBad": {}},
        )
        self.assertEqual(arts["bad"].status, "refuted")
        self.assertEqual(arts["constBad"].status, "refuted")
        self.assertIn("theorem bad_refuted : ¬", lean_text)
        self.assertIn("(0 : ℝ) (1 : ℤ) (by norm_num)", lean_text)
        self.assertIn("theorem constBad_refuted : ¬", lean_text)
        self.assertNotIn("sorry", lean_text)
        self.assertNotIn("exact ?_", lean_text)

    def test_counterexample_search_near_irrational_boundaries(self):
        s = Session()
        s.submit("theorem narrow(x: Real) prove (x - 100)^2 >= 2")
        r = s.submit("verify(narrow, refute: true)")
        self.assertEqual(r["status"], "refuted")
        x = r["counterexample"]["x"].term
        self.assertTrue(x.is_Rational and (x - 100) ** 2 < 2)
        # A caller changing the first report cannot replace cached evidence.
        r["counterexample"].clear()
        self.assertEqual(s.submit("verify(narrow, refute: true).counterexample.x").term, x)

        s.submit("theorem natural(n: Int) given n^2 < 2 prove n = 0")
        self.assertIn(s.submit("verify(natural, refute: true).counterexample.n").term, (-1, 1))
        s.submit("theorem partial(x: Real) prove x>0 by { have q: x/x = 1 by ring; finish order }")
        r = s.submit("verify(partial, refute: true)")
        self.assertEqual(r["status"], "open")
        self.assertIn("x != 0", r["goals"])

    def test_lean_refutation_checks_external_assignments(self):
        from fractions import Fraction

        from forma.compiler import Compiler
        from forma.lean import translate_program

        code = "theorem claim(n: Int) given n >= 0 prove n >= 1"
        prog = Compiler().compile(code)
        for witness in [
            {},
            {"n": Fraction(-1)},  # fails the hypothesis
            {"n": Fraction(1)},  # satisfies the conclusion
            {"n": Fraction(1, 2)},  # outside the parameter domain
            {"n": Fraction(0), "extra": Fraction(0)},
        ]:
            with self.subTest(witness=witness):
                text, arts = translate_program(prog, counterexamples={"claim": witness})
                self.assertEqual(arts["claim"].status, "unsupported")
                self.assertNotIn("theorem claim_refuted", text)

    def test_piecewise_abs_disjunctions_reductions_and_local_blocks(self):
        # Verified theorems using abs, if-then-else, disjunctions, sum/product/mean,
        # top-level scalar constants, and pure do { ... } blocks.
        src = """
        scale := 1/2
        clamp(x: Real): Real := if x < 0 then 0 else if x > 1 then 1 else x
        theorem absNonneg(x: Real) prove abs(x) >= 0 by order
        theorem absNonnegHint(x: Real) prove abs(x) >= 0 by nonnegative
        theorem absSq(x: Real) prove abs(x)^2 = x^2 by ring
        theorem absProd(x: Real) prove abs(x) * abs(x) = x^2 by ring
        theorem absTriangle(x: Real, y: Real) prove abs(x + y) <= abs(x) + abs(y) by order
        theorem absPos(x: Real) given x >= 1 prove abs(x) = x by ring
        theorem clampBounds(x: Real) prove 0 <= clamp(x) <= 1 by order
        theorem disjGiven(x: Real) given x <= -1 or x >= 1 prove abs(x) >= 1 by order
        theorem trichotomy(x: Real) prove x < 0 or x = 0 or x > 0 by order
        theorem sumLin(x: Real) prove sum(i in 1..5, i * x) = 15 * x by ring
        theorem prodCubic(x: Real) prove product(i in 1..3, x - i) = x^3 - 6*x^2 + 11*x - 6 by ring
        theorem meanSq(x: Real) prove mean(i in 1..4, (x - i)^2) >= 0 by squares
        theorem blockConst(x: Real) prove do { u := x - scale; u^2 >= 0 } by squares
        theorem negAbs(x: Real) prove not (abs(x) < 0) by order
        """
        reports = Session().submit(src, file="ext.forma", mode="verify")
        for name in (
            "absNonneg",
            "absNonnegHint",
            "absSq",
            "absProd",
            "absTriangle",
            "absPos",
            "clampBounds",
            "disjGiven",
            "trichotomy",
            "sumLin",
            "prodCubic",
            "meanSq",
            "blockConst",
            "negAbs",
        ):
            with self.subTest(name=name):
                self.assertEqual(reports[name]["status"], "verified")

        # REPL verify(...) also recognizes unshadowed abs/sum/product/mean cleanly.
        s = Session()
        s.submit("theorem tAbs(x: Real, y: Real) prove abs(x + y) <= abs(x) + abs(y) by order")
        self.assertEqual(s.submit("verify(tAbs).status"), "verified")
        # Shadowing abs by a user definition uses the user's definition, not builtin abs.
        shadow = Session().submit(
            "abs(t: Real): Real := t; theorem badShadow(x: Real) prove abs(x) >= 0 by order",
            mode="verify",
        )
        self.assertEqual(shadow["badShadow"]["status"], "failed")

        # Soundness: inconsistent given does NOT allow ring to vacuously prove abs(x) = 999.
        trick = Session().submit(
            "theorem trick(x: Real) given x > 1 and x < 0 prove abs(x) = 999 by ring",
            mode="verify",
        )
        self.assertEqual(trick["trick"]["status"], "failed")

        # Empty mean range emits a definedness obligation.
        empty_mean = Session().submit(
            "theorem em(x: Real) prove mean(i in 5..1, x) = 0 by ring",
            mode="verify",
        )
        self.assertEqual(empty_mean["em"]["status"], "open")
        self.assertIn("nonempty mean range", empty_mean["em"]["goals"])

        # Refutation works on abs, piecewise, disjunctions and finite sums.
        s2 = Session()
        s2.submit(
            """
            theorem absEqFalse(x: Real, y: Real) prove abs(x + y) = abs(x) + abs(y)
            theorem disjFalse(x: Real) given x <= -1 or x >= 1 prove x >= 0
            theorem sumFalse(x: Real) prove sum(i in 1..3, i * x) = 5 * x
            """
        )
        r_abs = s2.submit("verify(absEqFalse, refute: true)")
        self.assertEqual(r_abs["status"], "refuted")
        cx = r_abs["counterexample"]["x"].term
        cy = r_abs["counterexample"]["y"].term
        self.assertNotEqual(abs(cx + cy), abs(cx) + abs(cy))

        r_disj = s2.submit("verify(disjFalse, refute: true)")
        self.assertEqual(r_disj["status"], "refuted")
        self.assertLessEqual(r_disj["counterexample"]["x"].term, -1)

        r_sum = s2.submit("verify(sumFalse, refute: true)")
        self.assertEqual(r_sum["status"], "refuted")
        self.assertNotEqual(r_sum["counterexample"]["x"].term, 0)

    def test_lean4_export_for_abs_if_reductions_and_refutations(self):
        from forma.compiler import Compiler
        from forma.lean import translate_program
        from forma.proof import verify_program

        src = """
        c := 2
        theorem absTri(x: Real, y: Real) prove abs(x + y) <= abs(x) + abs(y) by order
        theorem clampPos(x: Real) prove (if x >= 0 then x else -x) >= 0 by order
        theorem sumId(x: Real) prove sum(i in 1..3, i * x) = (3 * c) * x by ring
        theorem absBad(x: Real, y: Real) prove abs(x + y) = abs(x) + abs(y)
        """
        prog = Compiler().compile(src, "ext.forma")
        reports = verify_program(prog, refute=True)
        cex = {
            k: {p: v.term for p, v in r["counterexample"].items()}
            for k, r in reports.items()
            if r["status"] == "refuted"
        }
        # Convert SymPy Rationals to Fractions for translate_program.
        from fractions import Fraction

        cex_f = {
            k: {p: Fraction(int(v.p), int(v.q)) for p, v in d.items()} for k, d in cex.items()
        }
        lean_text, arts = translate_program(prog, "ext.forma", counterexamples=cex_f)
        self.assertEqual(arts["absTri"].status, "translated")
        self.assertIn("|((x) + (y))|", arts["absTri"].lean_source)
        self.assertIn("split_ifs", arts["absTri"].lean_source)
        self.assertEqual(arts["clampPos"].status, "translated")
        self.assertIn("if ((x ≥ (0 : ℝ))) then (x) else ((-(x)))", arts["clampPos"].lean_source)
        self.assertEqual(arts["sumId"].status, "translated")
        self.assertEqual(arts["absBad"].status, "refuted")
        self.assertIn("theorem absBad_refuted", lean_text)
        self.assertNotIn("sorry", lean_text)
        self.assertNotIn("exact ?_", lean_text)
