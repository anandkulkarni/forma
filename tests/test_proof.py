import unittest
from pathlib import Path
from unittest.mock import patch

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
        # §13. Negating a disjunction yields both inequalities. A negated
        # comparison chain instead denotes a disjunction and must stay open.
        for statement, status in (
            ("given not (x<0 or x>1) prove 0<=x<=1", "verified"),
            ("given not (x<=0) prove x>0", "verified"),
            ("given not (x=0) prove x!=0", "verified"),
            ("given not (x<0) prove x>0", "failed"),
            ("given not (0<x<1) prove x<=0", "unsupported"),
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
