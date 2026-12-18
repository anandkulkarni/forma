import unittest
from pathlib import Path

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
