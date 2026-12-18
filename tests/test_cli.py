"""Black-box checks of the public command line and exit codes."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class CliTests(unittest.TestCase):
    def invoke(self, *args, stdin="", code=0):
        p = subprocess.run(
            [sys.executable, "-m", "forma", *args],
            text=True,
            encoding="utf8",
            input=stdin,
            capture_output=True,
            timeout=30,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        self.assertEqual(p.returncode, code, (p.stdout, p.stderr))
        self.assertNotIn("Traceback", p.stderr)
        return p

    def test_input_modes(self):
        proc = self.invoke("run", "-", stdin="symbol α: Real\nprint(diff(α^3,α))\n0.1+0.2")
        self.assertEqual(proc.stdout.splitlines(), ["3*α^2", "3/10"])
        self.assertIn("≈", self.invoke("run", "-e", "numeric(pi)").stdout)
        self.assertIn("E_PARSE", self.invoke("run", "-e", "2x", code=1).stderr)

    def test_file_and_no_effects(self):
        with TemporaryDirectory() as folder:
            p = Path(folder, "demo.forma")
            p.write_text('print("hidden")\n1/0', encoding="utf8")
            checked = self.invoke("check", str(p))
            self.assertNotIn("hidden", checked.stdout)
            self.assertIn("OK", checked.stdout)
            result = self.invoke("run", str(p), code=1)
            self.assertIn("hidden", result.stdout)
            self.assertIn("demo.forma:2:1: E_DOMAIN", result.stderr)
            p.write_text('print("hidden")\ntheorem t(x:Real) prove x^2 >= 0', encoding="utf8")
            report = self.invoke("verify", str(p), code=1)
            self.assertIn("status: open", report.stdout)
            self.assertNotIn("hidden", report.stdout)

    def test_repl_rollback_and_multiline(self):
        proc = self.invoke("repl", stdin="x:=2\nx:=4; 1/0\ndo {\nx^3\n}\n:quit\n")
        self.assertIn("E_DOMAIN", proc.stderr)
        self.assertEqual(proc.stdout.strip(), "8")

    def test_verify_emit_lean(self):
        with TemporaryDirectory() as folder:
            out_lean = Path(folder, "box.lean")
            proc = self.invoke("verify", "examples/box-bound.forma", "--emit-lean", str(out_lean))
            self.assertIn("status: verified", proc.stdout)
            text = out_lean.read_text(encoding="utf8")
            self.assertIn("theorem boxBound", text)
            self.assertIn("import Mathlib.Tactic", text)
            self.assertNotIn("sorry", text)
