"""Exercise the published beginner lesson as one CLI session."""

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PrimerTests(unittest.TestCase):
    def run_cli(self, *args, stdin=None):
        result = subprocess.run(
            [sys.executable, "-m", "forma", *args],
            input=stdin,
            cwd=ROOT,
            capture_output=True,
            check=False,
            encoding="utf-8",
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # A REPL recovers from individual diagnostics and may still exit successfully.
        self.assertEqual(result.stderr, "")
        return result.stdout.splitlines()

    def test_repl_examples_in_reading_order(self):
        primer = (ROOT / "docs" / "Forma-Primer.md").read_text(encoding="utf-8")
        blocks = re.findall(
            r"^```forma\n(.*?)\n```\n\n```text\n(.*?)\n```$", primer, re.MULTILINE | re.DOTALL
        )
        self.assertGreater(len(blocks), 0)
        self.assertEqual(len(blocks), primer.count("```forma\n"))
        session = "\n".join(code for code, _ in blocks) + "\n:quit\n"
        expected = [line for _, output in blocks for line in output.splitlines()]
        self.assertEqual(self.run_cli("repl", stdin=session), expected)

    def test_critical_points_script(self):
        # Specification §01. Include the left endpoint as well as both stationary cuts.
        self.assertEqual(
            self.run_cli("run", "examples/critical-points.forma"),
            ["cut volume", "2 128", "6 0", "left endpoint 0 0"],
        )
