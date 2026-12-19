"""Each sourced case becomes a separately selectable offline unittest."""

import json
import math
import re
import unittest
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError, tokenize
from forma.values import Scalar, info

CASES = Path(__file__).with_name("cases")
EXPECTED = {"exact", "approx", "error", "boolean", "text"}
REQUIRED = {"id", "source", "reference", "reason", "expr"}


class ExampleTests(unittest.TestCase):
    def check_case(self, case):
        self.assertFalse(REQUIRED - case.keys(), "Missing case metadata")
        self.assertFalse(case.keys() - REQUIRED - EXPECTED - {"setup", "atol"}, "Unknown field")
        self.assertEqual(len(EXPECTED & case.keys()), 1, "Choose one expectation")
        self.assertEqual("atol" in case, "approx" in case, "Use atol only for approximate cases")
        for field in REQUIRED | ({"setup"} & case.keys()):
            self.assertIsInstance(case[field], str)
            self.assertTrue(case[field].strip(), field)
        link = urlsplit(case["source"])
        self.assertEqual(link.scheme, "https")
        self.assertTrue(
            link.hostname and not link.username and not link.password and not link.query
        )
        setup, expr = case.get("setup", ""), case["expr"]
        for t in tokenize(setup + "\n" + expr):
            if (
                t.kind in ("import", "proc", "module", "export")
                or t.kind == "name"
                and t.text in ("print", "display", "show", "save")
            ):
                self.fail("Examples must be self-contained and free of I/O")
        session = Session(output=lambda _: self.fail("Unexpected output"), steps=20000)
        session.submit(setup)
        if "error" in case:
            with self.assertRaises(FormaError) as cm:
                session.submit(expr)
            self.assertEqual(cm.exception.code, case["error"])
            return
        v = session.submit(expr)
        if "text" in case:
            self.assertIsInstance(v, str)
            self.assertEqual(v, case["text"])
            return
        self.assertIsInstance(v, Scalar)
        self.assertFalse(v.guards, "A closed answer has unexpected conditions")
        if "approx" in case:
            self.assertEqual(info(v)["kind"], "approximate")
            self.assertTrue(math.isfinite(case["atol"]) and case["atol"] > 0)
            self.assertTrue(math.isfinite(float(v.term)))
            self.assertAlmostEqual(float(v.term), case["approx"], delta=case["atol"])
        elif "boolean" in case:
            self.assertIs(type(case["boolean"]), bool)
            self.assertIs(v.term, sp.true if case["boolean"] else sp.false)
        else:
            self.assertIsInstance(case["exact"], str)
            self.assertEqual(info(v)["kind"], "exact")
            self.assertEqual(v.term, sp.Rational(Fraction(case["exact"])))


def register():
    for path in sorted(CASES.glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            raise ValueError(f"{path.name} must contain a nonempty JSON list")
        for case in records:
            name = "test_" + case["id"]
            if not re.fullmatch(r"[a-z][a-z0-9_]*", case["id"]) or hasattr(ExampleTests, name):
                raise ValueError(f"Invalid or duplicate id in {path.name}: {name}")

            def run(self, record=case):
                self.check_case(record)

            setattr(ExampleTests, name, run)


register()
