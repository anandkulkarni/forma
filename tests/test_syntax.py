import unittest

from forma.syntax import FormaError, parse


class SyntaxTests(unittest.TestCase):
    def test_power_and_signs(self):
        a, b = parse("-2^2; 2^3^-2")
        self.assertEqual((a.value, a.args[0].value), ("-", "^"))
        self.assertEqual((b.value, b.args[1].value, b.args[1].args[1].value), ("^", "^", "-"))

    def test_nested_separators(self):
        source = "f(\r\ndo {\n a := [1,\n 2] # comment\n a[1]\n}, 3\n)\n"
        (call,) = parse(source)
        self.assertEqual(len(call.args[1].args), 2)
        self.assertEqual(call.args[1].args[1].at.line, 5)
        self.assertEqual(parse("# hello\n;"), ())

    def test_nfc_strings_and_ranges(self):
        name, string, rng = parse('e\u0301; "a\\tb"; 1..2e3')
        self.assertEqual(name.value, "é")
        self.assertEqual(string.value, "a\tb")
        self.assertEqual(rng.value, "..")
        self.assertEqual(rng.args[1].value, "2e3")

    def test_no_implicit_multiplication(self):
        with self.assertRaisesRegex(FormaError, r"trial.forma:2:2: E_PARSE.*2\*x"):
            parse("symbol x\n2x", "trial.forma")
        for expr in ("(2x)", "f(2x)", "[2x, 3]", "if 2x > 0 then 1 else 2"):
            with self.subTest(expr=expr), self.assertRaisesRegex(FormaError, r"E_PARSE.*2\*x"):
                parse(expr)

    def test_malformed_numbers_and_top_level_update(self):
        for bad in ("2.x", "1.2.3", "1e+", "1e-x", "1E+"):
            with self.subTest(bad=bad), self.assertRaisesRegex(FormaError, "E_PARSE"):
                parse(bad)
        with self.assertRaisesRegex(FormaError, r"E_PARSE.*<-.*block or procedure"):
            parse("x <- 1")
        # Lone CR line endings still separate statements cleanly.
        nodes = parse("a := 1\rb := 2")
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[1].at.line, 2)

    def test_equality_alias_in_a_comparison_chain(self):
        source = "0 < 1+1==2 = 2"
        (chain,) = parse(source)
        self.assertEqual((chain.tag, chain.value), ("compare", "< = ="))
        self.assertEqual(chain.args[1].value, "+")
        self.assertEqual(chain.text, source)
        self.assertEqual(chain.args[2].at.column, source.index("2") + 1)

    def test_invalid_programs(self):
        for bad in [
            "==",
            "1 ==",
            "1 === 1",
            "1 = = 1",
            "v[1)",
            '"\\a"',
            '"a\nb"',
            "a..b..c",
            "f(1; 2)",
            "model M() { x }",
            "record A {}",
            "proc f() {",
            "1e",
            "2.",
        ]:
            with self.subTest(bad=bad), self.assertRaises(FormaError):
                parse(bad)

    def test_declaration_or_expression(self):
        f, eq, loop = parse("f(x: Real) := x^2; f(2) = 4; do {var x := 0; x<-1}")
        self.assertEqual((f.tag, eq.tag, loop.args[-1].tag), ("def", "compare", "update"))

    def test_model_and_proof(self):
        model, theorem = parse("""
        model Transport(n: Int) {
            decision flow[i in 1..n, j in 1..i]: Real
            constraint bound[i in 1..n]: flow[i, i] >= 0
        }
        theorem positive(t: Real) prove t^2 >= 0 by {
            have sq: t^2 >= 0 by squares
            finish order
        }
        """)
        self.assertEqual(len(model.args[2].args[0].args[0]), 2)
        self.assertEqual(theorem.args[3][0].value, "sq")
