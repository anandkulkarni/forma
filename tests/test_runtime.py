import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import sympy as sp

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


class RuntimeTests(unittest.TestCase):
    def test_exact_values(self):
        cases = [
            ("-2^2 + 2^-3", "-31/8"),
            ("2^3^2", "512"),
            ("0.1+0.2=0.3", "true"),
            ("f(t):=t^2; [f(2),f(im)]", "[4, -1]"),
            ("sum(i in 3..1, i)", "0"),
            ("if true then 4 else 1/0", "4"),
            ("do {var x := 0; x<-1; x}", "1"),
            ("x := -2; x < -1", "true"),
            ("record Sample {time: Real; value}; typeOf(Sample(0,21))", "Sample[Int]"),
            ("(-8)^(1/3)", "-2"),
            ("sqrt(complex(-1))", "im"),
            ("1e-2 + 0.11", "3/25"),
            ("[j^2 for j in range(4,1,step:-2)]", "[16, 4]"),
            ("[[1,2],[3,4]] * [1,3]", "[7, 15]"),
            ("dot([im,1],[im,1])", "2"),
            ("reshape([1,2,3,4],[2,2])", "[[1, 2], [3, 4]]"),
            ("contract([[1,2]],[[3],[4]],[2],[1])", "[[11]]"),
            ("linearSolve([[1,1],[1,-1]],[5,1]).solution", "[3, 2]"),
            ("map(fn(t)=>t+1,[1,2,3])", "[2, 3, 4]"),
            ("f(n:Int):Int := if n=0 then 1 else n*f(n-1); f(5)", "120"),
            ("do {var n:=0; for i in 1..4 {n<-n+i^2}; n}", "30"),
            ("do {var n:Real:=9; var k:=0; while n>1 {n<-n/2; k<-k+1}; k}", "4"),
        ]
        for src, expected in cases:
            with self.subTest(src=src):
                self.assertEqual(show(Session().submit(src)), expected)

    def test_assumptions_do_not_leak(self):
        s = Session()
        s.submit("symbol x: Real")
        x = s.env["x"].term
        q = s.submit("assuming x >= 0 {simplify(sqrt(x^2))}")
        self.assertEqual(q.term, x)
        self.assertEqual(q.guards, (x >= 0,))
        self.assertEqual(s.submit("simplify(sqrt(x^2))").term, sp.Abs(x))
        self.assertEqual(show(s.submit("subst(if x=0 then 0 else x/x,x=0)")), "0")
        self.assertEqual(show(s.submit("conditions(simplify(x/x))")), "x != 0")

    def test_errors(self):
        for code, expr in [
            ("E_CONFLICT", "assuming x>1 and x<0 {x}"),
            ("E_DOMAIN", "subst(simplify(x/x),x=0)"),
            ("E_DOMAIN", "sqrt(-1)"),
            ("E_DOMAIN", "0^0"),
            ("E_DOMAIN", "log(0)"),
            ("E_DOMAIN", "mean(i in 2..1,i)"),
            ("E_DOMAIN", "(-3)^(1/2)"),
            ("E_UNDECIDED", "if x>0 then print(1) else print(2)"),
            ("E_LIMIT", "do {while true {1}}"),
        ]:
            with self.subTest(expr=expr), self.assertRaisesRegex(FormaError, code):
                Session(steps=100).submit("symbol x: Real; " + expr)

    def test_closure_and_rollback(self):
        s = Session()
        s.submit("offset := 1; f(x) := x+offset")
        s.submit("offset := 100")
        self.assertEqual(show(s.submit("f(1)")), "2")
        with self.assertRaises(FormaError):
            s.submit("lost := 2; 1/0")
        self.assertNotIn("lost", s.env)

    def test_effects(self):
        lines = []
        s = Session(output=lines.append)
        s.submit("check(print(1)); typeOf(print(2))")
        s.submit("print(3)", mode="check")
        self.assertEqual(lines, [])
        s.submit('proc f(t) {print("Square",t*t)}; f(3)')
        self.assertEqual(lines, ["Square 9"])

    def test_module_initializes_once(self):
        with TemporaryDirectory() as folder:
            Path(folder, "M.forma").write_text('module M; print("init"); f(x):=x^2; export f')
            lines = []
            s = Session(output=lines.append, roots=[folder])
            self.assertEqual(show(s.submit("import M; import M as m; M.f(2) + m.f(3)")), "13")
            self.assertEqual(lines, ["init"])

    def test_multivariate_assuming_contradictions(self):
        s = Session()
        s.submit("symbol x: Real, y: Real, z: Real")
        for bad in (
            "assuming x > y and y > x { x }",
            "assuming x >= 0 and y >= 0 and x + y < 0 { x + y }",
            "assuming x = y + 1 and y = x + 1 { x }",
            "assuming x >= y and y >= x and x != y { x }",
            "assuming x < y and y < z and z < x { x }",
            "assuming x > 0 { assuming y > 0 { assuming x + y <= 0 { x } } }",
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(FormaError, "E_CONFLICT"):
                s.submit(bad)
        self.assertIn("where", show(s.submit("assuming x >= 0 and y >= 0 and x + y <= 1 { x }")))
        self.assertIn("where", show(s.submit("assuming x >= 0 and y >= 0 and x != y { x }")))

    def test_disjunction_is_not_a_contradiction(self):
        # §04. The union of two nonempty open half-lines is feasible.
        s = Session()
        s.submit("symbol x:Real; q:=assuming x<0 or x>1 {x}")
        self.assertEqual(s.submit("subst(q,x=2)").term, 2)
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("subst(q,x=1/2)")
