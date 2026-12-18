import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.compiler import Compiler
from forma.syntax import FormaError


class CheckerTests(unittest.TestCase):
    def test_guard_and_inspection(self):
        p = Compiler().compile('symbol x: Real; check(1/x); check(print("dry run"))')
        expr = p.graph[id(p.nodes[1].args[1])]
        self.assertEqual(str(expr.type), "Real")
        self.assertEqual(expr.guards, ("x != 0",))
        self.assertEqual(p.graph[id(p.nodes[2].args[1])].effects, ("print",))
        self.assertFalse(p.graph[id(p.nodes[2])].effects)

    def test_diagnostics(self):
        for code, src in [
            ("E_CALL", "x := 3; x(4)"),
            ("E_NAME", "a := missingName + 1"),
            ("E_NAME", "f(x,x) := x"),
            ("E_NAME", "x := 1; x := 2"),
            ("E_NAME", "f(x) := g(x); g(x) := x"),
            ("E_TYPE", "symbol z: Complex; z > 0"),
            ("E_TYPE", "symbol n: Int; diff(n^2,n)"),
            ("E_TYPE", "v: Vec[2.5, Real] := [1,2]"),
            ("E_SHAPE", "[[1,2]] * [1,2,3]"),
            ("E_SHAPE", "[[1],[1,2]]"),
            ("E_INDEX", "v := [1, 2]; v[0]"),
            ("E_EFFECT", "f(x) := print(x)"),
            ("E_EFFECT", "do { var i := 0; g() := i }"),
            ("E_EFFECT", "do { j := 1; j <- 2 }"),
            ("E_EFFECT", "proc say() {print(1)}; f() := say()"),
            ("E_ARG", "f(x) := x; f(1, x:2)"),
            ("E_ARG", "f(x,y) := x+y; f(x:1,2)"),
            ("E_ARG", "numeric(1,digit:2)"),
            ("E_MODE", "exact(numeric(pi))"),
            ("E_INEXACT", "x := numeric(pi); exact(x)"),
        ]:
            with self.subTest(src=src), self.assertRaises(FormaError) as cm:
                Compiler().compile(src)
            self.assertEqual(cm.exception.code, code)

    def test_scoped_binders_and_shape(self):
        p = Compiler().compile("v := sum(i in 1..4, i); m := [[1,2],[3,4]] * [5,6]")
        self.assertEqual(str(p.scope.names["m"].type), "Vec[2, Int]")
        self.assertNotIn("i", p.scope.names)

    def test_qualified_exports(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "Geometry.forma")
            path.write_text("module Geometry; hidden := 1; square(t) := t^2; export square")
            compiler = Compiler([folder])
            compiler.compile("import Geometry as g; g.square(2)")
            with self.assertRaisesRegex(FormaError, "E_NAME"):
                compiler.compile("import Geometry; Geometry.hidden")
            path.write_text("module Geometry; import Geometry")
            with self.assertRaisesRegex(FormaError, "E_MODULE"):
                Compiler([folder]).compile("import Geometry")

    def test_generic_calls_specialize_independently(self):
        from forma.runtime import Session

        s = Session()
        s.submit("f(t):=t*t")
        self.assertEqual(s.submit("typeOf(f(3))"), "Int")
        self.assertEqual(s.submit("typeOf(f([[1,2],[3,4]]))"), "Mat[2, 2, Int]")
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            s.submit("f([1,2])")

    def test_effectful_higher_order_inputs(self):
        for source in (
            "f(t):=map(print,[t])",
            "f(t):=compose(print,sin)(t)",
            "symbol x: Real; plot(do {print(x);x}, x in interval(1,2))",
        ):
            with self.subTest(source=source), self.assertRaisesRegex(FormaError, "E_EFFECT"):
                Compiler().compile(source)

    def test_inference_survives_only_successful_submissions(self):
        from forma.runtime import Session

        s = Session()
        s.submit("symbol x")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("diff(x^2,x); 1/0")
        self.assertEqual(s.submit("typeOf(x)"), "?")
        s.submit("diff(x^2,x)")
        self.assertEqual(s.submit("typeOf(x)"), "Real")
        self.assertEqual(s.submit("solve(x^2=-1,x).values").items, ())
