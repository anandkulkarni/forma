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

    def test_static_collection_and_tensor_inference(self):
        from forma.runtime import Session

        s = Session()
        cases = [
            ("typeOf([j^2 for j in 1..3])", "Vec[3, Int]"),
            ("typeOf([j for j in range(1, 5, step: 2)])", "Vec[3, Int]"),
            ("typeOf([j for j in range(8, 1, step: -3)])", "Vec[3, Int]"),
            ("typeOf([j for j in range(1, 8, step: -1)])", "Vec[0, Int]"),
            (
                "typeOf([j for j in range(1, 100000000000000000000)])",
                "Vec[100000000000000000000, Int]",
            ),
            ("typeOf([j for j in seq(1, 1/2)])", "Vec[2, Rat]"),
            ("typeOf([[i + j for j in 1..2] for i in 1..3])", "Mat[3, 2, Int]"),
            ("typeOf([2*v for v in [1, 2, 3, 4]])", "Vec[4, Int]"),
            ("typeOf(map(fn(t) => t + 1, [1, 2, 3]))", "Vec[3, Int]"),
            ("typeOf(map(sin, [0, 1]))", "Vec[2, Real]"),
            ("typeOf(map(sin, seq(0, 1)))", "Vec[2, Real]"),
            ("typeOf(map(abs, [numeric(pi)]))", "Vec[1, Approx[Real]]"),
            ("typeOf(map(fn(t)=>[t,t], [1,2]))", "Mat[2, 2, Int]"),
            ("typeOf(map(transpose, [[[1,2]],[[3,4]]]))", "Tensor[2, 2, 1, Int]"),
            ("typeOf(map(fn(row) => row[1], [[1, 2], [3, 4]]))", "Vec[2, Int]"),
            ("typeOf(dot([1, 2], [3, 4]))", "Int"),
            ("typeOf(dot([1/2, 2], [3, 4]))", "Rat"),
            ("typeOf(mean(i in 1..4, i))", "Rat"),
            ("typeOf(reshape([1, 2, 3, 4, 5, 6], [2, 3]))", "Mat[2, 3, Int]"),
            ("typeOf(reshape([[1, 2], [3, 4]], 4))", "Vec[4, Int]"),
            ("typeOf(contract([1, 2], [3, 4], [1], [1]))", "Int"),
            (
                "typeOf(contract([[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4], [5, 6]], [2], [1]))",
                "Mat[2, 2, Int]",
            ),
            (
                "typeOf(contract([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], [1, 2], [3], [1]))",
                "Mat[2, 2, Int]",
            ),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(s.submit(expr), expected)

        # Static shape errors caught at compile time without executing.
        for bad in (
            "dot([1, 2], [1, 2, 3])",
            "dot([[1, 2]], [[1, 2]])",
            "transpose([1, 2, 3])",
            "adjoint(4)",
            "linearSolve([1, 2], [1, 2])",
            "linearSolve([[1, 2], [3, 4]], [1, 2, 3])",
            "reshape([1, 2, 3], [2, 2])",
            "reshape([1, 2], [-1])",
            "reshape([1, 2], [])",
            "reshape(1, [2])",
            "contract([1, 2], [1, 2, 3], [1], [1])",
            "contract([[1, 2], [3, 4]], [[1, 2], [3, 4]], [1, 1], [1, 2])",
            "contract([1, 2], [1, 2], [2], [1])",
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(FormaError, "E_SHAPE"):
                Compiler().compile(bad)

    def test_map_checks_the_function_and_collection_without_evaluation(self):
        # §§04–05. Each ordered input supplies one element to a unary function.
        for expr, code in (
            ("map(fn(x,y)=>x+y,[1,2])", "E_ARG"),
            ("map(dot,[1,2])", "E_ARG"),
            ('map(fn(x:Real)=>x,["a","b"])', "E_TYPE"),
            ("map(1,[1,2])", "E_CALL"),
            ("map(sin,set(0,1))", "E_TYPE"),
            ("[j for j in set(0,1)]", "E_TYPE"),
        ):
            with self.subTest(expr=expr), self.assertRaisesRegex(FormaError, code):
                Compiler().compile(f"typeOf({expr})")

    def test_branch_sensitive_and_partial_static_obligations(self):
        from forma.runtime import Session

        s = Session()
        s.submit("symbol x: Real, y: Real, k: Int; v := [10, 20, 30]")

        # Section 04: guard in else branch discharged by `not (x = 0)` -> `x != 0`.
        self.assertEqual(s.submit("check(if x = 0 then 0 else x/x).obligations"), ())
        self.assertEqual(s.submit("check(if x > 0 then log(x) else 0).obligations"), ())
        self.assertEqual(s.submit("check(if true then 4 else 1/0).obligations"), ())
        self.assertEqual(s.submit("check(if false then 1/0 else 4).obligations"), ())

        # Unresolved obligations in conditional branches carry their branch condition.
        self.assertEqual(
            s.submit("check(if x > 0 then 1/y else 0).obligations"),
            ("(x > 0) => y != 0",),
        )
        self.assertEqual(
            s.submit("check(if x = 0 then 0 else 1/y).obligations"),
            ("not (x = 0) => y != 0",),
        )

        # Lexical `assuming` discharges implied static obligations without leaking.
        self.assertEqual(s.submit("check(assuming x >= 0 { sqrt(x) }).obligations"), ())
        self.assertEqual(s.submit("check(assuming x >= 1 { log(x) + 1/x }).obligations"), ())
        self.assertEqual(s.submit("check(sqrt(x)).obligations"), ("x >= 0",))

        # Partial functions and nonpositive powers generate explicit obligations.
        self.assertEqual(s.submit("check(tan(x)).obligations"), ("cos(x) != 0",))
        self.assertEqual(s.submit("check(asin(x)).obligations"), ("-1 <= x <= 1",))
        self.assertEqual(s.submit("check(assuming -1 <= x <= 1 { acos(x) }).obligations"), ())
        self.assertEqual(s.submit("check(x^-1).obligations"), ("x != 0",))
        self.assertEqual(s.submit("check(2^-3).obligations"), ())

        # Dynamic array index range obligations are emitted and discharged by range binders/assuming.
        self.assertEqual(s.submit("check(v[k]).obligations"), ("1 <= k <= 3",))
        self.assertEqual(s.submit("check(assuming 1 <= k <= 3 { v[k] }).obligations"), ())
        self.assertEqual(s.submit("check(sum(j in 1..3, v[j]^2)).obligations"), ())
        self.assertEqual(s.submit("check(sum(j in 1..2, v[j])).obligations"), ())
        self.assertEqual(s.submit("check([v[j] for j in 1..3]).obligations"), ())

    def test_assumptions_follow_bindings_and_cell_updates(self):
        from forma.runtime import Session

        s = Session()
        s.submit("symbol x: Real, k: Int")
        cases = [
            ("assuming k > 0 { sum(k in 0..2, 1/k) }", ("k != 0",)),
            ("if x > 0 then do { x := 0; 1/x } else 1", ("(x > 0) => x != 0",)),
            ("do { var r := 2; assuming r > 0 { r <- 0; 1/r } }", ("r != 0",)),
            ("do { var r := 2; assuming r > 0 { check(do { r <- 0 }); 1/r } }", ()),
            ("do { var r := 2; assuming r > 0 { for i in 1..2 { 1/r; r <- 0 } } }", ("r != 0",)),
            ("do { var r := 2; while r > 0 { 1/r; r <- r-1 } }", ()),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(s.submit(f"check({expr}).obligations"), expected)

    def test_exact_domain_checks_and_logic(self):
        from forma.runtime import Session

        s = Session()
        s.submit("symbol x: Real, y: Real")
        cases = [
            ("1/1e-500", ()),
            ("x^0.0", ("x != 0",)),
            ("x^(1/2)", ("x >= 0",)),
            ("x^(-1/2)", ("x > 0",)),
            ("x^(1/3)", ()),
            ("x^(-2/3)", ("x != 0",)),
            ("if 0 < x and x <= 1 then asin(x) else 0", ()),
            ("if x = 0 or x < 0 then 0 else 1/x", ()),
            ("if cos(x) != 0 then tan(x) else 0", ()),
            ("if y+x > 0 then log(y + x) else 0", ()),
            ("false and 1/0 > 3", ()),
            ("true or 1/0 > 3", ()),
            ("x != 0 and 1/x > 0", ("x != 0",)),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(s.submit(f"check({expr}).obligations"), expected)

    def test_index_bounds_use_the_reached_range_and_resolved_builtin(self):
        from forma.runtime import Session

        s = Session()
        s.submit("symbol k: Int; v := [1,2,3,4]")
        bounds = ("1 <= k <= 4",)
        cases = [
            ("sum(k in 2..4, v[k])", ()),
            ("sum(k in range(2, 5, step: 2), v[k])", ()),
            ("[v[k] for k in range(4, 1, step: -1)]", ()),
            ("sum(k in range(4, 0, step: -1), v[k])", bounds),
            ("assuming 1 <= k <= 4 { sum(k in 0..4, v[k]) }", bounds),
            ("do { range(a, b) := [0, 1]; sum(k in range(1, 4), v[k]) }", bounds),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(s.submit(f"check({expr}).obligations"), expected)
