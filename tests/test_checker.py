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

    def test_symbolic_dimension_inference_and_call_substitution(self):
        from forma.runtime import Session
        from forma.values import show

        s = Session()
        s.submit("n := 3; m := n - 1")
        # Immutable integer bindings resolve statically in annotations, ranges, reshape & contract.
        cases = [
            ("typeOf([i for i in 1..n])", "Vec[3, Int]"),
            ("typeOf([n for n in 1..n])", "Vec[3, Int]"),
            ("typeOf([[i + j for j in 1..n] for i in 1..m])", "Mat[2, 3, Int]"),
            ("typeOf(reshape([1, 2, 3, 4, 5, 6], [m, n]))", "Mat[2, 3, Int]"),
            (
                "typeOf(contract([[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4], [5, 6]], [m], [1]))",
                "Mat[2, 2, Int]",
            ),
            ("typeOf(do { v: Vec[n, Real] := [1, 2, 3]; v })", "Vec[3, Real]"),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(s.submit(expr), expected)

        # Concrete dimension mismatches through named constants fail statically.
        for bad in (
            "n := 3; v: Vec[n, Real] := [1, 2]",
            "neg := -1; v: Vec[neg, Real] := []",
            "n := 4; reshape([1, 2, 3, 4, 5, 6], [2, n])",
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(FormaError, "E_SHAPE"):
                Compiler().compile(bad)

        # Call-site dimension unification, substitution and runtime execution.
        s.submit(
            """
            matvec(r: Int, c: Int, A: Mat[r, c, Real], v: Vec[c, Real]) := A * v
            scaleVec(k: Int, v: Vec[k, Real], a: Real) := [a * v[i] for i in 1..k]
            revVec(k: Int, v: Vec[k, Real]) := [v[i] for i in range(k, 1, step: -1)]
            eye(k: Int) := assuming k >= 0 {
                [[if i = j then 1 else 0 for j in 1..k] for i in 1..k]
            }
            zeros(k: Int) := [0 for i in 1..k]
            flipShape(r: Int, c: Int, A: Mat[r, c, Real]) := reshape(A, [c, r])
            makeAdder(k: Int, u: Vec[k, Real]) := fn(v: Vec[k, Real]) => u + v
            rowSums(k: Int, A: Mat[k, k, Real]) := map(
                fn(row: Vec[k, Real]) => sum(i in 1..k, row[i]), A
            )
            symbol p: Int, q: Int
            """
        )
        call_cases = [
            ("typeOf(matvec(2, 3, [[1, 2, 3], [4, 5, 6]], [1, 2, 3]))", "Vec[2, Real]"),
            (
                "typeOf(matvec(r: 2, c: 3, A: [[1, 2, 3], [4, 5, 6]], v: [1, 2, 3]))",
                "Vec[2, Real]",
            ),
            ("typeOf(scaleVec(3, [1, 2, 3], 2))", "Vec[3, Real]"),
            ("typeOf(revVec(3, [1, 2, 3]))", "Vec[3, Real]"),
            ("typeOf(eye(3))", "Mat[3, 3, Int]"),
            ("typeOf(eye(p))", "Mat[p, p, Int]"),
            ("typeOf(eye(p + 1))", "Mat[?, ?, Int]"),
            ("typeOf(eye(-2))", "Mat[?, ?, Int]"),
            ("typeOf(zeros(4))", "Vec[4, Int]"),
            ("typeOf(zeros(-2))", "Vec[0, Int]"),
            ("typeOf(zeros(p))", "Vec[?, Int]"),
            ("typeOf(flipShape(2, 3, [[1, 2, 3], [4, 5, 6]]))", "Mat[3, 2, Real]"),
            ("typeOf(makeAdder(3, [1, 2, 3]))", "Function[Vec[3, Real], Vec[3, Real]]"),
            ("typeOf(makeAdder(3, [1, 2, 3])([4, 5, 6]))", "Vec[3, Real]"),
            ("typeOf(rowSums(2, [[1, 2], [3, 4]]))", "Vec[2, Real]"),
            ("typeOf(map(zeros, [1, 2, 3]))", "Mat[3, ?, Int]"),
            ("typeOf(map(eye, [1, 2]))", "Tensor[2, ?, ?, Int]"),
            ("typeOf(zeros(p) + [1, 2, 3])", "Vec[3, Int]"),
            ("typeOf(if p > 0 then eye(p) else [[1]])", "Mat[?, ?, Int]"),
        ]
        for expr, expected in call_cases:
            with self.subTest(expr=expr):
                self.assertEqual(s.submit(expr), expected)

        # Runtime execution agrees with symbolic-dimension annotations.
        self.assertEqual(
            show(s.submit("matvec(2, 3, [[1, 2, 3], [4, 5, 6]], [1, 0, 2])")), "[7, 16]"
        )
        self.assertEqual(show(s.submit("revVec(3, [10, 20, 30])")), "[30, 20, 10]")
        self.assertEqual(show(s.submit("makeAdder(2, [1, 2])([3, 4])")), "[4, 6]")

        # Call-site dimension mismatches fail statically without running.
        for bad in (
            "matvec(2, 3, [[1, 2, 3], [4, 5, 6]], [1, 2])",
            "matvec(p, q, [[1, 2, 3], [4, 5, 6]], [1, 2])",
            "matvec(2, 3, [[1, 2], [3, 4]], [1, 2, 3])",
            "scaleVec(-1, [], 2)",
            "eye(3) * [1, 2]",
            "makeAdder(3, [1, 2, 3])([1, 2])",
            "rowSums(3, [[1, 2], [3, 4]])",
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(FormaError, "E_SHAPE"):
                s.submit(f"typeOf({bad})")

        # Unconstrained range does NOT assume n >= 0, while proven n >= 0 does.
        self.assertEqual(
            s.submit("typeOf(fn(k: Int) => [i for i in 1..k])"),
            "Function[Int, Vec[?, Int]]",
        )
        self.assertEqual(
            s.submit("typeOf(fn(k: Int) => assuming k >= 0 { [i for i in 1..k] })"),
            "Function[Int, Vec[k, Int]]",
        )
        # Positive symbolic reshape mismatch is caught; possibly-zero dim is not rejected.
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            Compiler().compile(
                "f(k: Int, v: Vec[k, Real]) := assuming k > 0 { reshape(v, [2, k]) }"
            )
        Compiler().compile("f(k: Int, v: Vec[k, Real]) := reshape(v, [2, k])")

    def test_symbolic_index_obligations_and_shadowing_soundness(self):
        from forma.runtime import Session

        s = Session()

        def body_guards(src):
            prog = Compiler().compile(src)
            fn_node = prog.nodes[0]
            return prog.graph[id(fn_node.args[2])].guards

        # Symbolic bounds discharged inside 1..n, descending range(n, 1, step: -1), if & assuming.
        self.assertEqual(body_guards("f(n: Int, v: Vec[n, Real]) := sum(i in 1..n, v[i])"), ())
        self.assertEqual(body_guards("f(n: Int, v: Vec[n, Real]) := sum(i in 2..n, v[i])"), ())
        self.assertEqual(
            body_guards("f(n: Int, v: Vec[n, Real]) := [v[i] for i in range(n, 1, step: -1)]"),
            (),
        )
        self.assertEqual(body_guards("f(n: Int, v: Vec[n, Real]) := sum(n in 1..n, v[n])"), ())
        self.assertEqual(
            body_guards("f(n: Int, k: Int, v: Vec[n, Real]) := if 1 <= k <= n then v[k] else 0"),
            (),
        )
        self.assertEqual(
            body_guards("f(n: Int, k: Int, v: Vec[n, Real]) := assuming 1 <= k <= n { v[k] }"),
            (),
        )
        self.assertEqual(
            body_guards("f(n: Int, v: Vec[n, Real]) := assuming n >= 1 { v[1] }"),
            (),
        )

        # Unchecked symbolic index, out-of-range start, shadowed name & mutated var keep guards.
        self.assertEqual(
            body_guards("f(n: Int, k: Int, v: Vec[n, Real]) := v[k]"), ("1 <= k <= n",)
        )
        self.assertEqual(
            body_guards("f(n: Int, v: Vec[n, Real]) := sum(i in 0..n, v[i])"), ("1 <= i <= n",)
        )
        self.assertEqual(
            body_guards("f(n: Int, v: Vec[n, Real]) := do { n := 10; v[n] }"), ("1 <= n <= n",)
        )
        self.assertEqual(body_guards("f(n: Int, v: Vec[n, Real]) := v[1]"), ("1 <= 1 <= n",))
        # Literal < 1 on a symbolic-length vector is always out of bounds.
        with self.assertRaisesRegex(FormaError, "E_INDEX"):
            Compiler().compile("f(n: Int, v: Vec[n, Real]) := v[0]")

        # Mutable cell updates invalidate symbolic dimension identity and nonnegativity.
        self.assertEqual(
            s.submit(
                "check(do { var n := 3; v: Vec[n, Real] := [1, 2, 3]; n <- 5; "
                "for i in 1..n { v[i] } }).obligations"
            ),
            ("1 <= i <= n",),
        )
        self.assertEqual(
            s.submit(
                "check(do { var n := 3; v: Vec[n, Real] := [1, 2, 3]; "
                "for i in 1..n { v[i]; n <- 5 } }).obligations"
            ),
            (),
        )
        self.assertEqual(
            s.submit("typeOf(do { var n := 3; assuming n >= 0 { n <- -2; [i for i in 1..n] } })"),
            "Vec[?, Int]",
        )
        # Immutable constant index discharges concrete vector bounds without rejecting dead code.
        self.assertEqual(
            s.submit("check(do { n := 3; v := [10, 20, 30]; v[n] }).obligations"),
            (),
        )
        self.assertEqual(
            s.submit("check(do { n := 4; v := [10, 20, 30]; v[n] }).obligations"),
            ("1 <= n <= 3",),
        )
        self.assertEqual(
            s.submit("do { n := 5; if n <= 2 then [1, 2][n] else 0 }").term,
            0,
        )
