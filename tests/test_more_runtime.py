"""Runtime and language-semantics conformance tests (wave 4, batch AB).

Expectations are taken from docs/language.md and docs/Forma-Specification.md
(sections cited per test), not from observed output. Existing coverage in
test_runtime.py / test_checker.py / test_syntax.py / test_cli.py is avoided:
exact precedence values, assumption non-leakage for sqrt(x^2), closure capture
with rebinding, rollback, module init-once, checker diagnostics table,
generic specialization, syntax shapes, and CLI modes are already covered.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


def run(src, **kw):
    return show(Session(**kw).submit(src))


class RecordTests(unittest.TestCase):
    # Spec section 06: nominal immutable record, declared field order,
    # constructor accepts positional or named fields.
    def test_record_named_fields_any_order(self):
        self.assertEqual(
            run("record Point {x: Real; y: Real}; p:=Point(y:4,x:3); p.x+p.y"), "7"
        )

    def test_record_inferred_field_type(self):
        # Spec 06 "Records with inferred fields": unannotated field is an
        # independent type parameter inferred afresh per construction.
        src = "record Sample {time: Real; value}; "
        self.assertEqual(run(src + "typeOf(Sample(1/2,[18,17]))"), "Sample[Vec[2, Int]]")
        self.assertEqual(run(src + "Sample(1/2,[18,17]).value[2]"), "17")

    def test_record_typed_parameter(self):
        self.assertEqual(
            run("record P {x: Real}; radius2(s:P):=s.x*2; radius2(P(21))"), "42"
        )

    def test_record_unknown_field_and_missing_arg(self):
        for code, src in [
            ("E_NAME", "record P {x: Real}; P(1).y"),
            ("E_ARG", "record P {x: Real}; P()"),
        ]:
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, code):
                Session().submit(src)


class ScopeAndMutationTests(unittest.TestCase):
    # Spec 06 "Local state": block scope, var cell with stable type,
    # only <- updates it, inner binder shadows outer.
    def test_inner_var_shadows_outer(self):
        self.assertEqual(run("do {var x:=1; do {var x:=10; x}; x}"), "1")
        self.assertEqual(run("x:=5; do {var x:=2; x} + x"), "7")

    def test_var_cell_type_is_stable(self):
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit("do {var x:=1; x<-1/2; x}")
        self.assertEqual(run("do {var x:Real:=1; x<-1/2; x}"), "1/2")

    def test_update_requires_local_var(self):
        with self.assertRaisesRegex(FormaError, "E_EFFECT"):
            Session().submit("do {y:=1; y<-2}")

    def test_nested_loops_and_while_guard(self):
        self.assertEqual(
            run("do {var t:=0; for i in 1..3 {for j in 1..3 {t<-t+i*j}}; t}"), "36"
        )
        # while tests before each iteration (spec 06).
        self.assertEqual(run("do {var n:=0; while n<0 {n<-n+1}; n}"), "0")

    def test_binder_does_not_escape(self):
        # Spec 03: reduction/comprehension index is scoped to its body.
        for src in ("sum(i in 1..3, i); i", "[i for i in 1..3]; i"):
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, "E_NAME"):
                Session().submit(src)


class FunctionTests(unittest.TestCase):
    def test_recursion_fibonacci(self):
        self.assertEqual(
            run("f(n:Int):Int:=if n<=1 then n else f(n-1)+f(n-2); f(10)"), "55"
        )

    def test_compose_order(self):
        # Spec 06: compose(f, g)(x) means f(g(x)).
        self.assertEqual(run("compose(fn(t)=>t+1, fn(t)=>t*t)(3)"), "10")

    def test_named_arguments_reordered(self):
        self.assertEqual(run("f(x,y):=x-y; f(y:1,x:5)"), "4")

    def test_parameter_specializes_per_call(self):
        # Spec 04: a parameter is fresh at each call.
        self.assertEqual(run("f(x):=x*2; [f(1),f(1/2),f(im)]"), "[2, 1, 2*im]")

    def test_argument_errors(self):
        for src in ("f(x):=x; f()", "f(x):=x; f(1,2)", "f(x):=x; f(z:1)"):
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, "E_ARG"):
                Session().submit(src)

    def test_pure_function_cannot_print(self):
        # Spec 06 "Branches and effects".
        with self.assertRaisesRegex(FormaError, "E_EFFECT"):
            Session().submit("f():=print(1)")


class LogicAndComparisonTests(unittest.TestCase):
    # Spec 03 precedence: comparisons chain; and/or short-circuit on a
    # decisive left operand (spec 06).
    def test_chained_comparisons(self):
        self.assertEqual(run("1<2<3"), "true")
        self.assertEqual(run("3>2>1"), "true")
        self.assertEqual(run("0<=1<=0"), "false")

    def test_short_circuit_avoids_domain_error(self):
        self.assertEqual(run("true or (1/0=0)"), "true")
        self.assertEqual(run("false and (1/0=0)"), "false")
        self.assertEqual(run("not (1<2)"), "false")

    def test_membership(self):
        self.assertEqual(run("1 in interval(0,2)"), "true")
        self.assertEqual(run("2 in 1..3"), "true")
        self.assertEqual(run("5 in 1..3"), "false")

    def test_exact_equality_of_rationals(self):
        self.assertEqual(run("1/2 = 2/4"), "true")
        self.assertEqual(run("1 = 1.0"), "true")


class CollectionTests(unittest.TestCase):
    # Spec 05: 1-based indexing, elementwise ops, matrix powers,
    # transpose/adjoint, reshape/contract, set vs seq.
    def test_elementwise_operators(self):
        self.assertEqual(run("[1,2,3] .* [4,5,6]"), "[4, 10, 18]")
        self.assertEqual(run("[1,2,3] .^ 2"), "[1, 4, 9]")
        self.assertEqual(run("2 .* [1,2]"), "[2, 4]")

    def test_matrix_powers(self):
        self.assertEqual(run("[[1,2],[3,4]]^0"), "[[1, 0], [0, 1]]")
        self.assertEqual(run("[[1,2],[3,4]]^2"), "[[7, 10], [15, 22]]")
        self.assertEqual(run("[[2,0],[0,4]]^-1"), "[[1/2, 0], [0, 1/4]]")

    def test_transpose_and_adjoint(self):
        self.assertEqual(
            run("transpose([[1,2,3],[4,5,6]])"), "[[1, 4], [2, 5], [3, 6]]"
        )
        self.assertEqual(run("adjoint([[1,im],[2,3]])"), "[[1, 2], [-im, 3]]")

    def test_set_deduplicates_seq_keeps(self):
        self.assertEqual(run("set(1,1,2,2,3)"), "set(1, 2, 3)")
        self.assertEqual(run("seq(2,1,2)"), "seq(2, 1, 2)")
        self.assertEqual(run("seq(1,2)[2]"), "2")

    def test_ranges(self):
        self.assertEqual(run("range(1,10,step:3)"), "[1, 4, 7, 10]")
        self.assertEqual(run("sum(i in range(1,10,step:3), i)"), "22")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            Session().submit("range(1,5,step:0)")

    def test_shape_and_index_errors(self):
        for code, src in [
            ("E_SHAPE", "[1,2] + [1,2,3]"),
            ("E_SHAPE", "[1,2] * [3,4]"),  # spec 05: plain vector product rejected
            ("E_SHAPE", "dot([1,2],[1])"),
            ("E_SHAPE", "reshape([1,2,3],[2,2])"),
            ("E_INDEX", "v:=[1,2]; v[3]"),
            ("E_TYPE", "v:=[1,2]; v[1/2]"),
        ]:
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, code):
                Session().submit(src)

    def test_higher_rank_indexing_and_contract(self):
        self.assertEqual(run("[[[1,2],[3,4]],[[5,6],[7,8]]][2,1,2]"), "6")
        self.assertEqual(run("contract([1,2],[3,4],[1],[1])"), "11")
        self.assertEqual(run("reshape([1,2,3,4,5,6],[2,3])"), "[[1, 2, 3], [4, 5, 6]]")

    def test_linear_solve_statuses(self):
        # Spec 05: unique / affine family / inconsistency reported.
        self.assertEqual(run("linearSolve([[1,1],[2,2]],[3,6]).status"), "affine")
        self.assertEqual(
            run("linearSolve([[1,1],[2,2]],[3,7]).status"), "inconsistent"
        )


class ReductionTests(unittest.TestCase):
    # Spec 05 "Reductions": empty sum 0, empty product 1, empty mean error.
    def test_empty_reductions(self):
        self.assertEqual(run("sum(i in 1..0, i)"), "0")
        self.assertEqual(run("product(i in 3..1, i)"), "1")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            Session().submit("mean(i in 1..0, i)")

    def test_conditional_binder_body(self):
        self.assertEqual(run("sum(i in 1..10, if i>5 then i else 0)"), "40")
        self.assertEqual(run("mean(i in 1..4, i)"), "5/2")
        self.assertEqual(run("sum(j in 1..3, sum(k in 1..3, j*k))"), "36")


class TypeAndModeTests(unittest.TestCase):
    # Spec 04 domains table; language.md typeOf/check inspection.
    def test_typeof_domains(self):
        cases = [
            ("typeOf(1/2)", "Rat"),
            ("typeOf(pi)", "Real"),
            ("typeOf(im)", "Imaginary"),
            ("typeOf(im+1)", "Complex"),
            ("typeOf(true)", "Bool"),
            ('typeOf("hi")', "String"),
            ("typeOf([1,2,3])", "Vec[3, Int]"),
            ("typeOf([[1,2],[3,4]])", "Mat[2, 2, Int]"),
            ("typeOf(interval(0,1))", "Interval"),
            ("typeOf(set(1,2))", "Set[Int]"),
            ("typeOf(seq(1,2))", "Seq[Int]"),
            ("symbol k: Int; typeOf(k+1)", "Int"),
            ("symbol b: Binary; typeOf(b)", "Binary"),
        ]
        for src, expected in cases:
            with self.subTest(src=src):
                self.assertEqual(run(src), expected)

    def test_unannotated_symbol_inference(self):
        # Spec 04 inference trace: addition alone leaves domain open;
        # differentiation imposes Real.
        s = Session()
        s.submit("symbol a; a+1")
        self.assertEqual(s.submit("typeOf(a)"), "?")
        s.submit("diff(a^2,a)")
        self.assertEqual(s.submit("typeOf(a)"), "Real")

    def test_check_inspects_without_running(self):
        self.assertEqual(
            run("check(1+1)"), "{type: Int, obligations: [], effects: []}"
        )
        # Obligation is reported, not raised (language.md conditions).
        self.assertEqual(run("check(1/0)"), "{type: Rat, obligations: [0 != 0], effects: []}")

    def test_info_evidence(self):
        # Spec 07 "Inspecting evidence": kind/mode/precision fields.
        self.assertEqual(run("info(1/2).kind"), "exact")
        self.assertEqual(run("info(numeric(pi)).kind"), "approximate")
        self.assertEqual(run("info(numeric(pi,digits:30)).precision"), "30")
        self.assertEqual(run("symbol x: Real; info(x).kind"), "symbolic")
        self.assertEqual(run("symbol x: Real; info(simplify(x/x)).conditions"), "x != 0")

    def test_exact_numeric_mode_conflicts(self):
        # Spec 07: nested conflicting mode changes raise E_MODE.
        for src in ("exact(numeric(1/2))", "numeric(exact(1/2))"):
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, "E_MODE"):
                Session().submit(src)
        self.assertEqual(run("exact(1/3+1/6)"), "1/2")

    def test_near_tolerance(self):
        # Spec 07: near defined by abs(a-b) <= atol + rtol*max(abs a, abs b).
        self.assertEqual(run("near(1, 1001/1000, atol: 1/100)"), "true")
        self.assertEqual(run("near(1, 2, atol: 1/100)"), "false")

    def test_narrowing_needs_check(self):
        # Spec 04: asInt(6/3) succeeds, asInt(3/2) fails.
        self.assertEqual(run("asInt(6/3)"), "2")
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit("asInt(3/2)")


class GuardTests(unittest.TestCase):
    # Spec 04 "Conditions travel with expressions".
    def test_cancellation_guard_preserved(self):
        s = Session()
        s.submit("symbol x: Real")
        self.assertEqual(
            show(s.submit("conditions(simplify((x^2-1)/(x-1)))")), "x - 1 != 0"
        )
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("subst(simplify((x^2-1)/(x-1)), x=1)")

    def test_assumption_discharges_abs(self):
        self.assertEqual(
            run("symbol x: Real; assuming x>0 {simplify(abs(x))}"), "x where x > 0"
        )
        self.assertEqual(
            run("symbol x: Real; assuming x<0 {simplify(abs(x))}"), "-x where x < 0"
        )
        self.assertEqual(run("symbol x: Real; simplify(abs(x))"), "abs(x)")

    def test_contradictory_assumptions(self):
        with self.assertRaisesRegex(FormaError, "E_CONFLICT"):
            Session().submit("symbol x: Real; assuming x>0 and x<0 {x}")

    def test_piecewise_symbolic_condition(self):
        # Spec 06: pure symbolic condition may leave a piecewise value.
        self.assertEqual(
            run("symbol x: Real; if x>0 then 1 else -1"),
            "Piecewise((1, x > 0), (-1, True))",
        )


class StringTests(unittest.TestCase):
    # Spec 04: String is immutable text; no arithmetic/ordering on strings.
    def test_string_equality_and_type_errors(self):
        self.assertEqual(run('"a" = "a"'), "true")
        for src in ('"a" + "b"', '"a" < "b"'):
            with self.subTest(src=src), self.assertRaisesRegex(FormaError, "E_TYPE"):
                Session().submit(src)


class ModuleTests(unittest.TestCase):
    # language.md: import loads once, exported names are qualified,
    # import cycles are rejected.
    def test_qualified_export_and_hidden_name(self):
        with TemporaryDirectory() as folder:
            Path(folder, "Geo.forma").write_text(
                "module Geo; hidden:=7; area(r):=pi*r^2; export area"
            )
            s = Session(roots=[folder])
            self.assertEqual(show(s.submit("import Geo; Geo.area(1)")), "pi")
            with self.assertRaisesRegex(FormaError, "E_NAME"):
                Session(roots=[folder]).submit("import Geo as g; g.hidden")

    def test_import_cycle_and_missing_module(self):
        with TemporaryDirectory() as folder:
            Path(folder, "A.forma").write_text(
                "module A; import B; f(x):=B.g(x); export f"
            )
            Path(folder, "B.forma").write_text(
                "module B; import A; g(x):=x; export g"
            )
            with self.assertRaisesRegex(FormaError, "E_MODULE"):
                Session(roots=[folder]).submit("import A; A.f(1)")
            with self.assertRaisesRegex(FormaError, "E_MODULE"):
                Session(roots=[folder]).submit("import Missing; 1")


if __name__ == "__main__":
    unittest.main()
