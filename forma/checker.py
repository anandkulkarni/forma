"""Name resolution and type, shape, effect and definedness analysis."""

from dataclasses import dataclass, replace
from math import prod

from .library import EFFECTS, REDUCTIONS, SIGNATURES, SPECIAL
from .syntax import FormaError
from .types import (
    ANY,
    ARRAY_RANK,
    BOOL,
    INT,
    NUMBERS,
    PRIMITIVES,
    PROP,
    REAL,
    STR,
    UNIT,
    Type,
    arithmetic,
    array,
    bind_args,
    common,
    compatible_shape,
    expect,
    number_type,
    unlift,
)


def _norm_text(text):
    return " ".join(text.split())


def _is_nonzero_literal(node):
    if node.tag == "number":
        return float(node.value) != 0.0
    if node.tag == "unary" and node.value in ("+", "-"):
        return _is_nonzero_literal(node.args[0])
    return False


def _flip_op(op):
    return {"=": "!=", "!=": "=", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}.get(op)


def _swap_op(op):
    return {"=": "=", "!=": "!=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op)


def _extract_facts(node, negated=False):
    """Extract normalized atomic comparison facts `(lhs, op, rhs)` from a condition AST."""
    if node.tag == "unary" and node.value == "not":
        return _extract_facts(node.args[0], not negated)
    if node.tag == "binary":
        if node.value == "and" and not negated:
            return _extract_facts(node.args[0], False) + _extract_facts(node.args[1], False)
        if node.value == "or" and negated:
            return _extract_facts(node.args[0], True) + _extract_facts(node.args[1], True)
        return []
    if node.tag == "compare":
        ops = node.value.split()
        if negated:
            if len(ops) != 1:
                return []
            flipped = _flip_op(ops[0])
            if not flipped:
                return []
            return [(_norm_text(node.args[0].text), flipped, _norm_text(node.args[1].text))]
        out = []
        for op, a, b in zip(ops, node.args, node.args[1:]):
            if op in ("=", "!=", "<", "<=", ">", ">="):
                out.append((_norm_text(a.text), op, _norm_text(b.text)))
        return out
    return []


def _parse_int_str(s):
    try:
        return int(s)
    except ValueError:
        return None


def _fact_implies(fact, target):
    """Return True if normalized atomic fact `(a, op1, b)` entails `(x, op2, y)`."""
    a, op1, b = fact
    x, op2, y = target
    pairs = [(a, op1, b)]
    swapped = _swap_op(op1)
    if swapped:
        pairs.append((b, swapped, a))
    for lhs, op, rhs in pairs:
        if lhs != x:
            continue
        if rhs == y:
            if op == op2:
                return True
            if op == ">" and op2 in (">=", "!="):
                return True
            if op == "<" and op2 in ("<=", "!="):
                return True
        c1, c2 = _parse_int_str(rhs), _parse_int_str(y)
        if c1 is not None and c2 is not None:
            if op == "=":
                if op2 == "=" and c1 == c2:
                    return True
                if op2 == "!=" and c1 != c2:
                    return True
                if op2 == ">=" and c1 >= c2:
                    return True
                if op2 == ">" and c1 > c2:
                    return True
                if op2 == "<=" and c1 <= c2:
                    return True
                if op2 == "<" and c1 < c2:
                    return True
            elif op == ">=":
                if op2 == ">=" and c1 >= c2:
                    return True
                if op2 in (">", "!=") and c1 > c2:
                    return True
            elif op == ">":
                if op2 in (">", ">=", "!=") and c1 >= c2:
                    return True
            elif op == "<=":
                if op2 == "<=" and c1 <= c2:
                    return True
                if op2 in ("<", "!=") and c1 < c2:
                    return True
            elif op == "<" and op2 in ("<", "<=", "!=") and c1 <= c2:
                return True
    return False


def _discharged(obligation_targets, facts):
    """Return True iff every required atomic target is entailed by the active facts."""
    return bool(obligation_targets) and all(
        any(_fact_implies(f, tgt) for f in facts) for tgt in obligation_targets
    )


def _static_int(node):
    if node.tag == "number":
        try:
            value = int(node.value)
        except ValueError:
            return None
        return value
    if node.tag == "unary" and node.value in ("+", "-"):
        inner = _static_int(node.args[0])
        if inner is not None:
            return inner if node.value == "+" else -inner
    return None


def _item_type(collection):
    if collection.dims:
        return array(collection.dims[1:], collection.element)
    if collection.name == "Range":
        return INT
    if collection.name in ("Seq", "Set") and collection.args:
        return collection.args[0]
    return ANY


@dataclass
class Judgment:
    type: Type
    guards: tuple = ()
    effects: tuple = ()
    cell: int | None = None
    at: object = None
    declared: Type = ANY
    symbolic: bool = False


def prelude():
    names = {n: Judgment(Type("Builtin", builtin=n)) for n in SIGNATURES}
    names.update(pi=Judgment(REAL), e=Judgment(REAL), im=Judgment(Type("Imaginary")))
    return names


class Scope:
    def __init__(self, parent=None):
        self.parent = parent
        self.names = {}

    def lookup(self, t, name):
        current = self
        while current is not None:
            if name in current.names:
                return current.names[name]
            current = current.parent
        raise FormaError(t, "E_NAME", f"Unknown name {name}. Declare symbol {name} for an unknown.")

    def add(self, t, name, binding):
        if name in self.names:
            raise FormaError(t, "E_NAME", f"{name} was already declared at {self.names[name].at}.")
        self.names[name] = replace(binding, at=t)


def signature_params(params, types):
    return tuple((p.value, t) for p, t in zip(params, types))


class Checker:
    def __init__(self, graph, load):
        self.graph = graph
        self.load = load
        self.guards = []
        self.hypotheses = []
        self.effects = []
        self.pure = False
        self.depth = 0
        self.mode = "auto"
        self.refined = {}
        self.specializing = set()

    def program(self, nodes, outer, requested=None):
        scope = Scope(outer)
        exports = {}
        module = nodes[0].value if nodes and nodes[0].tag == "module" else None
        if requested and module != requested:
            raise FormaError(
                nodes[0].at if nodes else requested, "E_MODULE", f"Expected module {requested}."
            )
        body = False
        for i, n in enumerate(nodes):
            if n.tag == "module":
                if i:
                    raise FormaError(n.at, "E_MODULE", "A module declaration must come first.")
            elif n.tag == "import":
                if body:
                    raise FormaError(n.at, "E_MODULE", "Imports must precede the program body.")
                interface = self.load(n)
                scope.add(n.at, n.value, Judgment(Type("Module", fields=interface)))
            elif n.tag == "export":
                if not module:
                    raise FormaError(n.at, "E_MODULE", "Only a module can export names.")
                for name in n.args:
                    if name.text in exports or name.text not in scope.names:
                        raise FormaError(
                            name, "E_MODULE", f"Invalid or repeated export {name.text}."
                        )
                    exports[name.text] = scope.names[name.text].type
            else:
                body = True
                self.visit(n, scope)
        # Keep refinements transactional across REPL submissions.
        for name, binding in self.refined.values():
            home = scope
            while home and name not in home.names:
                home = home.parent
            if home and home.names[name] is binding:
                scope.names[name] = replace(binding, type=REAL)
        return scope, exports

    def annotation(self, node, scope):
        if not node:
            return ANY
        name, parts = node.value, node.args

        def invalid():
            raise FormaError(node.at, "E_TYPE", f"Invalid type {node.text.strip()}.")

        if node.tag == "dim":
            invalid()
        if name in ARRAY_RANK:
            rank = ARRAY_RANK[name]
            if len(parts) < 2 or (rank and len(parts) != rank + 1):
                invalid()
            dims = []
            for d in parts[:-1]:
                if d.tag == "dim" and d.value.isdecimal():
                    dims.append(int(d.value))
                elif d.tag == "type" and not d.args:
                    expect(scope.lookup(d.at, d.value).type, INT, d.at)
                    dims.append(d.value)
                else:
                    invalid()
            return array(dims, self.annotation(parts[-1], scope))
        args = tuple(self.annotation(a, scope) for a in parts)
        if name in PRIMITIVES and not parts:
            return Type(name)
        if (
            name in ("Seq", "Set", "Approx")
            and len(parts) == 1
            or name == "Function"
            and len(parts) >= 2
        ):
            return Type(name, args)
        if name not in (*PRIMITIVES, "Seq", "Set", "Approx", "Function"):
            rec = scope.lookup(node.at, name).type
            if rec.name == "Constructor":
                base = rec.args[-1]
                if not args or len(args) == len(base.args):
                    return replace(base, args=args)
        invalid()

    def parameters(self, params, inner):
        types = []
        for p in params:
            typ = self.annotation(p.args[0], inner)
            inner.add(p.at, p.value, Judgment(typ))
            types.append(typ)
        return signature_params(params, types)

    def visit(self, n, s):
        g, e = len(self.guards), len(self.effects)
        result = self.infer(n, s)
        self.graph[id(n)] = Judgment(
            result, tuple(dict.fromkeys(self.guards[g:])), tuple(dict.fromkeys(self.effects[e:]))
        )
        if n.tag in ("def", "proc", "model", "record", "theorem", "var"):
            self.graph[id(n)].declared = s.names[n.value].type
        return result

    def add_guard(self, text, targets=()):
        if targets and _discharged(targets, self.hypotheses):
            return
        self.guards.append(text)

    def isolated(self, fn, pure=True):
        context = self.pure, self.depth, self.guards, self.hypotheses, self.effects
        self.pure, self.depth, self.guards, self.hypotheses, self.effects = (
            pure,
            self.depth + 1,
            [],
            [],
            [],
        )
        try:
            return fn()
        finally:
            self.pure, self.depth, self.guards, self.hypotheses, self.effects = context

    def infer(self, n, s):
        at, k, a, name = n.at, n.tag, n.args, n.value
        if k == "name":
            binding = s.lookup(at, name)
            if binding.cell is not None and binding.cell != self.depth:
                raise FormaError(at, "E_EFFECT", "A function cannot capture a mutable cell.")
            self.guards.extend(binding.guards)
            return REAL if id(binding) in self.refined else binding.type
        if k == "number":
            return number_type(name)
        if k == "string":
            return STR
        if k in ("true", "false"):
            return BOOL
        if k == "symbol":
            for p in a:
                typ = self.annotation(p.args[0], s)
                if typ != ANY and typ.name not in NUMBERS:
                    raise FormaError(p.at, "E_TYPE", "Only scalar numeric symbols are supported.")
                s.add(p.at, p.value, Judgment(typ, symbolic=True))
                self.graph[id(p)] = s.names[p.value]
            return UNIT
        if k == "record":
            fields = dict(self.parameters(a, Scope(s)))
            result = Type(name, tuple(ANY for t in fields.values() if t == ANY), fields=fields)
            s.add(
                at, name, Judgment(Type("Constructor", (result,), signature=tuple(fields.items())))
            )
            return UNIT
        if k in ("def", "var") and (k == "var" or a[0] is None):
            typ = self.annotation(a[-2], s)
            actual = self.visit(a[-1], s)
            if actual.builtin in SPECIAL:
                raise FormaError(at, "E_TYPE", "A special form requires its argument syntax.")
            expect(actual, typ, at)
            s.add(
                at,
                name,
                Judgment(
                    actual if typ == ANY else typ,
                    self.graph[id(a[-1])].guards,
                    cell=self.depth if k == "var" else None,
                ),
            )
            return UNIT
        if k in ("def", "fn", "proc", "unknown", "model", "theorem"):
            inner = Scope(s)
            params = self.parameters(a[0], inner)
            if k == "theorem":
                self.isolated(lambda: self.proof(n, inner))
                s.add(at, name, Judgment(Type("Theorem")))
                return UNIT
            result = self.annotation(a[1], inner)
            if k == "model":
                result = Type("Model")
            kind = "Procedure" if k == "proc" else "Function"
            typ = Type(kind, tuple(t for _, t in params) + (result,), signature=params)
            if name:
                s.add(at, name, Judgment(typ))
            if k == "model":
                self.isolated(lambda: self.model(a[2], inner))
            elif k != "unknown":
                body = self.isolated(lambda: self.visit(a[2], inner), k != "proc")
                expect(body, result, at)
                if result == ANY:
                    template = (a[2], s) if body.element == ANY and k != "proc" else None
                    typ = replace(typ, args=(*typ.args[:-1], body), template=template)
                    if name:
                        s.names[name].type = typ
            return UNIT if name else typ
        if k == "block":
            inner = Scope(s)
            result = UNIT
            for item in a:
                result = self.visit(item, inner)
            return result
        if k == "update":
            var = s.lookup(at, name)
            if var.cell != self.depth:
                raise FormaError(at, "E_EFFECT", f"{name} must be a local var for an update.")
            expect(self.visit(a[0], s), var.type, at)
            self.effects.append("update")
            return UNIT
        if k in ("for", "collect"):
            binder, body = a if k == "for" else a[::-1]
            inner = Scope(s)
            domain_type = self.binder(binder, inner)
            if domain_type.name == "Set":
                raise FormaError(at, "E_TYPE", "An ordered iteration needs a sequence.")
            prev_hyp = len(self.hypotheses)
            self._add_range_facts(binder.value, binder.args[0])
            try:
                result = self.visit(body, inner)
            finally:
                del self.hypotheses[prev_hyp:]
            if k == "for":
                return UNIT
            outer = self.static_length(binder.args[0], domain_type)
            return array((outer, *result.dims), result.element)
        if k == "if":
            expect(self.visit(a[0], s), PROP, at)
            cond_text = _norm_text(a[0].text)
            g_then = len(self.guards)
            h_len = len(self.hypotheses)
            self.hypotheses.extend(_extract_facts(a[0], negated=False))
            try:
                t_yes = self.visit(a[1], s)
            finally:
                del self.hypotheses[h_len:]
            then_guards = self.guards[g_then:]
            del self.guards[g_then:]

            g_else = len(self.guards)
            self.hypotheses.extend(_extract_facts(a[0], negated=True))
            try:
                t_no = self.visit(a[2], s)
            finally:
                del self.hypotheses[h_len:]
            else_guards = self.guards[g_else:]
            del self.guards[g_else:]

            if a[0].tag == "true":
                self.guards.extend(then_guards)
            elif a[0].tag == "false":
                self.guards.extend(else_guards)
            else:
                for g in then_guards:
                    self.guards.append(f"({cond_text}) => {g}")
                for g in else_guards:
                    self.guards.append(f"not ({cond_text}) => {g}")
            return common(t_yes, t_no, at)
        if k == "assuming":
            expect(self.visit(a[0], s), PROP, at)
            h_len = len(self.hypotheses)
            self.hypotheses.extend(_extract_facts(a[0], negated=False))
            try:
                return self.visit(a[1], s)
            finally:
                del self.hypotheses[h_len:]
        if k == "while":
            expect(self.visit(a[0], s), PROP, at)
            h_len = len(self.hypotheses)
            self.hypotheses.extend(_extract_facts(a[0], negated=False))
            try:
                self.visit(a[1], s)
            finally:
                del self.hypotheses[h_len:]
            return UNIT
        if k == "array":
            ts = [self.visit(v, s) for v in a]
            t = ts[0] if ts else ANY
            for item in ts[1:]:
                t = common(t, item, at)
            return array((len(ts), *t.dims), t.element)
        if k == "index":
            base = self.visit(a[0], s)
            for i in a[1:]:
                t = self.visit(i, s)
                if base.dims:
                    expect(t, INT, i.at)
            if base == ANY or base.name == "Family":
                return ANY
            if base.name == "Seq" and len(a) == 2:
                return base.args[0] if base.args else ANY
            if not base.dims or len(base.dims) != len(a) - 1:
                raise FormaError(at, "E_INDEX", f"Expected one index per axis of {base}.")
            for i, d in zip(a[1:], base.dims):
                idx_val = _static_int(i)
                if isinstance(d, int) and idx_val is not None:
                    if not 1 <= idx_val <= d:
                        raise FormaError(i.at, "E_INDEX", f"Expected an index from 1 through {d}.")
                elif i.tag == "number" and isinstance(d, int) and not 1 <= float(i.value) <= d:
                    raise FormaError(i.at, "E_INDEX", f"Expected an index from 1 through {d}.")
                elif isinstance(d, int):
                    idx_text = i.text.strip()
                    idx_norm = _norm_text(idx_text)
                    self.add_guard(
                        f"1 <= {idx_text} <= {d}",
                        [("1", "<=", idx_norm), (idx_norm, "<=", str(d))],
                    )
            return base.element
        if k == "field":
            t = self.visit(a[0], s)
            if t.fields is not None:
                if name not in t.fields:
                    raise FormaError(at, "E_NAME", f"{t.name} has no field {name}.")
                return t.fields[name]
            if t.name in (*NUMBERS, "String", "Bool", "Prop"):
                raise FormaError(at, "E_TYPE", f"{t} has no fields.")
            return ANY
        if k == "unary":
            t = self.visit(a[0], s)
            if name == "not":
                expect(t, PROP, at)
            elif t != ANY and unlift(t.element).name not in NUMBERS:
                raise FormaError(at, "E_TYPE", f"Expected a numeric operand, got {t}.")
            return t
        if k == "compare":
            if any(op in ("<", "<=", ">", ">=") for op in name.split()):
                for operand in a:
                    self.constrain_real(operand, s)
            ts = [self.visit(x, s) for x in a]
            for op, x, y in zip(name.split(), ts, ts[1:]):
                if op in (">", "<", ">=", "<="):
                    for t in (x, y):
                        if t != ANY and unlift(t).name not in ("Real", "Int", "Rat", "Binary"):
                            raise FormaError(
                                at, "E_TYPE", f"Ordering requires an ordered domain, got {t}."
                            )
            return PROP
        if k == "binary":
            left, right = (self.visit(x, s) for x in a)
            if name in ("/", "./") and not right.dims and not _is_nonzero_literal(a[1]):
                den = a[1].text.strip()
                self.add_guard(den + " != 0", [(_norm_text(den), "!=", "0")])
            if name == "^" and not left.dims and not right.dims:
                exp_int = _static_int(a[1])
                if exp_int is not None and exp_int <= 0 and not _is_nonzero_literal(a[0]):
                    base_txt = a[0].text.strip()
                    self.add_guard(base_txt + " != 0", [(_norm_text(base_txt), "!=", "0")])
            if name == "^" and a[1].tag == "unary" and a[1].value == "-" and left == INT:
                left = Type("Rat")
            if (
                name == "^"
                and left.name == "Imaginary"
                and a[1].tag == "number"
                and a[1].value.isdigit()
            ):
                return REAL if int(a[1].value) % 2 == 0 else left
            return arithmetic(name, left, right, at)
        if k == "call":
            return self.call(n, s)
        raise FormaError(at, "E_UNSUPPORTED", f"Cannot check {k}.")

    def _add_range_facts(self, var_name, domain_node):
        if domain_node.tag == "binary" and domain_node.value == "..":
            lo, hi = _static_int(domain_node.args[0]), _static_int(domain_node.args[1])
            if lo is not None and hi is not None and lo <= hi:
                self.hypotheses.append((str(lo), "<=", var_name))
                self.hypotheses.append((var_name, "<=", str(hi)))

    def binder(self, b, scope):
        t = self.visit(b.args[0], scope)
        if t.name == "Interval":
            raise FormaError(b.at, "E_TYPE", "Use a finite range for iteration.")
        scope.add(b.at, b.value, Judgment(_item_type(t)))
        return t

    def static_length(self, node, typ):
        if node.tag == "binary" and node.value == "..":
            lo, hi = _static_int(node.args[0]), _static_int(node.args[1])
            if lo is not None and hi is not None:
                return max(0, hi - lo + 1)
        if typ.dims:
            return typ.dims[0]
        if node.tag == "call" and self.graph[id(node.args[0])].type.builtin == "seq":
            return len(node.args) - 1
        if node.tag == "call" and self.graph[id(node.args[0])].type.builtin == "range":
            pos = [v for v in node.args[1:] if v.tag != "option"]
            kw = {v.value: v.args[0] for v in node.args[1:] if v.tag == "option"}
            if len(pos) == 2:
                lo, hi = _static_int(pos[0]), _static_int(pos[1])
                step = _static_int(kw["step"]) if "step" in kw else 1
                if lo is not None and hi is not None and step is not None and step != 0:
                    return max(0, (hi - lo) // step + 1)
        return "?"

    def builtin_unary_return(self, name, elem, at):
        if name in ("transpose", "adjoint"):
            if elem != ANY and len(elem.dims) != 2:
                raise FormaError(at, "E_SHAPE", f"{name} requires a rank-2 matrix, got {elem}.")
            return array(elem.dims[::-1], elem.element)
        if name in ("simplify", "factor", "expand", "conjugate"):
            return elem
        if name in (
            "sqrt",
            "log",
            "exp",
            "sin",
            "cos",
            "tan",
            "sinh",
            "cosh",
            "tanh",
            "asin",
            "acos",
            "atan",
            "abs",
            "real",
            "imag",
            "floor",
            "ceil",
            "asInt",
            "complex",
        ):
            if elem != ANY and unlift(elem).name not in NUMBERS:
                raise FormaError(at, "E_TYPE", f"{name} expects a scalar.")
            if name in ("asInt", "floor", "ceil"):
                result = INT
            elif name in ("abs", "real", "imag"):
                result = REAL
            elif name == "complex" or unlift(elem).name in ("Complex", "Imaginary"):
                result = Type("Complex")
            else:
                result = REAL
            return Type("Approx", (result,)) if elem.name == "Approx" else result
        return ANY

    def model(self, body, s):
        seen = set()
        for n in body.args:
            if n.tag == "require":
                expect(self.visit(n.args[0], s), PROP, n.at)
                continue
            if n.value in seen or n.value in s.names:
                raise FormaError(n.at, "E_NAME", f"Duplicate member {n.value}.")
            seen.add(n.value)
            if n.tag == "def":
                self.visit(n, s)
                continue
            indices, expr = n.args
            local = Scope(s)
            for i in indices:
                self.binder(i, local)
            if n.tag == "decision":
                typ = self.annotation(expr, local) if expr else REAL
                if typ.name not in ("Binary", "Int", "Real"):
                    raise FormaError(n.at, "E_TYPE", "A decision must be Binary, Int or Real.")
                s.add(n.at, n.value, Judgment(Type("Family") if indices else typ))
            else:
                expect(self.visit(expr, local), PROP if n.tag == "constraint" else REAL, n.at)

    def proof(self, n, s):
        _, given, goal, steps = n.args
        for stmt in (given, goal):
            if stmt:
                expect(self.visit(stmt, s), PROP, stmt.at)
        for step in steps:
            if step == steps[-1]:
                hint = step
            else:
                fact, hint = step.args
                expect(self.visit(fact, s), PROP, fact.at)
                s.add(step.at, step.value, Judgment(PROP))
            if hint.text not in ("ring", "squares", "order", "nonnegative"):
                raise FormaError(hint, "E_NAME", f"Unknown proof hint {hint.text}.")

    def constrain_real(self, n, s):
        if n.tag == "name":
            binding = s.lookup(n.at, n.value)
            if binding.symbolic and binding.type == ANY:
                self.refined[id(binding)] = (n.value, binding)
                # Update declarations in this graph only, never a previous submission.
                if any(node is binding for node in self.graph.values()):
                    binding.type = REAL

    def specialize(self, t, bindings):
        body, captured = t.template
        if id(body) in self.specializing or len(self.specializing) >= 16:
            return ANY
        # Each call gets fresh parameter types and a separate graph. The closure's
        # own graph remains generic, so calls at other types stay independent.
        inner = Scope(captured)
        inner.names = {k: Judgment(v) for k, v in bindings.items()}
        checker = Checker({}, self.load)
        checker.specializing = self.specializing | {id(body)}
        checker.pure = True
        checker.mode = self.mode
        return checker.visit(body, inner)

    def call(self, n, s):
        callee, *args = n.args
        at = n.at
        t = self.visit(callee, s)
        name = t.builtin
        if not name and t.name not in ("?", "Function", "Procedure", "Constructor"):
            label = callee.text.strip()
            raise FormaError(
                at,
                "E_CALL",
                f"{label} is a {t}. Write {label}*({', '.join(v.text.strip() for v in args)}) to multiply.",
            )
        pos, kw = [], {}
        for arg in args:
            if arg.tag == "option":
                if arg.value in kw:
                    raise FormaError(arg.at, "E_ARG", f"Repeated option {arg.value}.")
                kw[arg.value] = arg.args[0]
            elif kw:
                raise FormaError(
                    arg.at, "E_ARG", "Put positional arguments before named arguments."
                )
            else:
                pos.append(arg)
        if name:
            lo, hi, options = SIGNATURES[name]
            if (
                len(pos) < lo
                or (hi is not None and len(pos) > hi)
                or name == "integrate"
                and len(pos) == 3
            ):
                raise FormaError(at, "E_ARG", f"Wrong number of arguments to {name}.")
            if "*" not in options and kw.keys() - options:
                raise FormaError(
                    at, "E_ARG", f"Unknown option for {name}: {min(kw.keys() - options)}."
                )
        if name in EFFECTS or t.name == "Procedure" or name == "solve" and "seconds" in kw:
            if self.pure:
                raise FormaError(
                    at, "E_EFFECT", "Effects require a procedure (proc) or top-level code."
                )
            self.effects.append(name or "proc")
        if name in ("typeOf", "check"):
            g, e = len(self.guards), len(self.effects)
            old = self.pure
            self.pure = False
            self.visit(pos[0], s)
            self.pure = old
            del self.guards[g:], self.effects[e:]
            return STR if name == "typeOf" else Type("Judgment")
        if name in REDUCTIONS:
            b, body = pos
            if b.tag != "compare" or b.value != "in" or b.args[0].tag != "name":
                raise FormaError(b.at, "E_ARG", "Expected an index such as i in 1..n.")
            inner = Scope(s)
            self.binder(replace(b, args=b.args[1:], value=b.args[0].value), inner)
            h_len = len(self.hypotheses)
            self._add_range_facts(b.args[0].value, b.args[1])
            try:
                body_type = self.visit(body, inner)
            finally:
                del self.hypotheses[h_len:]
            if name == "mean" and body_type.element.name in ("Int", "Binary"):
                return array(body_type.dims, Type("Rat"))
            return body_type
        if name == "subst":
            for pair in pos[1:]:
                if pair.tag != "compare" or pair.value != "=":
                    raise FormaError(pair.at, "E_ARG", "Expected a substitution such as x = 2.")
        if name in ("diff", "integrate", "limit"):
            self.constrain_real(pos[1], s)
        elif name in ("grad", "jacobian", "hessian") and pos[1].tag == "array":
            for variable in pos[1].args:
                self.constrain_real(variable, s)
        prev = self.mode
        if name in ("numeric", "exact"):
            if prev not in ("auto", name):
                raise FormaError(at, "E_MODE", "Cannot mix exact and numeric contexts.")
            self.mode = name
        old_pure = self.pure
        if name in ("plot", "parametric", "heatmap", "surface", "contour", "ode", "pde"):
            self.pure = True
        vals = [self.visit(x, s) for x in pos]
        opts = {k: self.visit(v, s) for k, v in kw.items()}
        self.mode = prev
        self.pure = old_pure
        if any(v.builtin in EFFECTS or v.name == "Procedure" for v in [*vals, *opts.values()]):
            raise FormaError(at, "E_EFFECT", "Call an effectful operation directly in a procedure.")
        if any(v.builtin in SPECIAL for v in [*vals, *opts.values()]):
            raise FormaError(at, "E_TYPE", "Special forms cannot be passed as values.")
        if not name:
            if t.signature is not None:
                bindings = bind_args([key for key, _ in t.signature], vals, opts, at)
                for key, typ in t.signature:
                    expect(bindings[key], typ, at)
                if t.template and bindings and any(v != ANY for v in bindings.values()):
                    return self.specialize(t, bindings)
                if t.name == "Constructor":
                    fields = {k: bindings[k] if typ == ANY else typ for k, typ in t.signature}
                    return replace(
                        t.args[-1],
                        fields=fields,
                        args=tuple(fields[k] for k, v in t.signature if v == ANY),
                    )
            return t.args[-1] if t.args else ANY
        x = vals[0] if vals else ANY
        if name in ("sqrt", "log") and x.name not in ("Complex", "Imaginary"):
            arg_txt = pos[0].text.strip()
            op = ">=" if name == "sqrt" else ">"
            self.add_guard(f"{arg_txt} {op} 0", [(_norm_text(arg_txt), op, "0")])
        if name == "tan":
            arg_txt = pos[0].text.strip()
            self.add_guard(f"cos({arg_txt}) != 0", [(f"cos({_norm_text(arg_txt)})", "!=", "0")])
        if name in ("asin", "acos") and x.name not in ("Complex", "Imaginary"):
            arg_txt = pos[0].text.strip()
            arg_norm = _norm_text(arg_txt)
            self.add_guard(
                f"-1 <= {arg_txt} <= 1",
                [("-1", "<=", arg_norm), (arg_norm, "<=", "1")],
            )
        if name in ("diff", "integrate", "limit", "root") and vals[1].name in (
            "Binary",
            "Int",
            "Rat",
            "Complex",
            "Imaginary",
        ):
            raise FormaError(at, "E_TYPE", f"{name} needs a continuous real variable.")
        if name in ("diff", "integrate", "limit"):
            return Type("Complex") if x.name in ("Complex", "Imaginary") else REAL
        if name == "grad" and vals[1].dims:
            return array(vals[1].dims, REAL)
        if name in ("jacobian", "hessian") and vals[1].dims:
            rows = vals[1].dims if name == "hessian" else x.dims
            return array((*rows, *vals[1].dims), REAL)
        if name == "exact" and x.name == "Approx":
            raise FormaError(at, "E_INEXACT", "An approximation cannot be made exact.")
        if name == "numeric":
            return Type("Approx", (unlift(x),)) if x.name in NUMBERS else ANY
        if name in EFFECTS:
            return UNIT
        if name == "exact":
            return x
        if name in ("range", "interval"):
            return Type(name.title())
        if name in ("set", "seq"):
            item = x
            for other in vals[1:]:
                try:
                    item = common(item, other, at)
                except FormaError:
                    # A sequence may contain rows of differing lengths.
                    item = ANY
                    break
            return Type(name.title(), (item,))
        if name in ("plot", "parametric", "heatmap", "contour", "surface"):
            return Type("Figure")
        if name in (
            "line",
            "points",
            "labels",
            "facet",
            "scale",
            "theme",
            "band",
            "bars",
            "histogram",
        ):
            return Type("Layer")
        if name == "near":
            return BOOL
        if name == "compose":
            return Type("Function")
        if name == "map":
            fn_t, seq_t = vals[0], vals[1]
            if not seq_t.dims and seq_t.name not in ("?", "Seq", "Range"):
                raise FormaError(at, "E_TYPE", "Map requires a finite ordered collection.")
            dim = self.static_length(pos[1], seq_t)
            elem_in = _item_type(seq_t)
            if fn_t.builtin:
                lo, hi, _ = SIGNATURES[fn_t.builtin]
                if lo > 1 or hi == 0:
                    raise FormaError(at, "E_ARG", "Map requires a unary function.")
            elif fn_t.name not in ("?", "Function", "Constructor"):
                raise FormaError(at, "E_CALL", "Map requires a function.")
            elif fn_t.signature is not None:
                if len(fn_t.signature) != 1:
                    raise FormaError(at, "E_ARG", "Map requires a unary function.")
                expect(elem_in, fn_t.signature[0][1], at)
            if fn_t.template and fn_t.signature and elem_in != ANY:
                elem_out = self.specialize(fn_t, {fn_t.signature[0][0]: elem_in})
            elif fn_t.builtin:
                elem_out = self.builtin_unary_return(fn_t.builtin, elem_in, at)
            elif fn_t.args:
                elem_out = fn_t.args[-1]
            else:
                elem_out = ANY
            if seq_t != ANY:
                return array((dim, *elem_out.dims), elem_out.element)
            return ANY
        if name == "dot":
            u, v = vals[0], vals[1]
            if u != ANY and len(u.dims) != 1 or v != ANY and len(v.dims) != 1:
                raise FormaError(at, "E_SHAPE", "dot needs equal-length vectors.")
            if u.dims and v.dims and not compatible_shape(u.dims, v.dims):
                raise FormaError(at, "E_SHAPE", "dot needs equal-length vectors.")
            return arithmetic("*", u.element, v.element, at)
        if name == "linearSolve":
            mat, rhs = vals[0], vals[1]
            if mat != ANY and len(mat.dims) != 2:
                raise FormaError(at, "E_SHAPE", "Expected a matrix.")
            if rhs != ANY and len(rhs.dims) != 1:
                raise FormaError(
                    at, "E_SHAPE", "One right-hand side entry per equation is required."
                )
            if mat.dims and rhs.dims and not compatible_shape(mat.dims[:1], rhs.dims):
                raise FormaError(
                    at, "E_SHAPE", "One right-hand side entry per equation is required."
                )
            return ANY
        if name == "reshape":
            dim_nodes = pos[1].args if len(pos) == 2 and pos[1].tag == "array" else pos[1:]
            dims = [_static_int(d) for d in dim_nodes]
            if not dims or any(d is not None and d < 0 for d in dims):
                raise FormaError(at, "E_SHAPE", "reshape must preserve the element count.")
            if all(d is not None for d in dims):
                if (
                    x != ANY
                    and all(isinstance(d, int) for d in x.dims)
                    and prod(dims) != prod(x.dims)
                ):
                    raise FormaError(at, "E_SHAPE", "reshape must preserve the element count.")
                return array(dims, x.element)
            return ANY
        if name == "contract":
            a_t, b_t = vals[0], vals[1]
            if pos[2].tag == "array" and pos[3].tag == "array":
                ax_raw = [_static_int(d) for d in pos[2].args]
                ay_raw = [_static_int(d) for d in pos[3].args]
                if all(d is not None for d in ax_raw) and all(d is not None for d in ay_raw):
                    ax = [d - 1 for d in ax_raw]
                    ay = [d - 1 for d in ay_raw]
                    if len(ax) != len(ay):
                        raise FormaError(at, "E_SHAPE", "Contraction extents differ.")
                    if len(set(ax)) != len(ax) or len(set(ay)) != len(ay):
                        raise FormaError(at, "E_SHAPE", "Invalid contraction axes.")
                    if a_t.dims and any(i < 0 or i >= len(a_t.dims) for i in ax):
                        raise FormaError(at, "E_SHAPE", "Invalid contraction axes.")
                    if b_t.dims and any(i < 0 or i >= len(b_t.dims) for i in ay):
                        raise FormaError(at, "E_SHAPE", "Invalid contraction axes.")
                    if a_t.dims and b_t.dims:
                        for ia, ib in zip(ax, ay):
                            da, db = a_t.dims[ia], b_t.dims[ib]
                            if isinstance(da, int) and isinstance(db, int) and da != db:
                                raise FormaError(at, "E_SHAPE", "Contraction extents differ.")
                        rem = [d for i, d in enumerate(a_t.dims) if i not in ax] + [
                            d for i, d in enumerate(b_t.dims) if i not in ay
                        ]
                        elem = arithmetic("*", a_t.element, b_t.element, at)
                        return array(rem, elem)
            return ANY
        return self.builtin_unary_return(name, x, at)
