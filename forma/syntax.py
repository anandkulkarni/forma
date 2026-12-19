"""Source-located syntax shared by scripts, modules and interactive submissions."""

import re
import unicodedata
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    line: int
    column: int
    offset: int
    file: str
    source: str = field(repr=False, compare=False)

    def __str__(self):
        return f"{self.file}:{self.line}:{self.column}"


class FormaError(Exception):
    def __init__(self, token, code, message):
        self.token, self.code, self.message = token, code, message
        super().__init__(f"{token}: {code}: {message}")


@dataclass(frozen=True)
class Node:
    tag: str
    at: Token
    args: tuple = ()
    value: str = ""
    end: int = 0

    @property
    def text(self):
        return self.at.source[self.at.offset : self.end]


KEYWORDS = {
    "module",
    "import",
    "as",
    "export",
    "symbol",
    "unknown",
    "record",
    "proc",
    "var",
    "for",
    "in",
    "while",
    "model",
    "require",
    "decision",
    "constraint",
    "minimize",
    "maximize",
    "theorem",
    "given",
    "prove",
    "by",
    "have",
    "finish",
    "if",
    "then",
    "else",
    "fn",
    "or",
    "and",
    "not",
    "true",
    "false",
    "do",
    "assuming",
}
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
OPERATORS = (":=", "<-", "=>", ".*", "./", ".^", "..", "==", "!=", "<=", ">=")
ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r"}


def tokenize(source, file="<input>"):
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    i, line, start = 0, 1, 0
    stack = []
    while i < len(source):
        pos = i
        c = source[i]
        i += 1
        if c in " \t":
            continue
        if c == "#":
            i = source.find("\n", pos)
            if i == -1:
                break
            continue
        t = Token("raw", c, line, pos - start + 1, pos, file, source)
        if c in ";\n":
            if c == ";" or not stack or stack[-1].text == "{":
                yield Token("sep", c, line, t.column, pos, file, source)
            if c == "\n":
                line, start = line + 1, i
            continue
        if c in "([{":
            stack.append(t)
        elif c in ")]}" and (not stack or stack.pop().text != {")": "(", "]": "[", "}": "{"}[c]):
            raise FormaError(t, "E_PARSE", f"Unmatched {c}.")
        if c.isalpha() or c == "_":
            while i < len(source):
                ch = source[i]
                if not (
                    ch == "_"
                    or ch.isalpha()
                    or ch.isdecimal()
                    or unicodedata.category(ch).startswith("M")
                ):
                    break
                i += 1
            name = unicodedata.normalize("NFC", source[pos:i])
            kind = name if name in KEYWORDS else "name"
        elif m := NUMBER.match(source, pos):
            i, kind, name = m.end(), "number", m.group()
            if i < len(source) and source[i] == "." and not source.startswith("..", i):
                raise FormaError(t, "E_PARSE", "Invalid numeric literal.")
            if i + 1 < len(source) and source[i] in "eE" and source[i + 1] in "+-":
                raise FormaError(t, "E_PARSE", "Expected exponent digits in numeric literal.")
        elif c == '"':
            kind, name = "string", ""
            while i < len(source) and source[i] != '"':
                if source[i] == "\n":
                    raise FormaError(t, "E_PARSE", "Newline in string.")
                if source[i] == "\\":
                    i += 1
                    if i == len(source) or source[i] not in ESCAPES:
                        raise FormaError(t, "E_PARSE", "Unknown string escape.")
                    name += ESCAPES[source[i]]
                else:
                    name += source[i]
                i += 1
            if i == len(source):
                raise FormaError(t, "E_PARSE", "Unterminated string.")
            i += 1
        elif source.startswith(OPERATORS, pos):
            i += 1
            name = source[pos:i]
            # Keep the source spelling for diagnostics while sharing one equality operator.
            kind = "=" if name == "==" else name
        elif c in "()[]{}.,:+-*/^=<>":
            name = kind = c
        else:
            raise FormaError(t, "E_PARSE", f"Unexpected character {c!r}.")
        yield Token(kind, name, line, t.column, pos, file, source)
    end = Token("end", "", line, len(source) - start + 1, len(source), file, source)
    if stack:
        raise FormaError(end, "E_PARSE", f"Unclosed {stack[-1].text} at {stack[-1]}.")
    yield end


PREC = {
    "or": 1,
    "and": 2,
    "=": 4,
    "!=": 4,
    "<": 4,
    "<=": 4,
    ">": 4,
    ">=": 4,
    "in": 4,
    "..": 5,
    "+": 6,
    "-": 6,
    "*": 7,
    "/": 7,
    ".*": 7,
    "./": 7,
    "^": 9,
    ".^": 9,
}


class Parser:
    def __init__(self, source, file):
        self.tokens = list(tokenize(source, file))
        self.i = 0

    @property
    def here(self):
        return self.tokens[self.i]

    @property
    def kind(self):
        return self.here.kind

    def _check_implicit_mul(self):
        if self.i <= 0:
            return
        prev = self.tokens[self.i - 1]
        if self.kind in ("name", "number", "[") and prev.kind in ("name", "number", ")", "]"):
            self.error(f"Use explicit multiplication, e.g. {prev.text}*{self.here.text}.")

    def take(self, kind=None):
        t = self.here
        if kind and t.kind != kind:
            if kind in (")", "]", "}", ",", "then", "else"):
                self._check_implicit_mul()
            self.error(f"Expected {kind!r}, found {t.text or 'end of input'!r}.")
        self.i += 1
        return t

    def eat(self, kind):
        if self.kind == kind:
            return self.take()
        return None

    def error(self, message):
        raise FormaError(self.here, "E_PARSE", message)

    def make(self, tag, t, *args, value=""):
        return Node(tag, t, args, value, self.here.offset if self.i else 0)

    def separated(self, parse):
        items = [parse()]
        while self.eat(","):
            items.append(parse())
        return tuple(items)

    def sequence(self, parse, end):
        items = []
        while True:
            while self.eat("sep"):
                pass
            if self.kind == end:
                return tuple(items)
            items.append(parse())
            if self.kind not in ("sep", end):
                prev = self.tokens[self.i - 1]
                if self.kind in ("name", "number", "[") and prev.kind in (
                    "name",
                    "number",
                    ")",
                    "]",
                ):
                    self.error(f"Use explicit multiplication, e.g. {prev.text}*{self.here.text}.")
                self.error("Expected a newline or semicolon between statements.")

    def block(self, parse=None):
        t = self.take("{")
        body = self.sequence(parse or (lambda: self.item(local=True)), "}")
        self.take("}")
        if parse and not body:
            raise FormaError(t, "E_PARSE", "Expected at least one member.")
        return self.make("block", t, *body)

    def annotation(self):
        return self.type_name() if self.eat(":") else None

    def type_name(self):
        t = self.take("name")

        def arg():
            if self.kind == "number":
                n = self.take()
                return self.make("dim", n, value=n.text)
            return self.type_name()

        parts = ()
        if self.eat("["):
            parts = self.separated(arg)
            self.take("]")
        return self.make("type", t, *parts, value=t.text)

    def param(self):
        t = self.take("name")
        return self.make("param", t, self.annotation(), value=t.text)

    def params(self):
        self.take("(")
        fields = () if self.kind == ")" else self.separated(self.param)
        self.take(")")
        return fields

    def index(self):
        t = self.take("name")
        self.take("in")
        return self.make("binder", t, self.expr(), value=t.text)

    def is_definition(self):
        if self.kind != "name":
            return False
        j = self.i + 1
        if self.tokens[j].kind == "(":
            depth = 1
            while depth:
                j += 1
                depth += (self.tokens[j].kind == "(") - (self.tokens[j].kind == ")")
            j += 1
        return self.tokens[j].kind in (":", ":=")

    def definition(self):
        name = self.take("name")
        params = self.params() if self.kind == "(" else None
        typ = self.annotation()
        self.take(":=")
        return self.make("def", name, params, typ, self.expr(), value=name.text)

    def item(self, local=False):
        t, k = self.here, self.kind
        if not local:
            if self.eat("module"):
                return self.make(k, t, value=self.take("name").text)
            if self.eat("import"):
                name = self.take("name").text
                alias = self.take("name").text if self.eat("as") else name
                return self.make(k, t, name, value=alias)
            if self.eat("export"):
                return self.make(k, t, *self.separated(lambda: self.take("name")))
            if self.eat("record"):
                name = self.take("name").text
                return self.make(k, t, *self.block(self.param).args, value=name)
            if self.eat("theorem"):
                return self.theorem(t)
            if self.eat("model") or self.eat("proc"):
                name = self.take("name").text
                params = self.params()
                typ = self.annotation() if k == "proc" else None
                body = self.block(self.member if k == "model" else None)
                return self.make(k, t, params, typ, body, value=name)
        else:
            if self.eat("var"):
                p = self.param()
                self.take(":=")
                return self.make(k, t, p.args[0], self.expr(), value=p.value)
            if self.eat("for"):
                return self.make(k, t, self.index(), self.block())
            if self.eat("while"):
                return self.make(k, t, self.expr(), self.block())
            if k == "name" and self.tokens[self.i + 1].kind == "<-":
                self.take()
                self.take()
                return self.make("update", t, self.expr(), value=t.text)
        if self.eat("symbol"):
            return self.make(k, t, *self.separated(self.param))
        if self.eat("unknown"):
            name = self.take("name").text
            return self.make(k, t, self.params(), self.annotation(), value=name)
        if self.is_definition():
            return self.definition()
        if k in ("var", "for", "while"):
            self.error(f"Use {k} inside a do block or procedure.")
        if not local and k == "name" and self.tokens[self.i + 1].kind == "<-":
            self.error("Use <- inside a do block or procedure.")
        return self.expr()

    def member(self):
        t, k = self.here, self.kind
        if self.eat("require"):
            return self.make(k, t, self.expr())
        if k in ("minimize", "maximize", "decision", "constraint"):
            self.take()
            name = self.take("name").text
            indices = ()
            if k in ("decision", "constraint") and self.eat("["):
                indices = self.separated(self.index)
                self.take("]")
            if k == "decision":
                val = self.annotation()
            else:
                self.take(":")
                val = self.expr()
            return self.make(k, t, indices, val, value=name)
        if self.is_definition():
            return self.definition()
        self.error("Expected a model member.")

    def theorem(self, t):
        name = self.take("name").text
        params = self.params()
        given = self.expr() if self.eat("given") else None
        self.take("prove")
        goal = self.expr()
        proof = []
        if self.eat("by"):
            if self.eat("{"):
                while self.eat("sep"):
                    pass
                while f := self.eat("have"):
                    label = self.take("name").text
                    self.take(":")
                    fact = self.expr()
                    self.take("by")
                    proof.append(self.make("fact", f, fact, self.take("name"), value=label))
                    self.take("sep")
                    while self.eat("sep"):
                        pass
                self.take("finish")
                proof.append(self.take("name"))
                while self.eat("sep"):
                    pass
                self.take("}")
            else:
                proof.append(self.take("name"))
        return self.make("theorem", t, params, given, goal, tuple(proof), value=name)

    def expr(self, minimum=0):
        t, k = self.here, self.kind
        if minimum == 0 and self.eat("if"):
            cond = self.expr()
            self.take("then")
            yes = self.expr()
            self.take("else")
            return self.make("if", t, cond, yes, self.expr())
        if minimum == 0 and self.eat("fn"):
            params = self.params()
            self.take("=>")
            return self.make("fn", t, params, None, self.expr())
        if self.eat("-") or self.eat("+") or (minimum <= 3 and self.eat("not")):
            left = self.make("unary", t, self.expr(3 if k == "not" else 8), value=k)
        else:
            left = self.primary()
        while PREC.get(self.kind, -1) >= minimum:
            p = PREC[self.kind]
            if p == 4:
                ops, terms = [], [left]
                while PREC.get(self.kind) == 4:
                    ops.append(self.take().kind)
                    terms.append(self.expr(5))
                left = self.make("compare", t, *terms, value=" ".join(ops))
            else:
                op = self.take().text
                right = self.expr(p if p == 9 else p + 1)
                left = self.make("binary", t, left, right, value=op)
                if p == 5 and self.kind == "..":
                    self.error("A range takes two endpoints. Use range with a step.")
        return left

    def argument(self):
        if self.kind == "name" and self.tokens[self.i + 1].kind == ":":
            t = self.take()
            self.take()
            return self.make("option", t, self.expr(), value=t.text)
        return self.expr()

    def primary(self):
        t, k = self.here, self.kind
        if k in ("name", "string", "number", "true", "false"):
            self.take()
            a = self.make(k, t, value=t.text)
        elif self.eat("("):
            a = self.expr()
            self.take(")")
        elif self.eat("["):
            items = []
            if self.kind != "]":
                items.append(self.expr())
                if self.eat("for"):
                    items.append(self.index())
                else:
                    while self.eat(","):
                        items.append(self.expr())
            self.take("]")
            a = self.make("collect" if items and items[-1].tag == "binder" else "array", t, *items)
        elif self.eat("do"):
            a = self.block()
        elif self.eat("assuming"):
            a = self.make("assuming", t, self.expr(), self.block())
        else:
            self.error(f"Expected an expression, found {t.text or 'end of input'!r}.")
        while True:
            if self.eat("("):
                args = () if self.kind == ")" else self.separated(self.argument)
                self.take(")")
                a = self.make("call", t, a, *args)
            elif self.eat("["):
                args = self.separated(self.expr)
                self.take("]")
                a = self.make("index", t, a, *args)
            elif self.eat("."):
                a = self.make("field", t, a, value=self.take("name").text)
            else:
                return a


def parse(source, file="<input>"):
    parser = Parser(source, file)
    return parser.sequence(parser.item, "end")
