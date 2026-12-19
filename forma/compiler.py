"""Compile a submission and its qualified imports without executing user code."""

from dataclasses import dataclass
from pathlib import Path

from .checker import Checker, Scope, prelude
from .syntax import FormaError, parse


@dataclass
class Program:
    nodes: tuple
    scope: Scope
    graph: dict
    imports: dict
    exports: dict


class Compiler:
    def __init__(self, roots=()):
        self.roots = tuple(map(Path, roots))
        self.base = Scope()
        self.base.names = prelude()
        self.modules = {}
        self.loading = set()

    def compile(self, source, file="<input>", outer=None, requested=None):
        nodes = parse(source, str(file))
        graph, imports = {}, {}

        def load(n):
            (name,) = n.args
            for folder in (Path(file).parent, *self.roots):
                path = (folder / (name + ".forma")).resolve()
                if path.is_file():
                    break
            else:
                raise FormaError(n.at, "E_MODULE", f"Cannot find {name}.forma.")
            if path in self.loading:
                raise FormaError(n.at, "E_MODULE", f"Circular import of {name}.")
            if path not in self.modules:
                self.loading.add(path)
                try:
                    self.modules[path] = self.compile(
                        path.read_text(encoding="utf-8-sig"), path, requested=name
                    )
                except (OSError, UnicodeError) as exc:
                    raise FormaError(
                        n.at, "E_MODULE", f"Cannot read {name}.forma as UTF-8."
                    ) from exc
                finally:
                    self.loading.remove(path)
            module = self.modules[path]
            if not module.nodes or module.nodes[0].tag != "module" or module.nodes[0].value != name:
                raise FormaError(n.at, "E_MODULE", f"Expected module {name}.")
            imports[n.value] = (path, module)
            return module.exports

        scope, exports = Checker(graph, load).program(nodes, outer or self.base, requested)
        return Program(nodes, scope, graph, imports, exports)
