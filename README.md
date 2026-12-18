# Forma

Forma is a command-line language for applied mathematics. Define a function once, differentiate it, solve an equation, draw a curve and optimize a model with the same expression.

Explore the diagrams and syntax checker in the [interactive Forma companion](https://faridani.github.io/forma/) or download the [standalone HTML file](docs/Forma-Companion.html) for offline use. The [Forma 0.1 draft specification](docs/Forma-Specification.md) describes the language, and the [CLI guide](docs/language.md) covers the implemented features.

```forma
volume(x) := x*(12 - 2*x)^2
symbol x: Real
slope := factor(diff(volume(x), x))
critical := solve(slope = 0, x in interval(0, 6))
print(slope, critical.values)
```

```text
12*(x - 6)*(x - 2) set(2, 6)
```

Cut a square from each corner of a 12 × 12 sheet and fold up the sides. The [box example](examples/box.forma) compares the stationary points and endpoints. A cut of **2 units** gives the largest volume, **128 cubic units**.

![Box volume rises from zero to 128 at a corner cut of 2, then falls to zero at a cut of 6.](docs/graphs/box.png)

The [box proof](examples/box-bound.forma) checks the upper bound, feasibility and attainment separately.

## Install

Use Python 3.11 or later from a checkout of this repository. The optional `plots` extra enables file rendering. The optional `solvers` extra enables SciPy/HiGHS. The core installation, `python -m pip install -e .`, includes symbolic math, exact optimization and the proof checker.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[plots,solvers]"
forma run examples/box.forma
```

If activation is unavailable, use `.\.venv\Scripts\python.exe -m pip install -e ".[plots,solvers]"` and `.\.venv\Scripts\forma.exe run examples/box.forma`.

**Linux and macOS**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plots,solvers]"
forma run examples/box.forma
```

## Use the CLI

```sh
forma --help
forma check examples/box.forma
forma run examples/heat.forma
forma run examples/supply.forma
forma verify examples/box-bound.forma
forma verify examples/box-bound.forma --emit-lean box.lean
forma run -e "symbol x: Real; integrate(x^2, x, 0, 1)"
forma repl
```

| Command | Behavior |
| --- | --- |
| `forma run FILE` | Compile and execute in order. Prints explicit output and a final expression if it has a value. |
| `forma check FILE` | Parse, resolve imports, check names, types, shapes and effects without running the program. Dynamic conditions are checked during execution. |
| `forma verify FILE` | Check top-level theorem plans and list any remaining goals. Skips script execution. |
| `forma verify FILE --emit-lean OUT.lean` | Also export supported statements and proof plans for Lean 4 with Mathlib. Use `-` for source on standard output. Export alone provides no additional proof evidence. |
| `forma repl` | Submit expressions and multiline blocks. Earlier closures keep captured bindings. A failed submission publishes no new bindings. Exit with `:quit` or EOF. |

`python -m forma` accepts the same arguments. File commands accept `-` for UTF-8 standard input or `-e` for inline code. Add `-I DIR` for module roots. File-local modules take priority. Exit codes are 0 for success, 1 for a diagnostic or unverified theorem, 2 for incorrect command usage and 130 for interruption. A solver's infeasibility or unsupported report is a value. Inspect its fields in the program.

`display(fig)` writes a fresh `forma-N.svg` and prints the path and a text summary. To choose the directory, run `forma run examples/box.forma --output-dir figures`. Use `save(fig, "plot.png")` to specify a path directly. Scripts can load modules, print and write figures. Run trusted code only.

## Heat flow

The [heat example](examples/heat.forma) models a rod with both ends held at zero temperature. The heatmap shows the rod cooling over time with `k = 1`. The curves track the midpoint for three values of `k`. A higher value makes the center cool faster.

| Temperature across the rod | Temperature at the midpoint |
| --- | --- |
| ![Temperature is highest at the center initially and falls over time. Both ends stay at zero.](docs/graphs/rod.png) | ![Starting at 1, the center temperature falls to about 0.40, 0.16 and 0.03 at time 1 for k equal to 0.5, 1 and 2 respectively.](docs/graphs/cooling.png) |

For `k = 1`, the center first reaches `1/e` at time **0.510973429388569**. Run `forma run examples/heat.forma` to compute the crossing and check the equation's residual.

To regenerate all three README graphs, install the `plots` extra and run [the plotting script](examples/graphs.forma) from the repository root.

```sh
forma run examples/graphs.forma
```

## What to try

- [Box](examples/box.forma) combines exact algebra, a plot, polynomial optimization and a factored gap.
- [Supply](examples/supply.forma) chooses production lines. Its exact cost is 75/2. Add `method: "highs"` to `solve` to compare a numerical result.
- [Box bound](examples/box-bound.forma) has three proofs. Remove a hypothesis to see how `verify` handles missing evidence.
- [Language guide](docs/language.md) covers syntax, solvers, evidence, budgets and limitations.

## Implementation status

This is an early implementation of the Forma 0.1 draft. The Python compiler produces a source-located syntax tree and a graph of type, shape, effect and guard judgments. The runtime interprets the checked program. SymPy and mpmath provide mathematical operations. The CLI does not emit native binaries.

The supported subset includes exact numbers, guarded simplification, functions, records, scoped mutation, modules, tensors, symbolic calculus, real root finding, linear systems, selected differential equations, small optimization models and plots. General PDEs, arbitrary nonlinear constrained optimization and full type inference remain outside this release. The built-in proof checker and Lean source exporter cover a limited exact polynomial fragment. An optimizer's report and a checked proof have different meanings.

## Test and extend

```sh
python -m unittest discover -v
python -m unittest tests.test_examples -v
```

CI runs on Windows and Linux with Python 3.11 and 3.13. Optional adapter tests are skipped when their dependencies are absent. No test fetches its reference online.

**Adding tests with an AI assistant?** Start with [AGENTS.md](AGENTS.md) and [the worked guide](docs/adding-tests.md). The guide includes a ready-to-copy task, source selection, a translation table, independent checks and exact commands. Add an object to [the JSON cases](tests/cases/trigonometry.json) to create a separately runnable unit test.
