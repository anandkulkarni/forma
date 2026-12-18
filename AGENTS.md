# Working on Forma

## Adding math tests

Read [the worked guide](docs/adding-tests.md) first. The simplest contribution is a JSON object in `tests/cases/*.json`. The runner discovers it automatically. Use [existing cases](tests/cases/trigonometry.json) as a template.

1. Choose a small supported operation from [the README](README.md). Check for an existing case.
2. Find a public source with an answer. Record its direct HTTPS URL and the equation, table row or exercise number. Derive the expected result before running Forma.
3. Write an original, self-contained Forma example. Preserve the mathematical domain and exclude I/O. Use one unique ID and one expectation.
4. Run `python -m unittest tests.test_examples -v` and `python -m unittest discover -v`. Report the cases added, their sources and the results. Document any discrepancy separately. Changing correct expectations to fit compiler output hides bugs.
5. For test-only work, keep changes in `tests/`. Use focused Python tests when you need to inspect a symbolic expression, evidence, guards, shapes or a model report.

## Project map

- `forma/syntax.py` handles tokenization and parsing.
- `compiler.py`, `checker.py`, `types.py` and `library.py` handle imports, scope, typing and signatures.
- `runtime.py`, `values.py` and `operators.py` implement execution and guarded values.
- `calculus.py`, `differential.py`, `models.py`, `linear.py`, `highs.py`, `training.py`, `graphics.py` and `proof.py` implement mathematical capabilities.
- `forma/cli.py` defines commands. `examples/` contains small standalone scripts.

This repository is public. Keep private documents, local paths, credentials, personal details, transcripts and generated output out of commits. Review staged files and author metadata. Only publish changes when requested.
