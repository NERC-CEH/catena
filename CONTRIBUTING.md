# Contributing to catena

This guide covers setting up a development checkout and the conventions we follow.

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Set up for development

```bash
git clone https://github.com/NERC-CEH/catena.git
cd catena
uv sync
```

either `source .venv/bin/activate` or prefix all commands with `uv run`.
(Or use `direnv`!)


## Pre-commit hooks

```bash
pre-commit install
```

Pre-commit runs `uv-lock`, `pyright`, and `ruff` on every commit.
If a hook fails, the commit is aborted; fix the issues and try again. 

To run the hooks manually:

```bash
pre-commit run --all-files
```

## Common tasks

You can use [`just`](https://github.com/casey/just) (installed by `uv sync`) for common tasks, e.g.

```bash
just lint            # ruff format + check, marimo check (modifies files)
just typecheck       # pyright static type check
just test            # pytest
just docs-notebooks  # run and export the recipe notebooks into docs/recipes/
just docs            # build the docs with zensical
```

Most recipes come from the [python-package-template](https://github.com/jmarshrossney/python-package-template) in `template.just`, which `copier update` maintains.
Recipes specific to catena go in `justfile`, which imports it; a recipe there with the name of one in `template.just` replaces it.

Run `just -l` to list all available commands.


## Documentation

The docs are built with [zensical](https://zensical.org/).

`just docs-notebooks` runs each recipe's marimo notebook through `marimo-md-export`, writing each to the page named by `output` under `[tool.marimo-md-export]` in its script metadata, such as `docs/recipes/pipeline-101.md`.
That executes the pipelines, so it takes a while.
A cell that raises fails the export, unless it is marked `# @raises`, so this is also the check that the notebooks run.
`just run-notebook <path>` runs a single notebook as a script against the working tree.
`just docs` builds the site from the notebooks as last exported, without re-running them.

The docs are structured under six tabs:

| Tab | Holds |
| --- | --- |
| Home | the pitch and one worked example |
| Concepts | how catena works and why: the pipeline model, contracts, execution |
| Guides | how to do things: write nodes, write configs, validate, run and scale |
| Recipes | complete worked pipelines |
| Extending | building a package on catena |
| Reference | config schema, data formats, Python API, CLI, module docstrings |

Each fact has one home, and other pages link to it rather than restating it.


House style is **one sentence per line in Markdown files.**
It keeps diffs readable; rendering is unaffected.

### Adding a recipe

A recipe is a complete worked pipeline in `recipes/<name>/`, containing:

- `nodes.py` — the node functions
- `config.toml` — the pipeline
- `make_data.py` — a deterministic generator for synthetic inputs, exposing `write_inputs(data_dir)`
- `demo.py` — a marimo notebook that runs it, with a PEP 723 header so `marimo edit --sandbox` installs its dependencies and declaring `output = "docs/recipes/<name>.md"` under `[tool.marimo-md-export]`, and the `# ruff: noqa:` line below it that `just new-notebook` writes
- an entry for `recipes/<name>.md` in the `Recipes` section of the `zensical.toml` nav

Add it to `tests/test_recipes.py` as well.

## Pull requests

- Keep changes focused — one feature or fix per PR.
- Add tests for new functionality (coverage gate is 90% --- run `just test-cov`).
- Update documentation as needed.
- Run `just lint typecheck test` or the pre-commit hooks before submitting.

## Design principles

Please consider the following design principles:

- **Expose Hamilton and xarray rather than wrapping them.** Strongly prefer a thin passthrough to a new abstraction.
- **The core should remain domain-agnostic.** Don't build in assumptions about data structure or attributes (e.g. requiring a time axis).
- **The CLI should stay a thin wrapper.** Don't build functionality _into_ the CLI.
- **Contract checks should run at build time.** A feature that only works by deferring validation to runtime needs a different design.
- **Minimise dependency bloat.** Self-explanatory.
