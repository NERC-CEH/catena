# Contributing

Contributions are welcome.
Please open a Pull Request against the `main` branch.

## Getting started

This project uses [`uv`](https://docs.astral.sh/uv/). 
Install the project and its development dependencies with

```sh
uv sync
```

A [`justfile`](justfile) provides the common tasks.
Run the checks and build the docs, without re-exporting the notebooks, with

```sh
uv run just
```

or individually:

| Command | What it does |
|---|---|
| `just lint` | `ruff format`, `marimo check --fix`, `ruff check --fix`, `marimo check --strict` |
| `just lint-check` | Non-mutating variant, used by CI |
| `just check-canonical` | Asserts the notebooks are in marimo's canonical form |
| `just check-notebooks [path...]` | Runs the notebooks against the working tree — the only step that executes cells |
| `just new-notebook <path>` | Creates a notebook with its script metadata and ruff exemptions |
| `just edit <path>` | Opens a notebook in marimo, against the working tree |
| `just typecheck` | `pyright` |
| `just test` | `pytest` |
| `just test-cov` | `pytest` with coverage, failing under 90% |
| `just doctest` | Run the doctest examples in `src/` |
| `just docs-notebooks [path...]` | Export the given notebooks (default all) to `docs/notebooks/` with their outputs |
| `just docs` | `zensical build`, using the notebooks as last exported |
| `just docs-serve` | The same, with a live-reloading local server |
| `just bump` | Pin the uv hook and `uv_build` to the installed uv, update the ruff and pyright hooks, relock |

The recipes call tools installed in the project's virtual environment, so prefix each command with `uv run`, e.g. `uv run just test`, unless that environment is activated (for example by direnv).

Consider installing [`pre-commit`](https://pre-commit.com/) so that the hooks in [`.pre-commit-config.yaml`](.pre-commit-config.yaml) run before each commit:

```sh
uv tool install pre-commit
pre-commit install
```

## Notebooks

A [marimo](https://marimo.io/) notebook is any `.py` file outside `src/`, `tests/` and `docs/` that defines `app = marimo.App(`, so it can live in any directory (`notebooks/` by default), with helper modules and data beside it.
Create one with `just new-notebook <path>`, or start it by hand, below its script metadata, with `# ruff: noqa: B018, E501, F841, RUF001, RUF003, RUF100`; `pyproject.toml` explains why.
Each lists its own dependencies, this package included, in its inline script metadata.
Edit one with `just edit notebooks/<path>.py`, which installs this package from your working tree rather than the published copy the metadata names.

## Documentation

The documentation is built with [Zensical](https://zensical.org/) from the Markdown in `docs/`, plus an API reference generated from docstrings by [mkdocstrings](https://mkdocstrings.github.io/).

`docs/notebooks/` is **generated**: each notebook `<path>.py` is exported to `docs/notebooks/<path>.md`, less any leading `notebooks/`, with cell outputs rendered, by `just docs-notebooks`.
`just docs` and `just docs-serve` do not re-export, so after editing a notebook run, for example, `just docs-notebooks notebooks/example.py`.
Edit the notebook, not the Markdown.

Preview the site locally with `just docs-serve`.

## Releasing

Every PR merges to `main`; a release is a tag on it, made by the maintainer only.
Nothing is published to PyPI; users install a tag from GitHub.

1. `uv version --bump rc` (`0.2.0.dev1` → `0.2.0rc1`, `0.2.0rc1` → `0.2.0rc2`), or `--bump stable` for a full release, then `just pin-notebooks` to move every notebook's tag to that version, and commit it to `main`.
2. `just release`, which refuses a dev version, a dirty tree, an unpinned notebook, or a `main` that differs from `origin/main`.
3. After a full release, `uv version --bump minor --bump dev` and commit, so a git install of `main` does not report the released version.
   After a pre-release, `main` keeps reporting the rc version until the next bump; that is accepted.

A pre-release lets downstream projects test unreleased work by pinning its tag (`@v0.2.0rc1`), while everyone else keeps the last stable release.

The docs site deploys only on a stable release, so it documents the latest one.
To rebuild a release's docs: `gh workflow run docs.yml -f ref=v0.2.0`.
Running it without `ref` deploys `main`, so the site then documents unreleased work; to publish a docs fix properly, release a patch.

## Style

- Ruff enforces formatting and lint; see `[tool.ruff]` in `pyproject.toml`.
- Public functions and classes in `src/` need docstrings, in [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html).
- Type annotations are expected; `pyright` runs over `src/` and `tests/`.
