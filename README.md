# ukceh-catena

A unit-safe, scalable foundation for building configurable xarray data pipelines and forward models.

## Installation

With [uv](https://docs.astral.sh/uv/):

```sh
uv add git+https://github.com/NERC-CEH/catena --tag vX.Y.Z
```

or with pip:

```sh
pip install git+https://github.com/NERC-CEH/catena@vX.Y.Z
```

Replace `vX.Y.Z` with a [release](https://github.com/NERC-CEH/catena/releases) tag.

## Usage

```python
from catena import greet

greet("world")
```
See the [documentation](https://nerc-ceh.github.io/catena)
for more.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: `uv sync`, then `uv run just`.

```
uv run just                  # lint, typecheck, test, check-notebooks, docs
uv run just lint             # ruff format, marimo check --fix, ruff check --fix, marimo --strict
uv run just lint-check       # non-mutating variant, used by CI
uv run just check-canonical  # assert the notebooks are in marimo's canonical form
uv run just check-notebooks  # run the notebooks against the working tree (or give paths)
uv run just new-notebook <path>  # create a notebook, with metadata and ruff exemptions
uv run just edit <path>      # open a notebook in marimo
uv run just typecheck        # pyright
uv run just test             # pytest
uv run just test-cov         # pytest with coverage, fails under 90%
uv run just doctest          # run the doctest examples in src/
uv run just docs-notebooks   # export the notebooks to docs/notebooks/ (or give paths)
uv run just docs             # zensical build, without re-exporting the notebooks
uv run just docs-serve       # the same, with a live-reloading local server
uv run just bump             # re-pin uv and the pre-commit hooks to the installed uv
```

---

Generated from a [Copier](https://copier.readthedocs.io/) template, recorded in
`.copier-answers.yml`. Pull later template changes with `copier update`.
