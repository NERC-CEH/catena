# ukceh-catena

A unit-safe, scalable foundation for building configurable xarray data pipelines and forward models.

Built with
[uv](https://docs.astral.sh/uv/),
[just](https://just.systems/),
[ruff](https://docs.astral.sh/ruff/),
[pyright](https://github.com/microsoft/pyright),
[pytest](https://pytest.org/),
[marimo](https://marimo.io/) and
[zensical](https://zensical.org/).

## Installation

=== "uv"

    ```sh
    uv add git+https://github.com/NERC-CEH/catena --tag vX.Y.Z
    ```

=== "pip"

    ```sh
    pip install git+https://github.com/NERC-CEH/catena@vX.Y.Z
    ```

Replace `vX.Y.Z` with a [release](https://github.com/NERC-CEH/catena/releases) tag.

## Usage

```python
from catena import greet

greet("world")
```

See the [example](notebooks/example.md) for a worked notebook, and the
[API reference](api.md) for the full interface.
