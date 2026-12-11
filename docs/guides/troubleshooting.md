---
title: Troubleshooting
icon: lucide/wrench
---

# Troubleshooting

## Installation

### `graphviz` not found when running `catena graph`

`catena graph` needs the system Graphviz binary, not just the Python package:

```sh
sudo apt install graphviz     # Ubuntu/Debian
brew install graphviz         # macOS
sudo dnf install graphviz     # Fedora
```

## Wiring and contracts

Every kind of fault a dry run reports is shown, with an example and its fix, in [Dry-run faults](../reference/faults.md).

### "required input 'X' … is neither loaded nor set in the config"

A node needs an input that nothing produces.
Usually one of:

1. **Not listed in config** — the variable is missing from the `vars` of the right `[inputs.*]` section, or the scalar is missing from every module section.
2. **Suffix mismatch** — a parameter named `temperature_daily` needs a `temperature` variable under `[inputs.daily]`, or a `vars` mapping alias.
3. **Wrong resolution** — the variable exists only at another frequency; add a [`[[resample]]`](../reference/configuration.md#resample).

### A unit / dimension mismatch error

A node's declared contract disagrees with its producer's; see [Reading a contract failure](validate/validate-before-running.md#reading-a-contract-failure).
To fix it, correct whichever declaration is wrong, or [convert the units](nodes/contracts.md#converting-units) in a node of its own.

### `[[resample]]` entry is missing required key `freq`

Every `[[resample]]` needs an explicit `freq`, a pandas offset alias such as `"7D"`, `"1ME"` or `"W-SUN"`, because no frequency is inferred from labels like `daily`.
Resampling only aggregates; for a finer resolution, provide finer input data.

### Time index frequency mismatch

`frequency mismatch on 'time': expected '7D', got 'D'` means the data contradicts a declared `Freq` contract.
Either the declaration or the data is wrong; fix whichever, or drop the declaration.

`got irregular spacing` means the axis does not tick regularly, so a gap in the record fails a plain `Freq("D")`.
If gaps are expected, declare `Freq("D", gaps_ok=True)` on a Python node, and for values on varying days of the month, such as monthly midpoints, declare `Freq("month")`.
An axis of zero or one timestamps has no spacing, so it always passes.

## Data

### `crs_equal` reports an input has no CRS

`crs_equal` reads the CRS from the CF grid-mapping variable each data variable names, or a global `crs` attribute.
If your file has neither, write one before loading, for example with rioxarray:

```python
import xarray as xr

ds = xr.open_dataset("data.nc")
ds = ds.rio.write_crs("EPSG:4326")  # or your CRS
ds.to_netcdf("data_with_crs.nc")
```

## Running pipelines

### `'time' coordinate does not match Zarr store`

A subset run produced a time axis that differs from the shared store's, so the config has changed since the store was created: a different `[[resample]]` `freq`, input file, or date range.
Re-create the store from the current config:

```sh
catena subset create-store config.toml --overwrite
```

`--overwrite` erases what other subset runs have written, so re-run them all afterwards.

### Empty or missing output

Check that the `[outputs.*]` `vars` name nodes that exist, that the output's directory can be created or written to, and that the input data covers the range you expect.
`--dry-run` checks the first two.

### Slow on large grids

- Validate on a small [`[subset]`](../reference/configuration.md#subset) first.
- Bound memory with [`[blocking]`](../reference/configuration.md#blocking).
- Enable [`[cache]`](../reference/configuration.md#cache) for iterative re-runs.
- Parallelise across shards; see [Scale up](run/scale-up.md).

## Visualisation

### The graph is too large to read

`catena graph` draws only what the `[outputs.*]` sections need, so check that you have not passed `--all-nodes`.
To draw less, pass a `--style` file with Graphviz sizing attributes, or draw part of the DAG with one of Hamilton's views, styled by catena:

```python
from catena import build_driver_from_config, load_config
from catena.graph import GraphStyle

parsed = load_config("config.toml")
dr = build_driver_from_config(parsed)
style = GraphStyle.from_driver(dr)
style.apply(
    dr.visualize_path_between(
        "temperature_daily", "aridity_index_daily", **style.hamilton_kwargs()
    )
)
```

See [Styling Hamilton's other views](validate/visualise-the-graph.md#styling-hamiltons-other-views).
