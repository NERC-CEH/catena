---
title: Configuration
icon: lucide/settings
---

# Configuration reference

A catena pipeline is described by a [TOML](https://toml.io/en/) file.
Each section switches on one part of the pipeline; leave a section out and that part is not there.

Recognised top-level sections are listed below.
**Any other section is treated as your own module**, named by an `_import_path` key or registered by an installed package (see [Modules](#modules)), so a misspelt section name is an error.

!!! note "Paths are resolved relative to the config file"

    Every relative path in a config — `path` in `[inputs]`, `[outputs]` and `[cache]`, and a `.py` `_import_path` — is resolved against the config file's directory, not the working directory.

## Inputs

`[inputs.<label>]` declares where to load data from and which variables to expose.
The `<label>` is arbitrary (`climate`, `daily`, `static`, …), except that it may not be `inputs`.

```toml
[inputs.daily]
path = "data/daily.nc"
vars = ["temperature", "precipitation"]

[inputs.static]
path = "data/static.nc"
suffix = ""
vars = ["elevation"]
```

| Key | Description |
|-----|-------------|
| `path` | **Required.** File to load. Format is inferred from the extension — see [Data formats](data-formats.md). |
| `vars` | Which variables or coordinates to expose, and under what node names (see below). Omit to load every data variable. |
| `suffix` | Overrides the node-name suffix for the list form of `vars`. |
| `units` | Converts the named nodes as they load: `{ node_name = "unit" }` (see [Converting units on load](#converting-units-on-load)). Inputs only. |

**`vars` has three forms:**

- A **list** — `vars = ["temperature"]` — names each node `{var}{suffix}`.
  The suffix defaults to `_<label>` (so `temperature` under `[inputs.daily]` → node `temperature_daily`).
  Set `suffix = ""` for bare names on any section (e.g. a `static` section, as above), or `suffix = "_x"` for a custom one.
- A **mapping** — `vars = {temperature_daily = "t2m"}` — an explicit, suffix-free alias reading file variable `t2m` as node `temperature_daily`.
  Use this to decouple file naming from DAG naming.
- **Omitted** — every variable in the file is bound, through the suffix:

  ```toml
  [inputs.daily]
  path = "data/daily.nc"   # no `vars`: loads every variable as `{var}_daily`
  ```

  This form binds data variables only.
  An empty list (`vars = []`) is a parse error.
  Output sections always require `vars`.

In the list and mapping forms, an input's `vars` may name a coordinate as well as a data variable.
This reads per-site metadata straight from a file.
A station file with dims `(time, site)` that carries `lat` and `altitude` as coordinates on `site` binds them as nodes `latitude` and `elevation`:

```toml
[inputs.site]
path = "stations.nc"
vars = { latitude = "lat", elevation = "altitude" }
```

The nodes keep the coordinates' attributes, `units` included, so contracts check them like any other input.

### Converting units on load

`units` converts an input to another unit as it loads, for a file whose unit differs from the one the modules declare:

```toml
[inputs.reanalysis]
path = "data/reanalysis.nc"
vars = { air_temperature = "t2m" }
units = { air_temperature = "degC" }   # t2m is in K
```

Each key is a node name of the section, and each value the unit to convert it to, which you write yourself: catena never converts an input to whatever its consumer declares.
The conversion uses `xarray_annotated.units.convert`, and runs whether or not contract checks are switched on.

A dry run checks each conversion from the units alone, reading no values, and reports one that cannot be made, because the file gives no unit or no conversion relates the two, as [`input_conversion_failed`](faults.md#input_conversion_failed).
Where no unit conversion relates the two, such as a precipitation mass flux and a depth per day, compute the value in a [`[[node]]`](#nodes) with `overwrite_units = true` instead.

!!! note "Conversion is eager"
    An input catena opens is lazy: its values are read from the file when a node first computes with them.
    A converted input is read when the run loads its inputs, before the DAG is built or any node runs, and the whole variable (within any [`[subset]`](#subset)) is then held in memory in the new unit.
    In practice:

    - An input that a node uses is read in full either way, so the cost is usually only when the read happens, not how much is read.
    - A run that fails after loading, such as on an input check or a DAG error, has already spent the time reading converted inputs. Run `catena run --dry-run` first: it reads no values.
    - A converted input that none of the requested outputs need is still read.
    - A variable too large to hold in memory needs [`[blocking]`](#blocking), under which each block is converted after it is sliced, so no more than one block is converted at a time, or [`[subset]`](#subset), which reads only its slice.

### A single input file

A pipeline that reads one file may write a single `[inputs]` section with no label:

```toml
[inputs]
path = "data/daily.nc"
vars = ["temperature", "precipitation"]
```

It takes the same keys, but its suffix defaults to `""`, so the nodes above are `temperature` and `precipitation`.
Its label is `inputs`, which is how a [`[validation]`](#validation) check would refer to it.
A config uses one form or the other: `[inputs]` keys and `[inputs.<label>]` sections cannot be mixed.

## Outputs

`[outputs.<label>]` declares which computed variables to write, and where.
Both `path` and at least one `vars` entry are required.

```toml
[outputs.daily]
path = "results/daily.nc"
vars = ["temperature_anomaly", "aridity_index"]
```

`vars` takes the same list/mapping forms as inputs — the mapping form (`{gpp_daily = "gpp"}`) writes node `gpp_daily` to file variable `gpp`.
Format is inferred from the extension.
Missing parent directories are created when the output is written.

As with inputs, a pipeline that writes one file may use a single `[outputs]` section, whose suffix defaults to `""`:

```toml
[outputs]
path = "results/daily.nc"
vars = ["temperature_anomaly", "aridity_index"]
```

The label `outputs` is reserved for this form.

## Modules

Apart from the built-in `[[node]]` and `[[resample]]`, any section is **your own module**.
A module's keyword-only parameters are set in its section.
Any other value in the section is available by name as a node input, so a `[[node]]` can list it in `inputs`.

```toml
# A .py file beside the config
[climate_nodes]
_import_path = "nodes.py"

# An installed package, with a parameter
[aridity]
_import_path = "mypackage.indices"
floor = 1e-4
```

`_import_path` takes either form, told apart by the `.py` ending:

| Value | Resolved as |
| --- | --- |
| `"nodes.py"`, `"lib/nodes.py"` | a file, relative to the config file's directory |
| `"/shared/nodes.py"` | a file, at an absolute path |
| `"mypackage.indices"` | a dotted module name, imported from the environment |

A `.py` module can import installed packages but [not a sibling file](../guides/nodes/bring-your-own-module.md#two-ways-to-name-a-module); code spanning several files must be an installed package.

### How a section finds its module

A section header is a free-form label wherever `_import_path` is present.
Without one, it has to name a module that an installed package registers.

| The section | What catena does |
| --- | --- |
| carries `_import_path` | imports that, whatever else the environment offers under the same name |
| carries no `_import_path`, and an installed package registers a module under the section name | imports the registered module, and reports which package supplied it |
| neither | fails at parse time, listing the registered names it does know |

An explicit `_import_path` always wins, so installing a package can never redirect a config that already says where its code lives.

Package authors: see [Register modules from a package](../extending/register-modules.md).

Parameters from every section share [one flat namespace](../guides/nodes/bring-your-own-module.md#parameter-names-share-one-namespace), so two sections defining `threshold` is a parse-time error:

```
Parameter 'threshold' is defined by both [modela] and [modelb]. Module parameters
share one flat namespace, so give the two parameters distinct names ...
```

Rename the parameter in the config *and* in the function that reads it (e.g. `aridity_floor`).

## Nodes

`[[node]]` (a TOML [array of tables](https://toml.io/en/v1.0.0#array-of-tables)) defines DAG nodes inline.
Each entry uses **either** an `expression` **or** (`_import_path` + `function`), never both.

```toml
[[node]]
name = "aridity_index_daily"
inputs = ["precipitation_daily", "evapotranspiration_daily"]
expression = "precipitation_daily / evapotranspiration_daily"
units = "1"
overwrite_units = true
```

| Key | Description |
|-----|-------------|
| `name` | **Required.** The node this entry produces. |
| `inputs` | **Required.** Node names this entry consumes (available in `expression`). |
| `expression` | A Python/xarray expression over `inputs` (`xr` and `xra`, for `xarray_annotated`, are in scope). A result computed with pint is checked as it is, then passed on as a plain array labelled with its unit. An exception the expression raises is reported as a `CatenaValueError` naming the node. |
| `_import_path` + `function` | Alternative to `expression`: call `function` in that module. Same two forms as a module section's. |
| `units` | Output unit contract (validated at parse time). An output with no `units` label is stamped with it; an output that kept a label from its inputs must match it. |
| `overwrite_units` | `true` replaces the label an output kept from its inputs with `units`. Needs `units`. Default `false`. |
| `dims` | Output dimension contract (list of names). |
| `dtype` | Output dtype contract (validated at parse time). A name with a width (`float64`) is exact; `float`, `int` and the like mean any width. |
| `coords` | Output coordinate contract (list of names). |
| `freq` | Output temporal-frequency contract, validated at parse time: a pandas offset alias (`"7D"`, `"1ME"`, `"W-SUN"`), or a calendar step on any day (`"month"`, `"3month"`, `"year"`, `"2year"`). |
| `for_each` | Fan-out: generate one node per value, substituting `{var}` in string fields. Each contract key may then be a table keyed by value instead of one value for every node. |

Declaring any of `units`/`dims`/`dtype`/`coords`/`freq` makes the node a typed producer the [contract check](../guides/nodes/contracts.md) can verify.
Any other key is an error.
See [Inline nodes & fan-out](../guides/configs/inline-nodes-and-fan-out.md) for worked examples.

An anchored `freq` (`"W-SUN"`, `"ME"`) pins the *phase* as well as the spacing; an unanchored one (`"7D"`, `"W"`) constrains the spacing only; a calendar step (`"month"`) accepts one value per step on any day, such as monthly means stamped at midpoints.

## Resample

`[[resample]]` aggregates to a coarser time frequency, keeping each input's units label and dims.
It expands to one `[[node]]` per variable, applying `catena.transforms.resample`.

```toml
[[resample]]
vars = ["temperature", "precipitation"]
from = "daily"
to = "weekly"
freq = "7D"
aggfunc = "mean"
```

| Key | Description |
|-----|-------------|
| `vars` | **Required.** Variables to resample; each `{v}_{from}` → `{v}_{to}`, where an empty suffix is the bare name `{v}`. |
| `from` | **Required.** Node-name suffix to read from; `""` reads the bare name. |
| `to` | **Required.** Node-name suffix to write to; `""` writes the bare name, so `from = "hourly"`, `to = ""` feeds each `{v}` to the nodes that consume it. Must differ from `from`. |
| `freq` | **Required.** Target frequency: a pandas offset alias (`"7D"`, `"1ME"`, `"W-SUN"`), validated at parse time. A calendar step such as `"month"` is refused, as it does not say where to stamp the result. |
| `aggfunc` | Aggregation: `mean` (default), `sum`, `max`, `min`, `first`, `last`. |
| `units`, `dims`, `dtype`, `coords` | Each node's declared output contract, as on a `[[node]]`: one value for every variable, or a table keyed by variable. Optional; an undeclared facet is not checked. |
| `overwrite_units` | `true` replaces the label each output kept from its input with `units`, as on a `[[node]]`. Needs `units`. Default `false`. |

`from` and `to` are free-form labels, so `from = "raw"`, `to = "smoothed"` works just as well; `freq` alone sets the time axis, and becomes the node's declared output frequency.
The time axis is detected from the data, so it need not be called `time`.
Any other key is an error.

!!! warning "No check can catch a wrong `aggfunc`"

    `mean` and `sum` give the same units, so the wrong one passes every contract check.
    Use `mean` for a rate and `sum` for an amount per period; see [Resampling & units](../guides/nodes/resampling-and-units.md).

## Cache

`[cache]` persists intermediate results to disk (Hamilton caching).
See [Scale up › caching](../guides/run/scale-up.md#caching-results).

```toml
[cache]
path = ".catena_cache"
recompute = ["my_calibrated_node"]
```

| Key | Description |
|-----|-------------|
| `path` | Cache directory (default `.catena_cache`). |
| `enabled` | Set `false` to keep the section but disable caching. |
| `recompute` | `true` or a list of node names — force recompute even on a hit. |
| `disable` | `true` or a list of node names — bypass the cache for those nodes. |

## Blocking

`[blocking]` processes a partition dimension in fixed-size sequential chunks to bound peak memory.
See [Scale up › blocking](../guides/run/scale-up.md#memory-bounded-execution-with-blocking).

```toml
[blocking]
block_size = 50
dim = "y"
```

| Key | Description |
|-----|-------------|
| `block_size` | **Required.** Positive integer — rows of `dim` per block. |
| `dim` | **Required.** Partition dimension, which at least one loaded input must have: a spatial dimension such as `y` for gridded inputs. |

## Subset

`[subset]` restricts the run to a contiguous slice of one dimension, so independent processes can each handle a different shard of the same inputs.
See [Scale up › parallel subset runs](../guides/run/scale-up.md#parallel-subset-runs).

```toml
[subset]
start = 0            # inclusive
stop  = 50           # exclusive
dim   = "y"
```

| Key | Description |
|-----|-------------|
| `start` | **Required.** First index along `dim` (inclusive, zero-based). |
| `stop` | **Required.** One past the last index (exclusive); must exceed `start`. |
| `dim` | **Required.** Partition dimension: one the input files have, with the same length in every file that has it. For gridded inputs this is a spatial dimension such as `y`. |

`catena run --subset DIM:START:STOP` (and the `subset` argument of `catena.run`) replaces this section, so parallel runs can share one config.

Each NetCDF part is written to its own suffixed file (`out_location0-500.nc`).
A Zarr output is region-written into a shared store that [`catena subset create-store`](cli.md#catena-subset-create-store) builds first.

## Validation

`[validation]` declares relationships the input files must satisfy, checked before compute and as a stage of [`--dry-run`](../guides/validate/validate-before-running.md).

```toml
[validation]
checks = [
  { check = "time_equal",   inputs = ["climate", "land"] },
  { check = "coords_equal", inputs = ["*"], coords = ["level"] },
]
```

Each entry names a `check` and the `inputs` to pass it.
`check` and `inputs` are reserved; **every other key is forwarded verbatim as a keyword argument** to the check (e.g. `coords`, `atol`).
A key the check does not take, or an input named twice, is an error when the config is parsed.

| Key | Description |
|-----|-------------|
| `check` | **Required.** The check to run (see below). |
| `inputs` | **Required.** `[inputs.*]` labels to compare, in order. `["*"]` means *all* input sections (declaration order) and must be the sole element. |
| *others* | Forwarded as keyword arguments to the named check. |

Available checks:

| `check` | Inputs | Asserts |
|---------|--------|---------|
| `time_equal` | any | all inputs share an identical time index |
| `time_subset` | exactly 2 | the second input's timestamps are a subset of the first's |
| `coords_equal` | any | the named `coords` match across all inputs (`atol` for float coords) |
| `crs_equal` | any | all inputs declare the same CRS, compared as the text stored in the files |

To check that gridded inputs share a grid before anything runs, declare `crs_equal` and `coords_equal` on the spatial coordinates; otherwise a mismatch is an error only when a node combines them ([Data formats › Spatial handling](data-formats.md#spatial-handling)).

The checks live in [`catena.input_checks`](modules/catena.input_checks.md) and can be called directly from Python, with a mapping from a name to each dataset.
They check the whole input files, also under [`[subset]`](#subset).

## Contract checks

No section configures contract checking, and every failed check raises.
Contracts are checked between nodes when the driver is built, and against each node's actual inputs when it runs; [`--dry-run`](../guides/validate/validate-before-running.md) brings the second forward without executing anything.

To switch off all checking, set `XARRAY_ANNOTATED_ENABLED=false`, or call catena inside `with xarray_annotated.enabled(False):`.
The block beats the variable, and covers only the current thread or async task, so use the variable to switch off worker threads.
