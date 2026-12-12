---
title: Dry-run faults
icon: lucide/circle-alert
---

# Dry-run faults

A [dry run](../guides/validate/validate-before-running.md) checks everything a run depends on without computing anything, and reports each fault it finds with a *kind*.
This page shows what each kind looks like, and how to fix it.

Every example is the same small pipeline with one mistake in it.
The pipeline runs a degree-day snow model, [`snow.py`](https://github.com/NERC-CEH/catena/blob/main/docs/examples/snow/snow.py), on daily air temperature and precipitation from a weather station:

```toml
--8<-- "docs/examples/snow/configs/reference.toml"
```

Each entry shows its change to that config as a diff, then what `catena run --dry-run` says about it.
`catena run --dry-run --json` reports the same faults as data, each with its `kind`; the Python API returns them as [`Fault`](modules/catena.faults.md) records.

```python exec="true" session="faults"
import sys

sys.path.insert(0, "docs/_scripts")
from catena_blocks import fault, snow_data

snow_data()
```

## Config

### `config_invalid`

The config file does not parse: a TOML syntax error, an unknown section, or a value catena rejects, such as a unit no registry knows in a `[[node]]`.

```python exec="true" session="faults"
print(fault("config_invalid"))
```

**Fix:** close the list.
The message gives the line and column where parsing stopped, which is usually just after the mistake.

## Inputs

### `input_unreadable`

An `[inputs.*]` file could not be opened, or does not hold a variable its `vars` names.

```python exec="true" session="faults"
print(fault("input_unreadable"))
```

**Fix:** correct the path.
Paths resolve against the config's own directory, which the message spells out in full.

### `input_conversion_failed`

An input section's `units` could not be applied: it names a node the section does not load, or the file gives no unit, or a unit no conversion relates to the one asked for.
Here precipitation is a rate, in mm d-1, and `units` asks for an amount, in mm.

```python exec="true" session="faults"
print(fault("input_conversion_failed"))
```

**Fix:** ask for a unit of the same kind, here `mm d-1`, which the model already gets, so the line can go.
Where no conversion applies, such as a mass flux to a depth, compute the value in a `[[node]]` instead, with `overwrite_units = true`.

### `blocking_dim_missing`

`[blocking]` names a dimension no input has.

```python exec="true" session="faults"
print(fault("blocking_dim_missing"))
```

**Fix:** use the dimension's name as the files have it, here `site`.
catena never renames or assumes a dimension.

### `input_check_failed`

A check under `[validation]` failed.
Here precipitation comes from a file covering a different year from the temperature, and `time_equal` catches it before the two are combined.

```python exec="true" session="faults"
print(fault("input_check_failed"))
```

**Fix:** load inputs that cover the same period.

## DAG

### `dag_build_failed`

The DAG could not be built: a module could not be found or imported, or two sources, modules or generated nodes, define the same node.

```python exec="true" session="faults"
print(fault("dag_build_failed"))
```

**Fix:** correct the `_import_path`.

### `contract_malformed`

A node declares a contract catena cannot read.
Here the config adds a second module, [`diagnostics.py`](https://github.com/NERC-CEH/catena/blob/main/docs/examples/snow/diagnostics.py), whose `snow_days` declares its input in `"milimetre"`.

```python exec="true" session="faults"
print(fault("contract_malformed"))
```

**Fix:** correct the declaration in the module, to `Unit("mm")`.
A module whose functions use `xarray_annotated.check_annotations` has its declarations checked when it is imported instead.

### `contract_conflict`

Two declarations on one edge of the DAG disagree, so the pipeline would fail when that edge is reached.
Here a `[[node]]` converts the reanalysis temperature from kelvin to Celsius, but declares its result in kelvin.

```python exec="true" session="faults"
print(fault("contract_conflict"))
```

**Fix:** declare what the node produces, `units = "degC"`.
A conflict is found from the declarations alone, before any data is read.

## Plan

### `unknown_target`

A requested node is not in the DAG.
A labelled `[outputs.<label>]` section adds `_<label>` to each name in a `vars` list, so without `suffix = ""` this one asks for `peak_snow_water_equivalent_annual`.

```python exec="true" session="faults"
print(fault("unknown_target"))
```

**Fix:** restore `suffix = ""`, or name the nodes in a table, `vars = { peak_snow_water_equivalent = "peak_snow_water_equivalent" }`.

### `input_unbound`

A node needs an input that is neither loaded from a file nor set in the config.

```python exec="true" session="faults"
print(fault("input_unbound"))
```

**Fix:** add `precipitation` to the input section's `vars`.

### `input_shadowed`

A loaded input has the name of a node the DAG computes, so the run would use the node's value and ignore the input.
Here the station's precipitation is loaded a second time as `snowfall`, to treat all of it as snow, but the model computes its own `snowfall`.

```python exec="true" session="faults"
print(fault("input_shadowed"))
```

**Fix:** drop `snowfall` from `vars`.
An input cannot replace a value the DAG computes: load it under a name no node has, and use it in a `[[node]]`.

### `plan_invalid`

Hamilton cannot plan the run for another reason, usually a value of the wrong type.
Here a number is quoted, so the setting arrives as a string.

```python exec="true" session="faults"
print(fault("plan_invalid"))
```

**Fix:** write the number unquoted, `melt_factor = 3.0`.

### `unused_input`

A loaded variable no node consumes.
This is a finding, not a fault: the dry run passes, but a variable loaded for nothing is often a typo or a leftover.

```python exec="true" session="faults"
print(fault("unused_input", returncode=0))
```

**Fix:** drop `wind_speed` from `vars`, or add the node that was meant to use it.

## Contracts

### `contract_violation`

A loaded input fails a declaration on it.
Here the temperature comes from the reanalysis file, which stores it in kelvin, while the snow model declares Celsius.

```python exec="true" session="faults"
print(fault("contract_violation"))
```

**Fix:** load a variable in the declared units, or convert it in a node of its own; see [converting units](../guides/nodes/contracts.md#converting-units).
catena never converts units between nodes, so kelvin and Celsius are different units to it, even though one converts to the other.

## Outputs

### `output_not_writable`

An `[outputs.*]` destination cannot be written, because of its format, its permissions, or a file in the way.

```python exec="true" session="faults"
print(fault("output_not_writable"))
```

**Fix:** write a format catena supports; see [data formats](data-formats.md).
