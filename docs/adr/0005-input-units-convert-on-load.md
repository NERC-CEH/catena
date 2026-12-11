# 5. An input section may convert units as it loads

- **Status:** accepted
- **Date:** 2026-12-11
- **Discussion:** [#53](https://github.com/NERC-CEH/catena/issues/53) (agent trials of `catena-mcp`)

## Context

A file whose unit differs from the one a module declares, such as temperature in K for a model wanting degC, had one fix: load the variable under another node name and convert it in a `[[node]]` with `xra.units.convert`.
That has three costs.

- Every user rediscovers the pattern. In agent trials, every run that succeeded wrote it, and every run that failed did not know it existed.
- A `[[node]]` declares its output only (ADR 0001), so the dry run cannot see that the conversion is impossible. Two Sonnet runs converted a precipitation mass flux to `mm d-1` with `xra.units.convert`, passed the dry run, and failed at run time with a `DimensionalityError`.
- The edge from the converted node to its consumer is checked for frequency and dims only when it runs, where the same input loaded directly is checked before compute.

xarray-annotated's ADR 0001 already recommends this conversion "where the data enters", with one `xra.units.convert`, and rejected `Unit("hPa", convert=True)` because switching the package off then changes results.

## Decision

1. **`units` on an `[inputs]` section converts the nodes it names as they load**: `units = { air_temperature = "degC" }`, keyed by node name.
2. **The target unit is written in the config, never taken from the consuming node's declaration.** Converting to whatever a consumer declares would be `convert=True` in another place, and would let a wrong source convert silently, such as a variable in Pa bound by mistake to a node declaring hPa.
3. **The conversion always runs**, whether or not contract checks are switched on: it is an operation like `xra.units.convert`, not a check.
4. **The dry run checks a conversion without making it.** It runs the same `xra.units.convert` on a stand-in holding only the variable's unit, which reports exactly the errors the real conversion would, and labels the input with its target unit for the contract checks. No values are read.
5. **The run converts as it loads its inputs, and a blocked run converts each block after slicing it.** `xra.units.convert` reads a plain array's values, as any arithmetic on it does, so a converted input becomes numpy-backed and is read once. Under `[blocking]`, no more than one block is converted at a time. An input that is already dask-backed converts lazily.
6. **A conversion that cannot be made is a dry-run fault, `input_conversion_failed`**, found from the units alone before anything computes.
7. **Output sections refuse `units`**, and every I/O section now refuses an unknown key, so a misplaced `units` is never silently ignored.

## Consequences

- The dry run checks a converted input's contracts (unit, frequency, dims) before compute, as for any other input.
- Without `[blocking]`, a converted input is read in full when the run loads it, rather than when a node first needs it, as an unconverted one is; it is read in full either way.
- `load_inputs` converts, so any caller gets converted inputs. The dry run and a blocked run call `open_inputs`, which checks the conversions without making them, and convert, or label, themselves, so the conversion is carried in two places. Two functions rather than a flag on one, so neither's result depends on an argument.
- Conversion relies on the file's label, so a wrong label stays wrong (xarray-annotated ADR 0001).
- A conversion between quantities of different kinds, such as a mass flux to a depth, still needs a `[[node]]` with `overwrite_units`, whose arithmetic no check can verify.
- The dry run's hint for an input in a convertible unit now points at `units`.

## Alternatives considered

- **Convert a single dask chunk on load** (the first version of this change). The dry run reads nothing, but every compute reads and converts the source again, since dask caches nothing between computes, where a file variable as catena opens it is read once and cached. And node code that writes into `.values` silently loses the write on a dask array, so the node computes a wrong answer with no error.
- **Wrap the variable with xarray's `lazy_elemwise_func`**, as xarray applies `scale_factor` on read. It reads lazily, once, and stays numpy-backed, for the least code, but it is private, and has already moved from `xarray.coding.variables` to `xarray.coding.common`.
- **Desugar `units` into a generated `[[node]]`.** Lazy and simple, but the edge into the consumer would become a generated node's, so its frequency and dims would be checked only at run time.
- **Convert to the consumer's declared unit automatically.** Rejected under decision 2.
- **Compute with pint in `[[node]]` expressions and convert to the declared unit at the end.** Rejected for the reasons in xarray-annotated's ADR 0003: conversion would hide the unit errors pint finds, such as a sum left per day.
