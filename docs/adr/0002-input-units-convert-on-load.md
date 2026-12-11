# 2. An input section may convert units as it loads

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
4. **The variable becomes a single dask chunk before converting**, so no values are read until a node computes it. `xra.units.convert` on a plain array reads it whole, which would make the dry run read data and copy each converted input in memory before `[blocking]` could split it.
5. **A conversion that cannot be made is a dry-run fault, `input_conversion_failed`**, found from the units alone before anything computes.
6. **Output sections refuse `units`**, and every I/O section now refuses an unknown key, so a misplaced `units` is never silently ignored.

## Consequences

- The dry run checks a converted input's contracts (unit, frequency, dims) before compute, as for any other input.
- A converted input reaches its nodes dask-backed, where it would otherwise be a lazily indexed array. Code that drops units on dask arrays, such as `rolling(...).mean()` and `ffill`, does so here too; a declared output unit catches it.
- Conversion relies on the file's label, so a wrong label stays wrong (xarray-annotated ADR 0001).
- A conversion between quantities of different kinds, such as a mass flux to a depth, still needs a `[[node]]` with `overwrite_units`, whose arithmetic no check can verify.
- The dry run's hint for an input in a convertible unit now points at `units`.

## Alternatives considered

- **Desugar `units` into a generated `[[node]]`.** Lazy and simple, but the edge into the consumer would become a generated node's, so its frequency and dims would be checked only at run time.
- **Relabel in the dry run and convert eagerly in the run.** Keeps the dry run cheap, but reads and copies every converted input whole at load.
- **Convert to the consumer's declared unit automatically.** Rejected under decision 2.
- **Compute with pint in `[[node]]` expressions and convert to the declared unit at the end.** Rejected for the reasons in xarray-annotated's ADR 0003: conversion would hide the unit errors pint finds, such as a sum left per day.
