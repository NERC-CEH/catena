---
title: Adapt data to a model
icon: lucide/shuffle
---

# Adapt data to a model

A model declares the data it needs, and a data file rarely matches it as it stands.
The config is where the two meet: it can convert units as an input loads, compute a value no unit conversion gives, aggregate to the model's time step, and choose between variables.
This page takes one model through four data files that hold the same weather in different forms, and shows what the dry run says about each and how the config answers it.

```python exec="true" session="adapt"
import sys

sys.path.insert(0, "docs/_scripts")
from catena_blocks import choice, choice_outputs, snow_data, snow_files

snow_data()
```

## The model and the data

The model is the degree-day snow model of the [fault gallery](../../reference/faults.md), [`snow.py`](https://github.com/NERC-CEH/catena/blob/main/docs/examples/snow/snow.py).
It needs daily air temperature in degrees Celsius and daily precipitation as a depth per day:

```python
DailyTemperature = Annotated[xr.DataArray, Unit("degC"), Freq("D")]
DailyDepth = Annotated[xr.DataArray, Unit("mm d-1"), Freq("D")]
```

The files, all for the same two sites over the same two years:

```python exec="true" session="adapt"
print(snow_files("station", "reanalysis", "hourly", "met", "gauge"))
```

Every config below writes the same outputs, and every one that is right computes the same numbers.
The configs are in [`docs/examples/snow/choice/`](https://github.com/NERC-CEH/catena/tree/main/docs/examples/snow/choice).

## A station file: use it as it is

The station file matches every contract, so the config only names the file:

```python exec="true" session="adapt"
print(choice("station"))
```

## Reanalysis: convert, and compute what no conversion gives

Pointing the same config at the reanalysis file fails the dry run on both inputs:

```python exec="true" session="adapt"
print(choice("reanalysis-first-try", against="station", returncode=1))
```

Temperature in kelvin converts to degrees Celsius, so `units` on the input section converts it as it loads (see [converting units on load](../../reference/configuration.md#converting-units-on-load)).
Precipitation is a mass flux, and no unit conversion turns a mass into a depth, so a [`[[node]]`](../../reference/configuration.md#nodes) computes it, with the density of water stated in a comment:

```python exec="true" session="adapt"
print(choice("reanalysis"))
```

`overwrite_units` replaces the label without looking at the values, so nothing checks that arithmetic.
[Relating two kinds of quantity with pint](../nodes/resampling-and-units.md#relating-two-kinds-of-quantity-with-pint) shows a version that is checked.

## Hourly data: convert, then aggregate

The hourly file fails on its time step, and precipitation on its unit as well:

```python exec="true" session="adapt"
print(choice("hourly-first-try", against="station", returncode=1))
```

The hints say what to do.
Labelling the section `[inputs.hourly]` loads the nodes as `air_temperature_hourly` and `precipitation_hourly`, `units` converts the precipitation rate to `mm d-1`, and a [`[[resample]]`](../../reference/configuration.md#resample) aggregates both to daily, under the names the model asks for:

```python exec="true" session="adapt"
print(choice("hourly"))
```

Both are rates, so a day's value is the mean of its hours, the resample's default.

## Two files: choose the right variable

The gauge file has a `temperature`, and binding it passes the dry run:

```python exec="true" session="adapt"
print(choice("distractor-first-try", against="station"))
```

It is soil temperature, as its long name says, in the right unit at the right step, so no contract can tell it from air temperature.
The air temperature is `tas`, in the met file, so the config loads one variable from each:

```python exec="true" session="adapt"
print(choice("distractor"))
```

## What the dry run cannot catch

Each right config gives the station's numbers.
Three wrong ones pass the dry run as well, and only the numbers show it:

```python exec="true" session="adapt"
print(
    choice_outputs(
        "reanalysis",
        "hourly",
        "distractor",
        "reanalysis-wrong",
        "hourly-wrong",
        "distractor-first-try",
    )
)
```

- `reanalysis-wrong.toml` multiplies by 3600, the seconds in an hour, where a day has 86400. `overwrite_units` vouches for the label, whatever the arithmetic.
- `hourly-wrong.toml` sets `aggfunc = "sum"`. A sum of 24 hourly rates keeps the unit of one, so it is 24 times too large and labelled correctly (see [the trap: summing a rate](../nodes/resampling-and-units.md#the-trap-summing-a-rate)).
- `distractor-first-try.toml` binds soil temperature, which here never falls below the model's 1 °C snow threshold, so no snow falls.

Contracts check that the data is consistent with what the model declares, not that it is the right data; [what contracts cannot catch](../../concepts/contracts.md#what-contracts-cannot-catch) lists the limits.
Checking a new config's outputs against a source you trust, as this page does against the station, is what catches the rest.

These four files are also the tasks `snow-station`, `snow-reanalysis`, `snow-hourly` and `snow-distractor` in `dev/agent_trial/`, which give an agent the model, one file and the [MCP server](../agents/mcp-server.md), and grade the config it writes by these outputs.
