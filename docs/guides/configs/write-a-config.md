---
title: Write a config
icon: lucide/file-cog
---

# Write a config

A config is the pipeline.
It names the files to read, the computations to run, and the results to write.
It needs no Python unless you are adding a computation nobody has written yet.

This page covers the shape of a config; the [configuration reference](../../reference/configuration.md) has every key.

## The anatomy

Here is a complete config — the one from [Pipeline 101](../../notebooks/recipes/pipeline_101/demo.md):

```toml
--8<-- "recipes/pipeline_101/config.toml"
```

Three kinds of section do the work:

`[inputs.<label>]`
:   Where data comes from. One section per file, `path` plus the `vars` you want. The format follows the [file extension](../../reference/data-formats.md). A pipeline with one input file can write a single `[inputs]` section instead.

`[[node]]`, `[[resample]]`, and your own module sections
:   What gets computed. An inline `[[node]]` holds a Python expression; a section with an `_import_path` pulls in a module of node functions.

`[outputs.<label>]`
:   What gets written. One section per output file, `path` plus the nodes to put in it. Likewise, a single `[outputs]` section will do for one file.

The optional sections `[validation]`, `[cache]`, `[blocking]` and `[subset]` change how the pipeline is checked or executed, never what it computes.

Any other section is treated as one of your modules and must carry an `_import_path`, so a typo like `[valdation]` fails at parse time instead of being silently ignored.

## Names are what wire it together

A config is connected when node names line up ([why](../../concepts/pipeline-model.md#names-are-the-wiring)).
Three rules cover almost everything:

1. An `[inputs.<label>]` section with `vars = ["temperature"]` produces a node called `temperature_<label>`.
   The suffix is the section label, so `[inputs.daily]` gives `temperature_daily`.
   A single unlabelled `[inputs]` section has no suffix, so it gives `temperature`.
2. A node's `inputs` are node names, written exactly, suffix included.
3. An `[outputs.<label>]` section's `vars` are node names too.

So the chain in the config above reads: `[inputs.climate]` produces `temperature_climate`; the imported function `temperature_anomaly_climate` consumes it by parameter name; the inline `[[node]]` consumes *that*; and `[outputs.climate]` asks for both computed nodes.

Two escape hatches:

- `suffix = ""` on an input section gives bare node names, useful for a static file that feeds everything.
- The mapping form of `vars`, `vars = {temperature_daily = "t2m"}`, gives a file variable a different node name.

`vars` can also name a coordinate, so per-site metadata needs no `[[node]]` to extract it.
`vars = { latitude = "lat", elevation = "altitude" }` binds the `lat` and `altitude` coordinates of a station file as nodes, units included.
Coordinates are only bound when named: a section that omits `vars` binds data variables only.

To see what actually connected to what, draw it with [`catena graph config.toml --pdf`](../validate/visualise-the-graph.md).

## The edits you will actually make

Most work on a config is adapting one that already runs.

**Point it at different data.**
Change `path` in the input sections and in the output sections.
If the new files name their variables differently, use the mapping form of `vars` rather than renaming anything downstream.

**Add a variable from a file you already read.**
Add it to that section's `vars` list.
It becomes a node; until something consumes it, catena only warns that it is unused.

**Add a derived quantity.**
If it fits in one expression, add an [inline `[[node]]`](inline-nodes-and-fan-out.md).
Otherwise [write a module](../nodes/bring-your-own-module.md) and add a section pointing at it.

**Ask for different results.**
Edit `vars` in the output sections.
Only the nodes your outputs depend on are executed, so removing a variable makes the run smaller.
Any node can be requested, including an intermediate you want to inspect.

**Change a parameter.**
A module's keyword-only arguments are set in that module's section.
They [share one namespace](../nodes/bring-your-own-module.md#parameter-names-share-one-namespace) across every section, so `floor` set under `[aridity]` is the same `floor` everywhere.

## Start from your modules

`catena init` writes a starting config for a set of modules:

```sh
catena init -m nodes.py -m diagnostics
```

Name each module by the section a package [registers](../../extending/register-modules.md) it under, or by its `_import_path`; with no `-m`, it asks.
The config has one `[inputs]` section listing every data input the modules need and none of them produces, and one `[outputs]` section listing every node nothing else consumes.
Each module's section holds its keyword-only settings at their defaults.

File paths are placeholders, `inputs.nc` and `outputs.nc`, so set them before running, and split a section in two where your variables live in different files.
Anything else left to fill in, such as a setting with no default or a contract two modules disagree on, is listed in `TODO` comments at the top of the file.
An input is listed under its node name, so a file whose variables are named differently needs the [mapping form of `vars`](../../reference/configuration.md#inputs).

The body of the config describes one complete build, the modules at their defaults, and the `TODO` comments describe how other choices differ from it.
Where a setting picks between `@config.when` variants, a `TODO` names each value that needs other inputs, and the inputs it adds or drops:

```toml
# TODO: [pmodel] method_kphio = 'sandoval' also needs 'aridity_index'.
```

Each value is checked with every other setting at its default, so a variant only a combination of two settings selects is not listed.
[`catena.scaffold.variant_inputs`](../../reference/modules/catena.scaffold.md) gives the same listing as data, for instance to document a module's inputs by method.

From Python, [`catena.scaffold.generate_config`](../../reference/modules/catena.scaffold.md) does the same.

## Before you run it

```sh
catena run config.toml --dry-run
```

This checks everything short of computing: it catches a suffix that does not match, a renamed file variable, or an output nothing produces.
See [Validate before running](../validate/validate-before-running.md).
