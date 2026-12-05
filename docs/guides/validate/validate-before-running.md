---
title: Validate before running
icon: lucide/shield-check
---

# Validate before running

Loading inputs and building the DAG is cheap; computing the pipeline may not be.
`--dry-run` does everything a real run does short of executing a node or writing an output, so a transposed axis, a hPa-for-Pa slip or a renamed input fails in a second rather than forty minutes into a run.

## The `--dry-run` pre-flight

```sh
catena run config.toml --dry-run
```

It checks, in order, and prints a summary per stage:

1. **Config** — the TOML parses into a valid pipeline.
2. **Inputs** — every input file exists and opens.
   Only headers are read, not arrays.
3. **Input checks** — any [`[validation]` checks](#input-compatibility-checks) you declared pass (aligned time axes, matching coordinates).
   Skipped if you declared none.
4. **DAG** — the driver builds, and the contract check passes on every edge with a contract at both ends.
5. **Execution plan and wiring** — every variable in `[outputs.*]` is reachable from the inputs, required inputs are all bound, and unused inputs are reported ([below](#the-wiring-check)).
   With no `[outputs.*]`, this checks every terminal node of the DAG, the nodes nothing else consumes.
   From Python, `catena.dry_run(config, final_vars=[...])` checks the nodes you name instead, for when you pass `final_vars` to `Driver.execute` yourself.
6. **Input contracts** — each loaded input's metadata (units, dims, coords, dtype) is checked against what its consuming node declares.
   A normal run defers this to when the node is called, so this stage is how you catch a file with wrong or missing `units` without running the pipeline.
7. **Output paths** — every destination would accept a write (supported extension, a parent directory that is writable or can be created, and — for subset runs — a pre-created Zarr store).

A clean pre-flight exits `0`.
A stage that finds a fault is marked `✗` with each fault under it, and the dry run carries on, so one run reports every fault it can reach.
A stage that needs the output of a failed one is skipped: with an input file missing, the DAG is still built and checked, but the execution plan and input contracts are not.
If any stage failed, the dry run exits `1`.
A config that does not parse stops it at once.
If checks are [switched off](../nodes/contracts.md#turning-the-checks-off), the contract stages say so.

## Output for a program

```sh
catena run config.toml --dry-run --json
```

`--json` prints the same report as one JSON document, for a CI script, an editor or an agent fixing a config, with the same exit code.
Each stage lists its faults as records, so a program reads what went wrong without parsing a message:

For the [broken flux config](#reading-a-contract-failure) below, the `dag` stage's one fault is:

```json
{
  "kind": "contract_conflict",
  "message": "'sat_gpp': output of sat_gpp and input of compare_with_satellite conflict on unit: Unit('umol m-2 s-1') and Unit('g m-2 d-1') are dimensionally incompatible",
  "node": "sat_gpp",
  "source": "output of sat_gpp",
  "target": "input of compare_with_satellite",
  "facet": "unit",
  "reason": "unit_incompatible",
  "expected": {"unit": "g m-2 d-1"},
  "found": {"unit": "umol m-2 s-1"},
  "hint": null,
  "location": null
}
```

The [`catena.faults`](../../reference/modules/catena.faults.md) reference lists every `kind` and field.
The top-level `schema_version` changes if the layout does.
From Python, `DryRunReport.to_dict()` returns the same data.

## Input compatibility checks

Some expectations concern the input files themselves, which nothing in the DAG records: "these two records must share a time axis", say, or "every input must have the same vertical levels".
Declare those in a [`[validation]`](../../reference/configuration.md#validation) block:

```toml
[validation]
checks = [
  { check = "time_equal",   inputs = ["climate", "land"] },
  { check = "coords_equal", inputs = ["*"], coords = ["level"] },
]
```

Each entry runs a named check over the listed `[inputs.*]` sections; `["*"]` means all of them.
The checks run on every `catena run`, and a failure aborts before any node executes, listing every check that failed and why.
They are opt-in because differing inputs are normal — a daily forcing beside a monthly boundary condition — so only you know which relationships must hold.
Gridded inputs that must share one grid are a common case: declare `crs_equal` and `coords_equal` over their spatial coordinates, since nothing else checks it.
The available checks and their arguments are in the [configuration reference](../../reference/configuration.md#validation).

## The wiring check

The wiring check asks whether every node gets fed.
On every run, before compute, catena compares the inputs the DAG requires with the ones the config loaded:

- **Unbound input → error.** A node needs `temperature_daily` but nothing produces it.
  Usually a rename that did not propagate across file, config and function signature, or a missing `[inputs.*]` entry.
- **Unused input → warning.** You loaded a variable no node consumes, often a typo or a leftover.

## Reading a contract failure

When the contract check rejects an edge, the message names the two nodes, the facet, and the conflicting declarations.

The [flux recipe](../../notebooks/recipes/flux_pipeline/demo.md) keeps a `broken.toml` beside its working config: the same pipeline with one mistake in it.

```toml
--8<-- "recipes/flux_pipeline/broken.toml"
```

A stand-in for the satellite retrieval is built from the modelled weekly GPP, but declared in `umol m-2 s-1`, the units of the molar flux several nodes upstream, rather than the `g m-2 d-1` that `compare_with_satellite` consumes.
Each declaration looks fine on its own; they are only inconsistent with each other.

```python exec="true" session="validate"
import sys

sys.path.insert(0, "docs/_scripts")
from catena_blocks import cli, make_data

make_data("flux_pipeline")
print(cli("run --dry-run recipes/flux_pipeline/broken.toml", returncode=1))
```

The failure names both ends of the edge, and comes from the DAG alone, before any node runs.

To fix it, correct whichever annotation is wrong.
Units that merely differ in scale, `umol m-2 s-1` against `nmol m-2 s-1` say, fail the same way, since nothing [converts](../nodes/contracts.md#converting-units) them between nodes.
The check flags an edge only when both ends declare a contract, so a partly annotated pipeline can adopt it without a wave of false positives.

To run this from a test or CI, see [Test your pipeline](test-your-pipeline.md); for specific error messages, see [Troubleshooting](../troubleshooting.md).
