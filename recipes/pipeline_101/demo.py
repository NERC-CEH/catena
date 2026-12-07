# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "ukceh-catena[all] @ git+https://github.com/NERC-CEH/catena@v0.5.0rc1",
#     "marimo",
# ]
#
# [tool.marimo-md-export]
# output = "docs/recipes/pipeline-101.md"
# ///
# ruff: noqa: B018, E501, F841, RUF001, RUF003, RUF100

"""Executable walkthrough of the smallest complete catena pipeline."""

import marimo

__generated_with = "0.23.14"
app = marimo.App(app_title="Pipeline 101")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo

    recipe_dir = Path(__file__).parent
    project_dir = recipe_dir.parents[1]
    config_path = recipe_dir / "config.toml"
    nodes_path = recipe_dir / "nodes.py"
    data_dir = recipe_dir / "data"
    results_dir = recipe_dir / "results"
    data_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    def rel(path):
        """Path relative to the repository root, so output is machine-independent."""
        return Path(path).relative_to(project_dir)

    return config_path, data_dir, mo, nodes_path, recipe_dir, rel


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Pipeline 101

    The smallest pipeline that still has every moving part: an input file, a node function imported from a Python module and configured from the config file, a node defined inline in the config, and an output file.

    It derives a temperature anomaly against a 30-day baseline from 90 days of daily temperature at three sites, then reduces the anomaly to a per-site range.

    Everything below drives the library directly, so nothing here needs the `catena` command installed.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## The input

    `make_data.py` writes a deterministic NetCDF file next to this notebook.
    The `units` attribute on the variable is what lets catena check the pipeline's unit contracts against the file before running anything.
    """)
    return


@app.cell
def _(data_dir, recipe_dir, rel):
    from catena.importing import import_user_module

    # make_data.py sits next to this notebook. This is the same loader catena uses
    # for an `_import_path` naming a .py file, so nothing goes on sys.path.
    make_data = import_user_module(str(recipe_dir / "make_data.py"))

    rel(make_data.write_inputs(data_dir))
    return


@app.cell(hide_code=True)
def _(mo, nodes_path):
    mo.md(f"""
    ## The node module

    An ordinary xarray function is an ordinary DAG node.
    The function name is the node name, each positional parameter name is the node it consumes, a keyword-only parameter is config, and the annotations declare the units.

    ```python
    {nodes_path.read_text()}
    ```
    """)
    return


@app.cell(hide_code=True)
def _(config_path, mo):
    mo.md(f"""
    ## The config

    Three kinds of section, and between them they describe the whole graph.

    ```toml
    {config_path.read_text()}
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## The graph catena builds

    `catena.build_graph` returns a `graphviz.Digraph` without running anything, so it renders inline.
    Node labels carry the declared units, so a wiring mistake is often visible before a dry run reports it.
    Each node's data inputs and config are drawn as separate tables, and the config table shows the value in use: `baseline_days` from the config file.
    Hover over a node for the first line of its docstring and its declared contract; a node defined in `nodes.py` links to its entry under [The node functions](#the-node-functions), and previews it on hover.
    """)
    return


@app.cell
def _():
    import catena

    return (catena,)


@app.cell
def _(catena, config_path, mo, nodes_path):
    import inspect

    from dotdoc import autoref, graph_html

    def api_url(node, fn):
        """Link a function from nodes.py to its entry under its documented path."""
        if fn is None or inspect.getsourcefile(inspect.unwrap(fn)) != str(
            nodes_path.resolve()
        ):
            return None
        return autoref(f"pipeline_101.nodes.{fn.__qualname__}")

    graph = catena.build_graph(config_path, link=api_url)
    mo.Html(graph_html(graph, controls=True))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Validate, then run

    `catena.dry_run` parses the config, opens the input headers, builds the DAG and checks every contract, without executing a node.
    Only then is it worth spending compute.
    It returns a `DryRunReport`, one `Stage` per thing it checked.
    """)
    return


@app.cell
def _(catena, config_path, mo):
    dry = catena.dry_run(config_path)

    mo.md(
        "| Stage | Status | Detail |\n|---|---|---|\n"
        + "\n".join(
            f"| `{stage.name}` | {stage.status} | {stage.detail} |"
            for stage in dry.stages
        )
    )
    return


@app.cell
def _(catena, config_path, mo, rel):
    run = catena.run(config_path)

    mo.md(
        f"Completed in {run.elapsed:.2f}s.\n\n"
        "| Written | Variables | Size |\n|---|---|---:|\n"
        + "\n".join(
            f"| `{rel(out.path)}` | {len(out.variables)} | {out.size_bytes / 1000:.1f} kB |"
            for out in run.written
        )
    )
    return (run,)


@app.cell
def _(run):
    result = run.outputs["climate"]
    return (result,)


@app.cell(hide_code=True)
def _(mo, rel, result, run):
    import xarray as xr

    written = run.written[0].path
    with xr.open_dataset(written) as saved:
        sha256 = saved.attrs["catena_config_sha256"]

    mo.md(f"""
    ## The output

    `run.outputs` holds the datasets in memory, carrying the units declared on the nodes:

    - `temperature_anomaly` — {result["temperature_anomaly"].attrs.get("units")}
    - `anomaly_range` — {result["anomaly_range"].attrs.get("units")}

    Provenance is stamped as the file is written rather than onto the returned dataset, so it is read back from `{rel(written)}`: the config text, and `catena_config_sha256 = {sha256[:16]}…`
    """)
    return


@app.cell
def _(result):
    result
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## The node functions

    The documentation of `nodes.py`, which the graph links to.

    ::: pipeline_101.nodes
        options:
          show_root_heading: false
    """)
    return


if __name__ == "__main__":
    app.run()
