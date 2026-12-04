"""`catena graph`: write the pipeline visualisation to a file.

Options in, `catena.graph.build_graph` out, rendered to disk. The graph itself
is built and styled in `catena.graph`; picking formats and destinations is what
belongs to the command.
"""

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from ..graph import ContractFaultWarning, build_graph

if TYPE_CHECKING:
    # graphviz ships in the optional `viz` extra, and this module is imported to
    # register the `catena graph` command whether or not that extra is installed.
    import graphviz

app = typer.Typer(help="Visualise a pipeline defined in a configuration file.")


@app.command()
def graph(
    config_file: Annotated[
        Path, typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True)
    ],
    output: Annotated[
        str, typer.Option("-o", "--output", help="Name of output file")
    ] = "pipeline",
    style: Annotated[
        Path | None,
        typer.Option(
            "-s",
            "--style",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Optional TOML file customising the DAG styling.",
        ),
    ] = None,
    allow_overrides: Annotated[
        bool,
        typer.Option(
            "--allow-overrides",
            help="Allow later modules to override earlier ones.",
        ),
    ] = False,
    all_nodes: Annotated[
        bool,
        typer.Option(
            "--all-nodes",
            help="Draw every node the modules define, not only what the outputs need.",
        ),
    ] = False,
    upstream_of: Annotated[
        list[str] | None,
        typer.Option(
            "--upstream-of",
            metavar="NODE",
            help="Draw only NODE and what it depends on. Repeat for more nodes.",
        ),
    ] = None,
    downstream_of: Annotated[
        list[str] | None,
        typer.Option(
            "--downstream-of",
            metavar="NODE",
            help="Draw only NODE and what depends on it. Repeat for more nodes.",
        ),
    ] = None,
    between: Annotated[
        tuple[str, str] | None,
        typer.Option(
            "--between",
            metavar="START END",
            help="Draw only the paths from START to END.",
        ),
    ] = None,
    hide_inputs: Annotated[
        bool,
        typer.Option(
            "--hide-inputs", help="Leave out the tables of data inputs and config."
        ),
    ] = False,
    deduplicate_inputs: Annotated[
        bool,
        typer.Option(
            "--deduplicate-inputs",
            help="Draw each data input once, shared by the nodes that use it.",
        ),
    ] = False,
    svg: Annotated[
        bool, typer.Option(help="Convert to SVG format, with clickable links")
    ] = False,
    png: Annotated[bool, typer.Option(help="Convert to PNG format")] = False,
    pdf: Annotated[bool, typer.Option(help="Convert to PDF format")] = False,
) -> None:
    """Visualise a pipeline defined in a configuration file.

    Draws what the `[outputs.*]` sections need, or the whole DAG with
    `--all-nodes` or when the config has no outputs. `--upstream-of`,
    `--downstream-of` and `--between` draw part of the DAG instead. Each node shows its
    declared unit; requested outputs are highlighted and edges are coloured by
    temporal frequency.  Pass `--style` to override the default styling (see
    `catena.graph_style`). A DAG with contract faults is still drawn, with
    each fault outlined, and the faults are printed as a warning.

    Attention
    ---------
    This requires graphviz to be installed.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ContractFaultWarning)
        digraph = build_graph(
            config_file,
            style=style,
            allow_overrides=allow_overrides,
            outputs_only=not all_nodes,
            upstream_of=upstream_of or (),
            downstream_of=downstream_of or (),
            between=between,
            hide_inputs=hide_inputs,
            deduplicate_inputs=deduplicate_inputs,
        )
    for warning in caught:
        if issubclass(warning.category, ContractFaultWarning):
            typer.secho(f"Warning: {warning.message}", fg=typer.colors.YELLOW, err=True)
        else:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )

    output_path = Path(output).with_suffix(".dot")
    output_path.write_text(digraph.source)
    typer.echo(f"Wrote {output_path}")

    for enabled, fmt in ((svg, "svg"), (png, "png"), (pdf, "pdf")):
        if enabled:
            _render(digraph, output_path.with_suffix(f".{fmt}"), fmt)


def _render(digraph: "graphviz.Digraph", dest: Path, fmt: str) -> None:
    """Render `digraph` to `dest` via the graphviz API.

    A missing `dot` binary or a graph `dot` rejects is reported as a usage
    error naming `dest`.
    """
    import graphviz

    try:
        dest.write_bytes(digraph.pipe(format=fmt))
    except graphviz.ExecutableNotFound as exc:
        raise typer.BadParameter(
            f"Cannot write {dest.name}: the graphviz 'dot' executable was not "
            f"found. Install graphviz (e.g. `apt install graphviz` / "
            f"`brew install graphviz`), or drop --{fmt} to emit only the .dot source."
        ) from exc
    except graphviz.CalledProcessError as exc:  # graphviz ran, but failed
        raise typer.BadParameter(
            f"graphviz failed to render {dest.name}: {exc.stderr or exc}"
        ) from exc
    typer.echo(f"Wrote {dest}")
