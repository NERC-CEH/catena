"""Run catena in-process for the documentation's executed code blocks.

markdown-exec runs a `python exec="true"` block inside the documentation
build, so catena is imported once per build rather than once per block. Each
helper returns Markdown for the block to `print`: markdown-exec captures only
the block's own `print`, not output written by imported code.

A page's first block puts this directory on `sys.path`:

```python exec="true" session="page"
import sys

sys.path.insert(0, "docs/_scripts")
from catena_blocks import cli
```

Paths are relative to the repository root, where the build runs.
"""

import difflib
import runpy
import shlex
import shutil
import sys
import tempfile
from base64 import b64encode
from pathlib import Path

import graphviz
import numpy as np
import pandas as pd
import xarray as xr
from dotdoc import graph_html
from typer.testing import CliRunner

from catena import run
from catena.cli.app import app

GRAPH_EXAMPLE = Path("docs/guides/validate/graph_example").resolve()
SNOW = Path("docs/examples/snow")
CHOICE = SNOW / "choice"


def _invoke(args: list[str], returncode: int) -> str:
    """Run `catena ARGS`, returning its output; raise on an unexpected exit."""
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    if result.exit_code != returncode:
        raise RuntimeError(
            f"`catena {shlex.join(args)}` exited with {result.exit_code}, "
            f"expected {returncode}:\n{result.output}"
        )
    return result.output


def cli(command: str, *, returncode: int = 0) -> str:
    """Show `catena COMMAND` and its output, as two code blocks.

    A backslash-newline in `command` continues the line, as in a shell, and is
    shown as written.
    """
    output = _invoke(shlex.split(command.replace("\\\n", " ")), returncode)
    return f"```bash\ncatena {command}\n```\n\n```text\n{output.rstrip()}\n```\n"


def png(path: str, alt: str) -> str:
    """Return an `<img>` with the PNG at `path` inlined."""
    data = b64encode(Path(path).read_bytes()).decode()
    return (
        f'<img src="data:image/png;base64,{data}" alt="{alt}" style="max-width:100%">'
    )


def make_data(recipe: str) -> None:
    """Write a recipe's synthetic input with its `make_data.write_inputs`."""
    runpy.run_path(f"recipes/{recipe}/make_data.py")["write_inputs"]()


def snow_data() -> None:
    """Write the snow example's synthetic input with its `make_data.write_inputs`."""
    runpy.run_path(str(SNOW / "make_data.py"))["write_inputs"]()


def _diff(before: Path, after: Path) -> str:
    """Return a diff block from `before` to `after`, leaving out leading comments."""

    def lines(path: Path) -> list[str]:
        text = path.read_text().splitlines()
        while text and text[0].startswith("#"):
            text.pop(0)
        return text

    diff = [
        line
        for line in difflib.unified_diff(lines(before), lines(after), n=1, lineterm="")
        if not line.startswith(("---", "+++", "@@"))
    ]
    return "```diff\n" + "\n".join(diff) + "\n```\n"


def fault(kind: str, *, returncode: int = 1) -> str:
    """Show a fault gallery entry: its change to the reference config, as a diff,
    then `catena run --dry-run` on it.
    """
    configs = SNOW / "configs"
    command = f"run --dry-run {configs / kind}.toml"
    return (
        _diff(configs / "reference.toml", configs / f"{kind}.toml")
        + "\n"
        + cli(command, returncode=returncode)
    )


def snow_files(*names: str) -> str:
    """Tabulate the variables in the snow example's data files `names`."""
    rows = [
        "| File | Variable | Units | Step | Long name |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in names:
        with xr.open_dataset(SNOW / "data" / f"{name}.nc") as ds:
            step = pd.infer_freq(ds.indexes["time"])
            for var, da in ds.data_vars.items():
                rows.append(
                    f"| `{name}.nc` | `{var}` | `{da.attrs.get('units', '')}` "
                    f"| `{step}` | {da.attrs.get('long_name', '')} |"
                )
    return "\n".join(rows) + "\n"


def choice(name: str, *, against: str | None = None, returncode: int = 0) -> str:
    """Show a choice scenario config, as a whole or as a diff `against` another,
    then `catena run --dry-run` on it.
    """
    path = CHOICE / f"{name}.toml"
    shown = (
        _diff(CHOICE / f"{against}.toml", path)
        if against
        else f"```toml\n{path.read_text().rstrip()}\n```\n"
    )
    return shown + "\n" + cli(f"run --dry-run {path}", returncode=returncode)


def choice_outputs(*names: str) -> str:
    """Run choice scenario configs and tabulate their outputs against the
    station's, to within rounding: the largest peak snowpack and the total melt,
    at each site.
    """
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "snow"
        shutil.copytree(SNOW, work, ignore=shutil.ignore_patterns("results"))
        outputs = {}
        for name in ("station", *names):
            report = run(work / "choice" / f"{name}.toml")
            outputs[name] = (
                report.outputs["annual"]["peak_snow_water_equivalent"].max("time"),
                report.outputs["daily"]["melt"].sum("time"),
            )
    station = outputs["station"]
    rows = [
        "| Config | Peak snowpack (mm) | Total melt (mm) | Same as the station's |",
        "| --- | --- | --- | --- |",
    ]
    for name, (peak, melt) in outputs.items():
        same = bool(np.allclose(peak, station[0]) and np.allclose(melt, station[1]))
        rows.append(
            f"| `{name}.toml` | {' / '.join(f'{v:.0f}' for v in peak.values)} "
            f"| {' / '.join(f'{v:.0f}' for v in melt.values)} "
            f"| {'yes' if same else '**no**'} |"
        )
    return "\n".join(rows) + "\n"


def graph_example(*options: str) -> str:
    """Show `catena graph config.toml OPTIONS` for the graph example, and its graph.

    The command is shown as run from the example's directory, and the graph
    is drawn with `dotdoc.graph_html`. A `--style` file is taken from the
    example's directory, which is put on `sys.path` so the style function it
    names can be imported.
    """
    if str(GRAPH_EXAMPLE) not in sys.path:
        sys.path.insert(0, str(GRAPH_EXAMPLE))
    args = list(options)
    if "--style" in args:
        i = args.index("--style") + 1
        args[i] = str(GRAPH_EXAMPLE / args[i])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "pipeline"
        config = str(GRAPH_EXAMPLE / "config.toml")
        _invoke(["graph", config, *args, "--output", str(out)], returncode=0)
        dot = out.with_suffix(".dot").read_text()
    prefix = "PYTHONPATH=. " if "--style" in options else ""
    command = shlex.join(["catena", "graph", "config.toml", *options])
    return f"```sh\n{prefix}{command}\n```\n\n" + graph_html(
        graphviz.Source(dot), overlay=None
    )
