"""The MCP server and its tools, for one workspace directory."""

import functools
import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .. import introspect
from .._version import __version__
from ..errors import (
    CatenaError,
    CatenaFileNotFoundError,
    CatenaPermissionError,
    CatenaValueError,
)
from ..importing import discover_registered_modules, is_file_form
from ..pipeline import DryRunError, dry_run
from ..scaffold import generate_config
from .jobs import Jobs

GUIDE = files(__package__).joinpath("guide.md").read_text(encoding="utf-8")
"""The agent guide, sent to the client as the server's instructions."""

# Caps a listing so that a large workspace cannot flood the client.
MAX_FILES = 500


def _reported[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Pass a `CatenaError`'s message to the agent, which the SDK otherwise hides.

    The SDK shows the model the message of a `ToolError` only; any other exception
    reads as "Error executing tool". A `CatenaError` is a condition the user can
    fix, so its message is what the agent needs.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except CatenaError as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


@dataclass(frozen=True)
class Workspace:
    """The directory every tool path is resolved against."""

    root: Path

    def resolve(self, path: str) -> Path:
        """Resolve `path` against the root, refusing anything outside it."""
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise CatenaPermissionError(
                f"{path!r} is outside the workspace {self.root}. Give a path "
                f"relative to the workspace."
            )
        return resolved

    def relative(self, path: Path) -> str:
        """Return `path` relative to the root, as tools report it."""
        return path.relative_to(self.root).as_posix()

    def config(self, path: str) -> Path:
        """Resolve a config path, which must name a `.toml` file."""
        resolved = self.resolve(path)
        if resolved.suffix != ".toml":
            raise CatenaValueError(f"{path!r} is not a .toml file.")
        return resolved


def build_server(root: str | Path) -> MCPServer:
    """Return the MCP server for the workspace at `root`."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise CatenaFileNotFoundError(f"The workspace {root} is not a directory.")
    ws = Workspace(root)
    server = MCPServer(
        name="catena",
        version=__version__,
        instructions=GUIDE,
    )

    @server.tool()
    @_reported
    def list_files(pattern: str = "**/*") -> dict[str, Any]:
        """List the files in the workspace that match a glob pattern.

        Hidden files and directories, and `__pycache__`, are left out. Use it to
        find data files (`**/*.nc`), node modules (`**/*.py`) and configs
        (`**/*.toml`).
        """
        found = sorted(
            ws.relative(p)
            for p in ws.root.glob(pattern)
            if p.is_file()
            and not any(
                part.startswith(".") or part == "__pycache__"
                for part in p.relative_to(ws.root).parts
            )
        )
        return {"files": found[:MAX_FILES], "truncated": len(found) > MAX_FILES}

    @server.tool()
    @_reported
    def list_modules() -> dict[str, Any]:
        """List the node modules installed packages register.

        A registered module is named in a config by its section name alone, with
        no `_import_path`. A node module in the workspace is named by its `.py`
        path instead.
        """
        return {
            "modules": [
                {
                    "section": m.section,
                    "import_path": m.import_path,
                    "distribution": m.distribution,
                }
                for m in sorted(
                    discover_registered_modules().values(), key=lambda m: m.section
                )
            ]
        }

    @server.tool()
    @_reported
    def describe_modules(modules: list[str]) -> dict[str, Any]:
        """Describe node modules built into one DAG at their default settings.

        Give each module as a registered section name, a dotted module path, or
        a `.py` path in the workspace. Returns each module's settings and the
        `@config.when` variants they select, and each node's inputs and output
        with their declared contracts (unit, dims, coords, dtype, freq). An input
        of kind `data` is loaded from a file by an `[inputs.*]` section, and one
        of kind `setting` is set in the module's section. `data_inputs` lists
        what a config must load.
        """
        return introspect.describe_modules(modules, base=ws.root).to_dict()

    @server.tool()
    @_reported
    def describe_dataset(path: str, vars: list[str] | None = None) -> dict[str, Any]:
        """Summarise a data file in the workspace from its metadata alone.

        Returns each variable's dims, shape, dtype and `units` attribute, and the
        span and inferred frequency of each time axis: the facts the contract
        check compares against the nodes' declarations. `vars` limits it to
        those data variables.
        """
        data = introspect.describe_dataset(ws.resolve(path), vars=vars).to_dict()
        data["path"] = path
        return data

    @server.tool()
    @_reported
    def scaffold_config(
        modules: list[str], path: str, overwrite: bool = False
    ) -> dict[str, Any]:
        """Write a starting config for node modules, and return it.

        Name modules as for `describe_modules`. The config gets one section per
        module with its settings at their defaults, one `[inputs]` section
        listing every data input at the placeholder path `inputs.nc`, and one
        `[outputs]` section listing the terminal nodes. `notes` lists what is
        left to fill in by hand. Edit it with `write_config`.
        """
        target = ws.config(path)
        generated = generate_config(
            [_relative_module(m, ws.root, target.parent) for m in modules],
            base=target.parent,
        )
        generated.dump(target, overwrite_ok=overwrite)
        return {"path": path, "notes": generated.notes, "toml": generated.dumps()}

    @server.tool()
    @_reported
    def read_config(path: str) -> str:
        """Return the text of a `.toml` config in the workspace."""
        target = ws.config(path)
        if not target.is_file():
            raise CatenaFileNotFoundError(f"There is no config at {path!r}.")
        return target.read_text(encoding="utf-8")

    @server.tool()
    @_reported
    def write_config(path: str, toml: str) -> dict[str, Any]:
        """Write a `.toml` config to the workspace, then dry-run it.

        Replaces any config already at `path`. Paths inside the config resolve
        against the config's own directory. Returns the dry-run report, as
        `validate_config` does.
        """
        target = ws.config(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(toml, encoding="utf-8")
        return _report(target, path)

    @server.tool()
    @_reported
    def validate_config(path: str) -> dict[str, Any]:
        """Dry-run a config: check everything a run depends on, computing nothing.

        Parses the config, opens the inputs (metadata only), builds the DAG,
        checks the contracts across it and against the inputs, the wiring, and
        that the outputs can be written. `ok` is true when no stage failed; each
        failed stage lists its faults in `errors`, each with a `kind`, a
        `message` and, where it applies, a `hint` saying how to fix it.
        """
        return _report(ws.config(path), path)

    jobs = Jobs(ws.root)

    @server.tool()
    @_reported
    def run_pipeline(path: str, wait: float = 20) -> dict[str, Any]:
        """Run a config: compute its outputs and write them, as a background job.

        Dry-runs the config first; if that finds a fault, no job starts and
        `state` is `rejected`, with the dry-run report under `dry_run`. Otherwise
        the run starts and this waits up to `wait` seconds (at most 50) for it to
        finish. Returns the job's status, as `job_status` does: if `state` is
        still `running`, call `job_status` with its `job_id` until it is not.
        """
        target = ws.config(path)
        report = _report(target, path)
        if not report["ok"]:
            return {"job_id": None, "state": "rejected", "dry_run": report}
        return jobs.status(jobs.start(target), wait=wait)

    @server.tool()
    @_reported
    def job_status(job_id: str, wait: float = 0) -> dict[str, Any]:
        """Return a run's state and latest progress, and its result once finished.

        Waits up to `wait` seconds (at most 50) for a running job to finish
        first. `state` is `running`, `succeeded`, `failed`, `cancelled`, or `lost`
        for a job whose server exited before it finished. On success, `report`
        lists each file written and summarises it from its metadata, as
        `describe_dataset` does; on failure, `error` says why.
        """
        return jobs.status(job_id, wait=wait)

    @server.tool()
    @_reported
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Stop a running job, and return its status."""
        return jobs.cancel(job_id)

    return server


def _report(target: Path, path: str) -> dict[str, Any]:
    """Dry-run the config at `target`, reporting it under the path it was given."""
    try:
        report = dry_run(target)
    except DryRunError as exc:
        report = exc.report
    data = report.to_dict()
    data["config_file"] = path
    return data


def _relative_module(module: str, root: Path, config_dir: Path) -> str:
    """Re-express a workspace-relative `.py` module relative to the config."""
    if not is_file_form(module):
        return module
    return Path(os.path.relpath(Workspace(root).resolve(module), config_dir)).as_posix()
