"""Experimental: an MCP server that lets an agent compose, check and run pipelines.

`catena-mcp` serves catena's tools over stdio to an MCP client such as Claude
Desktop or Claude Code. Every path a tool takes is resolved against one
workspace directory, and a path outside it is refused:

```bash
catena-mcp --root path/to/workspace
```

The tools wrap library functions: `catena.introspect.describe_modules` and
`describe_dataset`, `catena.scaffold.generate_config`, and
`catena.pipeline.dry_run` and `run`. A run happens in a subprocess, tracked by
`catena.mcp.jobs`, so it can take longer than a tool call.

`build_server` returns the server for a workspace, for use from Python or a
test.

The paths a config names, such as its inputs, outputs and `_import_path`s, are
not confined to the workspace.

Requires the `mcp` extra.
"""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

__all__ = ["build_server", "main"]

_INSTALL_HINT = (
    "The 'catena-mcp' command requires the optional 'mcp' extra. "
    "Install it with "
    '`pip install "ukceh-catena[mcp] @ git+https://github.com/NERC-CEH/catena"`.'
)


def build_server(root: str | Path) -> "MCPServer":
    """Return the MCP server for the workspace at `root`.

    Raises
    ------
    CatenaFileNotFoundError
        If `root` is not a directory.
    """
    from .server import build_server as build

    return build(root)


def main(argv: list[str] | None = None) -> None:
    """Entry point for `catena-mcp`: serve the tools over stdio."""
    parser = argparse.ArgumentParser(
        prog="catena-mcp", description="Serve catena's MCP tools over stdio."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="The workspace directory every tool path is resolved against "
        "(default: the current directory).",
    )
    args = parser.parse_args(argv)
    try:
        server = build_server(args.root)
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".")[0] != "mcp":
            raise
        print(_INSTALL_HINT, file=sys.stderr)
        raise SystemExit(1) from exc
    server.run("stdio")
