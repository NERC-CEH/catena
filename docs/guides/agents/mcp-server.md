---
title: Use catena from an agent
icon: lucide/bot
---

# Use catena from an agent

!!! warning "Experimental"
    The MCP server and its tools may change in any release.

`catena-mcp` is an [MCP](https://modelcontextprotocol.io) server.
It lets an agent in an MCP client, such as Claude Desktop or Claude Code, find node modules and data, write a config and dry-run it, without a shell.
It runs on your machine, as a subprocess of the client, and every path a tool takes is resolved against one workspace directory.

## Set up

The server needs the `mcp` extra, and any package that registers node modules the agent should see.
[uv](https://docs.astral.sh/uv/)'s `uvx` runs it in an environment of its own; add each such package with `--with`.

=== "Claude Code"

    ```sh
    claude mcp add catena -- \
      uvx --from "ukceh-catena[mcp] @ git+https://github.com/NERC-CEH/catena" \
      catena-mcp --root /path/to/workspace
    ```

=== "Claude Desktop"

    Add the server to `claude_desktop_config.json`:

    ```json
    {
      "mcpServers": {
        "catena": {
          "command": "uvx",
          "args": [
            "--from", "ukceh-catena[mcp] @ git+https://github.com/NERC-CEH/catena",
            "catena-mcp", "--root", "/path/to/workspace"
          ]
        }
      }
    }
    ```

To work on catena itself, run the server from a checkout instead: `uv run --directory /path/to/catena catena-mcp --root /path/to/workspace`.

## Tools

| Tool | Does |
| --- | --- |
| `list_files` | List the workspace's files matching a glob, leaving out hidden ones. |
| `list_modules` | List the node modules installed packages register. |
| `describe_modules` | Describe modules built into one DAG: settings, variants, and each node's inputs and output with their contracts. |
| `describe_dataset` | Summarise a data file from its metadata: variables, dims, dtype, units and time axes. |
| `scaffold_config` | Write a starting config for a set of modules, as `catena init` does. |
| `read_config` | Return the text of a config. |
| `write_config` | Write a config, then dry-run it. |
| `validate_config` | Dry-run a config, as `catena run --dry-run --json` does. |
| `run_pipeline` | Dry-run a config and, if it passes, run it as a background job, waiting a few seconds for a quick run to finish. |
| `job_status` | Report a job's progress, and its outputs once it finishes, each summarised from its metadata. |
| `cancel_job` | Stop a running job. |

Each tool wraps a library function: `catena.introspect.describe_modules` and `describe_dataset`, `catena.scaffold.generate_config`, and `catena.pipeline.dry_run` and `run`.
A run happens in a separate process, which keeps its progress log and result in `.catena-mcp/jobs/` in the workspace.

## Limits

- Only the paths tools take are confined to the workspace.
  The paths a config names, such as its inputs, outputs and `_import_path`s, are not, and a `[[node]]` expression runs arbitrary Python, as it does from the command line.
  Point the server at a workspace you would run catena in yourself.
- A job runs in a process the server starts, and the server only keeps track of the jobs it started.
  If the server exits while a job is running, the job carries on, but `job_status` from a new server reports it as `lost` unless it has already written its result.

## What the agent is told

The server sends its client this guide, which the agent reads before calling any tool:

--8<-- "src/catena/mcp/guide.md"
