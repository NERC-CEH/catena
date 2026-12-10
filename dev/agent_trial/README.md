# Agent trial

Runs an agent on a catena task with only `catena-mcp`'s tools, and grades the config it writes.
It is how a change to a tool description or the agent guide (`src/catena/mcp/guide.md`) is judged: run the tasks before and after, and compare.

```sh
uv run python dev/agent_trial/trial.py run rebuild --model sonnet --repeat 3
uv run python dev/agent_trial/trial.py summary
```

## Tasks

Each `tasks/<name>.toml` names a recipe, the files the workspace starts with, the prompt, the outputs the config must write, and a reference config.

| Task | The agent must |
| --- | --- |
| `rebuild` | write the flux recipe's pipeline from its node module and data alone |
| `fix` | diagnose and fix `broken.toml`, shipped without the comments that explain it |

## Runs

Each run builds a workspace in a temporary directory outside any repository, so the agent finds no `CLAUDE.md` or `AGENTS.md`.
`claude` runs with `--tools ""`, so the MCP tools are the only tools it has, and `--setting-sources project`, so your own instructions stay out.
The workspace, transcript and grade are then copied to `runs/<run>/`, which git ignores.

A run is graded on two counts:

- **valid**: `agent.toml` passes a dry run and writes every output the task asks for.
- **matches reference**: it also loads every input the reference config loads, from the same file variable.

A config can be valid and still not match: in `fix`, declaring the faked satellite series in the right units passes the dry run, but the real fix reads `sat_gpp` from `satellite.nc`.
Contracts catch inconsistent declarations, not a wrong choice that happens to be consistent.

## Recording a demo

`setup` builds a workspace and prints the command that starts an interactive session with the same restrictions:

```sh
uv run python dev/agent_trial/trial.py setup fix /tmp/demo
asciinema rec --idle-time-limit 2 demo.cast   # then run the printed command, and paste the prompt
```
