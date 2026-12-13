# Agent trial

Runs an agent on a catena task with only `catena-mcp`'s tools, and grades the config it writes.
It is how a change to a tool description or the agent guide (`src/catena/mcp/guide.md`) is judged: run the tasks before and after, and compare.

The `justfile` here runs the experiments: `just` in this directory lists its recipes, and `just -f dev/agent_trial/justfile <recipe>` runs one from the repository root.

| Recipe | Runs |
| --- | --- |
| `run <task> <model> [args]` | one task, passing any other `trial.py run` options |
| `catena-claude [tasks] [models] [repeat]` | each task with catena, through `claude` |
| `catena-opencode [tasks] [models] [repeat]` | each task with catena, through OpenCode, one at a time |
| `baseline [tasks] [models] [repeat] [variants]` | each task without catena, in both variants |
| `all [tasks] [repeat]` | all three, on the same tasks |
| `summary`, `grade <run>` | `trial.py summary` and `grade` |

The task and model lists are space-separated, and default to every snow task, Haiku and Sonnet, and the three flash models: `just all "snow-accumulation snow-labels" 2`.
Or call `trial.py` directly:

```sh
uv run python dev/agent_trial/trial.py run rebuild --model sonnet --repeat 3
uv run python dev/agent_trial/trial.py run snow-station --client opencode --model opencode-go/claude-haiku-5-5
uv run python dev/agent_trial/trial.py summary
```

## Tasks

Each `tasks/<name>.toml` names a source directory, the files the workspace starts with, which of the data files its `make_data.py` writes to keep, the prompt, the outputs the config must write, and a reference config.

| Task | The agent must |
| --- | --- |
| `rebuild` | write the flux recipe's pipeline from its node module and data alone |
| `fix` | diagnose and fix `broken.toml`, shipped without the comments that explain it |
| `snow-station` | run the snow model on station data that fits its contracts as it is |
| `snow-reanalysis` | the same, on reanalysis data in kelvin and kg m-2 s-1 |
| `snow-hourly` | the same, on hourly data, with precipitation as a rate |
| `snow-distractor` | the same, where `temperature` is soil temperature and the air temperature is `tas` |
| `snow-accumulation` | the same, on hourly data with precipitation as the amount fallen in each hour, so a day's is the sum, not the mean |
| `snow-labels` | the same, where air and soil temperature are told apart only by the long names "temperature (screen)" and "temperature (10 cm)" |

The `snow-*` tasks share one prompt, which does not describe the data, and differ only in the files the workspace holds.
Their references in `docs/examples/snow/choice/` all compute the same outputs, since every file holds the station's weather in another form.

## Runs

Each run builds a workspace in a temporary directory outside any repository, so the agent finds no `CLAUDE.md` or `AGENTS.md`.
`--client` picks the agent, `claude` (the default) or `opencode`, and either way catena's MCP tools are the only tools it has:

| Client | `--model` | Restriction | Your instructions kept out by |
| --- | --- | --- | --- |
| `claude` | `sonnet`, `haiku`, ...; default `sonnet` | `--tools ""` | `--setting-sources project` |
| `opencode` | `provider/model`, as `opencode models` lists them; required | permissions denying every action but `catena_*`, in `<workspace>/.opencode/opencode.json`, which `list_files` does not show | `OPENCODE_DISABLE_CLAUDE_CODE=1` |

Both clients pass the server's `instructions` (the agent guide) to the model.
`opencode` runs with `--standalone`, so each run has a private server that reads the workspace's config.
OpenCode 2.5.1 sends the prompt without waiting for MCP servers to connect, and catena-mcp takes longer to start than it waits, so an `opencode` agent is sometimes offered no catena tools.
An attempt that calls no catena tool is therefore retried in a fresh workspace, up to three attempts; `run.json` records `attempts`, and the discarded transcripts are kept as `transcript-<n>.jsonl`.
Run `opencode` trials one at a time: run alongside each other, catena-mcp starts too slowly for the fast models to get tools at all, even in three attempts.
Models on a subscription report a cost of 0.

Each run's `run.json` records five token counts under `transcript.tokens`, for either client, and `summary` tabulates them.
They are disjoint, so no count includes another:

| Count | Tokens |
| --- | --- |
| `input` | prompt tokens neither read from nor written to the cache |
| `output` | generated tokens, less reasoning |
| `reasoning` | thinking or reasoning tokens, where the provider reports them apart |
| `cache_read` | prompt tokens read from the cache |
| `cache_write` | prompt tokens written to the cache |

They cost and take energy at very different rates per token, and differently from model to model, so compare them count by count and model by model rather than summing them.

`transcript.process` records how the agent got to its answer, from what its tool calls returned:

| Measure | Counts |
| --- | --- |
| `dry_runs` | dry runs: every `write_config` and `validate_config`, and the one `run_pipeline` makes first |
| `dry_runs_failed` | those that reported a fault |
| `faults` | the kind of each fault reported, in order |
| `full_runs` | `run_pipeline` calls that passed the dry run and started a run |
| `tool_errors` | calls to catena's tools that failed outright, such as `read_config` on a `.py` file |
The workspace, transcript and grade are then copied to `runs/<run>/`, which git ignores.

A run is graded on three counts:

- **valid**: `agent.toml` passes a dry run and writes every output the task asks for.
- **matches reference**: it also loads every file variable the reference config loads, under whatever node name.
- **outputs correct**: it also runs, in a copy of the workspace, and every output it writes equals the reference's.

A config can be valid and still not match: in `fix`, declaring the faked satellite series in the right units passes the dry run, but the real fix reads `sat_gpp` from `satellite.nc`.
Contracts catch inconsistent declarations, not a wrong choice that happens to be consistent.
Likewise a config can match and still be wrong: in `snow-reanalysis`, converting `tp` with `* 3600` binds the right variable, passes the dry run, and feeds the model precipitation 24 times too small.

## Baseline without catena

`--baseline contracts` or `--baseline plain` runs a snow task without catena, to compare what catena costs and saves:

```sh
uv run python dev/agent_trial/trial.py run snow-labels --baseline plain --model haiku
```

The agent is asked to write and run a script, `agent.py`, that writes the same outputs.
It gets a shell and file tools in place of catena's, and one of two copies of the model as `snow.py`, from `baseline/`:

| Variant | `snow.py` |
| --- | --- |
| `contracts` | the model with its xarray-annotated contracts, and catena's one helper inlined |
| `plain` | the model as plain functions, with each input's and output's units in its docstring |

A test (`tests/test_choice_scenario.py`) checks that both compute the station's outputs.
The run is graded on the variables the script wrote under `results/`, against the outputs of the task's catena reference config; `matches_reference` does not apply and is `null`.
`transcript.process` counts Bash calls, those that ran Python, and failed tool calls.

Bash runs in Claude Code's sandbox, and the run fails rather than run without it.
The agent cannot read your home directory, so not catena, its docs or the reference configs; it cannot reach the network; and it can write only to its workspace.
Its `python` is a virtual environment beside the workspace, from the system Python, with the harness's versions of xarray and its neighbours and without catena.

On Ubuntu, AppArmor's `bwrap-userns-restrict` profile stops the sandbox starting (`apply-seccomp: ... nested userns is capability-restricted`).
The fix in Claude Code's sandbox troubleshooting docs, a profile letting `/usr/bin/bwrap` create user namespaces, takes effect only with the packaged profile disabled.
`just apparmor-allow` does both, after asking; `just apparmor-restore` undoes them, and `just apparmor-status` shows which is in place.
The change lets any program use bubblewrap to create unprivileged user namespaces, which Ubuntu restricts by default, so restore it when you are done.

## Recording a demo

`setup` builds a workspace and prints the command that starts an interactive session with the same restrictions, for either client:

```sh
uv run python dev/agent_trial/trial.py setup fix /tmp/demo
asciinema rec --idle-time-limit 2 demo.cast   # then run the printed command, and paste the prompt
```
