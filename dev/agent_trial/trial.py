"""Run an agent on a catena task through `catena-mcp`, and grade what it wrote.

Each run builds a clean workspace in a temporary directory outside any repository,
so the agent sees no `CLAUDE.md` or `AGENTS.md`, starts the agent (`claude` or
`opencode`) with only catena's MCP tools, and copies the workspace, transcript and
grade into `dev/agent_trial/runs/<run>/`, which git ignores.

    uv run python dev/agent_trial/trial.py run rebuild --model sonnet --repeat 3
    uv run python dev/agent_trial/trial.py run snow-station --client opencode \\
        --model opencode-go/claude-haiku-5-5
    uv run python dev/agent_trial/trial.py grade dev/agent_trial/runs/<run>
    uv run python dev/agent_trial/trial.py summary
    uv run python dev/agent_trial/trial.py setup fix /tmp/demo   # for a recording
"""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import warnings
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import xarray as xr
import xarray_annotated as xra

from catena import DryRunError, dry_run, load_config, run
from catena.io import var_mapping

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
RUNS = HERE / "runs"
REPO = HERE.parents[1]
BASELINE = HERE / "baseline"
ANSWER = "agent.toml"
SCRIPT = "agent.py"
TIMEOUT = 30 * 60
BASELINE_PROMPT = """
This workspace holds a degree-day snow model, `snow.py`, and weather data for \
two sites. Write a Python script, `agent.py`, that runs the model on the data, \
writing the daily snow water equivalent and melt to `results/snow_daily.nc` and \
the annual peak snow water equivalent to `results/snow_annual.nc`, as variables \
named `snow_water_equivalent`, `melt` and `peak_snow_water_equivalent`. \
`python` on the PATH has xarray installed. Run the script, so that the files \
exist. When you are done, say which data variable you bound to each model input \
and why.
""".strip()
# The packages of the baseline's Python, at the versions this harness has.
BASELINE_PACKAGES = ("xarray", "numpy", "pandas", "netCDF4", "xarray-annotated")


@dataclass(frozen=True)
class Task:
    """A task: the files a workspace starts with, the prompt, and the answer key.

    `source` is a directory of the repository holding the task's files and a
    `make_data.py`; `data` keeps only the named files of those it writes, so one
    source can serve several tasks. `reference` is a config under `source`, run
    from the same place in a fresh workspace to give the outputs to compare.

    A task with `baseline` set is the no-catena form of a snow task: the agent
    writes and runs a script, and `snow.py` is the variant of the model in
    `baseline/snow_<baseline>.py`.
    """

    name: str
    source: str
    copy: list[str]
    prompt: str
    outputs: list[str]
    reference: str | None = None
    data: list[str] | None = None
    strip_comments: list[str] = field(default_factory=list)
    baseline: str | None = None

    def as_baseline(self, variant: str) -> "Task":
        """This task without catena: a script, on the `variant` model module."""
        if self.copy != ["snow.py"]:
            raise SystemExit(f"{self.name} is not a snow task; it has no baseline.")
        return replace(self, prompt=BASELINE_PROMPT, baseline=variant)

    @property
    def source_dir(self) -> Path:
        return REPO / self.source

    @classmethod
    def load(cls, name: str) -> "Task":
        data = tomllib.loads((TASKS / f"{name}.toml").read_text())
        data["prompt"] = data["prompt"].strip()
        return cls(name=name, **data)


def build_workspace(task: Task, workspace: Path) -> None:
    """Copy the task's files into `workspace` and generate its data."""
    source = task.source_dir
    workspace.mkdir(parents=True, exist_ok=True)
    for name in task.copy:
        origin = source / name
        if task.baseline is not None:
            origin = BASELINE / f"snow_{task.baseline}.py"
        text = origin.read_text()
        if name in task.strip_comments:
            text = _strip_comments(text)
        (workspace / name).write_text(text)
    spec = importlib.util.spec_from_file_location(
        f"{source.name}_make_data", source / "make_data.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for path in module.write_inputs(workspace / "data"):
        if task.data is not None and Path(path).name not in task.data:
            Path(path).unlink()


def _strip_comments(text: str) -> str:
    """Drop whole-line TOML comments, and the blank lines they leave leading."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return "\n".join(lines).lstrip("\n") + "\n"


def _catena_mcp(workspace: Path) -> list[str]:
    """The command serving this checkout's `catena-mcp` for `workspace`."""
    return [str(Path(sys.executable).parent / "catena-mcp"), "--root", str(workspace)]


TOKENS = ("input", "output", "reasoning", "cache_read", "cache_write")
"""The token counts a run records, disjoint, so that none includes another.

`input` excludes tokens read from or written to the prompt cache, and `output`
excludes `reasoning`; a provider that does not report reasoning apart from its
output counts it in `output`.
"""


class Claude:
    """`claude`, restricted to catena's MCP tools.

    `--tools ""` removes every built-in tool, and `--setting-sources project` keeps
    the user's own instructions out. The MCP config is written beside the
    workspace, where the agent cannot see it.
    """

    name = "claude"
    attempts = 1
    env: ClassVar[dict[str, str]] = {}

    def environment(self, workspace: Path) -> dict[str, str]:
        """Variables to set for the agent, over the harness's own."""
        return dict(self.env)

    def prepare(self, workspace: Path, model: str) -> Path:
        config = workspace.parent / f"{workspace.name}-mcp.json"
        server = _catena_mcp(workspace)
        config.write_text(
            json.dumps(
                {"mcpServers": {"catena": {"command": server[0], "args": server[1:]}}}
            )
        )
        return config

    def command(self, model: str, config: Path, prompt: str | None) -> list[str]:
        """The command line; with `prompt`, the run is headless."""
        command = [
            "claude",
            "--model",
            model,
            "--mcp-config",
            str(config),
            "--strict-mcp-config",
            "--tools",
            "",
            "--allowedTools",
            "mcp__catena__*",
            "--setting-sources",
            "project",
        ]
        if prompt is not None:
            command += [
                "-p",
                prompt,
                "--output-format",
                "stream-json",
                "--verbose",
                "--no-session-persistence",
            ]
        return command

    def summarise(self, path: Path) -> dict[str, Any]:
        """Pull the tool calls and the final result out of a stream-json transcript.

        `output_tokens` includes the thinking tokens, which are taken out of it
        to give `output` and `reasoning` as `TOKENS` defines them.
        """
        tools: list[str] = []
        names: dict[str, str] = {}
        results: list[ToolResult] = []
        final: dict[str, Any] = {}
        for event in _events(path):
            message = event.get("message")
            content = message.get("content", []) if isinstance(message, dict) else []
            if event.get("type") == "assistant":
                for block in content:
                    if block.get("type") == "tool_use":
                        name = block["name"].removeprefix("mcp__catena__")
                        tools.append(name)
                        names[block["id"]] = name
            elif event.get("type") == "user" and isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        results.append(
                            ToolResult(
                                names.get(block.get("tool_use_id", ""), ""),
                                _text(block.get("content")),
                                bool(block.get("is_error")),
                            )
                        )
            elif event.get("type") == "result":
                final = event
        return {
            "tool_calls": tools,
            "process": process_measures(results),
            "turns": final.get("num_turns"),
            "duration_s": round(final.get("duration_ms", 0) / 1000, 1),
            "cost_usd": final.get("total_cost_usd"),
            "tokens": _claude_tokens(final.get("usage", {})),
            "is_error": final.get("is_error"),
            "result": final.get("result"),
        }


def _text(content: Any) -> str:
    """The text of a tool result's content: a string, or a list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def _claude_tokens(usage: dict[str, Any]) -> dict[str, int]:
    """The `TOKENS` counts in the `usage` of a `claude` result event."""
    reasoning = usage.get("output_tokens_details", {}).get("thinking_tokens", 0)
    return {
        "input": usage.get("input_tokens", 0),
        "output": usage.get("output_tokens", 0) - reasoning,
        "reasoning": reasoning,
        "cache_read": usage.get("cache_read_input_tokens", 0),
        "cache_write": usage.get("cache_creation_input_tokens", 0),
    }


class OpenCode:
    """`opencode`, restricted to catena's MCP tools.

    The config goes in `<workspace>/.opencode/opencode.json`, which `list_files`
    does not show. Its permissions deny every action but catena's tools, and
    `codemode: false` offers those tools directly, as `catena_<tool>`.
    `OPENCODE_DISABLE_CLAUDE_CODE` stops OpenCode reading `~/.claude/CLAUDE.md`,
    and `--standalone` gives each run a private server that reads this config,
    not the background service. `--model` takes `provider/model`, as
    `opencode models` lists them.

    `opencode run` sends the prompt without waiting for MCP servers to connect,
    and catena-mcp takes longer to start than OpenCode waits, so the model is
    sometimes offered no catena tools (OpenCode 2.5.1). `run_once` retries such
    an attempt.
    """

    name = "opencode"
    attempts = 3
    env: ClassVar[dict[str, str]] = {"OPENCODE_DISABLE_CLAUDE_CODE": "1"}

    def environment(self, workspace: Path) -> dict[str, str]:
        """Variables to set for the agent, over the harness's own."""
        return dict(self.env)

    def prepare(self, workspace: Path, model: str) -> Path:
        config = workspace / ".opencode" / "opencode.json"
        config.parent.mkdir(exist_ok=True)
        config.write_text(
            json.dumps(
                {
                    "$schema": "https://opencode.ai/config.json",
                    "model": model,
                    "mcp": {
                        "servers": {
                            "catena": {
                                "type": "local",
                                "command": _catena_mcp(workspace),
                                "codemode": False,
                            }
                        }
                    },
                    "permissions": [
                        {"action": "*", "resource": "*", "effect": "deny"},
                        {"action": "catena_*", "resource": "*", "effect": "allow"},
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        return config

    def command(self, model: str, config: Path, prompt: str | None) -> list[str]:
        """The command line; with `prompt`, the run is headless."""
        if prompt is None:
            return ["opencode", "--standalone"]
        return [
            "opencode",
            "run",
            "--standalone",
            "--format",
            "json",
            "--archived",
            "--model",
            model,
            prompt,
        ]

    def summarise(self, path: Path) -> dict[str, Any]:
        """Pull the tool calls and the final result out of a `--format json` run.

        A call to a tool that is not catena's, which OpenCode refuses, is listed
        in `rejected_calls`. Each token count is summed over the run's steps;
        OpenCode reports them as `TOKENS` defines them. Subscription models
        report a cost of 0.
        """
        tools: list[str] = []
        rejected: list[str] = []
        results: list[ToolResult] = []
        steps = 0
        cost = 0.0
        tokens = dict.fromkeys(TOKENS, 0)
        texts: list[str] = []
        errors: list[str] = []
        stamps: list[int] = []
        for event in _events(path):
            stamps.append(event.get("timestamp", 0))
            part = event.get("part", {})
            match event.get("type"):
                case "tool_use":
                    name = part.get("tool", "")
                    if not name.startswith("catena_"):
                        rejected.append(name[:80])
                        continue
                    tools.append(name.removeprefix("catena_"))
                    state = part.get("state", {})
                    failed = state.get("status") == "error"
                    results.append(
                        ToolResult(
                            name.removeprefix("catena_"),
                            str(state.get("error" if failed else "output") or ""),
                            failed,
                        )
                    )
                case "text":
                    texts.append(part.get("text", ""))
                case "step_finish":
                    steps += 1
                    cost += part.get("cost") or 0
                    used = part.get("tokens", {})
                    for key in ("input", "output", "reasoning"):
                        tokens[key] += used.get(key, 0)
                    cache = used.get("cache", {})
                    tokens["cache_read"] += cache.get("read", 0)
                    tokens["cache_write"] += cache.get("write", 0)
                case "error":
                    error = event.get("error", {})
                    errors.append(f"{error.get('type')}: {error.get('message')}")
        return {
            "tool_calls": tools,
            "rejected_calls": rejected,
            "process": process_measures(results),
            "turns": steps,
            "duration_s": round((max(stamps) - min(stamps)) / 1000, 1) if stamps else 0,
            "cost_usd": round(cost, 4),
            "tokens": tokens,
            "is_error": bool(errors),
            "errors": errors,
            "result": texts[-1] if texts else None,
        }


class ClaudeShell(Claude):
    """`claude` with a shell and file tools and no catena, for the baseline.

    Bash runs in Claude Code's sandbox, which must be available, with no
    unsandboxed fallback and no network. Reads of the user's home directory are
    denied to the sandbox and to the file tools alike, so the agent cannot read
    catena, its docs or the reference configs, and writes are confined to the
    workspace. The agent's `python` is a virtual environment beside the
    workspace, built from the system Python with copies of
    `BASELINE_PACKAGES` at the versions this harness has: catena is not among
    them, nothing in it links into the home directory, and the agent cannot
    write to it.

    On Ubuntu, the sandbox needs AppArmor to let bubblewrap create nested user
    namespaces; see `README.md`.
    """

    name = "claude-shell"
    tools = "Bash,Read,Write,Edit,Glob,Grep"

    def prepare(self, workspace: Path, model: str) -> Path:
        python = workspace.parent / "python"
        subprocess.run(
            ["uv", "venv", "-q", "--python", "/usr/bin/python3", str(python)],
            check=True,
        )
        pins = [f"{p}=={importlib.metadata.version(p)}" for p in BASELINE_PACKAGES]
        install = ["uv", "pip", "install", "-q", "--link-mode", "copy"]
        subprocess.run(
            [*install, "--python", str(python / "bin" / "python"), *pins], check=True
        )
        home = str(Path.home())
        (workspace.parent / "tmp").mkdir(exist_ok=True)
        settings = workspace.parent / f"{workspace.name}-settings.json"
        settings.write_text(
            json.dumps(
                {
                    "sandbox": {
                        "enabled": True,
                        "failIfUnavailable": True,
                        "autoAllowBashIfSandboxed": True,
                        "allowUnsandboxedCommands": False,
                        "network": {"strictAllowlist": True, "allowedDomains": []},
                        "filesystem": {
                            "denyRead": [home],
                            "allowWrite": [str(workspace)],
                            "denyWrite": [f"{python}/**"],
                        },
                    },
                    "permissions": {
                        "blockReadsOutsideWorkingDirectories": True,
                        "denyInsteadOfPrompting": True,
                        "disableBypassPermissionsMode": "disable",
                        "deny": [f"Read(/{home}/**)", "WebFetch", "WebSearch"],
                    },
                },
                indent=2,
            )
        )
        return settings

    def environment(self, workspace: Path) -> dict[str, str]:
        """Put the baseline's Python first on the PATH, and give it its own `TMPDIR`.

        The sandbox lets commands write to `TMPDIR`, which is otherwise `/tmp`.
        """
        python = workspace.parent / "python"
        return {
            "PATH": f"{python / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "VIRTUAL_ENV": str(python),
            "TMPDIR": str(workspace.parent / "tmp"),
        }

    def command(self, model: str, config: Path, prompt: str | None) -> list[str]:
        """The command line; with `prompt`, the run is headless."""
        command = [
            "claude",
            "--model",
            model,
            "--settings",
            str(config),
            "--strict-mcp-config",
            "--tools",
            self.tools,
            "--allowedTools",
            self.tools,
            "--setting-sources",
            "project",
        ]
        if prompt is not None:
            command += [
                "-p",
                prompt,
                "--output-format",
                "stream-json",
                "--verbose",
                "--no-session-persistence",
            ]
        return command

    def summarise(self, path: Path) -> dict[str, Any]:
        """As for `claude`, with shell measures in place of catena's."""
        summary = super().summarise(path)
        commands: list[str] = []
        errors = 0
        for event in _events(path):
            message = event.get("message")
            content = message.get("content", []) if isinstance(message, dict) else []
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use" and block.get("name") == "Bash":
                    commands.append(str(block.get("input", {}).get("command", "")))
                elif block.get("type") == "tool_result" and block.get("is_error"):
                    errors += 1
        summary["process"] = {
            "bash_calls": len(commands),
            "python_runs": sum(bool(re.search(r"\bpython", c)) for c in commands),
            "tool_errors": errors,
        }
        return summary


class ToolResult(NamedTuple):
    """What one tool call returned: the tool, its output, and whether it failed."""

    tool: str
    output: str
    is_error: bool


DRY_RUN_TOOLS = ("write_config", "validate_config", "run_pipeline")


def process_measures(results: list[ToolResult]) -> dict[str, Any]:
    """How the agent worked towards its answer, from what its tool calls returned.

    `write_config`, `validate_config` and `run_pipeline` each dry-run the config;
    `run_pipeline` starts a full run only if that passes. `faults` lists the kind
    of each fault the dry runs reported, in order, and `tool_errors` counts calls
    that failed outright, such as `read_config` on a file that is not a config.
    """
    dry_runs = failed = full_runs = errors = 0
    faults: list[str] = []
    for result in results:
        if result.is_error:
            errors += 1
            continue
        if result.tool not in DRY_RUN_TOOLS:
            continue
        try:
            data = json.loads(result.output)
        except json.JSONDecodeError:
            continue
        report = data
        if result.tool == "run_pipeline":
            report = data.get("dry_run")
            if data.get("state") != "rejected":
                full_runs += 1
        dry_runs += 1
        kinds = [
            str(error.get("kind"))
            for stage in (report or {}).get("stages", [])
            for error in stage.get("errors", [])
        ]
        if kinds:
            failed += 1
            faults += kinds
    return {
        "dry_runs": dry_runs,
        "dry_runs_failed": failed,
        "faults": faults,
        "full_runs": full_runs,
        "tool_errors": errors,
    }


CLIENTS = {client.name: client for client in (Claude(), OpenCode())}
SHELL = ClaudeShell()


def _events(path: Path) -> list[dict[str, Any]]:
    """The JSON events of a transcript, skipping any line that is not one."""
    events = []
    for line in path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


@dataclass
class Grade:
    """What a run's `agent.toml`, or a baseline run's script, achieved.

    A baseline run is graded on the files its script wrote: `dry_run_ok` does
    not apply to it, and `matches_reference` is None.
    """

    answered: bool = False
    script: bool = False
    dry_run_ok: bool = False
    faults: list[str] = field(default_factory=list)
    outputs_missing: list[str] = field(default_factory=list)
    reference_mismatches: dict[str, Any] = field(default_factory=dict)
    run_error: str | None = None
    output_mismatches: dict[str, str] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """The config passes a dry run and writes every output the task asks for.

        For a script, it wrote every output the task asks for.
        """
        ok = self.answered if self.script else self.dry_run_ok
        return ok and not self.outputs_missing

    @property
    def matches_reference(self) -> bool | None:
        """It also loads every file variable the reference loads."""
        if self.script:
            return None
        return self.valid and not self.reference_mismatches

    @property
    def outputs_correct(self) -> bool:
        """It runs, and every output the task asks for equals the reference's."""
        return self.valid and self.run_error is None and not self.output_mismatches


def grade(task: Task, workspace: Path) -> Grade:
    """Grade the config the agent wrote to `workspace/agent.toml`."""
    if task.baseline is not None:
        return _grade_script(task, workspace)
    answer = workspace / ANSWER
    result = Grade(answered=answer.is_file())
    if not result.answered:
        return result
    try:
        report = dry_run(answer)
    except DryRunError as exc:
        report = exc.report
    except Exception as exc:  # A config bad enough to fail before the dry run starts.
        result.faults = [f"{type(exc).__name__}: {exc}"]
        return result
    result.dry_run_ok = not report.failed
    result.faults = [
        f"[{stage.name}] {fault}" for stage in report.failed for fault in stage.errors
    ]
    if not result.dry_run_ok:
        return result
    parsed = load_config(answer)
    written = {
        node
        for label, spec in parsed.output_specs.items()
        for node in var_mapping(label, spec)
    }
    result.outputs_missing = sorted(set(task.outputs) - written)
    if task.reference is None:
        return result
    result.reference_mismatches = _binding_mismatches(
        _bindings(load_config(task.source_dir / task.reference)), _bindings(parsed)
    )
    if result.outputs_missing:
        return result
    with tempfile.TemporaryDirectory(prefix="catena-grade-") as tmp:
        copy = Path(tmp) / "agent"
        shutil.copytree(workspace, copy, ignore=shutil.ignore_patterns("results"))
        try:
            agent = _run_outputs(copy / ANSWER)
        except Exception as exc:
            result.run_error = f"{type(exc).__name__}: {exc}"
            return result
        expected = _run_outputs(_reference_workspace(task, Path(tmp) / "reference"))
    result.output_mismatches = _output_mismatches(
        {name: expected[name] for name in task.outputs}, agent
    )
    return result


def _grade_script(task: Task, workspace: Path) -> Grade:
    """Grade a baseline run on the variables its script wrote under `results/`."""
    result = Grade(answered=(workspace / SCRIPT).is_file(), script=True)
    agent: dict[str, xr.DataArray] = {}
    for path in sorted((workspace / "results").glob("*.nc")):
        try:
            with xr.open_dataset(path) as ds:
                agent |= {str(k): v.load() for k, v in ds.data_vars.items()}
        except Exception as exc:
            result.run_error = f"{path.name}: {type(exc).__name__}: {exc}"
    result.outputs_missing = sorted(set(task.outputs) - set(agent))
    if not result.valid:
        return result
    with tempfile.TemporaryDirectory(prefix="catena-grade-") as tmp:
        reference = replace(task, baseline=None)
        expected = _run_outputs(_reference_workspace(reference, Path(tmp)))
    result.output_mismatches = _output_mismatches(
        {name: expected[name] for name in task.outputs}, agent
    )
    return result


def _reference_workspace(task: Task, root: Path) -> Path:
    """Build a fresh workspace with the reference config in it; return its path."""
    assert task.reference is not None
    build_workspace(task, root)
    config = root / task.reference
    config.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(task.source_dir / task.reference, config)
    return config


def _run_outputs(config: Path) -> dict[str, xr.DataArray]:
    """Run `config` with contracts enforced, and return every variable it wrote."""
    with xra.enabled(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run(config)
    return {
        str(name): da.load()
        for ds in report.outputs.values()
        for name, da in ds.data_vars.items()
    }


def _output_mismatches(
    expected: dict[str, xr.DataArray], agent: dict[str, xr.DataArray]
) -> dict[str, str]:
    """Each expected output the agent's run did not reproduce, and how it differs."""
    mismatches = {}
    for name, want in expected.items():
        if name not in agent:
            mismatches[name] = f"not written; the run wrote {sorted(agent)}"
            continue
        got = agent[name].reset_coords(drop=True).drop_attrs()
        if set(got.dims) == set(want.dims):
            got = got.transpose(*want.dims)
        try:
            xr.testing.assert_allclose(got, want.reset_coords(drop=True).drop_attrs())
        except AssertionError as exc:
            mismatches[name] = str(exc).splitlines()[0]
    return mismatches


def _bindings(parsed: Any) -> set[tuple[str, str]]:
    """The file name and variable of each input the config loads.

    Node names are left out: an agent may load a variable under any name and
    rename it in a `[[node]]`.
    """
    return {
        (Path(spec.path).name, file_var)
        for label, spec in parsed.input_specs.items()
        for file_var in var_mapping(label, spec).values()
    }


def _binding_mismatches(
    reference: set[tuple[str, str]], agent: set[tuple[str, str]]
) -> dict[str, Any]:
    """The file variables the reference loads and the agent does not.

    Those the agent loads besides are listed too, but alone are no mismatch.
    """
    if missing := reference - agent:
        return {
            "missing": [list(v) for v in sorted(missing)],
            "extra": [list(v) for v in sorted(agent - reference)],
        }
    return {}


def run_once(task: Task, client: Claude | OpenCode, model: str) -> Path:
    """Run the agent on `task` once, returning the run's directory.

    An attempt in which the agent called no catena tool is retried in a fresh
    workspace, up to `client.attempts` times in all, and its transcript kept as
    `transcript-<n>.jsonl`.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    label = client.name if task.baseline is None else f"{client.name}-{task.baseline}"
    run_dir = RUNS / f"{stamp}-{task.name}-{label}-{model.replace('/', '-')}"
    run_dir.mkdir(parents=True)
    attempt = 0
    while True:
        attempt += 1
        outcome = _attempt(task, client, model, run_dir, attempt == client.attempts)
        if outcome is not None:
            break
        (run_dir / "transcript.jsonl").rename(run_dir / f"transcript-{attempt}.jsonl")
    summary, result, exit_code, wall_s = outcome
    record = {
        "task": task.name,
        "client": client.name,
        "baseline": task.baseline,
        "model": model,
        "attempts": attempt,
        "exit_code": exit_code,
        "wall_s": wall_s,
        "valid": result.valid,
        "matches_reference": result.matches_reference,
        "outputs_correct": result.outputs_correct,
        "grade": asdict(result),
        "transcript": summary,
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return run_dir


def _attempt(
    task: Task, client: Claude | OpenCode, model: str, run_dir: Path, final: bool
) -> tuple[dict[str, Any], Grade, int, float] | None:
    """Run one attempt; grade it unless it called no tool and is not `final`."""
    transcript = run_dir / "transcript.jsonl"
    with tempfile.TemporaryDirectory(prefix="catena-trial-") as tmp:
        workspace = Path(tmp) / "workspace"
        build_workspace(task, workspace)
        config = client.prepare(workspace, model)
        started = time.monotonic()
        with transcript.open("w") as out:
            proc = subprocess.run(
                client.command(model, config, task.prompt),
                cwd=workspace,
                env=os.environ | client.environment(workspace),
                stdout=out,
                stderr=subprocess.PIPE,
                text=True,
                timeout=TIMEOUT,
                check=False,
            )
        wall_s = round(time.monotonic() - started, 1)
        (run_dir / "stderr.txt").write_text(proc.stderr)
        summary = client.summarise(transcript)
        if not summary["tool_calls"] and not final:
            return None
        result = grade(task, workspace)
        shutil.copytree(workspace, run_dir / "workspace")
    return summary, result, proc.returncode, wall_s


def _model(args: argparse.Namespace) -> str:
    """`--model`, or `sonnet` for `claude`, the one client with a default."""
    if args.model is not None:
        return args.model
    if args.client == "claude":
        return "sonnet"
    sys.exit(f"--model is required with --client {args.client}.")


def _cmd_run(args: argparse.Namespace) -> None:
    task = Task.load(args.task)
    model = _model(args)
    client = CLIENTS[args.client]
    if args.baseline is not None:
        if args.client != "claude":
            sys.exit("--baseline runs on claude only.")
        task, client = task.as_baseline(args.baseline), SHELL
    for _ in range(args.repeat):
        run_dir = run_once(task, client, model)
        record = json.loads((run_dir / "run.json").read_text())
        print(
            f"{run_dir.name}: valid={record['valid']} "
            f"matches_reference={record['matches_reference']} "
            f"outputs_correct={record['outputs_correct']} "
            f"tools={len(record['transcript']['tool_calls'])}"
        )


def _cmd_grade(args: argparse.Namespace) -> None:
    record = json.loads((args.run / "run.json").read_text())
    task = Task.load(record["task"])
    if record.get("baseline") is not None:
        task = task.as_baseline(record["baseline"])
    result = grade(task, args.run / "workspace")
    print(
        json.dumps(
            asdict(result)
            | {
                "valid": result.valid,
                "matches_reference": result.matches_reference,
                "outputs_correct": result.outputs_correct,
            },
            indent=2,
        )
    )


def _cmd_summary(args: argparse.Namespace) -> None:
    columns = [
        "run",
        "valid",
        "matches reference",
        "outputs correct",
        "tool calls",
        "dry runs",
        "failed dry runs",
        "full runs",
        "tool errors",
        "turns",
        "cost (USD)",
        *(f"{name} tokens".replace("_", " ") for name in TOKENS),
    ]
    print("| " + " | ".join(columns) + " |")
    print("|" + " --- |" * len(columns))
    for path in sorted(RUNS.glob("*/run.json")):
        r = json.loads(path.read_text())
        t = r["transcript"]
        tokens = t.get("tokens", {})
        process = t.get("process", {})
        row = [
            path.parent.name,
            r["valid"],
            r["matches_reference"],
            r.get("outputs_correct", "-"),
            len(t["tool_calls"]),
            *(
                process.get(key, "-")
                for key in ("dry_runs", "dry_runs_failed", "full_runs", "tool_errors")
            ),
            t["turns"],
            "-" if t["cost_usd"] is None else round(t["cost_usd"], 4),
            *(tokens.get(name, "-") for name in TOKENS),
        ]
        print("| " + " | ".join(str(cell) for cell in row) + " |")


def _cmd_setup(args: argparse.Namespace) -> None:
    task = Task.load(args.task)
    workspace = args.dir.resolve()
    if workspace.exists() and any(workspace.iterdir()):
        sys.exit(f"{workspace} is not empty.")
    client = CLIENTS[args.client]
    model = _model(args)
    build_workspace(task, workspace)
    config = client.prepare(workspace, model)
    (workspace.parent / f"{workspace.name}-prompt.md").write_text(task.prompt + "\n")
    command = " ".join(
        [f"{key}={value}" for key, value in client.environment(workspace).items()]
        + [
            f"'{part}'" if not part or " " in part or "*" in part else part
            for part in client.command(model, config, None)
        ]
    )
    print(f"Workspace: {workspace}")
    print(f"Prompt:    {workspace.parent / f'{workspace.name}-prompt.md'}")
    print(f"Start the agent from the workspace:\n  cd {workspace} && {command}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run and grade agent trials of catena-mcp."
    )
    sub = parser.add_subparsers(required=True)

    run = sub.add_parser("run", help="Run the agent headless and grade it.")
    run.add_argument("task", choices=sorted(p.stem for p in TASKS.glob("*.toml")))
    run.add_argument("--client", choices=sorted(CLIENTS), default="claude")
    run.add_argument(
        "--model", help="Default sonnet for claude; provider/model for opencode."
    )
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument(
        "--baseline",
        choices=["contracts", "plain"],
        help="Run the task without catena: a script, on this variant of snow.py.",
    )
    run.set_defaults(func=_cmd_run)

    grade_ = sub.add_parser("grade", help="Grade a finished run again.")
    grade_.add_argument("run", type=Path)
    grade_.set_defaults(func=_cmd_grade)

    summary = sub.add_parser("summary", help="Tabulate every run.")
    summary.set_defaults(func=_cmd_summary)

    setup = sub.add_parser("setup", help="Build a workspace for an interactive run.")
    setup.add_argument("task", choices=sorted(p.stem for p in TASKS.glob("*.toml")))
    setup.add_argument("dir", type=Path)
    setup.add_argument("--client", choices=sorted(CLIENTS), default="claude")
    setup.add_argument(
        "--model", help="Default sonnet for claude; provider/model for opencode."
    )
    setup.set_defaults(func=_cmd_setup)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
