"""Run an agent on a catena task through `catena-mcp`, and grade what it wrote.

Each run builds a clean workspace in a temporary directory outside any repository,
so the agent sees no `CLAUDE.md` or `AGENTS.md`, starts the agent with only
catena's MCP tools, and copies the workspace, transcript and grade into
`dev/agent_trial/runs/<run>/`, which git ignores.

    uv run python dev/agent_trial/trial.py run rebuild --model sonnet --repeat 3
    uv run python dev/agent_trial/trial.py grade dev/agent_trial/runs/<run>
    uv run python dev/agent_trial/trial.py summary
    uv run python dev/agent_trial/trial.py setup fix /tmp/demo   # for a recording
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from catena import DryRunError, dry_run, load_config
from catena.io import var_mapping

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
RUNS = HERE / "runs"
RECIPES = HERE.parents[1] / "recipes"
ANSWER = "agent.toml"
TIMEOUT = 30 * 60


@dataclass(frozen=True)
class Task:
    """A task: the files a workspace starts with, the prompt, and the answer key."""

    name: str
    recipe: str
    copy: list[str]
    prompt: str
    outputs: list[str]
    reference: str | None = None
    strip_comments: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, name: str) -> "Task":
        data = tomllib.loads((TASKS / f"{name}.toml").read_text())
        data["prompt"] = data["prompt"].strip()
        return cls(name=name, **data)


def build_workspace(task: Task, workspace: Path) -> None:
    """Copy the task's recipe files into `workspace` and generate its data."""
    recipe = RECIPES / task.recipe
    workspace.mkdir(parents=True, exist_ok=True)
    for name in task.copy:
        text = (recipe / name).read_text()
        if name in task.strip_comments:
            text = _strip_comments(text)
        (workspace / name).write_text(text)
    spec = importlib.util.spec_from_file_location(
        f"{task.recipe}_make_data", recipe / "make_data.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write_inputs(workspace / "data")


def _strip_comments(text: str) -> str:
    """Drop whole-line TOML comments, and the blank lines they leave leading."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return "\n".join(lines).lstrip("\n") + "\n"


def mcp_config(workspace: Path) -> dict[str, Any]:
    """The MCP config serving this checkout's `catena-mcp` for `workspace`."""
    command = Path(sys.executable).parent / "catena-mcp"
    return {
        "mcpServers": {
            "catena": {"command": str(command), "args": ["--root", str(workspace)]}
        }
    }


def claude_command(model: str, config: Path, prompt: str | None) -> list[str]:
    """The `claude` command line, restricted to catena's MCP tools.

    `--tools ""` removes every built-in tool, and `--setting-sources project` keeps
    the user's own instructions out. With `prompt`, the run is headless.
    """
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


@dataclass
class Grade:
    """What a run's `agent.toml` achieved."""

    answered: bool = False
    dry_run_ok: bool = False
    faults: list[str] = field(default_factory=list)
    outputs_missing: list[str] = field(default_factory=list)
    reference_mismatches: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """The config passes a dry run and writes every output the task asks for."""
        return self.dry_run_ok and not self.outputs_missing

    @property
    def matches_reference(self) -> bool:
        """It also binds every input the reference binds, to the same file variable."""
        return self.valid and not self.reference_mismatches


def grade(task: Task, workspace: Path) -> Grade:
    """Grade the config the agent wrote to `workspace/agent.toml`."""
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
    if task.reference is not None:
        result.reference_mismatches = _binding_mismatches(
            _bindings(load_config(RECIPES / task.recipe / task.reference)),
            _bindings(parsed),
        )
    return result


def _bindings(parsed: Any) -> dict[str, tuple[str, str]]:
    """Map each input node to the file name and variable it is loaded from."""
    return {
        node: (Path(spec.path).name, file_var)
        for label, spec in parsed.input_specs.items()
        for node, file_var in var_mapping(label, spec).items()
    }


def _binding_mismatches(
    reference: dict[str, tuple[str, str]], agent: dict[str, tuple[str, str]]
) -> dict[str, Any]:
    """Each reference input the agent binds differently, or not at all."""
    return {
        node: {
            "reference": list(want),
            "agent": list(agent[node]) if node in agent else None,
        }
        for node, want in sorted(reference.items())
        if agent.get(node) != want
    }


def summarise_transcript(path: Path) -> dict[str, Any]:
    """Pull the tool calls and the final result out of a stream-json transcript."""
    tools: list[str] = []
    final: dict[str, Any] = {}
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    tools.append(block["name"].removeprefix("mcp__catena__"))
        elif event.get("type") == "result":
            final = event
    return {
        "tool_calls": tools,
        "turns": final.get("num_turns"),
        "duration_s": round(final.get("duration_ms", 0) / 1000, 1),
        "cost_usd": final.get("total_cost_usd"),
        "is_error": final.get("is_error"),
        "result": final.get("result"),
    }


def run_once(task: Task, model: str) -> Path:
    """Run the agent on `task` once, returning the run's directory."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    run_dir = RUNS / f"{stamp}-{task.name}-claude-{model}"
    run_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="catena-trial-") as tmp:
        workspace = Path(tmp) / "workspace"
        build_workspace(task, workspace)
        config = Path(tmp) / "mcp.json"
        config.write_text(json.dumps(mcp_config(workspace)))
        started = time.monotonic()
        with (run_dir / "transcript.jsonl").open("w") as out:
            proc = subprocess.run(
                claude_command(model, config, task.prompt),
                cwd=workspace,
                stdout=out,
                stderr=subprocess.PIPE,
                text=True,
                timeout=TIMEOUT,
                check=False,
            )
        (run_dir / "stderr.txt").write_text(proc.stderr)
        result = grade(task, workspace)
        shutil.copytree(workspace, run_dir / "workspace")
    record = {
        "task": task.name,
        "client": "claude",
        "model": model,
        "exit_code": proc.returncode,
        "wall_s": round(time.monotonic() - started, 1),
        "valid": result.valid,
        "matches_reference": result.matches_reference,
        "grade": asdict(result),
        "transcript": summarise_transcript(run_dir / "transcript.jsonl"),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return run_dir


def _cmd_run(args: argparse.Namespace) -> None:
    task = Task.load(args.task)
    for _ in range(args.repeat):
        run_dir = run_once(task, args.model)
        record = json.loads((run_dir / "run.json").read_text())
        print(
            f"{run_dir.name}: valid={record['valid']} "
            f"matches_reference={record['matches_reference']} "
            f"tools={len(record['transcript']['tool_calls'])}"
        )


def _cmd_grade(args: argparse.Namespace) -> None:
    record = json.loads((args.run / "run.json").read_text())
    result = grade(Task.load(record["task"]), args.run / "workspace")
    print(
        json.dumps(
            asdict(result)
            | {"valid": result.valid, "matches_reference": result.matches_reference},
            indent=2,
        )
    )


def _cmd_summary(args: argparse.Namespace) -> None:
    print("| run | valid | matches reference | tool calls | turns | cost (USD) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for path in sorted(RUNS.glob("*/run.json")):
        r = json.loads(path.read_text())
        t = r["transcript"]
        print(
            f"| {path.parent.name} | {r['valid']} | {r['matches_reference']} | "
            f"{len(t['tool_calls'])} | {t['turns']} | {t['cost_usd']} |"
        )


def _cmd_setup(args: argparse.Namespace) -> None:
    task = Task.load(args.task)
    workspace = args.dir.resolve()
    if workspace.exists() and any(workspace.iterdir()):
        sys.exit(f"{workspace} is not empty.")
    build_workspace(task, workspace)
    config = workspace.parent / f"{workspace.name}-mcp.json"
    config.write_text(json.dumps(mcp_config(workspace)))
    (workspace.parent / f"{workspace.name}-prompt.md").write_text(task.prompt + "\n")
    command = " ".join(
        f"'{part}'" if not part or " " in part or "*" in part else part
        for part in claude_command(args.model, config, None)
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
    run.add_argument("--model", default="sonnet")
    run.add_argument("--repeat", type=int, default=1)
    run.set_defaults(func=_cmd_run)

    grade_ = sub.add_parser("grade", help="Grade a finished run again.")
    grade_.add_argument("run", type=Path)
    grade_.set_defaults(func=_cmd_grade)

    summary = sub.add_parser("summary", help="Tabulate every run.")
    summary.set_defaults(func=_cmd_summary)

    setup = sub.add_parser("setup", help="Build a workspace for an interactive run.")
    setup.add_argument("task", choices=sorted(p.stem for p in TASKS.glob("*.toml")))
    setup.add_argument("dir", type=Path)
    setup.add_argument("--model", default="sonnet")
    setup.set_defaults(func=_cmd_setup)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
