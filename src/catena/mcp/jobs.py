"""Pipeline runs in subprocesses, tracked by job id, for the server's run tools.

`Jobs.start` runs a config with `catena.run` in a separate Python process, so a
long or failing run cannot stall or crash the server. Each job keeps its files in
`<root>/.catena-mcp/jobs/<job id>/`:

- `log.txt`: the progress lines `catena.run` logs, as they happen;
- `report.json`: on success, the `RunReport` with a summary of each written file;
- `error.json`: on failure, the error message;
- `cancelled`: present if the job was cancelled.

Run as `python -m catena.mcp.jobs CONFIG JOB_DIR`, the module is the subprocess.
"""

import json
import logging
import os
import subprocess
import sys
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from xarray_annotated import ContractError

from ..errors import CatenaError, CatenaValueError

JOBS_DIR = Path(".catena-mcp") / "jobs"
"""Where each job's files are kept, relative to the workspace root."""

LOG_LINES = 20
"""How many of the latest progress lines a status carries."""

MAX_WAIT = 50.0
"""The longest a call may wait for a job, below common tool-call timeouts."""

State = Literal["running", "succeeded", "failed", "cancelled", "lost"]


class Jobs:
    """The jobs started in one workspace."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dir = root / JOBS_DIR
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def start(self, config: Path) -> str:
        """Start running `config` in a subprocess, and return its job id."""
        job_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        job_dir = self.dir / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "config").write_text(str(config))
        with (job_dir / "stderr.txt").open("wb") as stderr:
            # Never the server's own stdout, which carries the MCP protocol.
            self._procs[job_id] = subprocess.Popen(
                [sys.executable, "-m", "catena.mcp.jobs", str(config), str(job_dir)],
                stdin=subprocess.DEVNULL,
                stdout=stderr,
                stderr=stderr,
                cwd=config.parent,
            )
        return job_id

    def status(self, job_id: str, wait: float = 0.0) -> dict[str, Any]:
        """Return a job's state, latest progress and, once finished, its result.

        Waits up to `wait` seconds (at most `MAX_WAIT`) for a running job to
        finish first.
        """
        job_dir = self._job_dir(job_id)
        deadline = time.monotonic() + min(max(wait, 0.0), MAX_WAIT)
        while self._state(job_id, job_dir) == "running" and time.monotonic() < deadline:
            time.sleep(0.2)
        state = self._state(job_id, job_dir)
        log = (
            (job_dir / "log.txt").read_text() if (job_dir / "log.txt").exists() else ""
        )
        status: dict[str, Any] = {
            "job_id": job_id,
            "config_file": self._relative((job_dir / "config").read_text()),
            "state": state,
            "log": log.splitlines()[-LOG_LINES:],
            "report": None,
            "error": None,
        }
        if state == "succeeded":
            report = json.loads((job_dir / "report.json").read_text())
            report["config_file"] = status["config_file"]
            for entry in report["written"] + report["outputs"]:
                entry["path"] = self._relative(entry["path"])
            status["report"] = report
        elif state == "failed":
            status["error"] = self._error(job_dir)
        elif state == "lost":
            status["error"] = (
                "The server that started this job has exited, and the job left no "
                "result."
            )
        return status

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Stop a running job, and return its status."""
        job_dir = self._job_dir(job_id)
        proc = self._procs.get(job_id)
        if proc is not None and proc.poll() is None:
            (job_dir / "cancelled").touch()
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        return self.status(job_id)

    def _job_dir(self, job_id: str) -> Path:
        job_dir = self.dir / job_id
        if "/" in job_id or job_id.startswith(".") or not job_dir.is_dir():
            raise CatenaValueError(f"There is no job {job_id!r} in this workspace.")
        return job_dir

    def _state(self, job_id: str, job_dir: Path) -> State:
        proc = self._procs.get(job_id)
        if proc is not None and proc.poll() is None:
            return "running"
        if (job_dir / "cancelled").exists():
            return "cancelled"
        if (job_dir / "report.json").exists():
            return "succeeded"
        if (job_dir / "error.json").exists() or proc is not None:
            return "failed"
        return "lost"

    def _error(self, job_dir: Path) -> str:
        if (job_dir / "error.json").exists():
            return json.loads((job_dir / "error.json").read_text())["error"]
        tail = (job_dir / "stderr.txt").read_text(errors="replace").strip()
        return "The run exited without a result." + (
            f" Its last output:\n{tail[-2000:]}" if tail else ""
        )

    def _relative(self, path: str) -> str:
        resolved = Path(path)
        if resolved.is_relative_to(self.root):
            return resolved.relative_to(self.root).as_posix()
        return path


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write `data` so that a reader never sees a partial file."""
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2))
    os.replace(partial, path)


def run_job(config: Path, job_dir: Path) -> int:
    """Run `config`, writing the job's log and result to `job_dir`."""
    from ..introspect import describe_dataset
    from ..pipeline import run

    handler = logging.FileHandler(job_dir / "log.txt")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logging.captureWarnings(True)
    for name in ("catena", "py.warnings"):
        logger = logging.getLogger(name)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    try:
        report = run(config)
        data = report.to_dict()
        data["outputs"] = [
            describe_dataset(output.path).to_dict() for output in report.written
        ]
    except (CatenaError, ContractError) as exc:
        _write_json(job_dir / "error.json", {"error": str(exc)})
        return 1
    except Exception as exc:
        _write_json(
            job_dir / "error.json",
            {
                "error": f"{type(exc).__name__}: {exc}\n\n"
                + "".join(traceback.format_exception(exc))
            },
        )
        return 1
    _write_json(job_dir / "report.json", data)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_job(Path(sys.argv[1]), Path(sys.argv[2])))
