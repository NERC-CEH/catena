"""Tests for `catena.mcp`: the server's tools, called through an in-process client."""

import json
import os
import shutil
from pathlib import Path
from textwrap import dedent

import pytest
import xarray_annotated as xra
from mcp import Client
from mcp.types import CallToolResult, TextContent

import catena.mcp
from catena.mcp import build_server, main
from catena.mcp import server as server_module
from catena.mcp.jobs import Jobs, run_job
from catena.mcp.server import GUIDE, Workspace

SNAPSHOT = Path(__file__).parent / "mcp_tools.json"

NODES = '''\
"""Weekly means."""
from typing import Annotated
import xarray as xr
from xarray_annotated import Freq, Unit

def mean_temperature_weekly(
    temperature: Annotated[xr.DataArray, Unit("degC"), Freq("D")],
    *,
    window: str = "7D",
) -> Annotated[xr.DataArray, Unit("degC")]:
    """Weekly mean temperature."""
    return temperature.resample(time=window).mean()
'''


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def workspace(tmp_path, synthetic_data_dir):
    """A workspace holding a node module, a data file and a valid config."""
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "weekly.py").write_text(NODES)
    (tmp_path / "data").mkdir()
    shutil.copy(synthetic_data_dir / "daily.nc", tmp_path / "data" / "daily.nc")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "good.toml").write_text(
        dedent(
            """\
            [weekly]
            _import_path = "../models/weekly.py"

            [inputs]
            path = "../data/daily.nc"
            vars = ["temperature"]
            """
        )
    )
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.toml").write_text("")
    return tmp_path


def _text(result: CallToolResult) -> str:
    [content] = result.content
    assert isinstance(content, TextContent)
    return content.text


async def _call(root: Path, tool: str, **arguments):
    async with Client(build_server(root)) as client:
        return await client.call_tool(tool, arguments)


async def _ok(root: Path, tool: str, **arguments):
    result = await _call(root, tool, **arguments)
    assert not result.is_error, result.content
    return result.structured_content


async def _error(root: Path, tool: str, **arguments) -> str:
    result = await _call(root, tool, **arguments)
    assert result.is_error
    return _text(result)


pytestmark = pytest.mark.anyio


class TestServer:
    async def test_tools_match_the_snapshot(self, workspace):
        """Tool names and argument schemas change only on purpose.

        After an intended change, regenerate the snapshot with
        `CATENA_UPDATE_SNAPSHOTS=1 pytest tests/test_mcp.py` and review its diff.
        """
        async with Client(build_server(workspace)) as client:
            tools = (await client.list_tools()).tools
        current = {t.name: t.input_schema for t in tools}
        if os.environ.get("CATENA_UPDATE_SNAPSHOTS"):
            SNAPSHOT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        assert current == json.loads(SNAPSHOT.read_text())

    async def test_every_tool_is_described(self, workspace):
        async with Client(build_server(workspace)) as client:
            tools = (await client.list_tools()).tools
        assert all(t.description for t in tools)

    async def test_guide_is_sent_as_instructions(self, workspace):
        async with Client(build_server(workspace)) as client:
            assert client.instructions == GUIDE

    def test_root_must_be_a_directory(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_server(tmp_path / "missing")


class TestWorkspace:
    def test_resolves_inside_the_root(self, tmp_path):
        assert Workspace(tmp_path).resolve("a/b.nc") == tmp_path / "a" / "b.nc"

    @pytest.mark.parametrize("path", ["../x.nc", "/etc/passwd", "a/../../x.nc"])
    def test_refuses_paths_outside_the_root(self, tmp_path, path):
        with pytest.raises(PermissionError, match="outside the workspace"):
            Workspace(tmp_path).resolve(path)

    def test_refuses_a_symlink_out_of_the_root(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        (root / "link").symlink_to(tmp_path)
        with pytest.raises(PermissionError):
            Workspace(root).resolve("link/x.nc")

    async def test_tool_reports_a_refusal_to_the_agent(self, workspace):
        message = await _error(workspace, "read_config", path="../outside.toml")
        assert "outside the workspace" in message


class TestListing:
    async def test_list_files_skips_hidden(self, workspace):
        data = await _ok(workspace, "list_files", pattern="**/*.toml")
        assert data == {"files": ["configs/good.toml"], "truncated": False}

    async def test_list_files_is_capped(self, workspace, monkeypatch):
        monkeypatch.setattr(server_module, "MAX_FILES", 1)
        data = await _ok(workspace, "list_files")
        assert len(data["files"]) == 1
        assert data["truncated"]

    async def test_list_modules(self, workspace, monkeypatch):
        from catena.specs import RegisteredModule

        registered = {"met": RegisteredModule("met", "pkg.met", "pkg")}
        monkeypatch.setattr(
            server_module, "discover_registered_modules", lambda: registered
        )
        data = await _ok(workspace, "list_modules")
        assert data == {
            "modules": [
                {"section": "met", "import_path": "pkg.met", "distribution": "pkg"}
            ]
        }


class TestDescribing:
    async def test_describe_modules(self, workspace):
        data = await _ok(workspace, "describe_modules", modules=["models/weekly.py"])
        assert data["data_inputs"] == ["temperature"]
        [node] = data["nodes"]
        assert node["declared"] == {"unit": "degC"}

    async def test_describe_dataset_reports_the_path_given(self, workspace):
        data = await _ok(
            workspace, "describe_dataset", path="data/daily.nc", vars=["temperature"]
        )
        assert data["path"] == "data/daily.nc"
        assert [v["name"] for v in data["variables"]] == ["temperature"]
        assert data["time"][0]["freq"] == "D"

    async def test_describe_dataset_reports_a_missing_variable(self, workspace):
        message = await _error(
            workspace, "describe_dataset", path="data/daily.nc", vars=["rain"]
        )
        assert "holds no variable 'rain'" in message


class TestConfigs:
    async def test_validate_config_passes(self, workspace):
        data = await _ok(workspace, "validate_config", path="configs/good.toml")
        assert data["ok"]
        assert data["config_file"] == "configs/good.toml"

    async def test_validate_config_reports_faults_as_data(self, workspace):
        bad = (
            (workspace / "configs" / "good.toml")
            .read_text()
            .replace('"temperature"', '"precipitation"')
        )
        (workspace / "configs" / "bad.toml").write_text(bad)
        data = await _ok(workspace, "validate_config", path="configs/bad.toml")
        assert not data["ok"]
        kinds = {fault["kind"] for stage in data["stages"] for fault in stage["errors"]}
        assert "input_unbound" in kinds

    async def test_validate_config_refuses_other_files(self, workspace):
        message = await _error(workspace, "validate_config", path="data/daily.nc")
        assert "not a .toml file" in message

    async def test_read_config(self, workspace):
        text = await _call(workspace, "read_config", path="configs/good.toml")
        assert "[weekly]" in _text(text)

    async def test_validate_config_reports_a_missing_config(self, workspace):
        message = await _error(workspace, "validate_config", path="configs/nope.toml")
        assert "no config file" in message

    async def test_read_config_missing(self, workspace):
        message = await _error(workspace, "read_config", path="configs/nope.toml")
        assert "no config" in message

    async def test_write_config_writes_and_dry_runs(self, workspace):
        toml = (
            (workspace / "configs" / "good.toml").read_text().replace("../", "../../")
        )
        data = await _ok(
            workspace, "write_config", path="configs/new/c.toml", toml=toml
        )
        assert data["ok"]
        assert (workspace / "configs" / "new" / "c.toml").read_text() == toml

    async def test_write_config_reports_an_unparseable_config(self, workspace):
        data = await _ok(workspace, "write_config", path="c.toml", toml="[[[")
        assert not data["ok"]
        assert data["stages"][0]["errors"][0]["kind"] == "config_invalid"

    async def test_scaffold_config_resolves_modules_against_the_config(self, workspace):
        data = await _ok(
            workspace,
            "scaffold_config",
            modules=["models/weekly.py"],
            path="configs/scaffolded.toml",
        )
        assert '_import_path = "../models/weekly.py"' in data["toml"]
        written = (workspace / "configs" / "scaffolded.toml").read_text()
        assert written == data["toml"]

    async def test_scaffold_config_keeps_an_existing_config(self, workspace):
        message = await _error(
            workspace,
            "scaffold_config",
            modules=["models/weekly.py"],
            path="configs/good.toml",
        )
        assert "already a file" in message

    async def test_scaffold_config_overwrites_when_asked(self, workspace):
        await _ok(
            workspace,
            "scaffold_config",
            modules=["models/weekly.py"],
            path="configs/good.toml",
            overwrite=True,
        )
        assert "inputs.nc" in (workspace / "configs" / "good.toml").read_text()


def _runnable(
    workspace: Path, name: str, expression: str | None = None, units: str | None = None
) -> str:
    """Write a config with an output, optionally computed by `expression`."""
    node = (
        dedent(
            f"""\
            [[node]]
            name = "derived"
            inputs = ["temperature"]
            expression = "{expression}"
            """
        )
        + (f'units = "{units}"\n' if units else "")
        if expression
        else ""
    )
    output = "derived" if expression else "mean_temperature_weekly"
    (workspace / "configs" / name).write_text(
        (workspace / "configs" / "good.toml").read_text()
        + node
        + dedent(
            f"""\
            [outputs]
            path = "results/{name}.nc"
            vars = ["{output}"]
            """
        )
    )
    return f"configs/{name}"


SLOW = "__import__('time').sleep(60) or temperature"


class TestRunning:
    async def test_run_pipeline_rejects_a_config_that_fails_its_dry_run(
        self, workspace
    ):
        bad = (
            (workspace / "configs" / "good.toml")
            .read_text()
            .replace('"temperature"', '"precipitation"')
        )
        (workspace / "configs" / "bad.toml").write_text(bad)
        data = await _ok(workspace, "run_pipeline", path="configs/bad.toml")
        assert data["state"] == "rejected"
        assert data["job_id"] is None
        assert not data["dry_run"]["ok"]
        assert not (workspace / ".catena-mcp").exists()

    async def test_run_pipeline_returns_the_result_of_a_quick_run(self, workspace):
        path = _runnable(workspace, "run.toml")
        data = await _ok(workspace, "run_pipeline", path=path)
        assert data["state"] == "succeeded", data
        assert data["config_file"] == path
        [written] = data["report"]["written"]
        assert written["path"] == "configs/results/run.toml.nc"
        assert written["variables"] == ["mean_temperature_weekly"]
        [summary] = data["report"]["outputs"]
        assert [v["name"] for v in summary["variables"]] == ["mean_temperature_weekly"]
        assert any("DAG built" in line for line in data["log"])

    async def test_a_failing_run_reports_its_error(self, workspace):
        path = _runnable(workspace, "fail.toml", expression="1 / 0 + temperature")
        data = await _ok(workspace, "run_pipeline", path=path)
        assert data["state"] == "failed"
        assert "ZeroDivisionError" in data["error"]

    async def test_a_slow_run_can_be_polled_and_cancelled(self, workspace):
        path = _runnable(workspace, "slow.toml", expression=SLOW)
        async with Client(build_server(workspace)) as client:
            started = (
                await client.call_tool("run_pipeline", {"path": path, "wait": 0})
            ).structured_content
            assert started is not None
            assert started["state"] == "running"
            job_id = started["job_id"]
            status = (
                await client.call_tool("job_status", {"job_id": job_id, "wait": 0.5})
            ).structured_content
            assert status is not None
            assert status["state"] == "running"
            cancelled = (
                await client.call_tool("cancel_job", {"job_id": job_id})
            ).structured_content
            assert cancelled is not None
            assert cancelled["state"] == "cancelled"

    async def test_unknown_job(self, workspace):
        message = await _error(workspace, "job_status", job_id="nope")
        assert "no job 'nope'" in message

    @pytest.mark.parametrize("job_id", ["../configs", ".", "a/b"])
    def test_job_ids_cannot_leave_the_jobs_directory(self, workspace, job_id):
        jobs = Jobs(workspace)
        jobs.dir.mkdir(parents=True)
        with pytest.raises(ValueError, match="no job"):
            jobs.status(job_id)

    def test_a_job_another_server_started_is_lost_without_a_result(self, workspace):
        jobs = Jobs(workspace)
        job_id = jobs.start(workspace / _runnable(workspace, "s.toml", SLOW))
        try:
            later = Jobs(workspace)
            assert later.status(job_id)["state"] == "lost"
        finally:
            jobs.cancel(job_id)

    def test_a_job_that_dies_without_a_result_has_failed(self, workspace):
        jobs = Jobs(workspace)
        job_id = jobs.start(workspace / _runnable(workspace, "s.toml", SLOW))
        proc = jobs._procs[job_id]
        proc.kill()
        proc.wait()
        status = jobs.status(job_id)
        assert status["state"] == "failed"
        assert "exited without a result" in status["error"]


class TestRunJob:
    """`run_job` runs in a subprocess for real, so coverage needs it in-process."""

    def test_success_writes_the_report(self, workspace, tmp_path):
        job_dir = tmp_path / "job"
        job_dir.mkdir()
        assert run_job(workspace / _runnable(workspace, "ok.toml"), job_dir) == 0
        report = json.loads((job_dir / "report.json").read_text())
        assert report["outputs"][0]["variables"][0]["name"] == "mean_temperature_weekly"
        assert "DAG built" in (job_dir / "log.txt").read_text()

    def test_catena_error_writes_its_message(self, workspace, tmp_path):
        job_dir = tmp_path / "job"
        job_dir.mkdir()
        assert run_job(workspace / "configs" / "missing.toml", job_dir) == 1
        error = json.loads((job_dir / "error.json").read_text())["error"]
        assert error.startswith("There is no config file")
        assert "Traceback" not in error

    def test_contract_error_writes_its_message(self, workspace, tmp_path):
        job_dir = tmp_path / "job"
        job_dir.mkdir()
        path = _runnable(
            workspace,
            "unit.toml",
            expression="temperature.assign_attrs(units='K')",
            units="mm",
        )
        with xra.enabled(True):
            assert run_job(workspace / path, job_dir) == 1
        error = json.loads((job_dir / "error.json").read_text())["error"]
        assert error.startswith("[derived] output 'return'")
        assert "Traceback" not in error

    def test_other_errors_carry_the_traceback(self, workspace, tmp_path):
        job_dir = tmp_path / "job"
        job_dir.mkdir()
        (workspace / "models" / "broken.py").write_text(
            "def broken(temperature):\n    return 1 / 0\n"
        )
        (workspace / "configs" / "fail.toml").write_text(
            (workspace / "configs" / "good.toml").read_text()
            + dedent(
                """\
                [[node]]
                name = "derived"
                inputs = ["temperature"]
                _import_path = "../models/broken.py"
                function = "broken"

                [outputs]
                path = "results/fail.nc"
                vars = ["derived"]
                """
            )
        )
        assert run_job(workspace / "configs" / "fail.toml", job_dir) == 1
        error = json.loads((job_dir / "error.json").read_text())["error"]
        assert error.startswith("ZeroDivisionError")
        assert "Traceback" in error

    def test_an_expression_error_writes_its_message(self, workspace, tmp_path):
        job_dir = tmp_path / "job"
        job_dir.mkdir()
        path = _runnable(workspace, "expr.toml", expression="1 / 0 + temperature")
        assert run_job(workspace / path, job_dir) == 1
        error = json.loads((job_dir / "error.json").read_text())["error"]
        assert error.startswith("[[node]] 'derived': its expression")
        assert "ZeroDivisionError: division by zero" in error
        assert "Traceback" not in error


class TestMain:
    def test_serves_the_root_over_stdio(self, tmp_path, monkeypatch):
        served = {}

        class Server:
            def run(self, transport):
                served["transport"] = transport

        def build(root):
            served["root"] = root
            return Server()

        monkeypatch.setattr(catena.mcp, "build_server", build)
        main(["--root", str(tmp_path)])
        assert served == {"root": tmp_path, "transport": "stdio"}

    def test_missing_extra_prints_an_install_hint(self, monkeypatch, capsys):
        def build(root):
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")

        monkeypatch.setattr(catena.mcp, "build_server", build)
        with pytest.raises(SystemExit):
            main([])
        assert "ukceh-catena[mcp]" in capsys.readouterr().err

    def test_other_missing_modules_propagate(self, monkeypatch):
        def build(root):
            raise ModuleNotFoundError("No module named 'zzz'", name="zzz")

        monkeypatch.setattr(catena.mcp, "build_server", build)
        with pytest.raises(ModuleNotFoundError):
            main([])
