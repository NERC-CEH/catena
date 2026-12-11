"""Tests for `units` on an input section: conversion as the input loads."""

from pathlib import Path
from textwrap import dedent

import dask.array
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from catena import DryRunError, dry_run, load_config, run
from catena.config import Config
from catena.errors import CatenaValueError
from catena.io import InputConversionError, load_inputs

MODULE = """\
from typing import Annotated
import xarray as xr
from xarray_annotated import Unit

def doubled(temperature: Annotated[xr.DataArray, Unit("degC")]) -> xr.DataArray:
    return temperature * 2
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    time = pd.date_range("2025-01-01", periods=3, freq="D")
    xr.Dataset(
        {
            "t2m": ("time", np.array([273.15, 274.15, 275.15]), {"units": "K"}),
            "tp": ("time", np.ones(3), {"units": "kg m-2 s-1"}),
            "bare": ("time", np.ones(3)),
        },
        coords={"time": time},
    ).to_netcdf(tmp_path / "in.nc")
    (tmp_path / "nodes.py").write_text(MODULE)
    return tmp_path


def _config(workspace: Path, units: str, vars_: str = '{ temperature = "t2m" }'):
    path = workspace / "config.toml"
    path.write_text(
        dedent(
            f"""\
            [nodes]
            _import_path = "nodes.py"

            [inputs]
            path = "in.nc"
            vars = {vars_}
            units = {units}

            [outputs]
            path = "out.nc"
            vars = ["doubled"]
            """
        )
    )
    return path


class TestParse:
    def test_units_reach_the_spec(self, workspace):
        parsed = load_config(_config(workspace, '{ temperature = "degC" }'))
        assert parsed.input_specs["inputs"].units == {"temperature": "degC"}

    def test_an_unknown_unit_is_refused(self, workspace):
        with pytest.raises(CatenaValueError, match="'celsius_ish'"):
            load_config(_config(workspace, '{ temperature = "celsius_ish" }'))

    def test_units_must_be_a_table(self, workspace):
        with pytest.raises(CatenaValueError, match="table of node names to units"):
            load_config(_config(workspace, '"degC"'))

    def test_an_output_section_refuses_units(self):
        config = Config(
            {"outputs": {"path": "o.nc", "vars": ["g"], "units": {"g": "mm"}}}
        )
        with pytest.raises(
            CatenaValueError, match=r"unrecognised key\(s\) \['units'\]"
        ):
            config.parse()

    def test_an_unknown_input_key_is_refused(self):
        config = Config({"inputs": {"path": "a.nc", "unit": "K"}})
        with pytest.raises(CatenaValueError, match=r"unrecognised key\(s\) \['unit'\]"):
            config.parse()


class TestLoad:
    def test_converts_lazily(self, workspace):
        parsed = load_config(_config(workspace, '{ temperature = "degC" }'))
        loaded = load_inputs(parsed.input_specs)["temperature"]
        assert isinstance(loaded.data, dask.array.Array)
        assert loaded.attrs["units"] == "degC"
        np.testing.assert_allclose(loaded.values, [0.0, 1.0, 2.0])

    def test_names_a_node_the_section_does_not_load(self, workspace):
        parsed = load_config(_config(workspace, '{ t2m = "degC" }'))
        with pytest.raises(CatenaValueError, match=r"'units' names \['t2m'\]"):
            load_inputs(parsed.input_specs)

    def test_an_incompatible_unit_points_at_a_node(self, workspace):
        parsed = load_config(
            _config(workspace, '{ rain = "mm d-1" }', '{ rain = "tp" }')
        )
        with pytest.raises(InputConversionError, match=r"\[\[node\]\]") as exc:
            load_inputs(parsed.input_specs)
        assert "cannot convert 'rain'" in str(exc.value)

    def test_a_missing_label_cannot_convert(self, workspace):
        parsed = load_config(
            _config(workspace, '{ bare = "degC" }', '{ bare = "bare" }')
        )
        with pytest.raises(InputConversionError, match="'bare'"):
            load_inputs(parsed.input_specs)


class TestPipeline:
    def test_a_converted_input_meets_its_contract(self, workspace):
        config = _config(workspace, '{ temperature = "degC" }')
        dry_run(config)
        report = run(config)
        np.testing.assert_allclose(
            report.outputs["outputs"]["doubled"].values, [0.0, 2.0, 4.0]
        )

    def test_dry_run_reports_input_conversion_failed(self, workspace):
        config = _config(workspace, '{ temperature = "mm" }')
        with pytest.raises(DryRunError) as exc:
            dry_run(config)
        kinds = {f.kind for stage in exc.value.report.failed for f in stage.errors}
        assert kinds == {"input_conversion_failed"}


def test_conversion_does_not_depend_on_checks_being_enabled(workspace):
    import xarray_annotated as xra

    parsed = load_config(_config(workspace, '{ temperature = "degC" }'))
    for enabled in (True, False):
        with xra.enabled(enabled):
            loaded = load_inputs(parsed.input_specs)["temperature"]
        np.testing.assert_allclose(loaded.values, [0.0, 1.0, 2.0])
