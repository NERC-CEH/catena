"""Tests for `catena.introspect`: describing modules and data files."""

import json
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray_annotated import Coords, Declared, Dims, Dtype, Freq, Unit

from catena.errors import CatenaFileNotFoundError, CatenaValueError
from catena.introspect import (
    SCHEMA_VERSION,
    declared_dict,
    describe_dataset,
    describe_modules,
)

RECIPES = Path(__file__).parent.parent / "recipes"

HEADER = """\
from typing import Annotated
import xarray as xr
from hamilton.function_modifiers import config
from xarray_annotated import Freq, Unit
"""


@pytest.fixture
def modules(tmp_path):
    """A daily model feeding a weekly one, with settings and a variant."""
    (tmp_path / "first.py").write_text(
        '"""Wet days.\n\nMore detail that is not part of the summary.\n"""\n'
        + HEADER
        + dedent(
            '''
            def wet(
                rain: Annotated[xr.DataArray, Unit("mm d-1"), Freq("D")],
                *,
                threshold: float = 1.0,
                scale: float,
            ) -> Annotated[xr.DataArray, Unit("mm d-1"), Freq("D")]:
                """Flag wet days.

                Days above `threshold`.
                """
                return rain > threshold * scale
            '''
        )
    )
    (tmp_path / "second.py").write_text(
        HEADER
        + dedent(
            '''
            def wet_weeks(
                wet: Annotated[xr.DataArray, Unit("mm d-1"), Freq("D")],
                soil: Annotated[xr.DataArray, Unit("m")],
                mask: xr.DataArray | None = None,
            ) -> Annotated[xr.DataArray, Freq("7D")]:
                """Weekly wet fraction."""
                return wet.resample(time="7D").mean() * soil

            @config.when(method="simple")
            def runoff__simple(wet_weeks: xr.DataArray) -> xr.DataArray:
                return wet_weeks

            @config.when(method="routed")
            def runoff__routed(
                wet_weeks: xr.DataArray, slope: xr.DataArray
            ) -> xr.DataArray:
                return wet_weeks * slope

            def default_method(*, method: str = "simple") -> str:
                return method
            '''
        )
    )
    return tmp_path


@pytest.fixture
def described(modules):
    return describe_modules(["first.py", "second.py"], base=modules)


def _node(described, name):
    return next(n for n in described.nodes if n.name == name)


class TestDescribeModules:
    def test_modules_are_listed_in_order_with_their_summary(self, described):
        assert [(m.section, m.doc) for m in described.modules] == [
            ("first", "Wet days."),
            ("second", ""),
        ]

    def test_file_modules_are_not_registered(self, described):
        assert [m.registered for m in described.modules] == [False, False]
        assert described.modules[0].import_path == "first.py"

    def test_settings_record_defaults_and_their_absence(self, described):
        settings = {s.name: s for s in described.modules[0].settings}
        assert settings["threshold"].default == 1.0
        assert settings["threshold"].has_default
        assert not settings["scale"].has_default

    def test_inputs_are_classified(self, described):
        kinds = {i.name: i.kind for i in _node(described, "wet_weeks").inputs}
        assert kinds == {"wet": "node", "soil": "data", "mask": "data"}
        kinds = {i.name: i.kind for i in _node(described, "wet").inputs}
        assert kinds == {"rain": "data", "threshold": "setting", "scale": "setting"}

    def test_optional_input_is_not_required(self, described):
        required = {i.name: i.required for i in _node(described, "wet_weeks").inputs}
        assert required == {"wet": True, "soil": True, "mask": False}

    def test_contracts_are_read_off_inputs_and_outputs(self, described):
        node = _node(described, "wet_weeks")
        assert node.declared == Declared(freq=Freq("7D"))
        soil = next(i for i in node.inputs if i.name == "soil")
        assert soil.declared == Declared(unit=Unit("m"))

    def test_node_records_its_module_and_doc_summary(self, described):
        node = _node(described, "wet")
        assert (node.module, node.doc, node.function) == (
            "first",
            "Flag wet days.",
            None,
        )

    def test_data_inputs_exclude_optional_and_produced(self, described):
        assert described.data_inputs == ("rain", "soil")

    def test_terminal_nodes(self, described):
        assert "runoff" in described.terminal
        assert "wet" not in described.terminal

    def test_default_variant_is_built(self, described):
        runoff = _node(described, "runoff")
        assert [i.name for i in runoff.inputs] == ["wet_weeks"]

    def test_variants_name_what_each_value_changes(self, described):
        variants = described.modules[1].variants["method"]
        by_value = {v.value: v for v in variants}
        assert by_value["routed"].added == ("slope",)
        assert not by_value["simple"].added
        assert by_value[None].to_dict()["any_other"]

    def test_variants_belong_to_the_module_that_reads_them(self, described):
        assert described.modules[0].variants == {}

    def test_to_dict_is_json(self, described):
        data = json.loads(json.dumps(described.to_dict()))
        assert data["schema_version"] == SCHEMA_VERSION
        assert {n["name"] for n in data["nodes"]} >= {"wet", "wet_weeks"}

    def test_recipe_renamed_node_names_its_function(self):
        described = describe_modules(["nodes.py"], base=RECIPES / "flux_pipeline")
        assert _node(described, "bias").function == "compare_with_satellite"
        gpp = _node(described, "gpp")
        assert gpp.declared == Declared(unit=Unit("umol m-2 s-1"))

    def test_unknown_module_raises(self, tmp_path):
        with pytest.raises(CatenaValueError):
            describe_modules(["not a module"], base=tmp_path)


class TestDeclaredDict:
    def test_upstream_has_no_public_serialisation_yet(self):
        assert not hasattr(Declared, "to_dict"), (
            "xarray-annotated now has Declared.to_dict "
            "(jmarshrossney/xarray-annotated#51): use it in place of "
            "catena.introspect.declared_dict, and delete this test."
        )

    def test_none(self):
        assert declared_dict(None) is None

    def test_every_facet(self):
        declared = Declared(
            unit=Unit("K"),
            dims=Dims("time", "x", ordered=True),
            dtype=Dtype("float64"),
            coords=Coords("x"),
            freq=Freq("D", gaps_ok=True),
        )
        assert declared_dict(declared) == {
            "unit": "K",
            "dims": {"names": ["time", "x"], "ordered": True},
            "dtype": "float64",
            "coords": {"names": ["x"]},
            "freq": {"freq": "D", "dim": None, "gaps_ok": True},
        }


@pytest.fixture
def met_file(tmp_path):
    time = pd.date_range("2020-01-01", periods=10, freq="D")
    ds = xr.Dataset(
        {
            "tair": (
                ("time", "x"),
                np.zeros((10, 3)),
                {"units": "K", "long_name": "air temperature"},
            ),
            "elev": ("x", np.zeros(3, dtype="float32")),
        },
        coords={"time": time, "x": [0.0, 1.0, 2.0]},
    )
    path = tmp_path / "met.nc"
    ds.to_netcdf(path)
    return path


class TestDescribeDataset:
    def test_variables_from_metadata(self, met_file):
        described = describe_dataset(met_file)
        tair, elev = sorted(described.variables, key=lambda v: v.name != "tair")
        assert (tair.dims, tair.shape, tair.units) == (("time", "x"), (10, 3), "K")
        assert tair.long_name == "air temperature"
        assert (elev.dtype, elev.units) == ("float32", None)

    def test_dims_and_coords(self, met_file):
        described = describe_dataset(met_file)
        assert described.dims == {"time": 10, "x": 3}
        assert [c.name for c in described.coords] == ["time", "x"]

    def test_time_axis(self, met_file):
        [axis] = describe_dataset(met_file).time
        assert (axis.dim, axis.size, axis.freq) == ("time", 10, "D")
        assert (axis.start, axis.end) == ("2020-01-01T00:00:00", "2020-01-10T00:00:00")

    def test_vars_selects(self, met_file):
        described = describe_dataset(met_file, vars=["tair"])
        assert [v.name for v in described.variables] == ["tair"]

    def test_unknown_var_names_what_the_file_holds(self, met_file):
        with pytest.raises(CatenaValueError, match="'elev', 'tair'"):
            describe_dataset(met_file, vars=["rain"])

    def test_missing_file(self, tmp_path):
        with pytest.raises(CatenaFileNotFoundError):
            describe_dataset(tmp_path / "nope.nc")

    @pytest.mark.parametrize(
        "times",
        [
            pd.to_datetime(["2020-01-01", "2020-01-02"]),
            pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-05"]),
        ],
        ids=["short", "irregular"],
    )
    def test_freq_is_none_where_it_cannot_be_inferred(self, tmp_path, times):
        path = tmp_path / "t.nc"
        xr.Dataset({"v": ("time", np.zeros(len(times)))}, {"time": times}).to_netcdf(
            path
        )
        [axis] = describe_dataset(path).time
        assert axis.freq is None

    def test_cftime_calendar(self, tmp_path):
        times = xr.date_range(
            "2001-01-01", periods=4, freq="D", calendar="360_day", use_cftime=True
        )
        path = tmp_path / "t.nc"
        xr.Dataset({"v": ("time", np.zeros(4))}, {"time": times}).to_netcdf(path)
        [axis] = describe_dataset(path).time
        assert (axis.freq, axis.start) == ("D", "2001-01-01T00:00:00")

    def test_to_dict_is_json(self, met_file):
        data = json.loads(json.dumps(describe_dataset(met_file).to_dict()))
        assert data["schema_version"] == SCHEMA_VERSION
        assert data["time"][0]["freq"] == "D"
