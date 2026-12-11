"""Tests for the before-compute wiring check (`catena.wiring_check`)."""

import sys
import types

import pytest
import xarray as xr
from hamilton import driver
from hamilton.settings import ENABLE_POWER_USER_MODE

import catena
from catena.errors import CatenaValueError
from catena.wiring_check import (
    WiringWarning,
    check_wiring,
    shadowed_inputs,
    unused_inputs,
)


def _da():
    return xr.DataArray([1.0])


@pytest.fixture
def register():
    """Build Hamilton-scannable modules from functions and clean up afterwards."""
    names: list[str] = []

    def _make(name: str, *funcs) -> types.ModuleType:
        mod = types.ModuleType(name)
        for fn in funcs:
            fn.__module__ = name
            setattr(mod, fn.__name__, fn)
        sys.modules[name] = mod
        names.append(name)
        return mod

    yield _make

    for name in names:
        sys.modules.pop(name, None)


def _build(*mods) -> driver.Driver:
    return (
        driver.Builder()
        .with_modules(*mods)
        .with_config({ENABLE_POWER_USER_MODE: True})
        .build()
    )


def _consumer_module(register):
    """A node `out` requiring external input `x`."""

    def out(x: xr.DataArray) -> xr.DataArray:
        return x

    return _build(register("wire_mod", out))


class TestUnbound:
    def test_missing_required_input_raises(self, register):
        dr = _consumer_module(register)
        with pytest.raises(ValueError, match="required input 'x'"):
            check_wiring(dr, ["out"], {})

    def test_present_input_passes(self, register):
        dr = _consumer_module(register)
        check_wiring(dr, ["out"], {"x": _da()})

    def test_optional_input_not_flagged(self, register):
        """An external input with a default value is optional, not unbound."""

        def out(x: xr.DataArray, y: xr.DataArray = None) -> xr.DataArray:  # type: ignore[assignment]
            return x if y is None else x + y

        dr = _build(register("wire_opt", out))
        # y is not loaded, but it has a default, so this must not raise.
        check_wiring(dr, ["out"], {"x": _da()})

    def test_config_value_binds_a_required_input(self, register):
        def out(x: xr.DataArray, scale: float) -> xr.DataArray:
            return x * scale

        mod = register("wire_cfg", out)
        dr = driver.Builder().with_modules(mod).with_config({"scale": 3.0}).build()
        check_wiring(dr, ["out"], {"x": _da()})

    def test_config_scalar_reaches_a_node_expression(self, tmp_path):
        """A `[[node]]` may consume a scalar set in a module section (issue #7)."""
        xr.Dataset(
            {"source": ("time", [1.0, 1.0, 1.0])}, coords={"time": [0, 1, 2]}
        ).to_netcdf(tmp_path / "in.nc")
        (tmp_path / "mymodel.py").write_text(
            "import xarray as xr\n\n\n"
            "def doubled(source: xr.DataArray) -> xr.DataArray:\n"
            "    return source * 2\n"
        )
        config = tmp_path / "config.toml"
        config.write_text(
            """\
[mymodel]
_import_path = "mymodel.py"
scale = 3.0

[inputs.daily]
path = "in.nc"
vars = ["source"]
suffix = ""

[[node]]
name = "scaled"
inputs = ["doubled", "scale"]
expression = "doubled * scale"
units = "1"

[outputs.daily]
path = "out.nc"
vars = ["scaled"]
suffix = ""
"""
        )
        catena.dry_run(config)
        report = catena.run(config)
        assert report.outputs["daily"]["scaled"].values.tolist() == [6.0, 6.0, 6.0]


class TestUnknownTarget:
    def test_unknown_target_is_a_catena_error(self, register):
        dr = _consumer_module(register)
        with pytest.raises(CatenaValueError, match=r"requested node\(s\) \['outt'\]"):
            check_wiring(dr, ["out", "outt"], {"x": _da()})


class TestUnused:
    def test_unused_input_warns(self, register):
        dr = _consumer_module(register)
        with pytest.warns(WiringWarning, match="consumed by no node"):
            check_wiring(dr, ["out"], {"x": _da(), "stray": _da()})

    def test_clean_wiring_is_silent(self, register):
        import warnings

        dr = _consumer_module(register)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_wiring(dr, ["out"], {"x": _da()})


class TestShadowed:
    def test_an_input_named_like_a_computed_node_is_refused(self, register):
        dr = _consumer_module(register)
        with pytest.raises(CatenaValueError, match="loaded input 'out' has the name"):
            check_wiring(dr, ["out"], {"x": _da(), "out": _da()})

    def test_a_shadowed_input_is_not_also_unused(self, register):
        dr = _consumer_module(register)
        assert unused_inputs(dr, ["out"], {"x": _da(), "out": _da()}) == []
        assert shadowed_inputs(dr, {"x": _da(), "out": _da()}) == ["out"]


class TestUnboundMessage:
    def test_names_the_consuming_node_and_is_a_catena_error(self, register):
        dr = _consumer_module(register)
        with pytest.raises(
            CatenaValueError, match="required input 'x' of out is neither loaded"
        ):
            check_wiring(dr, ["out"], {})
