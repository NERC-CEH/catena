"""Tests for the resample transform and the [[resample]] preset pipeline.

`[[resample]]` is a preset that desugars to fan-out `[[node]]` entries applying
`catena.transforms.resample`; there is no dedicated DAG module.
These tests cover the transform directly and end-to-end via a built driver.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xarray_annotated as xra
from xarray_annotated.temporal import Freq, check_freq

from catena.build import build_driver
from catena.config import Config
from catena.errors import CatenaValueError
from catena.transforms import resample


def _daily_da(n_days: int = 14, n_pixel: int = 1, seed: int = 0) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    return xr.DataArray(
        rng.standard_normal((n_days, n_pixel)),
        dims=("time", "pixel"),
        coords={
            "time": pd.date_range("2020-01-01", periods=n_days, freq="D"),
            "pixel": np.arange(n_pixel),
        },
    )


class TestResampleTransform:
    """The plain transform function `catena.transforms.resample`."""

    @pytest.mark.parametrize("aggfunc", ["mean", "sum"])
    def test_holes_become_nan_bins_on_a_regular_axis(self, aggfunc):
        times = pd.date_range("2025-01-01", periods=31, freq="D").append(
            pd.date_range("2026-01-01", periods=31, freq="D")
        )
        da = xr.DataArray(np.ones(62), dims=("time",), coords={"time": times})
        out = resample(da, freq="1ME", aggfunc=aggfunc)
        assert out.sizes["time"] == 13
        assert int(out.isnull().sum()) == 11
        check_freq(out, Freq("1ME"), "out")

    def test_mean_values(self):
        da = _daily_da(14, 1)
        out = resample(da, freq="7D", aggfunc="mean")
        expected = da.isel(time=slice(0, 7)).mean("time").values
        np.testing.assert_allclose(out.isel(time=0).values, expected)

    def test_sum_values(self):
        da = _daily_da(14, 1)
        out = resample(da, freq="7D", aggfunc="sum")
        expected = da.isel(time=slice(0, 7)).sum("time").values
        np.testing.assert_allclose(out.isel(time=0).values, expected)

    def test_pixel_dimension_preserved(self):
        out = resample(_daily_da(365, 4), freq="7D")
        assert "pixel" in out.dims
        assert out.sizes["pixel"] == 4

    def test_units_attr_preserved(self):
        da = _daily_da(14, 1)
        da.attrs["units"] = "g m-2 d-1"
        out = resample(da, freq="1ME", aggfunc="mean")
        assert out.attrs["units"] == "g m-2 d-1"

    def test_monthly_frequency(self):
        out = resample(_daily_da(365, 1), freq="1ME")
        assert out.sizes["time"] == 12
        assert pd.infer_freq(out.coords["time"].values) in ("ME", "MS")


class TestResampleTimeDim:
    """The time axis is detected, not assumed to be called `time`."""

    def test_time_axis_need_not_be_called_time(self):
        da = _daily_da(14, 1).rename({"time": "acquired"})
        out = resample(da, freq="7D")
        assert out.sizes["acquired"] == 2

    def test_explicit_dim_overrides_detection(self):
        da = _daily_da(14, 1).rename({"time": "acquired"})
        out = resample(da, freq="7D", dim="acquired")
        assert out.sizes["acquired"] == 2

    def test_no_time_axis_raises(self):
        da = xr.DataArray(
            np.zeros((3, 2)),
            dims=("band", "pixel"),
            coords={"band": ["r", "g", "b"], "pixel": [0, 1]},
        )
        with pytest.raises(ValueError, match="has no time dimension"):
            resample(da, freq="7D")

    def test_ambiguous_time_axis_raises(self):
        da = xr.DataArray(
            np.zeros((4, 3)),
            dims=("time", "lead_time"),
            coords={
                "time": pd.date_range("2020-01-01", periods=4, freq="D"),
                "lead_time": pd.date_range("2020-06-01", periods=3, freq="D"),
            },
        )
        with pytest.raises(ValueError, match="multiple time dimensions"):
            resample(da, freq="7D")


class TestResamplePresetPipeline:
    """[[resample]] desugars to fan-out nodes; the built driver executes them."""

    def _driver(self, entry: dict):
        parsed = Config({"resample": [entry]}).parse()
        assert parsed.modules == ["node"]  # no dedicated resample module
        return build_driver(
            parsed.modules, parsed.driver_config, node_specs=parsed.node_specs
        )

    def test_weekly_offset(self):
        dr = self._driver(
            {"vars": ["temperature"], "from": "daily", "to": "weekly", "freq": "7D"}
        )
        da = _daily_da(14, 1)
        out = dr.execute(["temperature_weekly"], inputs={"temperature_daily": da})[
            "temperature_weekly"
        ]
        expected = da.isel(time=slice(0, 7)).mean("time").values
        np.testing.assert_allclose(out.isel(time=0).values, expected)

    def test_freq_is_independent_of_the_to_label(self):
        # `to` only names the output node; `freq` alone sets the frequency.
        dr = self._driver(
            {
                "vars": ["temperature"],
                "from": "daily",
                "to": "custom",
                "freq": "1ME",
            }
        )
        out = dr.execute(
            ["temperature_custom"], inputs={"temperature_daily": _daily_da(365, 1)}
        )["temperature_custom"]
        assert out.sizes["time"] == 12

    def test_aggfunc_sum(self):
        dr = self._driver(
            {
                "vars": ["precip"],
                "from": "daily",
                "to": "weekly",
                "freq": "7D",
                "aggfunc": "sum",
            }
        )
        da = _daily_da(14, 1)
        out = dr.execute(["precip_weekly"], inputs={"precip_daily": da})[
            "precip_weekly"
        ]
        expected = da.isel(time=slice(0, 7)).sum("time").values
        np.testing.assert_allclose(out.isel(time=0).values, expected)

    def test_multiple_vars_fan_out(self):
        dr = self._driver(
            {"vars": ["a", "b"], "from": "daily", "to": "weekly", "freq": "7D"}
        )
        da = _daily_da(14, 1)
        results = dr.execute(
            ["a_weekly", "b_weekly"],
            inputs={"a_daily": da, "b_daily": da},
        )
        assert set(results) == {"a_weekly", "b_weekly"}

    def test_empty_from_reads_the_bare_name(self):
        dr = self._driver(
            {"vars": ["temperature"], "from": "", "to": "weekly", "freq": "7D"}
        )
        da = _daily_da(14, 1)
        out = dr.execute(["temperature_weekly"], inputs={"temperature": da})[
            "temperature_weekly"
        ]
        expected = da.isel(time=slice(0, 7)).mean("time").values
        np.testing.assert_allclose(out.isel(time=0).values, expected)


class TestResampleSpecValidation:
    """ResampleSpec.from_config validation."""

    def test_default_aggfunc_is_mean(self):
        from catena.config import ResampleSpec

        spec = ResampleSpec.from_config(
            {"vars": ["x"], "from": "daily", "to": "weekly", "freq": "7D"}
        )
        assert spec.aggfunc == "mean"

    def test_unsupported_aggfunc_raises(self):
        from catena.config import ResampleSpec

        with pytest.raises(ValueError, match="Unsupported aggfunc"):
            ResampleSpec.from_config(
                {
                    "vars": ["x"],
                    "from": "daily",
                    "to": "weekly",
                    "freq": "7D",
                    "aggfunc": "banana",
                }
            )

    @pytest.mark.parametrize("missing", ["vars", "from", "to", "freq"])
    def test_missing_required_key_raises(self, missing):
        from catena.config import ResampleSpec

        entry = {"vars": ["x"], "from": "daily", "to": "weekly", "freq": "7D"}
        del entry[missing]
        with pytest.raises(ValueError, match=f"missing required key.*{missing}"):
            ResampleSpec.from_config(entry)

    def test_any_direction_is_allowed_given_a_freq(self):
        # There is no table of "supported directions" any more: the labels are
        # arbitrary and `freq` says what actually happens.
        from catena.config import ResampleSpec

        spec = ResampleSpec.from_config(
            {"vars": ["x"], "from": "monthly", "to": "seasonal", "freq": "QE"}
        )
        assert (spec.source, spec.target, spec.freq) == ("monthly", "seasonal", "QE")

    def test_invalid_freq_raises(self):
        from catena.config import ResampleSpec

        with pytest.raises(CatenaValueError, match="invalid frequency 'banana'"):
            ResampleSpec.from_config(
                {"vars": ["x"], "from": "daily", "to": "weekly", "freq": "banana"}
            )

    @pytest.mark.parametrize("suffix", ["", "daily"])
    def test_from_equal_to_raises(self, suffix):
        from catena.config import ResampleSpec

        with pytest.raises(CatenaValueError, match=f"from = to = '{suffix}'"):
            ResampleSpec.from_config(
                {"vars": ["x"], "from": suffix, "to": suffix, "freq": "7D"}
            )

    def test_empty_to_writes_the_bare_name(self):
        from catena.config import ResampleSpec

        spec = ResampleSpec.from_config(
            {"vars": ["x"], "from": "hourly", "to": "", "freq": "D"}
        )
        entry = spec.node_entry()
        assert (entry["name"], entry["inputs"]) == ("{var}", ["{var}_hourly"])


def _labelled(units: str) -> xr.DataArray:
    return _daily_da(14, 1).assign_attrs(units=units)


_TWO_VARS = {
    "vars": ["temperature", "precipitation"],
    "from": "daily",
    "to": "weekly",
    "freq": "7D",
}


class TestResampleContracts:
    """What a [[resample]] declares beyond its frequency, and where it is checked."""

    def _driver(self, **contract):
        parsed = Config({"resample": [{**_TWO_VARS, **contract}]}).parse()
        return build_driver(
            parsed.modules, parsed.driver_config, node_specs=parsed.node_specs
        )

    def test_per_variable_units_are_checked_when_run(self):
        dr = self._driver(units={"temperature": "K", "precipitation": "mm"})
        inputs = {
            "temperature_daily": _labelled("K"),
            "precipitation_daily": _labelled("K"),
        }
        with xra.enabled(True):
            out = dr.execute(["temperature_weekly"], inputs=inputs)
            assert out["temperature_weekly"].attrs["units"] == "K"
            with pytest.raises(xra.units.UnitError, match="precipitation"):
                dr.execute(["precipitation_weekly"], inputs=inputs)

    def test_declared_dims_are_checked_when_run(self):
        dr = self._driver(dims=["time", "site"])
        with xra.enabled(True), pytest.raises(xra.schema.SchemaError):
            dr.execute(
                ["temperature_weekly"], inputs={"temperature_daily": _labelled("K")}
            )

    def test_declared_units_stamp_an_unlabelled_input(self):
        dr = self._driver(units="K")
        with xra.enabled(True):
            out = dr.execute(
                ["temperature_weekly"], inputs={"temperature_daily": _daily_da()}
            )
        assert out["temperature_weekly"].attrs["units"] == "K"

    def test_a_summed_rate_is_relabelled_as_declared(self):
        dr = self._driver(
            aggfunc="sum",
            units={"precipitation": "mm week-1"},
            overwrite_units={"precipitation": True},
        )
        with xra.enabled(True):
            out = dr.execute(
                ["precipitation_weekly"],
                inputs={"precipitation_daily": _labelled("mm d-1")},
            )
        assert out["precipitation_weekly"].attrs["units"] == "mm week-1"

    def test_a_kept_label_contradicting_units_still_fails(self):
        dr = self._driver(aggfunc="sum", units="mm week-1")
        with xra.enabled(True), pytest.raises(xra.units.UnitError):
            dr.execute(
                ["precipitation_weekly"],
                inputs={"precipitation_daily": _labelled("mm d-1")},
            )

    def test_undeclared_units_are_not_checked(self):
        dr = self._driver()
        with xra.enabled(True):
            dr.execute(
                ["temperature_weekly"], inputs={"temperature_daily": _daily_da()}
            )

    @pytest.mark.parametrize(
        ("extra", "match"),
        [
            ({"overwrite_units": True}, "needs a declared 'units'"),
            ({"passthrough": True}, r"unrecognised key.*passthrough"),
            ({"units": {"temperature": "K", "wind": "m s-1"}}, r"\['wind'\]"),
            ({"freq_table": {"temperature": "7D"}}, "unrecognised key"),
        ],
    )
    def test_invalid_entry_is_refused(self, extra, match):
        with pytest.raises(CatenaValueError, match=match):
            Config({"resample": [{**_TWO_VARS, **extra}]}).parse()

    @pytest.mark.parametrize(
        ("extra", "match"),
        [
            ({"units": "notaunit"}, r"^\[\[resample\]\] of"),
            ({"dtype": {"temperature": "flaot"}}, r"^\[\[resample\]\] of"),
        ],
    )
    def test_invalid_contract_value_names_the_resample(self, extra, match):
        with pytest.raises(CatenaValueError, match=match):
            Config({"resample": [{**_TWO_VARS, **extra}]}).parse()

    def test_empty_vars_is_refused(self):
        with pytest.raises(CatenaValueError, match=r"vars = \[\]"):
            Config(
                {"resample": [{"vars": [], "from": "d", "to": "w", "freq": "7D"}]}
            ).parse()

    @pytest.mark.parametrize(
        ("contract", "match"),
        [
            ({"freq": "D"}, r"unrecognised key.*freq"),
            ({"overwrite_units": "yes", "units": "K"}, "must be true or false"),
        ],
    )
    def test_spec_built_in_python_is_validated(self, contract, match):
        from catena.specs import ResampleSpec

        with pytest.raises(CatenaValueError, match=match):
            ResampleSpec(
                vars=["t"],
                source="daily",
                target="weekly",
                freq="7D",
                contract=contract,
            )
