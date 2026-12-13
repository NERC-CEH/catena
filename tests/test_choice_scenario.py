"""The choice scenario: one snow model, its data in six forms.

`docs/guides/configs/adapt-data-to-a-model.md` renders these configs, and the
agent trial's `snow-*` tasks grade against the right ones. These tests keep the
page's claims true: which configs pass the dry run, and which compute the
station's outputs.
"""

import runpy
import shutil
from pathlib import Path

import pytest
import xarray as xr
import xarray_annotated as xra

from catena import DryRunError, dry_run, run

SNOW = Path(__file__).parents[1] / "docs" / "examples" / "snow"
BASELINE = Path(__file__).parents[1] / "dev" / "agent_trial" / "baseline"

RIGHT = ["station", "reanalysis", "hourly", "distractor", "accumulation", "labels"]
WRONG_BUT_VALID = [
    "reanalysis-wrong",
    "hourly-wrong",
    "distractor-first-try",
    "accumulation-wrong",
    "labels-wrong",
]
CAUGHT = ["reanalysis-first-try", "hourly-first-try", "accumulation-first-try"]


@pytest.fixture(scope="module")
def snow(tmp_path_factory) -> Path:
    """A copy of the snow example with its data generated."""
    root = tmp_path_factory.mktemp("snow")
    shutil.copytree(
        SNOW, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("data", "results")
    )
    runpy.run_path(str(root / "make_data.py"))["write_inputs"](root / "data")
    return root


@pytest.fixture(scope="module")
def station(snow) -> dict[str, xr.Dataset]:
    with xra.enabled(True):
        return run(snow / "choice" / "station.toml").outputs


def test_every_config_is_named_here():
    names = {p.stem for p in (SNOW / "choice").glob("*.toml")}
    assert names == {*RIGHT, *WRONG_BUT_VALID, *CAUGHT}


@pytest.mark.parametrize("name", CAUGHT)
def test_a_first_try_is_caught_by_the_dry_run(snow, name):
    with xra.enabled(True), pytest.raises(DryRunError):
        dry_run(snow / "choice" / f"{name}.toml")


@pytest.mark.parametrize("name", RIGHT[1:])
def test_a_right_config_computes_the_stations_outputs(snow, station, name):
    with xra.enabled(True):
        outputs = run(snow / "choice" / f"{name}.toml").outputs
    for label, ds in station.items():
        xr.testing.assert_allclose(outputs[label], ds)


@pytest.mark.parametrize("name", WRONG_BUT_VALID)
def test_a_wrong_config_passes_the_dry_run_and_computes_otherwise(snow, station, name):
    with xra.enabled(True):
        dry_run(snow / "choice" / f"{name}.toml")
        outputs = run(snow / "choice" / f"{name}.toml").outputs
    peak = outputs["annual"]["peak_snow_water_equivalent"]
    assert not peak.equals(station["annual"]["peak_snow_water_equivalent"])


@pytest.mark.parametrize("variant", ["contracts", "plain"])
def test_a_baseline_model_computes_the_stations_outputs(snow, station, variant):
    """The agent trial's no-catena baseline gives agents these copies of snow.py."""
    path = BASELINE / f"snow_{variant}.py"
    model = runpy.run_path(str(path))
    with xr.open_dataset(snow / "data" / "station.nc") as data:
        weather = data.load()
    snowfall = model["snowfall"](weather.precipitation, weather.air_temperature)
    swe = model["snow_water_equivalent"](
        snowfall, model["potential_melt"](weather.air_temperature)
    )
    outputs = {
        "snow_water_equivalent": swe,
        "melt": model["melt"](swe, snowfall),
        "peak_snow_water_equivalent": model["peak_snow_water_equivalent"](swe),
    }
    expected = {name: da for ds in station.values() for name, da in ds.items()}
    for name, da in outputs.items():
        xr.testing.assert_allclose(
            da.drop_attrs(), expected[name].drop_attrs().transpose(*da.dims)
        )
