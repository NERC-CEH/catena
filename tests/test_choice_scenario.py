"""The choice scenario: one snow model, its data in four forms.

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
PAGE = Path(__file__).parents[1] / "docs/guides/configs/adapt-data-to-a-model.md"

RIGHT = ["station", "reanalysis", "hourly", "distractor"]
WRONG_BUT_VALID = ["reanalysis-wrong", "hourly-wrong", "distractor-first-try"]
CAUGHT = ["reanalysis-first-try", "hourly-first-try"]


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


def test_the_page_quotes_the_models_contracts():
    model = (SNOW / "snow.py").read_text()
    quoted = PAGE.read_text().split("```python\n", 1)[1].split("```", 1)[0]
    assert all(line in model for line in quoted.splitlines())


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
