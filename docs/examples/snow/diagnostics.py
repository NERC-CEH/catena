"""Diagnostics of the snow model's output.

Used by the gallery's `contract_malformed` entry: `snow_days` declares its input
in "milimetre", a misspelling no unit registry knows.
"""

from typing import Annotated

import xarray as xr
from xarray_annotated import Freq, Unit

from catena.io import sole_time_dim


def snow_days(
    snow_water_equivalent: Annotated[xr.DataArray, Unit("milimetre"), Freq("D")],
    *,
    snow_day_depth: float = 1.0,
) -> Annotated[xr.DataArray, Freq("YS")]:
    """The number of days each year with a snowpack deeper than `snow_day_depth`."""
    dim = sole_time_dim(snow_water_equivalent, "snow_water_equivalent")
    deep = snow_water_equivalent > snow_day_depth
    return deep.resample({dim: "YS"}).sum()
