"""A degree-day snow model.

Precipitation falls as snow on days colder than a threshold, and the snowpack
melts in proportion to how far the day's mean air temperature is above another.
"""

from typing import Annotated

import numpy as np
import xarray as xr
import xarray_annotated as xra
from xarray_annotated import Freq, Unit


def sole_time_dim(da: xr.DataArray, what: str) -> str:
    """Return the name of `da`'s one datetime dimension, or raise."""
    dims = [d for d in da.dims if np.issubdtype(da[d].dtype, np.datetime64)]
    if len(dims) != 1:
        raise ValueError(f"{what} needs one time dimension; it has {dims}.")
    return str(dims[0])


DailyTemperature = Annotated[xr.DataArray, Unit("degC"), Freq("D")]
DailyDepth = Annotated[xr.DataArray, Unit("mm d-1"), Freq("D")]


@xra.check_annotations
@xra.stamp_output_units(overwrite=True)
def snowfall(
    precipitation: DailyDepth,
    air_temperature: DailyTemperature,
    *,
    snow_threshold: float = 1.0,
) -> DailyDepth:
    """Precipitation falling as snow: all of it, on days colder than the threshold."""
    return precipitation.where(air_temperature < snow_threshold, 0.0)


@xra.check_annotations
@xra.stamp_output_units(overwrite=True)
def potential_melt(
    air_temperature: DailyTemperature,
    *,
    melt_factor: float = 3.0,
    melt_threshold: float = 0.0,
) -> DailyDepth:
    """Melt the day's warmth could cause: `melt_factor` mm per degree-day."""
    return (melt_factor * (air_temperature - melt_threshold)).clip(min=0.0)


@xra.check_annotations
@xra.stamp_output_units(overwrite=True)
def snow_water_equivalent(
    snowfall: DailyDepth,
    potential_melt: DailyDepth,
) -> Annotated[xr.DataArray, Unit("mm"), Freq("D")]:
    """The snowpack at the end of each day, as a depth of water."""
    dim = sole_time_dim(snowfall, "snowfall")
    gain = snowfall.transpose(dim, ...).values
    loss = potential_melt.transpose(dim, ...).values
    pack = np.zeros_like(gain)
    level = np.zeros_like(gain[0])
    for i in range(gain.shape[0]):
        level = np.maximum(level + gain[i] - loss[i], 0.0)
        pack[i] = level
    return snowfall.transpose(dim, ...).copy(data=pack)


@xra.check_annotations
@xra.stamp_output_units(overwrite=True)
def melt(
    snow_water_equivalent: Annotated[xr.DataArray, Unit("mm"), Freq("D")],
    snowfall: DailyDepth,
) -> DailyDepth:
    """Water released from the snowpack each day."""
    dim = sole_time_dim(snowfall, "snowfall")
    before = snow_water_equivalent.shift({dim: 1}, fill_value=0.0)
    return (before + snowfall - snow_water_equivalent).clip(min=0.0)


@xra.check_annotations
@xra.stamp_output_units(overwrite=True)
def peak_snow_water_equivalent(
    snow_water_equivalent: Annotated[xr.DataArray, Unit("mm"), Freq("D")],
) -> Annotated[xr.DataArray, Unit("mm"), Freq("YS")]:
    """The deepest snowpack in each calendar year."""
    dim = sole_time_dim(snow_water_equivalent, "snow_water_equivalent")
    return snow_water_equivalent.resample({dim: "YS"}).max()
