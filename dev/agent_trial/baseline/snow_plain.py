"""A degree-day snow model.

Precipitation falls as snow on days colder than a threshold, and the snowpack
melts in proportion to how far the day's mean air temperature is above another.
Every input and output is daily: air temperature in degC, precipitation, snowfall
and melt in mm d-1, and the snowpack in mm.
"""

import numpy as np
import xarray as xr


def sole_time_dim(da: xr.DataArray, what: str) -> str:
    """Return the name of `da`'s one datetime dimension, or raise."""
    dims = [d for d in da.dims if np.issubdtype(da[d].dtype, np.datetime64)]
    if len(dims) != 1:
        raise ValueError(f"{what} needs one time dimension; it has {dims}.")
    return str(dims[0])


def snowfall(
    precipitation: xr.DataArray,
    air_temperature: xr.DataArray,
    *,
    snow_threshold: float = 1.0,
) -> xr.DataArray:
    """Precipitation falling as snow: all of it, on days colder than the threshold.

    `precipitation` is daily, in mm d-1; `air_temperature` is the daily mean, in
    degC. Returns daily snowfall in mm d-1.
    """
    return precipitation.where(air_temperature < snow_threshold, 0.0)


def potential_melt(
    air_temperature: xr.DataArray,
    *,
    melt_factor: float = 3.0,
    melt_threshold: float = 0.0,
) -> xr.DataArray:
    """Melt the day's warmth could cause: `melt_factor` mm per degree-day.

    `air_temperature` is the daily mean, in degC. Returns daily melt in mm d-1.
    """
    return (melt_factor * (air_temperature - melt_threshold)).clip(min=0.0)


def snow_water_equivalent(
    snowfall: xr.DataArray,
    potential_melt: xr.DataArray,
) -> xr.DataArray:
    """The snowpack at the end of each day, as a depth of water in mm.

    `snowfall` and `potential_melt` are daily, in mm d-1.
    """
    dim = sole_time_dim(snowfall, "snowfall")
    gain = snowfall.transpose(dim, ...).values
    loss = potential_melt.transpose(dim, ...).values
    pack = np.zeros_like(gain)
    level = np.zeros_like(gain[0])
    for i in range(gain.shape[0]):
        level = np.maximum(level + gain[i] - loss[i], 0.0)
        pack[i] = level
    return snowfall.transpose(dim, ...).copy(data=pack)


def melt(
    snow_water_equivalent: xr.DataArray,
    snowfall: xr.DataArray,
) -> xr.DataArray:
    """Water released from the snowpack each day, in mm d-1.

    `snow_water_equivalent` is the daily snowpack in mm; `snowfall` is daily, in
    mm d-1.
    """
    dim = sole_time_dim(snowfall, "snowfall")
    before = snow_water_equivalent.shift({dim: 1}, fill_value=0.0)
    return (before + snowfall - snow_water_equivalent).clip(min=0.0)


def peak_snow_water_equivalent(snow_water_equivalent: xr.DataArray) -> xr.DataArray:
    """The deepest snowpack in each calendar year, in mm.

    `snow_water_equivalent` is the daily snowpack in mm.
    """
    dim = sole_time_dim(snow_water_equivalent, "snow_water_equivalent")
    return snow_water_equivalent.resample({dim: "YS"}).max()
