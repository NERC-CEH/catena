"""Generate synthetic weather data for the snow example.

Writes, under `data/` beside this file:

- `station.nc`: two winters of daily air temperature (degC), precipitation
  (mm d-1) and wind speed (m s-1) at two sites, an upland one and a valley one;
- `station_2024.nc`: the same variables for the following year;
- `reanalysis.nc`: the same two winters as a reanalysis product delivers them,
  temperature `t2m` in kelvin and precipitation `tp` as a mass flux;
- `hourly.nc`: the same two winters hourly, temperature with a daily cycle about
  the station's daily mean, and precipitation as a rate in mm h-1;
- `met.nc` and `gauge.nc`: the same two winters split across two files, air
  temperature as `tas` in one, and precipitation beside a soil temperature
  called `temperature` in the other;
- `logger.nc`: the same two winters hourly, precipitation as the amount fallen
  in each hour (mm), not a rate;
- `obs.nc`: the same two winters daily, with air temperature as `t_screen` and
  soil temperature as `t_10`, labelled only "temperature (screen)" and
  "temperature (10 cm)".

Every file but `station_2024.nc` holds the station's weather, in another form, so
a correct pipeline on any of them computes the same snowpack.
The series are deterministic, so the example's outputs are reproducible.
"""

from pathlib import Path

import numpy as np
import xarray as xr

DATA_DIR = Path(__file__).parent / "data"
SEED = 20221001
# Integer ids: a string coordinate trips a netCDF4 crash when a file is reopened
# in one process (Unidata/netcdf4-python#1444), as the docs build does.
SITES = [1, 2]


def _weather(start: str, end: str, seed: int) -> xr.Dataset:
    """Daily weather at each site: a seasonal cycle plus day-to-day noise."""
    rng = np.random.default_rng(seed)
    time = np.arange(start, end, dtype="datetime64[D]").astype("datetime64[ns]")
    day = np.arange(time.size)
    # Coldest in mid-January; site 1, in the uplands, runs four degrees colder.
    season = -np.cos(2 * np.pi * (day - 106) / 365.25)
    offset = np.array([-4.0, 0.0])
    tair = (
        4.0 + 9.0 * season[:, None] + offset + rng.normal(0, 3, (time.size, 2))
    ).round(2)
    wet = rng.random((time.size, 2)) < 0.45
    precipitation = np.where(wet, rng.gamma(1.2, 5.0, (time.size, 2)), 0.0).round(2)
    wind = rng.gamma(2.0, 2.5, (time.size, 2)).round(2)
    coords = {"time": time, "site": SITES}
    dims = ("time", "site")
    return xr.Dataset(
        {
            "air_temperature": (
                dims,
                tair,
                {"units": "degC", "long_name": "daily mean air temperature"},
            ),
            "precipitation": (
                dims,
                precipitation,
                {"units": "mm d-1", "long_name": "daily total precipitation"},
            ),
            "wind_speed": (
                dims,
                wind,
                {"units": "m s-1", "long_name": "daily mean wind speed"},
            ),
        },
        coords=coords,
    )


def _hourly(daily: xr.Dataset, seed: int) -> xr.Dataset:
    """`daily` spread over the hours of each day, keeping each day's mean and total.

    Temperature swings about the daily mean, warmest at 15:00; a cosine sampled
    at whole hours sums to zero over a day, so the daily mean is unchanged.
    Each wet day's rain falls at a constant rate over a random stretch of hours.
    """
    rng = np.random.default_rng(seed)
    days, sites = daily.sizes["time"], daily.sizes["site"]
    hour = np.arange(24)
    cycle = 4.0 * np.cos(2 * np.pi * (hour - 15) / 24)
    tair = daily.air_temperature.values[:, None, :] + cycle[None, :, None]
    start = rng.integers(0, 24, (days, sites))
    length = rng.integers(2, 13, (days, sites))
    offset = (hour[None, :, None] - start[:, None, :]) % 24
    raining = offset < length[:, None, :]
    rate = daily.precipitation.values / length
    precipitation = np.where(raining, rate[:, None, :], 0.0)
    time = (daily.time.values[:, None] + hour * np.timedelta64(1, "h")).ravel()
    dims = ("time", "site")
    return xr.Dataset(
        {
            "air_temperature": (
                dims,
                tair.reshape(days * 24, sites),
                {"units": "degC", "long_name": "air temperature"},
            ),
            "precipitation": (
                dims,
                precipitation.reshape(days * 24, sites),
                {"units": "mm h-1", "long_name": "precipitation rate"},
            ),
        },
        coords={"time": time, "site": daily.site.values},
    )


def _soil_temperature(daily: xr.Dataset) -> xr.DataArray:
    """Soil temperature at 10 cm: the air's seasonal cycle, damped and lagged."""
    smooth = daily.air_temperature.rolling(time=30, min_periods=1).mean()
    return (
        (7.0 + 0.4 * (smooth - 4.0))
        .round(2)
        .assign_attrs(units="degC", long_name="soil temperature at 10 cm depth")
    )


def write_inputs(data_dir: Path = DATA_DIR) -> list[Path]:
    """Write the example's data files, returning their paths."""
    data_dir.mkdir(parents=True, exist_ok=True)
    station = _weather("2022-10-01", "2024-10-01", SEED)
    later = _weather("2024-10-01", "2025-10-01", SEED + 1)
    reanalysis = xr.Dataset(
        {
            "t2m": (
                station.air_temperature.dims,
                (station.air_temperature + 273.15).values,
                {"units": "K", "long_name": "2 metre temperature"},
            ),
            "tp": (
                station.precipitation.dims,
                (station.precipitation / 86400.0).values,
                {"units": "kg m-2 s-1", "long_name": "total precipitation rate"},
            ),
        },
        coords=station.coords,
    )
    met = xr.Dataset(
        {
            "tas": station.air_temperature.assign_attrs(
                long_name="near-surface air temperature, daily mean"
            ),
            "wind_speed": station.wind_speed,
        }
    )
    gauge = xr.Dataset(
        {
            "precipitation": station.precipitation,
            "temperature": _soil_temperature(station),
        }
    )
    hourly = _hourly(station, SEED + 2)
    # An hour's amount in mm equals its rate in mm h-1, so only the labels change.
    logger = hourly.assign(
        precipitation=hourly.precipitation.assign_attrs(
            units="mm", long_name="precipitation amount in the hour"
        )
    )
    obs = xr.Dataset(
        {
            "t_screen": station.air_temperature.assign_attrs(
                long_name="temperature (screen)"
            ),
            "t_10": _soil_temperature(station).assign_attrs(
                long_name="temperature (10 cm)"
            ),
            "precipitation": station.precipitation,
        }
    )
    paths = []
    for name, ds in [
        ("station", station),
        ("station_2024", later),
        ("reanalysis", reanalysis),
        ("hourly", hourly),
        ("met", met),
        ("gauge", gauge),
        ("logger", logger),
        ("obs", obs),
    ]:
        path = data_dir / f"{name}.nc"
        ds.to_netcdf(path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for path in write_inputs():
        print(path)
