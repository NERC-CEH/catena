"""Generate synthetic weather data for the snow example.

Writes, under `data/` beside this file:

- `station.nc`: two winters of daily air temperature (degC), precipitation
  (mm d-1) and wind speed (m s-1) at two sites, an upland one and a valley one;
- `station_2024.nc`: the same variables for the following year;
- `reanalysis.nc`: the same two winters as a reanalysis product delivers them,
  temperature `t2m` in kelvin and precipitation `tp` as a mass flux.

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
    paths = []
    for name, ds in [
        ("station", station),
        ("station_2024", later),
        ("reanalysis", reanalysis),
    ]:
        path = data_dir / f"{name}.nc"
        ds.to_netcdf(path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for path in write_inputs():
        print(path)
