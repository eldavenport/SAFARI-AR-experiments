"""Test (user, 2026-11-30): the model's top level from ERA5 data at its own pressure.

jcm.data.era5 reads the 13-level WeatherBench2 store (top 50 hPa) and clamps above it, so the top sigma level
(0.025: 12-26 hPa) starts with the 50 hPa temperature, winds and humidity. The 18.8 h forecast-clock mode sits in the
top two levels and is present at hour 0 (LESSONS_LEARNED.md, "Forecast-clock oscillation of JCM |IVT|"). Here the top
level's T, u, v, q are replaced by ERA5 from the 37-level ARCO store (the reanalysis WeatherBench2 is regridded from;
ar_tools.era5.ARCO_ERA5), bilinear in the horizontal and linear in log p between the levels LEVELS_HPA, as
jcm.data.era5 interpolates the levels below.

    python top_level_era5.py            # fetch for T255_CASE's START into DATA_ROOT (network; a CPU node)
T255_TOP_ERA5=<file> makes t255_model use it (replace_top).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import xarray as xr

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"   # as ar_tools.era5
LEVELS_HPA = (10, 20, 30, 50)   # ERA5 levels bracketing sigma 0.025 x p_s for p_s of 400-1050 hPa, down to the WB2 top
VARIABLES = {"temperature": "temperature", "u_wind": "u_component_of_wind", "v_wind": "v_component_of_wind",
             "specific_humidity": "specific_humidity"}


def fetch(start: str, path: str) -> None:
    """ERA5 at ``start`` on LEVELS_HPA, 0.25 deg, to netCDF ``path``."""
    # chunks=None: no dask graph over the store's ~10^6 hourly chunks per variable (out of memory at 15 GB with it)
    ds = xr.open_zarr(ARCO_ERA5, storage_options={"token": "anon"}, consolidated=True, chunks=None)
    # one variable at a time: a chunk holds all 37 levels of one hour (154 MB)
    out = xr.Dataset({v: ds[v].sel(time=np.datetime64(start), level=list(LEVELS_HPA)).load()
                      for v in VARIABLES.values()})
    out.attrs["source"] = ARCO_ERA5
    out.to_netcdf(path)


def interp_log_p(values: np.ndarray, levels_pa: np.ndarray, target_pa: np.ndarray) -> np.ndarray:
    """``values`` (level, ...) on increasing pressures ``levels_pa`` -> at ``target_pa`` (...), linear in log p,
    clamped outside the levels."""
    x, xl = np.log(target_pa), np.log(np.asarray(levels_pa, float))
    i = np.clip(np.searchsorted(xl, x) - 1, 0, xl.size - 2)
    w = np.clip((x - xl[i]) / (xl[i + 1] - xl[i]), 0.0, 1.0)
    lower = np.take_along_axis(values, i[None], axis=0)[0]
    upper = np.take_along_axis(values, (i + 1)[None], axis=0)[0]
    return (1.0 - w) * lower + w * upper


def top_level_fields(path: str, lon_deg: np.ndarray, lat_deg: np.ndarray, top_pressure: np.ndarray
                     ) -> dict[str, np.ndarray]:
    """The file's fields on the model grid (lon, lat) at ``top_pressure`` (Pa, (lon, lat))."""
    ds = xr.open_dataset(path).sortby("latitude")
    ds = xr.concat([ds, ds.isel(longitude=[0]).assign_coords(longitude=[360.0])], "longitude")   # cyclic point
    on_grid = ds.interp(longitude=xr.DataArray(lon_deg, dims="lon"), latitude=xr.DataArray(lat_deg, dims="lat"))
    levels_pa = on_grid.level.values * 100.0
    if not (np.diff(levels_pa) > 0).all():
        raise ValueError("pressure levels are not increasing")
    return {name: interp_log_p(on_grid[var].transpose("level", "lon", "lat").values.astype(float), levels_pa,
                               top_pressure) for name, var in VARIABLES.items()}


def replace_top(state, coords, path: str):
    """``state`` (jcm PhysicsState, arrays (level, lon, lat), level 0 the top) with the top level from ``path``; also
    returns the old-minus-new top-level fields."""
    import jax.numpy as jnp
    import jcm.constants as c

    sigma = np.asarray(coords.vertical.centers)
    if sigma.argmin() != 0:
        raise ValueError("level 0 is not the top")
    top_p = sigma[0] * np.asarray(state.normalized_surface_pressure, float) * c.p0
    new = top_level_fields(path, np.degrees(np.asarray(coords.horizontal.longitudes)),
                           np.degrees(np.asarray(coords.horizontal.latitudes)), top_p)
    changed, diff = {}, {}
    for name, value in new.items():
        old = getattr(state, name)
        if not np.isfinite(value).all():
            raise FloatingPointError(f"non-finite {name}")
        diff[name] = np.asarray(old[0], float) - value
        changed[name] = old.at[0].set(jnp.asarray(value, old.dtype))
    return state.copy(**changed), diff


if __name__ == "__main__":
    from t255_common import START
    target = sys.argv[1] if len(sys.argv) > 1 else os.environ["T255_TOP_ERA5"]
    fetch(START, target)
    print(f"wrote {target} for {START}")
