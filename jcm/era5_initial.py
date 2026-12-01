"""The atmosphere's initial state from the 37-level ERA5 store (user, 2026-11-30).

jcm.data.era5.initial_state reads WeatherBench2's 13-level store, whose top is 50 hPa, and clamps above it. SPEEDY's
top level (sigma 0.025, 13-26 hPa) then starts with the 50 hPa temperature and winds (15 K too cold and 22 m s-1 too
westerly at the equator in the test case), which starts a zonally symmetric oscillation that reaches |IVT|
(LESSONS_LEARNED.md, "Forecast-clock oscillation of JCM |IVT|"). Here the state is built from ERA5's own 37 pressure
levels (1-1000 hPa; the ARCO store that WeatherBench2 is regridded from), with jcm's interpolation unchanged
(jcm.data.era5._to_model_grid: bilinear in the horizontal, linear in log p to the model levels, surface pressure as
analysed).

Horizontal: the 0.25-deg fields are first averaged to 0.5 deg, the spacing nearest the T255 grid's 0.47 deg, with
trapezoid weights [1/2, 1, 1/2]/2 in latitude and longitude (the mean of the bilinear interpolant over each
0.5 x 0.5 deg cell, cos-latitude variation within a cell neglected; as ar_tools.era5 for 1 deg), so the bilinear
sampling does not alias the 0.25-deg scales.

    fetch(coords, start, path)       # network; prefetch_02_t255_data.py: era5_initial
    initial_state(path)              # the PhysicsState, from the file (T255_ERA5_INITIAL_FILE, data_paths.sh)
"""
from __future__ import annotations

import pathlib

import numpy as np
import xarray as xr

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"   # as ar_tools.era5
# jcm.data.era5's short names (its _RENAME) for the variables its initial_state reads
LEVEL_VARIABLES = {"u": "u_component_of_wind", "v": "v_component_of_wind", "T": "temperature",
                   "q": "specific_humidity", "z": "geopotential"}
SURFACE_PRESSURE = "surface_pressure"
FACTOR = 2                                          # 0.25 deg -> 0.5 deg
WEIGHTS = np.array([0.5, 1.0, 0.5]) / FACTOR        # trapezoid over one coarse cell


def coarsen(x: np.ndarray) -> np.ndarray:
    """(..., n_lat, n_lon) global field with both poles, longitude cyclic -> every FACTOR-th point, each the
    trapezoid mean over its coarse cell (latitude rows beyond a pole repeat the pole row)."""
    half = len(WEIGHTS) // 2
    lon = sum(w * np.roll(x, half - k, axis=-1)[..., ::FACTOR] for k, w in enumerate(WEIGHTS))
    padded = np.concatenate([lon[..., :1, :]] * half + [lon] + [lon[..., -1:, :]] * half, axis=-2)
    return sum(w * padded[..., k:k + x.shape[-2], :][..., ::FACTOR, :] for k, w in enumerate(WEIGHTS))


def fetch(coords, start: str, path: str | pathlib.Path) -> None:
    """ERA5 at ``start`` on the model grid and levels, to netCDF ``path`` (variables u, v, T, q, z (lev, lon, lat) and
    sp (lon, lat), as jcm.data.era5's cache)."""
    from jcm.data.era5 import _to_model_grid

    # chunks=None: no dask graph over the store's ~10^6 hourly chunks per variable (out of memory at 15 GB with it)
    ds = xr.open_zarr(ARCO_ERA5, storage_options={"token": "anon"}, consolidated=True, chunks=None)
    at = ds.sel(time=np.datetime64(start))
    if not (np.diff(at.latitude.values) < 0).all() or at.latitude.size % FACTOR != 1:
        raise ValueError("expected latitude from +90 to -90 including both poles")
    lat, lon = at.latitude.values[::FACTOR][::-1], at.longitude.values[::FACTOR]
    data = {}
    for short, name in LEVEL_VARIABLES.items():      # one variable at a time: 154 MB each
        data[short] = (("time", "level", "lat", "lon"), coarsen(at[name].values.astype(np.float64))[None, :, ::-1])
    data["sp"] = (("time", "lat", "lon"), coarsen(at[SURFACE_PRESSURE].values.astype(np.float64))[None, ::-1])
    coarse = xr.Dataset(data, coords=dict(time=[np.datetime64(start, "ns")], level=at.level.values, lat=lat, lon=lon))
    out = _to_model_grid(coarse, coords, tuple(LEVEL_VARIABLES)).isel(time=0)
    for name in out.data_vars:
        if not np.isfinite(out[name].values).all():
            raise FloatingPointError(f"non-finite {name}")
    out.attrs.update(source=ARCO_ERA5, start=str(start), horizontal="0.25 deg averaged to 0.5 deg, then bilinear",
                     vertical="linear in log p from 37 pressure levels")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    out.to_netcdf(tmp)
    tmp.replace(path)


def initial_state(path: str | pathlib.Path):
    """The jcm PhysicsState held in ``path`` (jcm.data.era5.initial_state's construction)."""
    import jax.numpy as jnp
    import jcm.constants as c
    from jcm.physics_interface import PhysicsState

    with xr.open_dataset(path) as ds:
        at = ds.load()
    return PhysicsState(
        u_wind=jnp.asarray(at["u"].values), v_wind=jnp.asarray(at["v"].values),
        temperature=jnp.asarray(at["T"].values), specific_humidity=jnp.asarray(at["q"].values),
        geopotential=jnp.asarray(at["z"].values),
        normalized_surface_pressure=jnp.asarray(at["sp"].values) / c.p0)
