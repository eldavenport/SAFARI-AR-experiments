#!/usr/bin/env python
"""Download every input of ``run_02_t255_veros_ar_sensitivity.py`` so the GPU job needs no network.

CPU only: this performs the run's data-reading calls (notebook cells 4 and 6) with the same
arguments, which fills the caches the run reads, and saves the ERA5 fields the run compares
the forecast with; it builds no model and takes no step.

    python prefetch_02_t255_data.py            # download (network)
    python prefetch_02_t255_data.py --check    # verify, with the Hugging Face hub forced offline

Cache locations come from the environment (``data_paths.sh``):
HF_HOME, JCM_ERA5_CACHE, VEROS_ASSET_DIR, T255_ERA5_SST_FILE, T255_ERA5_ATMOS_FILE,
T255_ERA5_PRECIP_FILE, T255_GLORYS_FILE.

The GLORYS download needs a Copernicus Marine account. Credentials are never read here: the
toolbox finds them itself, from ``copernicusmarine login`` (stored under ~/.copernicusmarine) or
from COPERNICUSMARINE_SERVICE_USERNAME / COPERNICUSMARINE_SERVICE_PASSWORD, which
prefetch_02_t255.sbatch sources from ~/.copernicusmarine_env if that file exists.
"""

import argparse
import os
import pathlib
import sys
import time

from t255_common import DAYS, START   # the run's dates; the ERA5 cache key includes the date
# GLORYS is daily: its start is 00 UTC of START's date (a T255_EXPERIMENT=lead120 START carries an hour).
OCEAN_DATE = START[:10]

# The HF mirror files include the truncation in their paths (the run's get_speedy_coords call).
SPECTRAL_TRUNCATION = 255
WB2_SST_STORE = ("gs://weatherbench2/datasets/era5/"
                 "1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr")   # notebook cell 6


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def jcm_inputs(check: bool) -> None:
    """Terrain, surface forcing bundle and ERA5 initial state at T255 (notebook cell 4)."""
    import numpy as np

    from jcm.data import era5
    from jcm.data.remote import fetch
    from jcm.forcing import ForcingData
    from jcm.initial_states import era5_state
    from jcm.physics.speedy.speedy_coords import get_speedy_coords
    from jcm.terrain import TerrainData

    coords = get_speedy_coords(spectral_truncation=SPECTRAL_TRUNCATION)
    log(f"coords: nodal shape {coords.nodal_shape}")

    terrain_file = fetch("bundles/t255/terrain.nc")
    TerrainData.from_coords(coords, terrain_file=terrain_file, interpolate=True)
    log(f"terrain: {terrain_file}")

    ForcingData.from_bundles(coords, surface="pd")
    log("surface forcing bundle (pd): resolved")

    # era5_state reads the day's window through dataset_on_model_grid with these variables
    # (jcm/data/era5.py: initial_state); the cache file name is derived the same way.
    cached = era5.cache_dir() / era5._window_key(coords, START, START, "6h", ("u", "v", "T", "q", "z"))
    if check and not cached.exists():
        raise FileNotFoundError(f"ERA5 initial state not cached: {cached}")
    state = era5_state(coords, START)
    if not np.all(np.isfinite(np.asarray(state.temperature))):
        raise ValueError("ERA5 initial state has non-finite temperature")
    log(f"ERA5 initial state: {cached}")


def era5_sst(check: bool) -> None:
    """ERA5 SST at 00 UTC on the start date: the exact slice notebook cell 6 reads."""
    import numpy as np
    import xarray as xr

    path = pathlib.Path(os.environ["T255_ERA5_SST_FILE"])
    if not check:
        sst = xr.open_zarr(WB2_SST_STORE, storage_options={"token": "anon"})[
            "sea_surface_temperature"].sel(time=np.datetime64(OCEAN_DATE)).load()   # 00 UTC, as named
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.nc")
        sst.to_netcdf(tmp)
        tmp.replace(path)
    with xr.open_dataarray(path) as sst:
        log(f"ERA5 SST: {path} {dict(sst.sizes)}, {int(sst.notnull().sum())} ocean points")


def era5_verification(check: bool) -> None:
    """ERA5 fields the forecast is compared with, days 1-DAYS (START .. START + DAYS - 1).

    * q, u, v and p_s, 6-hourly, regridded to the T255 grid and sigma levels by
      ``jcm.data.era5.dataset_on_model_grid`` (the initial state's regridding). Saved to an
      explicit file rather than jcm's cache, whose key hashes the float64 coordinates and so
      differs between CPU types (LESSONS_LEARNED.md, 2026-10-08).
    * ``total_precipitation_6hr`` (m) from the WB2 1-degree store, every accumulation ending
      in (START 00 UTC, START + DAYS 00 UTC].
    """
    import numpy as np
    import xarray as xr

    start = np.datetime64(START)
    last_day = str(start + np.timedelta64(DAYS - 1, "D"))
    atmos = pathlib.Path(os.environ["T255_ERA5_ATMOS_FILE"])
    precip = pathlib.Path(os.environ["T255_ERA5_PRECIP_FILE"])
    if not check:
        from jcm.data import era5
        from jcm.physics.speedy.speedy_coords import get_speedy_coords

        coords = get_speedy_coords(spectral_truncation=SPECTRAL_TRUNCATION)
        ds = era5.dataset_on_model_grid(coords, START, last_day, freq="6h", variables=("u", "v", "q"), cache=False)
        atmos.parent.mkdir(parents=True, exist_ok=True)
        tmp = atmos.with_suffix(".tmp.nc")
        ds.to_netcdf(tmp)
        tmp.replace(atmos)

        store = xr.open_zarr(WB2_SST_STORE, storage_options={"token": "anon"})
        first, last = start + np.timedelta64(6, "h"), start + np.timedelta64(DAYS, "D")
        tp6 = store["total_precipitation_6hr"].sel(time=slice(first - np.timedelta64(18, "h"), last)).load()
        tp24 = store["total_precipitation_24hr"].sel(time=slice(first + np.timedelta64(18, "h"), last)).load()
        # Accumulation convention. ERA5 accumulations end at the validity time (ECMWF, "ERA5: data
        # documentation", Copernicus Knowledge Base, section on accumulated parameters [citation to
        # confirm]). The store's attrs do not say, so test it: WB2's 24-h totals must match the sum of
        # the four 6-h totals ending at t-18 h .. t better than the four starting at t.
        trailing = tp6.rolling(time=4).sum().sel(time=tp24.time)
        leading = tp6.rolling(time=4).sum().shift(time=-3).sel(time=tp24.time)
        err_trailing = float(abs(trailing - tp24).max() / abs(tp24).max())
        err_leading = float(abs(leading - tp24).max() / abs(tp24).max())
        log(f"WB2 tp24 vs sum of tp6: max relative error {err_trailing:.2e} (ending at t), "
            f"{err_leading:.2e} (starting at t)")
        if not err_trailing < err_leading:
            raise ValueError("WB2 total_precipitation_6hr is not accumulated over the 6 h ending at its time stamp")
        tmp = precip.with_suffix(".tmp.nc")
        tp6.sel(time=slice(first, last)).to_netcdf(tmp)
        tmp.replace(precip)
    with xr.open_dataset(atmos) as ds:
        log(f"ERA5 atmosphere: {atmos} {dict(ds.sizes)}, {str(ds.time.values[0])[:13]} .. {str(ds.time.values[-1])[:13]}")
        if ds.time.size != 4 * DAYS:
            raise ValueError(f"expected {4 * DAYS} 6-hourly samples, got {ds.time.size}")
    with xr.open_dataarray(precip) as tp:
        log(f"ERA5 precipitation: {precip} {dict(tp.sizes)}, {str(tp.time.values[0])[:13]} .. {str(tp.time.values[-1])[:13]}")
        if tp.time.size != 4 * DAYS:
            raise ValueError(f"expected {4 * DAYS} 6-hourly accumulations, got {tp.time.size}")


def veros_climatology(check: bool) -> None:
    """Veros global_1deg climatology asset (notebook cell 6), MD5-verified by Veros on download."""
    asset_dir = pathlib.Path(os.environ["VEROS_ASSET_DIR"])
    asset_dir.mkdir(parents=True, exist_ok=True)
    from jem.components.veros.setups.global_latlon import CLIMATOLOGY_ASSET, climatology_file

    # Veros stores each asset under ASSET_DIRECTORY/<asset_id> (veros/tools/assets.py:112);
    # the asset id "global_1deg" is the one climatology_file() passes (global_latlon.py:128).
    path = asset_dir / "global_1deg" / pathlib.Path(CLIMATOLOGY_ASSET["forcing"]["url"]).name
    if check and not path.is_file():
        raise FileNotFoundError(f"Veros climatology not cached: {path}")
    log(f"Veros climatology: {climatology_file()}")


def open_glorys(days: list[str], **lat_range):
    """The first GLORYS dataset (``glorys_initial.GLORYS_DATASETS``) whose daily means cover ``days``,
    lazily opened with ``GLORYS_VARIABLES``; ``lat_range`` is passed to the toolbox. Returns (id, dataset).
    Shared with ``legoesm/ar_sensitivity/prefetch_lego_ar.py``."""
    from glorys_initial import GLORYS_DATASETS, GLORYS_SURFACE_VARIABLES, GLORYS_VARIABLES
    try:
        import copernicusmarine
    except ImportError as error:
        raise ImportError("copernicusmarine is not installed in this env: re-run setup_env.sh") from error
    errors = []
    for dataset_id in GLORYS_DATASETS:
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=dataset_id, variables=[*GLORYS_VARIABLES.values(), *GLORYS_SURFACE_VARIABLES.values()],
                start_datetime=f"{days[0]}T00:00:00", end_datetime=f"{days[-1]}T23:59:59", **lat_range)
        except Exception as error:   # the toolbox raises its own types for unknown ids / out-of-range dates
            errors.append(f"{dataset_id}: {type(error).__name__}: {error}")
            continue
        dates = ds.time.values.astype("datetime64[D]").astype(str)
        if sorted(dates) == list(days):
            return dataset_id, ds
        errors.append(f"{dataset_id}: time axis {list(dates)} does not hold {days}")
    raise RuntimeError("no GLORYS dataset covers " + ", ".join(days) + " (check the ids with "
                       "`copernicusmarine describe --contains GLOBAL_MULTIYEAR_PHY_001_030`):\n  "
                       + "\n  ".join(errors))


def glorys_initial_state(check: bool) -> None:
    """GLORYS12V1 T, S, u, v at the start, on the Veros grid and layers (glorys_initial.py).

    The run starts at 00 UTC on OCEAN_DATE, midway between the daily means of the day before and of
    OCEAN_DATE (each the mean over its calendar day, centred at 12 UTC). Their average is the linear
    interpolation in time to the start. u and v are saved for a later run; the current run reads
    only T and S (t255_common.OCEAN_INITIAL). The 1/12-degree fields (~1.8 GB per variable and
    day, float32) are reduced to one degree here and not kept.
    """
    import numpy as np
    import xarray as xr

    from glorys_initial import (GLORYS_SURFACE_VARIABLES, GLORYS_VARIABLES, STAGGER, regrid_surface_to_veros,
                                regrid_to_veros, snap_axis)
    from jem.components.veros.setups.global_latlon import GLOBAL_LATLON_LAYER_CENTRES, climatology_file

    path = pathlib.Path(os.environ["T255_GLORYS_FILE"])
    with xr.open_dataset(climatology_file()) as clim:
        olon, olat = clim.xt.to_numpy().astype(float), clim.yt.to_numpy().astype(float)
    layers = np.asarray(GLOBAL_LATLON_LAYER_CENTRES, float)
    days = [str(np.datetime64(OCEAN_DATE) - np.timedelta64(1, "D")), OCEAN_DATE]
    if not check:
        # Latitude margin: Veros' cells reach 80S/80N (yt = 79.5 +/- 0.5); one GLORYS cell more on each side.
        dataset_id, ds = open_glorys(days, minimum_latitude=float(olat[0] - 0.5 - 1 / 12),
                                     maximum_latitude=float(olat[-1] + 0.5 + 1 / 12))
        log(f"GLORYS: {dataset_id}, time labels {[str(t) for t in ds.time.values]}, attrs {dict(ds.time.attrs)}")
        # Stored as float32: snap to the exact 1/12-degree points before building cell bounds (snap_axis).
        src_lon, src_lat = snap_axis(ds.longitude.to_numpy()), snap_axis(ds.latitude.to_numpy())
        src_depth = ds.depth.to_numpy().astype(float)
        out = {}
        for name, variable in GLORYS_VARIABLES.items():
            t0 = time.time()
            field = ds[variable].transpose("time", "depth", "latitude", "longitude").mean("time").to_numpy()
            log(f"GLORYS {variable}: {field.shape} loaded in {time.time() - t0:.0f} s; units {ds[variable].attrs.get('units')}")
            regridded = regrid_to_veros(field, src_lon, src_lat, src_depth, olon, olat, layers, STAGGER[name])
            dims = ("x", "y", "z")
            out[name] = xr.DataArray(regridded["values"], dims=dims, attrs=dict(
                ds[variable].attrs, glorys_variable=variable, veros_point=STAGGER[name]))
            out[f"filled_{name}"] = xr.DataArray(regridded["filled"], dims=dims[:2], attrs=dict(
                description="column had no GLORYS water; values copied from the nearest column that had"))
            out[f"wet_fraction_{name}"] = xr.DataArray(regridded["wet_fraction"], dims=dims[:2], attrs=dict(
                description="GLORYS wet area fraction of the surface box"))
            del field
        for name, variable in GLORYS_SURFACE_VARIABLES.items():
            field = ds[variable].transpose("time", "latitude", "longitude").mean("time").to_numpy()
            regridded = regrid_surface_to_veros(field, src_lon, src_lat, olon, olat)
            out[name] = xr.DataArray(regridded["values"], dims=("x", "y"), attrs=dict(
                ds[variable].attrs, glorys_variable=variable, veros_point="T"))
            log(f"GLORYS {variable}: {field.shape}; units {ds[variable].attrs.get('units')}")
        result = xr.Dataset(out, coords=dict(xt=("x", olon), yt=("y", olat), zt=("z", layers)), attrs=dict(
            source=f"CMEMS GLOBAL_MULTIYEAR_PHY_001_030, dataset {dataset_id}",
            days_averaged=", ".join(days),
            valid_time=f"{OCEAN_DATE}T00:00 (mean of the two daily means)",
            method="glorys_initial.regrid_to_veros: area average over 1-degree boxes centred on Veros T/U/V "
                   "points, linear in depth onto the Veros layer centres, nearest-column fill",
            depth_note="zt: Veros T-point depths (m, positive down, surface first)"))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.nc")
        result.to_netcdf(tmp)
        tmp.replace(path)

    with xr.open_dataset(path) as ds:
        if not (np.allclose(ds.xt, olon) and np.allclose(ds.yt, olat) and np.allclose(ds.zt, layers)):
            raise ValueError(f"{path} is not on the Veros grid and layers: re-run the prefetch")
        if ds.attrs.get("valid_time", "")[:10] != OCEAN_DATE:
            raise ValueError(f"{path} is valid at {ds.attrs.get('valid_time')}, not {OCEAN_DATE}: re-run the prefetch")
        for name in [*GLORYS_VARIABLES, *GLORYS_SURFACE_VARIABLES]:
            if not np.isfinite(ds[name]).all():
                raise ValueError(f"{path}: {name} has non-finite values")
        t, s = ds.temperature.to_numpy(), ds.salinity.to_numpy()
        log(f"GLORYS on Veros grid: {path}; T {t.min():.2f}..{t.max():.2f} degC, S {s.min():.2f}..{s.max():.2f}, "
            f"|u| max {abs(ds.u).max().item():.2f} m/s, |v| max {abs(ds.v).max().item():.2f} m/s; "
            f"{int(ds.filled_temperature.sum())} T columns filled from neighbours")
        if s.min() < 0.0:   # Veros refuses negative salinity (veros/core/numerics.py:306-307)
            raise ValueError(f"{path}: negative salinity")

        # Offline mismatch check against ERA5 SST: the atmosphere's initial state was produced over
        # ERA5's SST, and the run now gives it GLORYS' 5 m temperature (Veros' top T point).
        from t255_common import UPPER_OCEAN_BOXES, in_box
        era5 = xr.open_dataarray(os.environ["T255_ERA5_SST_FILE"])
        era5 = xr.concat([era5, era5.isel(longitude=[0]).assign_coords(longitude=[360.0])], "longitude")
        era5_on_veros = era5.interp(longitude=xr.DataArray(olon % 360, dims="x"),
                                    latitude=xr.DataArray(olat, dims="y")).transpose("x", "y").to_numpy() - 273.15
        valid = np.isfinite(era5_on_veros) & ~ds.filled_temperature.to_numpy() & np.isclose(ds.wet_fraction_temperature.to_numpy(), 1.0)   # boxes wholly GLORYS ocean
        diff = np.where(valid, t[..., 0] - era5_on_veros, np.nan)
        weight = np.where(valid, np.cos(np.radians(olat))[None, :], 0.0)
        def stats(mask):
            w = weight * mask
            mean = np.nansum(w * diff) / w.sum()
            return f"mean {mean:+.2f} K, rms {np.sqrt(np.nansum(w * diff ** 2) / w.sum()):.2f} K, max |d| {np.nanmax(abs(np.where(w > 0, diff, np.nan))):.2f} K"
        log(f"GLORYS 5 m T minus ERA5 SST, open-ocean cells, area-weighted: global {stats(np.ones_like(weight))}")
        for label, box in UPPER_OCEAN_BOXES.items():   # includes the west coast ocean box (BOX)
            log(f"  {label}: {stats(in_box(box, olon % 360, olat))}")


def glorys_veros_check(check: bool) -> None:
    """``--check`` only: build the Veros setup from the GLORYS file (CPU) and confirm Veros holds it.

    The one test of glorys_initial.with_initial_state that needs Veros, so it runs here rather than
    on a login node. Checks that every wet cell's temperature and salinity, at all three time
    levels, equal the file's, and that the density Veros derives from them
    (numerics.calc_initial_conditions) is finite.
    """
    if not check:
        return
    import numpy as np
    import xarray as xr

    from glorys_initial import glorys_ts_setup
    from jem.components.veros.setups.global_latlon import climatology_file

    climatology = climatology_file()
    with xr.open_dataset(climatology) as clim:
        olon, olat = clim.xt.to_numpy().astype(float), clim.yt.to_numpy().astype(float)
    setup = glorys_ts_setup(climatology, olon, olat, np.datetime64(OCEAN_DATE))()
    setup.setup()
    vs = setup.state.variables
    mask = np.asarray(vs.maskT[2:-2, 2:-2, :]) > 0                  # Veros order: deepest layer first
    with xr.open_dataset(os.environ["T255_GLORYS_FILE"]) as ds:
        expected = {"temp": ds.temperature.transpose("x", "y", "z").to_numpy()[..., ::-1],
                    "salt": ds.salinity.transpose("x", "y", "z").to_numpy()[..., ::-1]}
    for name, values in expected.items():
        held = np.asarray(getattr(vs, name))[2:-2, 2:-2]
        for level in range(3):
            error = np.abs(held[..., level] - values)[mask].max()
            if error > 1e-12 * np.abs(values[mask]).max():
                raise ValueError(f"Veros {name}[..., {level}] differs from the GLORYS file by up to {error}")
    rho = np.asarray(vs.rho)[2:-2, 2:-2]
    if not np.isfinite(rho).all():
        raise ValueError("Veros density from the GLORYS T/S is not finite")
    log(f"Veros set-up from GLORYS: T/S held exactly at {int(mask.sum())} wet cells x 3 time levels; "
        f"rho {rho[mask].min():.3f}..{rho[mask].max():.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="verify the caches with the Hugging Face hub offline; download nothing")
    parser.add_argument("--only", nargs="+", metavar="STEP",
                        help="run only these steps (function names), e.g. glorys_initial_state glorys_veros_check")
    args = parser.parse_args()
    if args.check:
        os.environ["HF_HUB_OFFLINE"] = "1"   # must be set before huggingface_hub is imported
    steps = (era5_sst, veros_climatology, glorys_initial_state, glorys_veros_check, jcm_inputs, era5_verification)
    for step in steps:
        if not args.only or step.__name__ in args.only:
            step(args.check)
    log("PREFETCH CHECK OK" if args.check else "PREFETCH DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
