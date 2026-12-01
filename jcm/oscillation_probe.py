#!/usr/bin/env python
"""Diagnostic (user, 2026-11-30): hourly global fields of one screen forecast, to resolve the forecast-clock
oscillation of |IVT| that the 6-hourly screens alias (LESSONS_LEARNED.md, "Forecast-clock oscillation of JCM |IVT|").

The run is screen_forecast.py's (same ``forward_step``, same case start and length); only the saved fields differ.
Output ``OUTPUT/hourly.npz``: ivt_u, ivt_v (kg m-1 s-1), tcwv (kg m-2), surface_pressure (Pa), precipitation (mm/day),
each (time, lat, lon) float32 with latitude increasing; hours (end of each coupling step, h after START), lat, lon,
start, case.

Also ``OUTPUT/zonal.npz`` (user, 2026-11-30: the vertical structure of the zonally symmetric modes): zonal means of
temperature (K), u, v (m s-1) and specific humidity (kg kg-1) on the model levels, (time, level, lat), with hours
starting at 0 (the initial state), sigma and lat.

T255_MODE_INIT=<n> (default 0) first applies mode_initialization.remove_mode n times and saves its record
(init_period_h, init_removed_ps_zonal_mean, init_lsp_residual_fraction; one row per pass).

    T255_AR_SUITE=../output/era5_candidates T255_CASE=<id> T255_OUTPUT=<dir> python oscillation_probe.py
"""

import os

os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import pathlib  # noqa: E402
import time  # noqa: E402

from t255_model import build_model  # noqa: E402  first: Veros on JAX, x64 on

import jax  # noqa: E402
import numpy as np  # noqa: E402

from mode_initialization import remove_mode  # noqa: E402
from t255_common import CASE, COUPLING_HOURS, DAYS, N_STEPS, OUTPUT, START  # noqa: E402

MODE_INIT = int(os.environ.get("T255_MODE_INIT", "0"))
FIELDS = ("ivt_u", "ivt_v", "tcwv", "surface_pressure", "precipitation")
ZONAL = ("temperature", "u_wind", "v_wind", "specific_humidity")


def main() -> None:
    if not CASE:
        raise SystemExit("set T255_AR_SUITE and T255_CASE")
    pathlib.Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    model = build_model(OUTPUT)
    shape = (len(model.alon), len(model.alat))

    def zonal_means(state):
        """Zonal means (level, lat) of the dycore state's gridpoint fields (level, lon, lat)."""
        nodal = model.atm_model.dycore.to_physics_state(state)
        return {f"zm_{n}": getattr(nodal, n).mean(axis=1) for n in ZONAL}

    @jax.jit
    def forward_step(carry):
        new, diagnostics = model.step(carry)
        moisture = model.column_moisture(diagnostics)
        zonal = zonal_means(new.components["atm"]["state"])
        return new, dict(precipitation=model.precipitation(new), **moisture, **zonal,
                         sst=new.components["ocn"]["derived"].sea_surface_temperature)

    order = np.argsort(model.alat)                                   # latitude increasing
    out = {n: np.empty((N_STEPS, shape[1], shape[0]), np.float32) for n in FIELDS}
    t0 = time.time()
    carry, record = model.initial, []
    for _ in range(MODE_INIT):
        carry, info = remove_mode(model, forward_step, carry, coupling_hours=COUPLING_HOURS)
        record.append(info)
        print(f"mode initialization: period {info['period_h']:.1f} h, removed zonal-mean p_s up to "
              f"{np.abs(info['removed_ps_zonal_mean']).max():.4g}, fit residual fraction "
              f"{info['lsp_residual_fraction']:.3f}", flush=True)
    zm = [jax.device_get(jax.jit(zonal_means)(carry.components["atm"]["state"]))]   # hour 0
    for k in range(N_STEPS):
        carry, fields = forward_step(carry)
        f = jax.device_get({n: fields[n] for n in FIELDS + tuple(f"zm_{z}" for z in ZONAL)})
        zm.append({n: f[n] for n in zm[0]})
        for n in FIELDS:
            out[n][k] = np.asarray(f[n], np.float32).reshape(shape).T[order]   # model (lon, lat) -> (lat, lon)
    print(f"{CASE}: {DAYS}-day forecast in {time.time() - t0:.0f} s; {N_STEPS} hourly snapshots", flush=True)
    for n in FIELDS:
        if not np.isfinite(out[n]).all():
            raise FloatingPointError(f"non-finite {n}")
    init = {f"init_{k}": np.array([r[k] for r in record]) for k in (record[0] if record else {})}
    np.savez(pathlib.Path(OUTPUT) / "hourly.npz", **out, **init, hours=(np.arange(N_STEPS) + 1) * COUPLING_HOURS,
             lat=np.asarray(model.alat)[order], lon=np.asarray(model.alon), start=np.array(START), case=np.array(CASE))
    np.savez(pathlib.Path(OUTPUT) / "zonal.npz", hours=np.arange(N_STEPS + 1) * COUPLING_HOURS,
             sigma=np.asarray(model.coords.vertical.centers), lat=np.asarray(model.alat)[order],
             **{n: np.stack([np.asarray(z[f"zm_{n}"], np.float64) for z in zm])[..., order] for n in ZONAL})
    print(f"wrote {OUTPUT}/hourly.npz and zonal.npz", flush=True)


if __name__ == "__main__":
    main()
