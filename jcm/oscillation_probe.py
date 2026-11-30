#!/usr/bin/env python
"""Diagnostic (user, 2026-11-30): hourly global fields of one screen forecast, to resolve the forecast-clock
oscillation of |IVT| that the 6-hourly screens alias (LESSONS_LEARNED.md, "Forecast-clock oscillation of JCM |IVT|").

The run is screen_forecast.py's (same ``forward_step``, same case start and length); only the saved fields differ.
Output ``OUTPUT/hourly.npz``: ivt_u, ivt_v (kg m-1 s-1), tcwv (kg m-2), surface_pressure (Pa), precipitation (mm/day),
each (time, lat, lon) float32 with latitude increasing; hours (end of each coupling step, h after START), lat, lon,
start, case.

    T255_AR_SUITE=../output/era5_candidates T255_CASE=<id> T255_OUTPUT=<dir> python oscillation_probe.py
"""

import os

os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import pathlib  # noqa: E402
import time  # noqa: E402

from t255_model import build_model  # noqa: E402  first: Veros on JAX, x64 on

import jax  # noqa: E402
import numpy as np  # noqa: E402

from t255_common import CASE, COUPLING_HOURS, DAYS, N_STEPS, OUTPUT, START  # noqa: E402

FIELDS = ("ivt_u", "ivt_v", "tcwv", "surface_pressure", "precipitation")


def main() -> None:
    if not CASE:
        raise SystemExit("set T255_AR_SUITE and T255_CASE")
    pathlib.Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    model = build_model(OUTPUT)
    shape = (len(model.alon), len(model.alat))

    @jax.jit
    def forward_step(carry):
        new, diagnostics = model.step(carry)
        moisture = model.column_moisture(diagnostics)
        return new, dict(precipitation=model.precipitation(new), **moisture,
                         sst=new.components["ocn"]["derived"].sea_surface_temperature)

    order = np.argsort(model.alat)                                   # latitude increasing
    out = {n: np.empty((N_STEPS, shape[1], shape[0]), np.float32) for n in FIELDS}
    t0 = time.time()
    carry = model.initial
    for k in range(N_STEPS):
        carry, fields = forward_step(carry)
        f = jax.device_get({n: fields[n] for n in FIELDS})
        for n in FIELDS:
            out[n][k] = np.asarray(f[n], np.float32).reshape(shape).T[order]   # model (lon, lat) -> (lat, lon)
    print(f"{CASE}: {DAYS}-day forecast in {time.time() - t0:.0f} s; {N_STEPS} hourly snapshots", flush=True)
    for n in FIELDS:
        if not np.isfinite(out[n]).all():
            raise FloatingPointError(f"non-finite {n}")
    np.savez(pathlib.Path(OUTPUT) / "hourly.npz", **out, hours=(np.arange(N_STEPS) + 1) * COUPLING_HOURS,
             lat=np.asarray(model.alat)[order], lon=np.asarray(model.alon), start=np.array(START), case=np.array(CASE))
    print(f"wrote {OUTPUT}/hourly.npz", flush=True)


if __name__ == "__main__":
    main()
