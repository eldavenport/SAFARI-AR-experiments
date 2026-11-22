#!/usr/bin/env python
"""Stage 3 screen (plan of 2026-11-20): a 10-day JCM-JEM-Veros forecast of one ERA5 candidate, saving the global
column water-vapour transport every SCREEN_INTERVAL_H for IPART (screen/select_screen.py).

The candidate comes from SAFARI-AR-experiments/output/era5_candidates/ar_cases.json (T255_AR_SUITE, T255_CASE): its
start is 144 h before the ERA5 peak and t255_common gives DAYS = AR_DAYS = 10, so the run covers the accepted peak
hours (<= 168 h) plus IPART's THR half-length (2.5 d) and the 12-h cost window. ``forward_step`` is run_ar_peak.py's,
character for character: the stage-4 adjoint run then repeats this trajectory as the same compiled program on the
same GPU type (COMPUTE_REFERENCE.md, "Reproducibility across jobs"; run_ar_peak.py, surface_fields comment).

Output ``OUTPUT/screen_ivt.npz``: ivt_u, ivt_v (time, lat, lon) float32 in kg m-1 s-1 with latitude increasing,
hours (end of each saved step, h after START), lat, lon, start, case.

    T255_AR_SUITE=../output/era5_candidates T255_CASE=<id> T255_OUTPUT=<dir> python screen_forecast.py   # screen.sbatch
"""

import os

# Bit-reproducible GPU kernels, as run_ar_peak.py: XLA's GPU scatter-add is otherwise nondeterministic.
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import pathlib  # noqa: E402
import time  # noqa: E402

from t255_model import build_model  # noqa: E402  first: Veros on JAX, x64 on

import jax  # noqa: E402
import numpy as np  # noqa: E402

from t255_common import CASE, COUPLING_HOURS, DAYS, N_STEPS, OUTPUT, START  # noqa: E402

SCREEN_INTERVAL_H = 6     # IPART's time step (ar_tools.detect.STEP_H: its THR and tracking settings are 6-hourly)


def main() -> None:
    if not CASE:
        raise SystemExit("set T255_AR_SUITE and T255_CASE")
    pathlib.Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    model = build_model(OUTPUT)

    @jax.jit
    def forward_step(carry):
        new, diagnostics = model.step(carry)
        moisture = model.column_moisture(diagnostics)
        return new, dict(precipitation=model.precipitation(new), **moisture,
                         sst=new.components["ocn"]["derived"].sea_surface_temperature)

    t0 = time.time()
    carry, hours, u, v = model.initial, [], [], []
    for k in range(N_STEPS):
        carry, fields = forward_step(carry)
        if ((k + 1) * COUPLING_HOURS) % SCREEN_INTERVAL_H == 0:
            f = jax.device_get({n: fields[n] for n in ("ivt_u", "ivt_v")})
            hours.append((k + 1) * COUPLING_HOURS)
            u.append(np.asarray(f["ivt_u"], np.float32).T)          # model (lon, lat) -> (lat, lon)
            v.append(np.asarray(f["ivt_v"], np.float32).T)
    u, v = np.stack(u), np.stack(v)
    print(f"{CASE}: {DAYS}-day forecast in {time.time() - t0:.0f} s; {len(hours)} snapshots", flush=True)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise FloatingPointError("non-finite IVT")
    order = np.argsort(model.alat)                                   # latitude increasing (ar_tools.detect)
    np.savez(pathlib.Path(OUTPUT) / "screen_ivt.npz", ivt_u=u[:, order], ivt_v=v[:, order], hours=np.array(hours),
             lat=np.asarray(model.alat)[order], lon=np.asarray(model.alon), start=np.array(START), case=np.array(CASE))
    print(f"wrote {OUTPUT}/screen_ivt.npz", flush=True)


if __name__ == "__main__":
    main()
