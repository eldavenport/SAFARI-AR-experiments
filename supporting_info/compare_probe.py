"""Compare two hourly probes (jcm/oscillation_probe.py) of one case: the forecast-clock oscillation with and without an
initial state (user 2026-11-30; e.g. WeatherBench2 13 levels against ERA5 37 levels, jcm/era5_initial.py).

For each run: least-squares amplitudes over FIT_HOURS of the zonally symmetric modes (periods LADDER_H, measured in the
uninitialized probes, LESSONS_LEARNED.md) in zonal-mean surface pressure at the equator and 45 N, and in the 20-60 N
mean |IVT| and mean excess above EXCESS_THRESHOLD; then the high-passed standard deviation of each series in 48-h
blocks, and the RMS difference of 20-60 N |IVT| between the two forecasts.

    python compare_probe.py <case> <dir a> <dir b>      # dirs under output/, e.g. oscillation_probe oscillation_probe_psadj
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
LADDER_H = (18.8, 11.5, 8.9, 7.3, 6.2)   # zonal-mean surface-pressure modes of the two uninitialized probes
FIT_HOURS = 96                            # about five periods of the slowest mode; e-folding times are 212-381 h
EXCESS_THRESHOLD = 500.0                  # kg m-1 s-1, as oscillation_series.py


def series(run: pathlib.Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    z = np.load(run / "hourly.npz")
    lat = z["lat"].astype(float)
    w = np.cos(np.deg2rad(lat))
    nh = (lat >= 20) & (lat <= 60)
    ivt = np.hypot(z["ivt_u"][:, nh], z["ivt_v"][:, nh]).astype(float)
    ps = z["surface_pressure"].mean(axis=2, dtype=float)                       # (time, lat) zonal mean
    mean = lambda x: (x * w[nh, None]).sum((1, 2)) / (w[nh].sum() * x.shape[2])   # noqa: E731
    s = {"ps_eq": ps[:, np.abs(lat).argmin()], "ps_45N": ps[:, np.abs(lat - 45).argmin()],
         "ivt_NH": mean(ivt), "excess_NH": mean(np.clip(ivt - EXCESS_THRESHOLD, 0, None))}
    return s, ivt, w[nh]


def ladder_amplitudes(x: np.ndarray) -> np.ndarray:
    """Amplitudes of the LADDER_H harmonics fitted jointly with a cubic trend over the first FIT_HOURS hours."""
    t = np.arange(1.0, FIT_HOURS + 1)
    cols = [np.ones_like(t), t, t ** 2, t ** 3]
    for p in LADDER_H:
        cols += [np.cos(2 * np.pi * t / p), np.sin(2 * np.pi * t / p)]
    coef = np.linalg.lstsq(np.stack(cols, 1), x[:FIT_HOURS], rcond=None)[0][4:]
    return np.hypot(coef[0::2], coef[1::2])


def highpass(x: np.ndarray) -> np.ndarray:
    return x - pd.Series(x).rolling(25, center=True, min_periods=13).mean().to_numpy()


def main(case: str, a: str, b: str) -> None:
    runs = {n: series(ROOT / "output" / n / case) for n in (a, b)}
    for name in ("ps_eq", "ps_45N", "ivt_NH", "excess_NH"):
        print(f"\n{name}: amplitudes at periods {LADDER_H} h (first {FIT_HOURS} h); then high-passed sd in 48-h blocks")
        for n, (s, _, _) in runs.items():
            amp = ladder_amplitudes(s[name])
            hp = highpass(s[name])
            blocks = [hp[k:k + 48].std() for k in range(0, 240, 48)]
            print(f"  {n:28s} " + " ".join(f"{v:8.3g}" for v in amp) + "   |  " + " ".join(f"{v:8.3g}" for v in blocks)
                  + f"   mean {s[name].mean():.5g}")
    (_, ia, w), (_, ib, _) = runs[a], runs[b]
    print("\nRMS difference of 20-60 N |IVT| between the two forecasts (kg m-1 s-1) at hours 24, 72, 144, 240:")
    print("  " + " ".join(f"{np.sqrt((((ia[h - 1] - ib[h - 1]) ** 2) * w[:, None]).sum() / (w.sum() * ia.shape[2])):7.1f}"
                          for h in (24, 72, 144, 240)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
