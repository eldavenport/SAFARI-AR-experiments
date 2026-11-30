"""Hourly series from jcm/oscillation_probe.py for the forecast-clock |IVT| oscillation (user, 2026-11-30): writes
output/oscillation_probe/<case>/series.csv and prints dominant periods.

Series (area-weighted with cos(latitude); bands NH = 20-60 N, TR = 20 S-20 N, SH = 60-20 S):
  excess_<band>   mean of max(|IVT| - EXCESS_THRESHOLD, 0)            kg m-1 s-1
  ivt_<band>      mean |IVT|                                          kg m-1 s-1
  tcwv_<band>     mean column water vapour                            kg m-2
  speed_<band>    vapour-weighted wind speed, sum|IVT| / sum(tcwv)     m s-1
  precip_<band>   mean precipitation                                  mm day-1
  ps_global       global-mean surface pressure (dry + moist mass)     Pa
  dps_<band>      RMS of the 1-h surface-pressure change              Pa h-1
  ps_k<n>_<lat>   amplitude (Pa) and phase (rad) of zonal wavenumber n of surface pressure at the equator and 45 N
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXCESS_THRESHOLD = 500.0   # kg m-1 s-1: the level of the 6-hourly diagnosis (LESSONS_LEARNED.md); thresholds c are 341-1464
BANDS = {"NH": (20.0, 60.0), "TR": (-20.0, 20.0), "SH": (-60.0, -20.0)}


def band_mean(x: np.ndarray, w: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """(time,) cos-latitude-weighted mean of x (time, lat, lon) over the latitude rows ``sel``."""
    return (x[:, sel] * w[sel, None]).sum((1, 2)) / (w[sel].sum() * x.shape[2])


def main(case: str) -> None:
    out = ROOT / "output" / "oscillation_probe" / case
    z = np.load(out / "hourly.npz")
    lat, hours = z["lat"].astype(float), z["hours"].astype(float)
    w = np.cos(np.deg2rad(lat))
    sel = {b: (lat >= lo) & (lat <= hi) for b, (lo, hi) in BANDS.items()}
    s = {"hour": hours}
    ivt = np.hypot(z["ivt_u"], z["ivt_v"])
    tcwv = z["tcwv"]
    for b, m in sel.items():
        s[f"excess_{b}"] = band_mean(np.clip(ivt - EXCESS_THRESHOLD, 0, None), w, m)
        s[f"ivt_{b}"] = band_mean(ivt, w, m)
        s[f"tcwv_{b}"] = band_mean(tcwv, w, m)
        s[f"speed_{b}"] = s[f"ivt_{b}"] / s[f"tcwv_{b}"]
    del ivt, tcwv
    p = z["precipitation"]
    for b, m in sel.items():
        s[f"precip_{b}"] = band_mean(p, w, m)
    del p
    ps = z["surface_pressure"].astype(float)
    s["ps_global"] = band_mean(ps, w, np.ones(lat.size, bool))
    d = np.diff(ps, axis=0, prepend=np.nan * ps[:1])
    for b, m in sel.items():
        s[f"dps_{b}"] = np.sqrt(band_mean(d * d, w, m))
    del d
    for name, target in (("eq", 0.0), ("45N", 45.0)):
        row = int(np.abs(lat - target).argmin())
        f = np.fft.rfft(ps[:, row], axis=1) / ps.shape[2] * 2
        for n in (1, 2):
            s[f"ps_k{n}_{name}_amp"], s[f"ps_k{n}_{name}_phase"] = np.abs(f[:, n]), np.angle(f[:, n])
    df = pd.DataFrame(s)
    df.to_csv(out / "series.csv", index=False)

    # dominant periods after removing a 24-h running mean (which also removes the trend); hours 24-240
    print(case, str(z["start"]))
    for c in df.columns[1:]:
        if c.endswith("_phase"):
            continue
        x = df[c].to_numpy()
        a = (x - pd.Series(x).rolling(25, center=True, min_periods=13).mean().to_numpy())[23:]
        a = a[np.isfinite(a)]
        spec = np.abs(np.fft.rfft(a * np.hanning(a.size))) ** 2
        per = a.size / np.arange(1, spec.size)
        top = np.argsort(spec[1:])[::-1][:3]
        print(f"  {c:16s} mean {np.nanmean(x):11.4g}  anomaly sd {a.std():9.3g} ({100 * a.std() / abs(np.nanmean(x)):6.2f} %)"
              f"  periods h: " + ", ".join(f"{per[i]:.1f}" for i in top))


if __name__ == "__main__":
    for case in sys.argv[1:]:
        main(case)
