"""Averaging-window test of the AR-core cost (user, 2026-11-24): do the adjoint sensitivities change, or get noisier,
when the cost averages fewer hours about the peak?

One case, the frozen straightened-core cost ivt_ar_core over 1, 6 and 18 h about the JCM peak
(../output/ar_core_window/w<W>/<case>/results.npz) and over its full 30 h (../output/ar_core/<case>/results.npz).
Those runs were made with run_ar_peak.py at commit bbd6431 (``ar_core_window <W>``); the cost has since become
ivt_ar_excess over 6 h, and a new stage-4 run of the case replaces the 30-h reference, so this script documents how
../output/ar_core_window/window_sensitivity_<case>.csv (supporting_info S9) was made and cannot be rerun after that.
For each sensitivity field g = dJ/d(field) and every state it is recorded at (lead = peak hour - state hour):
- its Euclidean norm (the fields are per grid cell, so dJ = sum g dx);
- the cosine of the angle to each longer window's g (1: the same pattern);
- the power-weighted mean zonal wavenumber, sum_k k P_k / sum_k P_k with P_k the zonal power spectrum summed over
  latitude: a parameter-free measure of how fine-scaled g is.
Fields: sst and surface_pressure at every recorded state; the atmospheric and upper-ocean fields at the mapped states.

    python window_sensitivity.py [case id]     # window_sensitivity.sbatch; writes ../output/ar_core_window/
                                               # window_sensitivity_<case>.csv (supporting_info/fig_cost_window.py)
"""
from __future__ import annotations

import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
WINDOWS_H = (1, 6, 18, 30)       # 30 h: the suite's cost for a fully tracked target (ar_core_cost.py)
COST = "ivt_ar_core"
SERIES = ("sst", "surface_pressure", "sss", "current_u", "current_v")           # (state, lon, lat)
MAPPED = ("temperature_upper", "wind_u", "wind_v", "surface_t", "surface_q", "surface_u", "surface_v")


def results(case: str, window_h: int) -> pathlib.Path:
    base = ROOT / "output" / ("ar_core" if window_h == WINDOWS_H[-1] else f"ar_core_window/w{window_h}")
    return base / case / "results.npz"


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 0 else float("nan")


def mean_zonal_wavenumber(g: np.ndarray) -> float:
    """sum_k k P_k / sum_k P_k of g (lon, ...): zonal power spectrum summed over the other axes."""
    p = (np.abs(np.fft.rfft(np.asarray(g, float), axis=0)) ** 2).reshape(g.shape[0] // 2 + 1, -1).sum(axis=1)
    return float((np.arange(p.size) * p).sum() / p.sum()) if p.sum() > 0 else float("nan")


def compare(fields: dict[int, np.ndarray]) -> list[dict]:
    """One row per window (norm, mean zonal wavenumber) with its cosine to every longer window."""
    rows = []
    for w, g in fields.items():
        row = dict(window_h=w, norm=float(np.linalg.norm(np.asarray(g, float))), mean_wavenumber=mean_zonal_wavenumber(g))
        row.update({f"cos_w{o}": cosine(g, fields[o]) for o in fields if o > w})
        rows.append(row)
    return rows


def main(case: str) -> pd.DataFrame:
    z = {w: np.load(results(case, w)) for w in WINDOWS_H}
    peak = {float(np.asarray(v[f"{COST}__map_lead_hours"])[-1]) for v in z.values()}      # lead of the initial state
    if len(peak) != 1:
        raise ValueError(f"the runs disagree on the peak hour: {peak}")
    peak_h = peak.pop()
    steps = sorted(set.intersection(*(set(v[f"{COST}__lead_steps"].tolist()) for v in z.values())))
    rows = []
    for field in SERIES:
        g = {w: v[f"{COST}__{field}"] for w, v in z.items()}
        at = {w: {int(k): i for i, k in enumerate(v[f"{COST}__lead_steps"])} for w, v in z.items()}
        for k in steps:
            rows += [dict(r, field=field, step=k, lead_h=peak_h - k) for r in compare({w: g[w][at[w][k]] for w in z})]
    for field, k in itertools.product(MAPPED, z[WINDOWS_H[0]][f"{COST}__map_steps"].tolist()):
        rows += [dict(r, field=field, step=k, lead_h=peak_h - k)
                 for r in compare({w: v[f"{COST}__{field}_{k}"] for w, v in z.items()})]
    out = pd.DataFrame(rows)
    out.insert(0, "case", case)
    for w, v in z.items():
        out.loc[out.window_h == w, "J"] = float(v[f"{COST}__J"])
    out.to_csv(ROOT / "output" / "ar_core_window" / f"window_sensitivity_{case}.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t = main(sys.argv[1] if len(sys.argv) > 1 else "npac_2013-01-14_06")
    print(t[t.field.isin(SERIES[:2]) & t.step.isin([0, 28, 52, 76, 100, 124])].round(3).to_string(index=False))
    print(t[t.field.isin(MAPPED)].round(3).to_string(index=False))
