"""The level-set core of the cost ivt_ar_excess on the screens (user, 2026-11-24/25): is the region of
|IVT| >= half the target AR's peak maximum a usable, AR-following cost region?

For each chosen case, from the screen's 6-hourly |IVT| (screen_ivt.npz) and the target's frozen straightened-core
weights (weights.npz; their footprint at the peak is the seed), with the cost's own functions (ar_tools.cost; the
adjoint run does the same on hourly fields, jcm/ar_core_cost.py):
- M0 = the largest |IVT| in the seed at the peak, c = HALF_MAX x M0, the core = the connected region of {|IVT| >= c}
  holding that maximum; its area A0, core mean J1 and excess J = J1 - c; the share of it inside the seed footprint;
- at each other 6-h time of the peak +/- HALF_WINDOW_H: the region of {|IVT| >= c} sharing the most area with the
  core 6 h nearer the peak (followed outwards), its excess relative to the peak's (``excess_ratio``, 0 if the AR has
  left {|IVT| >= c}), its area ratio, and the share of the peak core's area it still covers (``overlap``).
``best_rel_hour``: the 6-h time of largest excess (0 = IPART's peak).

    python level_set.py        # supporting_info/figures_s10.sbatch; writes OUTPUT/level_set.csv
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from ar_tools.cost import HALF_MAX, core_integrals, gaussian_cell_area, level_set_core

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "jcm_screen"
RECORD_H = 6.0          # the screens' time step (jcm/screen_forecast.py: SCREEN_INTERVAL_H)
HALF_WINDOW_H = 12.0    # the screens' window about the peak (era5_candidates/select_candidates.py: HALF_WINDOW_H)


def follow(fields: dict[float, np.ndarray], seed: np.ndarray, area: np.ndarray) -> tuple[float, dict[float, np.ndarray]]:
    """(c, {relative hour: core}) from |IVT| (lat, lon) by relative hour (0 = the peak): the peak core holds the
    largest |IVT| in ``seed``; the others follow outwards by largest shared area (empty once the AR has left)."""
    f = fields[0.0]
    at = np.unravel_index(np.argmax(np.where(seed, f, -np.inf)), f.shape)
    c = HALF_MAX * float(f[at])
    start = np.zeros(f.shape, bool)
    start[at] = True
    cores = {0.0: level_set_core(f >= c, start, area)}
    for sign in (-1.0, 1.0):
        h = sign * RECORD_H
        while h in fields:
            cores[h] = level_set_core(fields[h] >= c, cores[h - sign * RECORD_H], area)
            h += sign * RECORD_H
    return c, cores


def case_rows(case: dict, output: pathlib.Path = OUTPUT) -> list[dict]:
    d = output / case["id"]
    w, z = np.load(d / "weights.npz"), np.load(d / "screen_ivt.npz")
    peak = float(w["peak_hour"])
    area = gaussian_cell_area(z["lon"].size, z["lat"].size)[:, None] * np.ones((1, z["lon"].size))
    hours = [h for h in peak + RECORD_H * np.arange(-HALF_WINDOW_H / RECORD_H, HALF_WINDOW_H / RECORD_H + 1)
             if h in z["hours"]]
    fields = {h - peak: np.hypot(*(z[k][int(np.flatnonzero(z["hours"] == h)[0])].astype(float)
                                   for k in ("ivt_u", "ivt_v"))) for h in hours}
    seed = w["weights"][int(np.flatnonzero(w["hours"] == peak)[0])] > 0
    c, cores = follow(fields, seed, area)
    excess0, a0, mean0 = core_integrals(fields[0.0], cores[0.0], c, area)
    rows = []
    for rel in sorted(fields):
        excess, a, mean = core_integrals(fields[rel], cores[rel], c, area)
        rows.append(dict(case=case["id"], region=case["era5_region"], matched_era5=bool(case["jcm_matched_era5"]),
                         rel_hour=rel, threshold=c, base_area_km2=a0, seed_area_km2=float(area[seed].sum()),
                         inside_seed=float(area[cores[0.0] & seed].sum() / a0), core_mean=mean,
                         excess=excess / a0, excess_ratio=excess / excess0, area_ratio=a / a0,
                         overlap=float(area[cores[rel] & cores[0.0]].sum() / a0)))
    best = max(rows, key=lambda r: r["excess"])["rel_hour"]
    return [dict(r, best_rel_hour=best) for r in rows]


def main() -> pd.DataFrame:
    cases = json.loads((OUTPUT / "cases.json").read_text())["cases"]
    t = pd.DataFrame([r for c in cases for r in case_rows(c)])
    t.to_csv(OUTPUT / "level_set.csv", index=False)
    p = t[t.rel_hour == 0]
    print(p[["threshold", "base_area_km2", "seed_area_km2", "inside_seed", "core_mean", "excess"]].describe().round(2))
    print(t.pivot(index="case", columns="rel_hour", values="overlap").describe().round(2))
    print(t.pivot(index="case", columns="rel_hour", values="excess_ratio").describe().round(2))
    print("largest excess at relative hour:", p.best_rel_hour.value_counts().sort_index().to_dict())
    return t


if __name__ == "__main__":
    main()
