"""Does the 6-hourly peak pick resolve the cost's peak? The target AR's excess integral at every hour around the
screen's peak, from the hourly probe forecast of the same case (jcm/oscillation_probe.sbatch; same GPU type and
trajectory as the screen).

The screen's peak core (peak.npz) is followed hour by hour, by largest shared area, through {|IVT| >= c}
(ar_tools.cost.level_set_core, as screen/level_set.py but hourly), c the screen's threshold.

    python hourly_peak.py <case> [probe dir, default ../output/oscillation_probe_era5_37]    # on a compute node
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

from ar_tools.cost import core_integrals, gaussian_cell_area, level_set_core

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPAN_H = 12       # the cost-window half-length of the earlier decisions (peak +/- 12 h)
RECORD_H = 6      # the screens' output interval


def hourly_excess(ivt: np.ndarray, hours: np.ndarray, core: np.ndarray, c: float, peak_hour: float,
                  area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(relative hours, excess integral) for peak +/- SPAN_H; ``ivt`` (time, lat, lon) at ``hours``."""
    k0 = int(np.flatnonzero(hours == peak_hour)[0])
    rel = np.arange(-SPAN_H, SPAN_H + 1)
    excess = np.zeros(rel.size)
    for sign in (-1, 1):
        prev = core
        for step in range(0 if sign == 1 else 1, SPAN_H + 1):
            f = ivt[k0 + sign * step]
            prev = level_set_core(f >= c, prev, area)
            excess[SPAN_H + sign * step] = core_integrals(f, prev, c, area)[0]
    return rel, excess


def main(case: str, probe: pathlib.Path) -> None:
    p = np.load(ROOT / "output" / "jcm_screen" / case / "peak.npz")
    z = np.load(probe / case / "hourly.npz")
    hours = z["hours"].astype(float)
    keep = np.abs(hours - float(p["peak_hour"])) <= SPAN_H
    ivt = np.hypot(z["ivt_u"][keep].astype(float), z["ivt_v"][keep].astype(float))
    area = np.broadcast_to(gaussian_cell_area(z["lon"].size, z["lat"].size)[:, None], ivt.shape[1:])
    rel, e = hourly_excess(ivt, hours[keep], p["core"], float(p["threshold"]), float(p["peak_hour"]), area)
    e0 = float(p["excess"])
    six = rel % RECORD_H == 0
    smooth = np.interp(rel, rel[six], e[six])    # what the 6-hourly records see
    print(f"{case}: screen peak hour {float(p['peak_hour']):g}, c {float(p['threshold']):.0f}; probe excess at the "
          f"peak / screen's = {e[SPAN_H] / e0:.4f}")
    print("relative hour   " + " ".join(f"{h:6d}" for h in rel))
    print("excess / peak   " + " ".join(f"{x:6.3f}" for x in e / e0))
    print(f"hourly maximum at {rel[e.argmax()]:+d} h, {e.max() / e0:.3f} of the 6-hourly peak; "
          f"6-hourly maximum at {rel[six][e[six].argmax()]:+d} h")
    print(f"departure of the hourly series from the 6-hourly records' interpolation: rms {np.sqrt(np.mean((e - smooth) ** 2)) / e0:.3f}, "
          f"max {np.abs(e - smooth).max() / e0:.3f} of the peak excess")


if __name__ == "__main__":
    main(sys.argv[1], pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "output" / "oscillation_probe_era5_37")
