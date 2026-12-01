"""Vertical structure of the zonally symmetric forecast-clock modes (user, 2026-11-30), from the zonal-mean level
output of jcm/oscillation_probe.py (OUTPUT/zonal.npz; hours from 0 = the initial state).

For temperature, u and v: a joint least-squares fit over the first FIT_HOURS hours of a cubic trend and the harmonics
at LADDER_H (compare_probe.py); prints, by level, the amplitude at selected latitudes and the phase, for the two
largest modes. Then the first hours of the anomaly from the fitted trend at the equator, by level, to show whether the
oscillation is present at hour 0 or grows.

    python zonal_modes.py <case> [dir under output/, default oscillation_probe]
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

from compare_probe import FIT_HOURS, LADDER_H

ROOT = pathlib.Path(__file__).resolve().parents[1]
LATS = (-60, -45, -30, -15, 0, 15, 30, 45, 60)


def fit(x: np.ndarray, hours: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x (time, ...) -> (amplitude, phase, trend), amplitude and phase (mode, ...); x ~ trend + A cos(2 pi t/P - phase)."""
    use = hours <= FIT_HOURS
    t = hours[use].astype(float)
    cols = [np.ones_like(t), t, t ** 2, t ** 3]
    for p in LADDER_H:
        cols += [np.cos(2 * np.pi * t / p), np.sin(2 * np.pi * t / p)]
    g = np.stack(cols, 1)
    coef = np.linalg.lstsq(g, x[use].reshape(use.sum(), -1), rcond=None)[0]
    c, s = coef[4::2], coef[5::2]
    shape = (len(LADDER_H),) + x.shape[1:]
    return np.hypot(c, s).reshape(shape), np.arctan2(s, c).reshape(shape), (g[:, :4] @ coef[:4]).reshape((use.sum(),) + x.shape[1:])


def main(case: str, run: str = "oscillation_probe") -> None:
    z = np.load(ROOT / "output" / run / case / "zonal.npz")
    hours, sigma, lat = z["hours"].astype(float), z["sigma"], z["lat"]
    rows = [int(np.abs(lat - L).argmin()) for L in LATS]
    for name, unit in (("temperature", "K"), ("v_wind", "m s-1"), ("u_wind", "m s-1")):
        amp, phase, trend = fit(z[name], hours)
        for m in (0, 1):
            print(f"\n{name} ({unit}): amplitude | phase (deg) of the {LADDER_H[m]} h mode; rows sigma, columns latitude {LATS}")
            for k in range(sigma.size):
                print(f"  {sigma[k]:5.3f}  " + " ".join(f"{amp[m, k, r]:6.3f}" for r in rows) + "   |  "
                      + " ".join(f"{np.degrees(phase[m, k, r]):5.0f}" for r in rows))
        r0 = rows[LATS.index(0)]
        anomaly = z[name][:trend.shape[0], :, r0] - trend[:, :, r0]
        print(f"\n{name}: anomaly from the cubic trend at the equator, hours 0-12 then 24, 48, 72; rows sigma")
        cols = list(range(13)) + [24, 48, 72]
        print("  sigma  " + " ".join(f"{h:6d}" for h in cols))
        for k in range(sigma.size):
            print(f"  {sigma[k]:5.3f}  " + " ".join(f"{anomaly[h, k]:6.3f}" for h in cols))
    # change over the first hour, zonal-mean temperature: the start-up adjustment by level
    d = z["temperature"][1] - z["temperature"][0]
    print("\ntemperature change over hour 0-1 (K), rows sigma, columns latitude")
    for k in range(sigma.size):
        print(f"  {sigma[k]:5.3f}  " + " ".join(f"{d[k, r]:6.3f}" for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:3])
