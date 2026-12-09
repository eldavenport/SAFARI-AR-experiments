"""Stage 1a: IPART on one October-March season of ERA5 (1 deg, 6-hourly); writes every Northern Hemisphere tracked AR
record with its track id, the quantities of the one peak definition (ar_tools.cost.excess_peak; user, 2026-11-25) and,
as a diagnostic, its straightened half-max core mean |IVT| (ar_tools.cost.core_mean).

    python sweep_season.py <season index>          # index into common.seasons()

Output: OUTPUT/season_<first peak date>.pkl (pandas pickle: IPART record columns + track, j_core, and per track the
threshold c (kg m-1 s-1), per record the excess integral over the level-set core (kg m-1 s-1 km2), the core's area
(km2), the core's area-weighted centre (core_lat, core_lon) and the object's largest |IVT|).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ar_tools.cost import core_mean, excess_peak, regular_cell_area
from ar_tools.detect import detect, track
from ar_tools.era5 import load
from common import OUTPUT, PAD, seasons


def core_centre(core: np.ndarray, area: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[float, float]:
    """(lat, lon in 0-360) of a core's area-weighted centroid, the longitude as a circular mean; NaN for no core."""
    w = np.where(core, area, 0.0)
    if not w.any():
        return float("nan"), float("nan")
    x = np.angle(np.sum(w.sum(axis=0) * np.exp(1j * np.deg2rad(lon))))
    return float(np.sum(w.sum(axis=1) * lat) / w.sum()), float(np.rad2deg(x) % 360.0)


def main() -> None:
    lo, hi = seasons()[int(sys.argv[1])]
    t0 = time.time()
    u, v = load(str(lo - PAD), str(hi + PAD))
    print(f"season {lo} .. {hi}: loaded {u.shape} in {time.time() - t0:.0f} s", flush=True)
    labels, records = detect(u, v)
    tracks = track(records)
    print(f"{len(records)} records, {len(tracks)} tracks after {time.time() - t0:.0f} s", flush=True)

    ivt = np.hypot(u.values, v.values)
    times = pd.DatetimeIndex(u.time.values)
    lat, lon = u.lat.values, u.lon.values
    area = np.broadcast_to(regular_cell_area(lat, lon.size)[:, None], ivt.shape[1:])
    rows = []
    for k, t in enumerate(tracks):
        if not (t.centroid_y > 0).all():          # Northern Hemisphere ARs only
            continue
        index = [times.get_loc(pd.Timestamp(time)) for time in t.time]
        masks = np.stack([labels.values[i] == ar for i, ar in zip(index, t.id)])
        c, excess, core_area, cores = excess_peak(ivt[index], masks, area)
        for n, (_, r) in enumerate(t.iterrows()):
            i = index[n]
            j, _, _ = core_mean(ivt[i], masks[n], r.axis_y, r.axis_x, lat, lon)
            rows.append({**r.to_dict(), "track": f"{lo.astype('datetime64[D]')}_{k}", "j_core": j, "threshold": c,
                         "excess": excess[n], "core_area_km2": core_area[n],
                         "object_max": float(ivt[i][masks[n]].max()),
                         **dict(zip(("core_lat", "core_lon"), core_centre(cores[n], area, lat, lon)))})
    out = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"season_{lo.astype('datetime64[D]')}.pkl"
    out.to_pickle(path)
    print(f"{len(out)} NH tracked records ({out.track.nunique()} tracks) -> {path} after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
