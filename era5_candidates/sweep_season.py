"""Stage 1a: IPART on one October-March season of ERA5 (1 deg, 6-hourly); writes every Northern Hemisphere tracked AR
record with its track id and its half-max core mean |IVT| J (ar_tools.cost.core_mean).

    python sweep_season.py <season index>          # index into common.seasons()

Output: OUTPUT/season_<first peak date>.pkl (pandas pickle: IPART record columns + track, j_core).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ar_tools.cost import core_mean
from ar_tools.detect import detect, track
from ar_tools.era5 import load
from common import OUTPUT, PAD, seasons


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
    rows = []
    for k, t in enumerate(tracks):
        if not (t.centroid_y > 0).all():          # Northern Hemisphere ARs only
            continue
        for _, r in t.iterrows():
            i = times.get_loc(pd.Timestamp(r.time))
            j, _, _ = core_mean(ivt[i], labels.values[i] == r.id, r.axis_y, r.axis_x, lat, lon)
            rows.append({**r.to_dict(), "track": f"{lo.astype('datetime64[D]')}_{k}", "j_core": j})
    out = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"season_{lo.astype('datetime64[D]')}.pkl"
    out.to_pickle(path)
    print(f"{len(out)} NH tracked records ({out.track.nunique()} tracks) -> {path} after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
