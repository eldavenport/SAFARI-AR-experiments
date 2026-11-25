"""Stage 4 check (user, 2026-11-23): why do some target ARs lack records inside the JCM peak +/- 12 h?

For every chosen case whose target track starts after peak - 12 h ("start" gap) or ends before peak + 12 h ("end"
gap), at the first 6-h time without a target record (the gap time), from select_screen.py's records.pkl:
- the other IPART object nearest the target's edge record by IPART's own linking distance (ar_tools.detect.
  link_distance; a link needs <= MAX_HAUSDORFF_KM), its track and whether that track also has a record at the edge
  time (it then coexisted with the target: a split at the start, a merger at the end) or not (a broken link);
- the edge record's frozen core weights applied to |IVT| at the gap time, relative to the edge core mean: the IVT
  already (still) in the place of the core, whatever IPART detected.
Classes: "coexisting track" / "unlinked track" (an object within the linking distance) or "no object" (none).

    python window_gaps.py        # supporting_info/figures.sbatch; writes OUTPUT/window_gaps.csv
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from ar_tools.detect import MAX_HAUSDORFF_KM, link_distance

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "jcm_screen"
RECORD_H = 6.0          # IPART's time step (jcm/screen_forecast.py: SCREEN_INTERVAL_H)
HALF_WINDOW_H = 12.0    # era5_candidates/select_candidates.py: HALF_WINDOW_H (asserted in main)


def gaps(window_hours: list[float], peak_hour: float) -> list[tuple[str, float, float]]:
    """(side, edge hour, gap hour) for each side of peak +/- HALF_WINDOW_H the target's records do not reach."""
    out = []
    if min(window_hours) > peak_hour - HALF_WINDOW_H:
        out.append(("start", min(window_hours), min(window_hours) - RECORD_H))
    if max(window_hours) < peak_hour + HALF_WINDOW_H:
        out.append(("end", max(window_hours), max(window_hours) + RECORD_H))
    return out


def nearest_other(rec: pd.DataFrame, target: int, side: str, edge_h: float, gap_h: float) -> dict:
    """The non-target record at ``gap_h`` nearest the target's record at ``edge_h`` (IPART's linking distance, the
    earlier axis as the track's), and whether its track has a record at ``edge_h``."""
    edge = rec[(rec.track == target) & (rec.hour == edge_h)].iloc[0]
    others = rec[(rec.track != target) & (rec.hour == gap_h)]
    if not len(others):
        return dict(n_objects=0, distance_km=np.inf, other_track=-1, other_at_edge=False, other_j_core=np.nan,
                    other_row=None)
    if side == "start":      # the other object is the earlier one
        d = [link_distance(r.axis_y, r.axis_x, edge.axis_y, edge.axis_x) for r in others.itertuples()]
    else:
        d = [link_distance(edge.axis_y, edge.axis_x, r.axis_y, r.axis_x) for r in others.itertuples()]
    i = int(np.argmin(d))
    o = others.iloc[i]
    return dict(n_objects=len(others), distance_km=float(d[i]), other_track=int(o.track),
                other_at_edge=bool(((rec.track == o.track) & (rec.hour == edge_h)).any()),
                other_j_core=float(o.j_core), other_row=o.name)


def classify(distance_km: float, other_at_edge: bool) -> str:
    if distance_km > MAX_HAUSDORFF_KM:
        return "no object"
    return "coexisting track" if other_at_edge else "unlinked track"


def main() -> pd.DataFrame:
    import sys
    sys.path.insert(0, str(ROOT / "era5_candidates"))
    import select_candidates
    assert select_candidates.HALF_WINDOW_H == HALF_WINDOW_H

    rows = []
    for c in json.loads((OUTPUT / "cases.json").read_text())["cases"]:
        d = OUTPUT / c["id"]
        s = json.loads((d / "screen.json").read_text())
        todo = gaps(s["window_hours"], s["peak_hour"])
        if not todo:
            continue
        rec = pd.read_pickle(d / "records.pkl")
        w = np.load(d / "weights.npz")
        z = np.load(d / "screen_ivt.npz")
        hours = z["hours"].astype(float)
        for side, edge_h, gap_h in todo:
            row = dict(case=c["id"], region=c["jcm_region"], matched_era5=c["jcm_matched_era5"],
                       peak_hour=s["peak_hour"], n_window=len(s["window_hours"]), side=side, edge_hour=edge_h,
                       gap_hour=gap_h, edge_is_peak=edge_h == s["peak_hour"],
                       target_records_outside=int(((rec.track == s["target_track"]) & (rec.hour == gap_h)).sum()))
            near = nearest_other(rec, s["target_track"], side, edge_h, gap_h)
            near.pop("other_row")
            k = int(np.flatnonzero(w["hours"] == edge_h)[0])
            # the edge core's weights on |IVT| at each missing window time: 6 h and, where the window reaches that
            # far (edge record = peak), 12 h beyond the edge
            for n, name in ((1, "core_ivt_ratio"), (2, "core_ivt_ratio_12h")):
                h = edge_h + n * (gap_h - edge_h)
                row[name] = np.nan
                if h in hours and abs(h - s["peak_hour"]) <= HALF_WINDOW_H:
                    i = int(np.flatnonzero(hours == h)[0])
                    ivt = np.hypot(z["ivt_u"][i].astype(float), z["ivt_v"][i].astype(float))
                    row[name] = float((w["weights"][k] * ivt).sum() / w["j_core"][k])
            rows.append({**row, **near, "class": classify(near["distance_km"], near["other_at_edge"])})
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT / "window_gaps.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(out.drop(columns=["matched_era5", "n_objects"]).round(2).to_string(index=False))
        print(out.groupby(["side", "edge_is_peak", "class"]).size())
        print(out.groupby(["side", "class"]).core_ivt_ratio.describe().round(2))
        print(out.groupby("side").core_ivt_ratio_12h.describe().round(2))
    return out


if __name__ == "__main__":
    main()
