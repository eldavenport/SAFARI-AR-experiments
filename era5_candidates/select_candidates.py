"""Stage 1b: pick the ERA5 candidate ARs from the season sweeps (rules agreed with the user 2026-11-20).

- A track's peak is its record with the largest half-max core mean |IVT| (j_core), the quantity the JCM cost uses.
- Eligible: peak centroid in NORTH_PACIFIC_EXTENT, peak in an October-March season within [FIRST_PEAK, LAST_PEAK],
  and the peak record non-relaxed (IPART length >= 2000 km), so every case is a clear AR.
- Coherent tracks only (user 2026-11-20, rule A): every 6-h centroid displacement along the track must be at most
  IPART's linking distance MAX_HAUSDORFF_KM plus half the change in AR length between the two records (an AR that
  grows or merges at one end moves its centroid by half the growth). Larger jumps are centroid/linking artefacts
  (supporting_info/README.md, S6). A plain 1200 km limit rejected genuine merging ARs, e.g. pnw_2022-12-18.
- Region = tercile of the axis-midpoint longitude averaged over the cost window (peak +/- HALF_WINDOW_H) among all
  eligible tracks: ARs move ~13 deg in that window and ~35 deg over their lives (supporting_info/README.md, S2-S3), so
  the region is defined where the cost is measured.
- N_CANDIDATES split equally over the regions (remainder to the western ones), strongest first within each. No
  time gap; a track is skipped as the same AR if, at its peak time, its axis lies within IPART's linking distance
  (MAX_HAUSDORFF_KM) of an already chosen track's axis.

Writes OUTPUT/ar_cases.json (fields of the SAFARI-DA ar_cases.json, start = peak - LEAD_H), candidates.pkl, pool.pkl.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ar_tools.detect import DETECT_PARAMS, MAX_HAUSDORFF_KM, THR_HALF_DAYS, link_distance
from ar_tools.straighten import EARTH_RADIUS_KM
from common import (COLD_MONTHS, FIRST_PEAK, LAST_PEAK, LEAD_H, N_CANDIDATES, NORTH_PACIFIC_EXTENT, OUTPUT,
                    SCREEN_H)

HALF_WINDOW_H = 12      # cost window peak +/- 12 h (plan; SAFARI-DA ar_landfall.HALF_WINDOW_H)
N_REGIONS = 3           # longitude terciles (user 2026-11-20)
REGION_NAMES = ("west", "central", "east")


def axis_midpoint(axis_lat: np.ndarray, axis_lon: np.ndarray) -> tuple[float, float]:
    """(lat, lon) of the point halfway along the axis (great-circle length). Assumes no 0/360 seam on the axis, true
    for North Pacific ARs on IPART's 0-360 longitudes."""
    y, x = np.deg2rad(np.asarray(axis_lat, float)), np.asarray(axis_lon, float)
    xr_ = np.deg2rad(x)
    step = np.arccos(np.clip(np.sin(y[1:]) * np.sin(y[:-1]) + np.cos(y[1:]) * np.cos(y[:-1]) * np.cos(xr_[1:] - xr_[:-1]),
                             -1.0, 1.0))
    d = np.r_[0.0, np.cumsum(step)]
    return float(np.interp(d[-1] / 2, d, np.asarray(axis_lat, float))), float(np.interp(d[-1] / 2, d, x))


def load_records() -> pd.DataFrame:
    rec = pd.concat([pd.read_pickle(p) for p in sorted(OUTPUT.glob("season_*.pkl"))], ignore_index=True)
    rec["time"] = pd.to_datetime(rec["time"])
    return rec[np.isfinite(rec.j_core)].reset_index(drop=True)


def pool(rec: pd.DataFrame) -> pd.DataFrame:
    """One row per eligible track: its peak record plus motion diagnostics and the region."""
    rec = rec.copy()
    rec["mid_lat"], rec["mid_lon"] = zip(*[axis_midpoint(a, b) for a, b in zip(rec.axis_y, rec.axis_x)])
    peaks = rec.loc[rec.groupby("track").j_core.idxmax()].set_index("track")
    west, east, south, north = NORTH_PACIFIC_EXTENT
    peaks = peaks[peaks.centroid_x.between(west, east) & peaks.centroid_y.between(south, north)
                  & peaks.time.dt.month.isin(COLD_MONTHS)
                  & peaks.time.between(pd.Timestamp(FIRST_PEAK), pd.Timestamp(LAST_PEAK))
                  & ~peaks.is_relaxed.astype(bool)].copy()
    tr = rec[rec.track.isin(peaks.index)].sort_values(["track", "time"])
    g = tr.groupby("track")
    near = tr[(tr.time - tr.track.map(peaks.time)).abs() <= pd.Timedelta(hours=HALF_WINDOW_H)].groupby("track")
    peaks["mid_lon_window"] = near.mid_lon.mean()
    peaks["mid_lat_window"] = near.mid_lat.mean()
    peaks["mid_span_window"] = near.mid_lon.max() - near.mid_lon.min()
    peaks["centroid_span_window"] = near.centroid_x.max() - near.centroid_x.min()
    peaks["genesis_time"] = g.time.min()
    peaks["hours_since_genesis"] = (peaks.time - peaks.genesis_time).dt.total_seconds() / 3600
    peaks["duration_h"] = (g.time.max() - g.time.min()).dt.total_seconds() / 3600
    # unwrapped across 0/360: tracks can run on past 360 E into the Atlantic
    lat0, lon0 = np.deg2rad(tr.centroid_y.to_numpy()), np.deg2rad(tr.centroid_x.to_numpy())
    same = tr.track.to_numpy()[1:] == tr.track.to_numpy()[:-1]
    step = EARTH_RADIUS_KM * np.arccos(np.clip(np.sin(lat0[1:]) * np.sin(lat0[:-1]) + np.cos(lat0[1:]) * np.cos(lat0[:-1])
                                               * np.cos(lon0[1:] - lon0[:-1]), -1.0, 1.0))
    dlen = np.abs(np.diff(tr.length.to_numpy(float)))
    idx = tr.track.to_numpy()[1:]
    peaks["max_step_km"] = pd.Series(np.where(same, step, 0.0), index=idx).groupby(level=0).max().reindex(
        peaks.index, fill_value=0.0)
    excess = pd.Series(np.where(same, step - dlen / 2, -np.inf), index=idx).groupby(level=0).max()
    peaks["max_excess_km"] = excess.reindex(peaks.index, fill_value=-np.inf)   # step - |dL|/2, worst along the track
    peaks["coherent"] = peaks.max_excess_km <= MAX_HAUSDORFF_KM
    peaks["life_shift_lon"] = g.centroid_x.apply(lambda x: float(np.rad2deg(np.unwrap(np.deg2rad(x.to_numpy())))[-1]
                                                                  - x.iloc[0]))
    bounds = peaks.mid_lon_window[peaks.coherent].quantile(np.arange(1, N_REGIONS) / N_REGIONS).to_numpy()
    peaks["region"] = np.digitize(peaks.mid_lon_window, bounds)
    out = peaks.reset_index()
    out.attrs["region_bounds"] = bounds.tolist()
    return out


def choose(rec: pd.DataFrame, n: int = N_CANDIDATES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(chosen peaks, eligible pool incl. incoherent tracks, flagged); chosen ordered by region, then strength."""
    eligible = pool(rec)
    quota = [n // N_REGIONS + (k < n % N_REGIONS) for k in range(N_REGIONS)]
    by_time = rec.set_index(["track", "time"]).sort_index()
    chosen, skipped = [], 0
    for _, p in eligible[eligible.coherent].sort_values("j_core", ascending=False).iterrows():
        if quota[p.region] == 0:
            continue
        same = False
        for c in chosen:
            if (c.track, p.time) in by_time.index:
                other = by_time.loc[(c.track, p.time)]
                if link_distance(other.axis_y, other.axis_x, p.axis_y, p.axis_x) <= MAX_HAUSDORFF_KM:
                    same = True
                    break
        if same:
            skipped += 1
            continue
        chosen.append(p)
        quota[p.region] -= 1
    out = pd.DataFrame(chosen, columns=eligible.columns).sort_values(["region", "j_core"], ascending=[True, False])
    print(f"{rec.track.nunique()} NH tracks, {len(eligible)} eligible, {int(eligible.coherent.sum())} coherent; region bounds "
          f"{eligible.attrs['region_bounds']} deg E; chose {len(out)} ({out.region.value_counts().sort_index().tolist()}"
          f" per region), skipped {skipped} as the same AR; unfilled quota {quota}")
    out.attrs = eligible.attrs
    return out, eligible


def main() -> None:
    cand, eligible = choose(load_records())
    cand.to_pickle(OUTPUT / "candidates.pkl")
    eligible.to_pickle(OUTPUT / "pool.pkl")
    cases = []
    for _, p in cand.iterrows():
        peak = np.datetime64(p.time, "h")
        cases.append({
            "id": f"npac_{np.datetime_as_string(peak, unit='h').replace('T', '_')}",
            "region": "npac",
            "start": np.datetime_as_string(peak - np.timedelta64(LEAD_H, "h"), unit="m"),
            "era5_peak_hour": float(LEAD_H),
            "era5_peak_lat": float(p.centroid_y), "era5_peak_lon": float(p.centroid_x),
            "era5_peak_ivt": float(p.j_core),
            "era5_region": REGION_NAMES[p.region], "era5_mid_lon_window": float(p.mid_lon_window),
            "era5_mid_lat_window": float(p.mid_lat_window),
            "era5_hours_since_genesis": float(p.hours_since_genesis),
            "era5_max_step_km": float(p.max_step_km),
            "era5_track": p.track,
            "era5_length_km": float(p.length), "era5_width_km": float(p.width),
            "era5_axis_lat": [float(x) for x in p.axis_y], "era5_axis_lon": [float(x) for x in p.axis_x],
        })
    meta = {"source": "era5_candidates/select_candidates.py", "days": SCREEN_H // 24,
            "era5_peak": "track maximum of half-max core mean |IVT| (kg m-1 s-1), IPART centroid at that time",
            "region_bounds_deg_e": cand.attrs["region_bounds"], "region_names": list(REGION_NAMES),
            "ipart": {**DETECT_PARAMS, "thr_half_days": THR_HALF_DAYS, "max_hausdorff_km": MAX_HAUSDORFF_KM},
            "north_pacific_extent": list(NORTH_PACIFIC_EXTENT), "cases": cases}
    (OUTPUT / "ar_cases.json").write_text(json.dumps(meta, indent=1))
    print(f"-> {OUTPUT / 'ar_cases.json'}; peak IVT range {cand.j_core.min():.0f}-{cand.j_core.max():.0f}")


if __name__ == "__main__":
    main()
