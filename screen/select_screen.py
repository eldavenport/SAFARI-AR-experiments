"""Stage 3: IPART on one JCM screen forecast; choose the case's target AR, its peak and the cost's threshold.

Rules (plan and user decisions of 2026-11-20), the same as for the ERA5 candidates where they apply:
- IPART detection and tracking with ar_tools.detect's settings, on JCM's own T255 grid (THR kernel by physical size).
- The one peak definition, as for ERA5 (user 2026-11-25; ar_tools.cost.excess_peak; supporting_info/README.md):
  c = half the object's largest |IVT| over its track; the peak is the record with the largest excess integral of
  (|IVT| - c) over the level-set core; the strength is J = that integral per unit core area (j_excess), the value of
  the cost ivt_ar_excess at the peak. IPART only identifies the object.
- Eligible JCM track: peak centroid in NORTH_PACIFIC_EXTENT, peak record non-relaxed, coherent (rule A,
  ar_tools.detect.track_coherence), peak hour in PEAK_ACCEPT_H.
- Target: the eligible track matching the ERA5 AR (a JCM record within HALF_WINDOW_H of the ERA5 peak whose axis is
  within IPART's linking distance of the ERA5 peak axis; the closest), else the strongest eligible track; the case is
  valid if there is a target. `matched_era5` records which.
- For stage 4 (jcm/ar_core_cost.py): peak.npz holds c, the peak hour and the target's core at the peak (the seed of
  the adjoint run's hourly cores), with the excess integral and core area at each record of the track.
- Trajectory check and diagnostics: weights.npz holds, at every 6-h record of the target within peak +/-
  HALF_WINDOW_H, the half-max core on the straightened AR as model-grid weights W_t = S_t^T (core_t / n_t)
  (ar_tools.cost), so W_t . |IVT_t| is the straightened core mean at t (records with an empty straightened core are
  left out).

    python select_screen.py <case id>       # select_screen.sbatch; writes OUTPUT/<case>/{screen.json, peak.npz,
                                            # weights.npz, records.pkl}
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr

from ar_tools.cost import core_mean, excess_peak, gaussian_cell_area, grid_weights
from ar_tools.detect import MAX_HAUSDORFF_KM, detect, link_distance, track, track_coherence

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "era5_candidates"))
from common import LEAD_H, NORTH_PACIFIC_EXTENT  # noqa: E402
from select_candidates import HALF_WINDOW_H, REGION_NAMES, axis_midpoint  # noqa: E402

CASES = ROOT / "output" / "era5_candidates" / "ar_cases.json"
OUTPUT = ROOT / "output" / "jcm_screen"
# Accepted JCM peak hours: SAFARI-DA's lead144 rule, 144 +/- PEAK_SHIFT_H (24 h) and no earlier than one adjoint block
# (4 h) after hour 120, so a 5-day state lies on the block grid (jcm/run_ar_peak.py:74-77).
PEAK_ACCEPT_H = (120.0 + 4 - 1, 144.0 + 24)


def run(case_id: str, cases: pathlib.Path = CASES, output: pathlib.Path = OUTPUT) -> dict:
    meta = json.loads(cases.read_text())
    case = {c["id"]: c for c in meta["cases"]}[case_id]
    out = output / case_id
    z = np.load(out / "screen_ivt.npz")
    start = np.datetime64(str(z["start"]))
    times = start + z["hours"].astype("timedelta64[h]")
    lat, lon = z["lat"].astype(float), z["lon"].astype(float)
    coords = dict(time=times, lat=lat, lon=lon)
    u = xr.DataArray(z["ivt_u"].astype(float), coords, ("time", "lat", "lon"))
    v = xr.DataArray(z["ivt_v"].astype(float), coords, ("time", "lat", "lon"))
    ivt = np.hypot(u.values, v.values)

    labels, records = detect(u, v)
    tracks = track(records)
    rows, peak_core = [], {}
    tindex = pd.DatetimeIndex(times)
    area = np.broadcast_to(gaussian_cell_area(lon.size, lat.size)[:, None], ivt.shape[1:])
    for k, t in enumerate(tracks):
        if not (t.centroid_y > 0).all():
            continue
        index = [tindex.get_loc(pd.Timestamp(time)) for time in t.time]
        masks = np.stack([labels.values[i] == ar for i, ar in zip(index, t.id)])
        c, excess, core_area, cores = excess_peak(ivt[index], masks, area)
        n_peak = int(excess.argmax())
        peak_core[k] = cores[n_peak], float(area[cores[n_peak] & masks[n_peak]].sum() / core_area[n_peak])
        for n, (_, r) in enumerate(t.iterrows()):
            i = index[n]
            j, _, _ = core_mean(ivt[i], masks[n], r.axis_y, r.axis_x, lat, lon)
            rows.append({**r.to_dict(), "track": k, "j_core": j, "hour": float(z["hours"][i]), "threshold": c,
                         "excess": excess[n], "core_area_km2": core_area[n],
                         "j_excess": excess[n] / core_area[n] if core_area[n] else np.nan,
                         "object_max": float(ivt[i][masks[n]].max())})
    rec = pd.DataFrame(rows)
    rec["time"] = pd.to_datetime(rec["time"])
    rec.to_pickle(out / "records.pkl")

    summary = dict(case=case_id, era5_region=case["era5_region"], era5_peak_ivt=case["era5_peak_ivt"],
                   n_nh_tracks=int(rec.track.nunique()) if len(rec) else 0, valid=False)
    if len(rec):
        peaks = rec.loc[rec.groupby("track").excess.idxmax()].set_index("track")
        peaks["max_excess_km"] = track_coherence(rec).reindex(peaks.index)
        west, east, south, north = NORTH_PACIFIC_EXTENT
        peaks["eligible"] = (peaks.centroid_x.between(west, east) & peaks.centroid_y.between(south, north)
                             & ~peaks.is_relaxed.astype(bool) & (peaks.max_excess_km <= MAX_HAUSDORFF_KM)
                             & peaks.hour.between(*PEAK_ACCEPT_H))
        # match with the ERA5 AR at its peak (start + LEAD_H)
        era5_t = pd.Timestamp(start + np.timedelta64(LEAD_H, "h"))
        near = rec[(rec.time - era5_t).abs() <= pd.Timedelta(hours=HALF_WINDOW_H)]
        dist = pd.Series({i: link_distance(case["era5_axis_lat"], case["era5_axis_lon"], r.axis_y, r.axis_x)
                          for i, r in near.iterrows()}, dtype=float)
        matched = near.loc[dist[dist <= MAX_HAUSDORFF_KM].index]
        matched_track = int(matched.track.loc[dist.loc[matched.index].idxmin()]) if len(matched) else None
        summary.update(n_eligible=int(peaks.eligible.sum()), matched_track=matched_track,
                       match_distance_km=float(dist.min()) if len(dist) else None,
                       matched_track_eligible=bool(matched_track is not None and peaks.eligible.get(matched_track)))
        el = peaks[peaks.eligible]
        target = matched_track if summary["matched_track_eligible"] else (int(el.j_excess.idxmax()) if len(el) else None)
        if target is not None:
            p = peaks.loc[target]
            tr = rec[rec.track == target].sort_values("time")
            core, inside = peak_core[target]
            np.savez(out / "peak.npz", core=core, threshold=float(p.threshold), peak_hour=float(p.hour),
                     excess=float(p.excess), core_area_km2=float(p.core_area_km2), lat=lat, lon=lon,
                     track_hours=tr.hour.to_numpy(float), track_excess=tr.excess.to_numpy(float),
                     track_core_area_km2=tr.core_area_km2.to_numpy(float))
            win = tr[((tr.time - p.time).abs() <= pd.Timedelta(hours=HALF_WINDOW_H)) & np.isfinite(tr.j_core)]
            weights, j_core, j_whole, hours, mids = [], [], [], [], []
            for _, r in win.iterrows():
                i = tindex.get_loc(r.time)
                j, geom, core = core_mean(ivt[i], labels.values[i] == r.id, r.axis_y, r.axis_x, lat, lon)
                s = geom.apply(ivt[i])
                weights.append(grid_weights([geom], [core], ivt[i].shape)[0])
                j_core.append(j)
                j_whole.append(float(np.nanmean(s[geom.apply_mask(labels.values[i] == r.id)])))
                hours.append(float(z["hours"][i]))
                mids.append(axis_midpoint(r.axis_y, r.axis_x))
            np.savez(out / "weights.npz", weights=np.stack(weights), hours=np.array(hours), lat=lat, lon=lon,
                     j_core=np.array(j_core), j_whole=np.array(j_whole), peak_hour=float(p.hour))
            mid_lon = float(np.mean([m[1] for m in mids]))
            region = int(np.digitize(mid_lon, meta["region_bounds_deg_e"]))
            summary.update(valid=True, matched_era5=bool(target == matched_track), target_track=target,
                           peak_hour=float(p.hour), peak_time=str(p.time), peak_lat=float(p.centroid_y),
                           peak_lon=float(p.centroid_x), peak_j=float(p.j_excess),
                           peak_threshold=float(p.threshold), peak_core_area_km2=float(p.core_area_km2),
                           peak_object_max=float(p.object_max), peak_core_inside_mask=inside,
                           peak_at_track_end=bool(p.hour in (tr.hour.iloc[0], tr.hour.iloc[-1])),
                           window_j_core=[float(x) for x in j_core], window_j_whole=[float(x) for x in j_whole],
                           window_hours=hours, mid_lon_window=mid_lon,
                           mid_lat_window=float(np.mean([m[0] for m in mids])), jcm_region=REGION_NAMES[region],
                           hours_since_genesis=float((p.time - tr.time.iloc[0]).total_seconds() / 3600),
                           length_km=float(p.length), max_excess_km=float(p.max_excess_km))
        else:
            summary["reason"] = "no eligible North Pacific AR peaking at hours %g-%g" % PEAK_ACCEPT_H
    else:
        summary["reason"] = "no Northern Hemisphere AR track"
    (out / "screen.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1])))
