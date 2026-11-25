"""Detection diagnostics A and B (user, 2026-11-23): where does IPART lose a target AR, and does an independent
detector see it? One chosen case per call; reruns IPART on the case's screen (as select_screen.py, same objects).

At each 6-h time of the JCM peak +/- 12 h, relative to the target's footprint F (its IPART mask at the nearest time it
is tracked; itself where tracked):
A. IPART, in the order of its own filters (ipart/AR_detector.py v3.6.1; parameters ar_tools.detect.DETECT_PARAMS):
   1. the THR anomaly region (anomaly > thres_low, 4-connected, as areaFilt) that covers most of F: its share of F and
      area against min_area / max_area (_findARs, AR_detector.py:1642-1647);
   2. its centroid latitude rule (AR_detector.py:1719-1722);
   3. an IPART record whose mask covers part of F (survives the length / L/W filters of getARData, :889-904);
   4. that record in a kept track (trackARs / filterTracks, and select_screen's Northern Hemisphere rule), and
      whether the track is the target's.
   ``stage`` is the first of these the plume fails: "no anomaly", "area > max", "area < min", "latitude",
   "length or L/W", "track dropped", "other track", or "target".
B. A threshold detector with no time filter: the 4-connected region of |IVT| >= THRESHOLD_IVT covering most of F,
   its area, length (extent along its principal axis), width (area / length, IPART's definition), L/W, and whether
   it meets length >= MIN_LENGTH_KM and L/W >= MIN_LW.
Also the isoperimetric quotient Q = 4 pi A / P^2 (grid cells) of F and of the threshold region: the filter of the
IPART paper (Q > 0.7 removed, GMD Sect. 2.2; SAFARI-AR-tools LESSONS) that v3.6.1 has commented out (:924-926).

    python diagnose_detection.py <case id>      # diagnose.sbatch; writes OUTPUT/<case>/detection_diag.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr
from skimage import measure

from ar_tools.detect import DETECT_PARAMS, detect

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "jcm_screen"
RECORD_H = 6.0            # IPART's time step (jcm/screen_forecast.py: SCREEN_INTERVAL_H)
HALF_WINDOW_H = 12.0      # era5_candidates/select_candidates.py: HALF_WINDOW_H
# Detector B: IVT >= 250 kg m-1 s-1 and length >= 2000 km [citation to insert: Rutz et al. 2014], with the
# length/width >= 2 of [citation to insert: Guan and Waliser 2015] (also IPART's min_LW and min_length).
THRESHOLD_IVT = 250.0
MIN_LENGTH_KM = float(DETECT_PARAMS["min_length"])
MIN_LW = float(DETECT_PARAMS["min_LW"])
Q_MAX = 0.7               # IPART paper: candidates with Q > 0.7 removed (SAFARI-AR-tools LESSONS_LEARNED.md)
EARTH_RADIUS_KM = 6371.0  # as ipart.AR_detector.prepareMeta


def cell_areas(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Grid-cell areas (km2) as IPART computes them (AR_detector.prepareMeta)."""
    from ipart.utils import funcs
    return np.asarray(funcs.dLongitude(lat, lon, R=EARTH_RADIUS_KM) * funcs.dLatitude(lat, lon, R=EARTH_RADIUS_KM))


def covering_region(mask: np.ndarray, footprint: np.ndarray) -> tuple[np.ndarray, float]:
    """(the 4-connected, zonally cyclic region of ``mask`` holding most cells of ``footprint``, the share of the
    footprint it holds); an all-False region and 0 if none overlaps."""
    from ipart.AR_detector import cyclicLabel
    labels = np.asarray(cyclicLabel(np.asarray(mask, dtype=int), connectivity=1, iszonalcyclic=True))
    hit = labels[footprint & (labels > 0)]
    if not hit.size:
        return np.zeros(mask.shape, bool), 0.0
    k = int(np.bincount(hit).argmax())
    return labels == k, float((hit == k).sum() / footprint.sum())


def isoperimetric_quotient(region: np.ndarray) -> float:
    """4 pi A / P^2 in grid cells (skimage regionprops, as IPART's commented-out filter); 1 for a disc.
    The region is rolled off the 0/360 seam first if it touches it."""
    if not region.any():
        return float("nan")
    if region[:, 0].any() or region[:, -1].any():
        empty = np.flatnonzero(~region.any(axis=0))
        if not empty.size:
            return float("nan")           # circles the globe
        region = np.roll(region, -int(empty[0]), axis=1)
    rp = max(measure.regionprops(measure.label(region.astype(int), connectivity=1)), key=lambda r: r.area)
    return float(4.0 * np.pi * rp.area / rp.perimeter ** 2) if rp.perimeter > 0 else float("nan")


def length_width(region: np.ndarray, areas: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[float, float, float]:
    """(area km2, length km, width km): length = extent along the principal axis of the cells on a plane tangent at
    their centroid (x = R cos(lat0) dlon, y = R dlat); width = area / length (ipart getARData)."""
    jj, ii = np.nonzero(region)
    if jj.size < 2:
        return float(areas[region].sum()), 0.0, 0.0
    w = areas[jj, ii]
    lon_c = np.rad2deg(np.angle(np.sum(w * np.exp(1j * np.deg2rad(lon[ii])))))     # circular mean
    lat_c = float(np.average(lat[jj], weights=w))
    x = EARTH_RADIUS_KM * np.cos(np.deg2rad(lat_c)) * np.deg2rad((lon[ii] - lon_c + 180.0) % 360.0 - 180.0)
    y = EARTH_RADIUS_KM * np.deg2rad(lat[jj] - lat_c)
    xy = np.stack([x - np.average(x, weights=w), y - np.average(y, weights=w)])
    _, vec = np.linalg.eigh(np.cov(xy, aweights=w))
    along = vec[:, -1] @ xy
    area = float(w.sum())
    length = float(along.max() - along.min())
    return area, length, area / length if length > 0 else 0.0


def ipart_stage(share: float, area: float, lat_ok: bool, record_found: bool, track, target: int) -> str:
    """The first IPART step the plume fails (module docstring, A)."""
    if share == 0.0:
        return "no anomaly"
    if area > DETECT_PARAMS["max_area"]:
        return "area > max"
    if area < DETECT_PARAMS["min_area"]:
        return "area < min"
    if not lat_ok:
        return "latitude"
    if not record_found:
        return "length or L/W"
    if track is None:
        return "track dropped"
    return "target" if track == target else "other track"


def load_ivt(out: pathlib.Path) -> tuple[np.ndarray, xr.DataArray, xr.DataArray]:
    """(forecast hours, ivt_u, ivt_v on (time, lat, lon)) of a case's screen forecast."""
    z = np.load(out / "screen_ivt.npz")
    hours = z["hours"].astype(float)
    coords = dict(time=np.datetime64(str(z["start"])) + hours.astype("timedelta64[h]"), lat=z["lat"].astype(float),
                  lon=z["lon"].astype(float))
    u, v = (xr.DataArray(z[k].astype(float), coords, ("time", "lat", "lon")) for k in ("ivt_u", "ivt_v"))
    return hours, u, v


def reference_hour(tracked: np.ndarray, hour: float, peak_hour: float) -> float:
    """The tracked hour nearest ``hour`` (itself where tracked); of two equally near, the one nearer the peak."""
    d = np.abs(tracked - hour)
    return float(min(tracked[d == d.min()], key=lambda t: abs(t - peak_hour)))


def run(case_id: str, output: pathlib.Path = OUTPUT) -> list[dict]:
    out = output / case_id
    s = json.loads((out / "screen.json").read_text())
    rec = pd.read_pickle(out / "records.pkl")
    hours, u, v = load_ivt(out)
    lat, lon, times = u.lat.values, u.lon.values, u.time.values
    labels, records, ano = detect(u, v, return_anomaly=True)
    labels = labels.values
    areas = cell_areas(lat, lon)
    target = int(s["target_track"])
    tr = rec[rec.track == target].set_index("hour")
    tracked = np.array(sorted(h for h in tr.index if abs(h - s["peak_hour"]) <= HALF_WINDOW_H))
    low = np.abs(lat) <= DETECT_PARAMS["min_lat"]

    rows = []
    for h in s["peak_hour"] + RECORD_H * np.arange(-2, 3):
        if h not in hours:
            continue
        i = int(np.flatnonzero(hours == h)[0])
        # footprint: the target's own mask where tracked, else at the nearest tracked time (the one nearer the peak)
        ref = reference_hour(tracked, h, s["peak_hour"])
        i_ref = int(np.flatnonzero(hours == ref)[0])
        footprint = labels[i_ref] == int(tr.loc[ref].id)
        if not footprint.any():
            raise ValueError(f"{case_id}: IPART rerun has no object {tr.loc[ref].id} at hour {ref}")
        ivt = np.hypot(u.values[i], v.values[i])
        row = dict(case=case_id, hour=float(h), rel_hour=float(h - s["peak_hour"]), tracked=bool(h in tracked),
                   footprint_hour=ref, footprint_q=isoperimetric_quotient(footprint),
                   footprint_ivt=float((ivt * areas)[footprint].sum() / areas[footprint].sum()))

        # A1: the anomaly region and its area
        region, share = covering_region(ano[i] > DETECT_PARAMS["thres_low"], footprint)
        area = float(areas[region].sum())
        # A2: IPART's latitude rule (anomaly-weighted centroid row; half the cells equatorward of min_lat)
        lat_ok = True
        if region.any():
            rp = measure.regionprops(region.astype(int), intensity_image=ano[i])[0]
            c_lat = lat[int(rp.weighted_centroid[0])]
            lat_ok = not ((abs(c_lat) <= DETECT_PARAMS["min_lat"] and region[low].sum() / region.sum() >= 0.5)
                          or abs(c_lat) >= DETECT_PARAMS["max_lat"])
            row["anomaly_centroid_lat"] = float(c_lat)
        # A3: an IPART object over the footprint
        ids = labels[i][footprint & (labels[i] > 0)]
        obj = int(np.bincount(ids).argmax()) if ids.size else None
        track = None
        if obj is not None:
            r = records[(records.id == obj) & (pd.to_datetime(records.time) == pd.Timestamp(times[i]))].iloc[0]
            kept = rec[(rec.id == obj) & (rec.hour == h)]
            track = int(kept.track.iloc[0]) if len(kept) else None
            row.update(ipart_share=float((ids == obj).sum() / footprint.sum()), ipart_length_km=float(r.length),
                       ipart_lw=float(r.LW_ratio), ipart_relaxed=bool(r.is_relaxed), ipart_area_km2=float(r.area),
                       ipart_q=isoperimetric_quotient(labels[i] == obj))
        row.update(anomaly_share=share, anomaly_area_km2=area, ipart_track=track,
                   stage=ipart_stage(share, area, lat_ok, obj is not None, track, target))

        # B: the threshold detector
        t_region, t_share = covering_region(ivt >= THRESHOLD_IVT, footprint)
        t_area, t_len, t_wid = length_width(t_region, areas, lat, lon)
        row.update(thr_share=t_share, thr_area_km2=t_area, thr_length_km=t_len, thr_width_km=t_wid,
                   thr_lw=t_len / t_wid if t_wid > 0 else float("nan"), thr_q=isoperimetric_quotient(t_region),
                   thr_is_ar=bool(t_share > 0 and t_len >= MIN_LENGTH_KM and t_wid > 0 and t_len / t_wid >= MIN_LW))
        rows.append(row)
    (out / "detection_diag.json").write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    print(pd.DataFrame(run(sys.argv[1])).round(2).to_string(index=False))
