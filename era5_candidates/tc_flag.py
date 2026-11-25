"""Tropical-cyclone rule for the ERA5 candidate ARs (user, 2026-11-24), from IBTrACS v04r01 best tracks (data/ibtracs).

A track is rejected (``near_tc``) if a best-track position (Western and Eastern North Pacific files; any stage:
tropical, subtropical, mixed, extratropical or disturbance) lies within NEAR_DEG of great-circle arc of its peak-time
IPART axis at any time in the cost window (peak +/- half_window_h). Applied to the whole eligible pool before the
candidates are ranked (select_candidates.py); the nearest storm in the window is recorded for every track, flagged or
not. The rule vets the observed event only: a JCM forecast started LEAD_H earlier need not contain the same storm.
Reasoning and literature: supporting_info/README.md, "Cyclone rejection rule".
"""
from __future__ import annotations

import pathlib

import netCDF4
import numpy as np
import pandas as pd

from ar_tools.straighten import EARTH_RADIUS_KM

ROOT = pathlib.Path(__file__).resolve().parents[1]
IBTRACS = [ROOT / "data" / "ibtracs" / f"IBTrACS.{b}.v04r01.nc" for b in ("WP", "EP")]
# AR points within 8 degrees of great-circle distance of a tropical-cyclone track point are removed in the
# TempestExtremes AR workflow (NodeFileFilter --bydist 8.0) [citation to insert: Ullrich et al. 2021, GMD, Sect. 3.5]
NEAR_DEG = 8.0
IBTRACS_EPOCH = pd.Timestamp("1858-11-17")   # IBTrACS ``time`` units: days since 1858-11-17 00:00:00


def load_tracks(paths: list[pathlib.Path] = IBTRACS) -> pd.DataFrame:
    """One row per best-track position: sid, name, time, lat, lon (0-360), nature (IBTrACS: TS tropical, SS
    subtropical, ET extratropical, DS disturbance, MX mixed, NR not reported), wind (``usa_wind``, kt as archived; NaN
    if missing) and the storm's lifetime maximum wind. Storms in both files (basin crossers) are kept once."""
    frames = []
    for path in paths:
        with netCDF4.Dataset(path) as d:
            d.set_auto_mask(True)
            ok = ~np.ma.getmaskarray(d["time"][:])
            storm, _ = np.nonzero(ok)
            wind = np.ma.filled(d["usa_wind"][:].astype(float), np.nan)

            def text(name: str) -> np.ndarray:
                return np.array(["".join(r).strip() for r in np.ma.filled(d[name][:], b"").astype(str)])

            nature = np.ma.filled(d["nature"][:], b"").astype(str)
            frames.append(pd.DataFrame(dict(
                sid=text("sid")[storm], name=text("name")[storm],
                time=IBTRACS_EPOCH + pd.to_timedelta(np.asarray(d["time"][:][ok], float), unit="D"),
                lat=np.ma.filled(d["lat"][:], np.nan)[ok].astype(float),
                lon=np.ma.filled(d["lon"][:], np.nan)[ok].astype(float) % 360.0,
                nature=np.char.add(nature[..., 0], nature[..., 1])[ok], wind_kt=wind[ok],
                max_wind_kt=np.nanmax(np.where(np.isnan(wind), -np.inf, wind), axis=1)[storm])))
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["sid", "time"])
    out["time"] = out.time.dt.round("min")
    return out.replace({"max_wind_kt": {-np.inf: np.nan}})


def axis_distance_km(axis_lat: np.ndarray, axis_lon: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Great-circle distance (km) from each (lat, lon) to the nearest axis point."""
    a, b = np.deg2rad(np.asarray(axis_lat, float))[None, :], np.deg2rad(np.asarray(lat, float))[:, None]
    dl = np.deg2rad(np.asarray(lon, float)[:, None] - np.asarray(axis_lon, float)[None, :])
    cosd = np.clip(np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(dl), -1.0, 1.0)
    return EARTH_RADIUS_KM * np.arccos(cosd).min(axis=1)


def nearest_storm(peak: pd.Timestamp, axis_lat: np.ndarray, axis_lon: np.ndarray, tracks: pd.DataFrame,
                  half_window_h: float) -> dict:
    """The best-track position nearest the axis among those within ``half_window_h`` of ``peak``: ``near_tc`` and,
    if any storm is in the window, its distance, name, id, nature and wind there, lifetime maximum wind and time
    relative to the peak."""
    near = tracks[(tracks.time - peak).abs() <= pd.Timedelta(hours=half_window_h)]
    if not len(near):
        return dict(near_tc=False)
    d = axis_distance_km(axis_lat, axis_lon, near.lat.to_numpy(), near.lon.to_numpy())
    s = near.iloc[int(np.argmin(d))]
    return dict(near_tc=bool(d.min() <= np.deg2rad(NEAR_DEG) * EARTH_RADIUS_KM), tc_distance_km=float(d.min()),
                tc_name=s["name"], tc_sid=s.sid, tc_nature=s.nature, tc_wind_kt=float(s.wind_kt),
                tc_max_wind_kt=float(s.max_wind_kt), tc_hour=float((s.time - peak).total_seconds() / 3600))
