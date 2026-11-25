import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ipart")
from select_screen import run  # noqa: E402

START = np.datetime64("2020-01-01T00")


def screen_case(tmp_path, peak_h=144.0, era5_lat=40.0):
    """A synthetic 10-day 'screen': one NE-ward AR at 35-45N drifting east, |IVT| peaking at peak_h."""
    lat, lon = np.arange(-90.0, 90.1, 1.0), np.arange(0.0, 360.0, 1.0)
    hours = np.arange(6, 241, 6)
    glat, glon = np.meshgrid(lat, lon, indexing="ij")
    u, v = [], []
    for h in hours:
        x0 = 170.0 + h / 6
        s = (glon - x0) * np.cos(np.deg2rad(40)) + (glat - 40)
        n = (glat - 40) - (glon - x0) * np.cos(np.deg2rad(40))
        amp = 300 + 500 * np.exp(-((h - peak_h) / 48.0) ** 2)
        mag = amp * np.exp(-(n / 3.0) ** 2) * np.exp(-(s / 18.0) ** 8) + 20
        u.append(mag * np.cos(np.deg2rad(40)))
        v.append(mag * np.sin(np.deg2rad(40)))
    (tmp_path / "case").mkdir()
    np.savez(tmp_path / "case" / "screen_ivt.npz", ivt_u=np.array(u, np.float32), ivt_v=np.array(v, np.float32),
             hours=hours, lat=lat, lon=lon, start=np.array(str(START)), case=np.array("case"))
    x144 = 170.0 + 144 / 6
    axis_lon = np.arange(x144 - 12, x144 + 12.1, 1.0)
    cases = {"region_bounds_deg_e": [167.0, 196.3], "cases": [{
        "id": "case", "era5_region": "central", "era5_peak_ivt": 900.0,
        "era5_axis_lat": list(era5_lat + (axis_lon - x144)), "era5_axis_lon": list(axis_lon)}]}
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    return tmp_path


def test_matched_target_and_frozen_weights(tmp_path):
    root = screen_case(tmp_path)
    s = run("case", root / "cases.json", root)
    assert s["valid"] and s["matched_era5"]
    assert 138 <= s["peak_hour"] <= 150
    w = np.load(root / "case" / "weights.npz")
    z = np.load(root / "case" / "screen_ivt.npz")
    ivt = np.hypot(z["ivt_u"].astype(float), z["ivt_v"].astype(float))
    for k, h in enumerate(w["hours"]):
        i = int(np.flatnonzero(z["hours"] == h)[0])
        # frozen weights reproduce the core mean at each window time
        np.testing.assert_allclose((w["weights"][k] * ivt[i]).sum(), w["j_core"][k], rtol=1e-10)
    assert set(w["hours"]) <= set(np.arange(s["peak_hour"] - 12, s["peak_hour"] + 12.1, 6))
    # the one peak definition: c = half the track's largest |IVT|, the peak at the largest excess integral, the core
    # the region above c there, the strength the integral per unit core area
    p = np.load(root / "case" / "peak.npz")
    rec = pd.read_pickle(root / "case" / "records.pkl")
    tr = rec[rec.track == s["target_track"]]
    assert p["threshold"] == pytest.approx(0.5 * tr.object_max.max())
    assert p["peak_hour"] == s["peak_hour"] == tr.hour[tr.excess.idxmax()]
    i = int(np.flatnonzero(z["hours"] == p["peak_hour"])[0])
    assert p["core"].any() and (ivt[i][p["core"]] >= p["threshold"]).all()
    assert s["peak_j"] == pytest.approx(float(p["excess"] / p["core_area_km2"]))
    assert 0 < s["peak_j"] < p["threshold"] and s["peak_core_inside_mask"] > 0.9


def test_unmatched_ar_still_valid(tmp_path):
    root = screen_case(tmp_path, era5_lat=10.0)      # the ERA5 axis 30 deg south: no match, but JCM has an AR
    s = run("case", root / "cases.json", root)
    assert s["valid"] and not s["matched_era5"] and s["matched_track"] is None


def test_peak_outside_accepted_hours_is_invalid(tmp_path):
    root = screen_case(tmp_path, peak_h=200.0)
    s = run("case", root / "cases.json", root)
    assert not s["valid"]
