import numpy as np
import pandas as pd
import pytest

from common import FIRST_PEAK, LAST_PEAK, seasons

pytest.importorskip("ipart")
from select_candidates import axis_midpoint, choose  # noqa: E402

AXIS = np.arange(-20.0, 20.1, 1.0)   # axis longitudes relative to its midpoint


def rec(track, time, j, lat, lon, relaxed=False, length=3000.0, core_area=1.0):
    return {"track": track, "time": pd.Timestamp(time), "excess": j * core_area, "core_area_km2": core_area,
            "threshold": 0.0, "object_max": 0.0, "centroid_y": lat, "centroid_x": lon,
            "axis_y": np.full_like(AXIS, lat), "axis_x": AXIS + lon, "is_relaxed": relaxed, "length": length}


def test_axis_midpoint_of_parallel():
    assert axis_midpoint(np.full(41, 40.0), np.arange(160.0, 200.1, 1.0)) == pytest.approx((40.0, 180.0))
    lat = np.arange(30.0, 50.1, 1.0)   # along a meridian: halfway in latitude
    assert axis_midpoint(lat, np.full_like(lat, 200.0)) == pytest.approx((40.0, 200.0))


def test_regions_quota_same_ar_and_eligibility():
    t = "2015-01-10T00"
    rows = [rec("w1", t, 990, 40, 150), rec("w2", t, 980, 45, 150),   # w2 within ~556 km of w1: same AR
            rec("w3", "2015-01-20T00", 970, 40, 150),
            rec("c1", t, 500, 40, 185), rec("c2", "2015-02-05T00", 490, 40, 185), rec("c3", "2015-03-05T00", 480, 40, 185),
            rec("e1", t, 400, 40, 220), rec("e2", "2015-02-05T00", 390, 40, 220), rec("e3", "2015-03-05T00", 380, 40, 220),
            rec("x1", t, 999, 40, 230, relaxed=True),                    # relaxed peak: not eligible
            rec("x2", "2015-07-01T00", 999, 40, 150)]                     # July: not eligible
    out, pool = choose(pd.DataFrame(rows), n=3)
    assert set(pool.track) == {"w1", "w2", "w3", "c1", "c2", "c3", "e1", "e2", "e3"}
    # one per region despite the strong western tail; strongest first within each
    assert list(out.track) == ["w1", "c1", "e1"]
    out, _ = choose(pd.DataFrame(rows), n=6)
    assert sorted(out.track) == ["c1", "c2", "e1", "e2", "w1", "w3"]       # w2 skipped as the same AR as w1


def test_region_uses_window_mean_midpoint():
    # peak (06 UTC) midpoint at 180E; the window mean over 00-18 UTC is 185E
    rows = [rec("m", "2015-01-10T00", 500, 40, 170), rec("m", "2015-01-10T06", 900, 40, 180),
            rec("m", "2015-01-10T12", 600, 40, 190), rec("m", "2015-01-10T18", 550, 40, 200),
            rec("m", "2015-01-12T00", 300, 40, 240)]                     # outside the window: ignored
    _, pool = choose(pd.DataFrame(rows), n=1)
    assert pool.iloc[0].mid_lon_window == pytest.approx(185.0)
    assert pool.iloc[0].hours_since_genesis == 6


def test_seasons_cover_the_allowed_peaks():
    s = seasons()
    assert s[0][0] == FIRST_PEAK and s[-1][1] == LAST_PEAK
    assert len(s) == 14


def test_incoherent_track_excluded():
    # a track whose centroid jumps 40 deg of longitude (~3400 km at 40N) in 6 h is not chosen, even if strongest
    rows = [rec("j", "2015-01-10T00", 999, 40, 150), rec("j", "2015-01-10T06", 990, 40, 190),
            rec("k", "2015-01-20T00", 500, 40, 150), rec("k", "2015-01-20T06", 510, 40, 152)]
    out, pool = choose(pd.DataFrame(rows), n=3)
    assert dict(zip(pool.track, pool.coherent)) == {"j": False, "k": True}
    assert list(out.track) == ["k"]


def test_growth_explains_centroid_step():
    # 1300 km centroid step while the AR grows by 4000 km (a merge at its head): coherent, as for pnw_2022-12-18
    dlon = 1300 / (6371 * np.cos(np.deg2rad(40)) * np.pi / 180)
    rows = [rec("g", "2015-01-10T00", 800, 40, 150, length=6600), rec("g", "2015-01-10T06", 900, 40, 150 + dlon,
                                                                       length=10600)]
    _, pool = choose(pd.DataFrame(rows), n=1)
    assert bool(pool.iloc[0].coherent)
    assert pool.iloc[0].max_step_km == pytest.approx(1300, rel=0.01)


def test_track_near_a_cyclone_is_rejected_and_replaced_by_the_next_strongest():
    rows = [rec("s", "2015-10-10T00", 990, 30, 150), rec("t", "2015-10-20T00", 900, 30, 150)]
    storms = pd.DataFrame(dict(sid=["A", "A"], name=["ALPHA", "ALPHA"], nature=["TS", "TS"], wind_kt=[80.0, 80.0],
                               max_wind_kt=[90.0, 90.0], lat=[27.0, 27.0], lon=[150.0, 150.0],
                               time=pd.to_datetime(["2015-10-10T06", "2015-10-20T18"])))   # 6 h and 18 h from the peaks
    out, pool = choose(pd.DataFrame(rows), n=3, storms=storms)   # one per region; both tracks share one
    assert dict(zip(pool.track, pool.near_tc)) == {"s": True, "t": False}
    assert list(out.track) == ["t"]
    assert pool.set_index("track").tc_distance_km["s"] == pytest.approx(np.deg2rad(3.0) * 6371.0, rel=1e-3)
    assert list(choose(pd.DataFrame(rows), n=3)[0].track) == ["s"]             # no best tracks: nothing flagged


def test_peak_is_the_largest_excess_integral_and_strength_is_per_unit_core_area():
    # 06 UTC: J = 300 on 3 area units (integral 900); 12 UTC: J = 500 on 1 (integral 500). a2 has the larger J.
    rows = [rec("a1", "2015-01-10T06", 300, 40, 150, core_area=3.0), rec("a1", "2015-01-10T12", 500, 40, 150),
            rec("a2", "2015-01-25T00", 400, 40, 150)]
    out, pool = choose(pd.DataFrame(rows), n=3)
    p = pool.set_index("track")
    assert p.time["a1"] == pd.Timestamp("2015-01-10T06") and p.j_excess["a1"] == pytest.approx(300)
    assert list(out.track) == ["a2"]            # one per region; both tracks share one


def test_core_centre_across_the_seam():
    import numpy as np
    from sweep_season import core_centre
    lat, lon = np.arange(-2.0, 3.0), np.arange(0.0, 360.0, 1.0)
    core = np.zeros((5, 360), bool)
    core[1:4, [358, 359, 0, 1, 2]] = True                       # centred on 0 E, 0 N
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], core.shape)
    y, x = core_centre(core, area, lat, lon)
    assert abs(y) < 1e-9 and min(x, 360 - x) < 1e-9
    assert np.isnan(core_centre(np.zeros_like(core), area, lat, lon)).all()


def test_core_share_is_below_one_for_a_two_piece_object():
    import numpy as np
    from sweep_season import strong_part
    lat, lon = np.arange(0.0, 5.0), np.arange(0.0, 10.0)
    field = np.zeros((5, 10))
    field[2, 1:4], field[2, 6:8] = 10.0, 8.0                    # two strong pieces, three and two cells
    field[2, 2] = 12.0
    mask, area = np.ones_like(field, bool), np.ones_like(field)
    core = np.zeros_like(mask)
    core[2, 1:4] = True
    out = strong_part(field, mask, core, 6.0, area, lat, lon)
    assert (out["max_lat"], out["max_lon"]) == (2.0, 2.0) and abs(out["core_share"] - 0.6) < 1e-12
    assert strong_part(field, mask, core, 9.0, area, lat, lon)["core_share"] == 1.0
