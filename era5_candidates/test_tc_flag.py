import numpy as np
import pandas as pd

from tc_flag import EARTH_RADIUS_KM, axis_distance_km, nearest_storm

HALF_WINDOW_H = 12.0


def test_axis_distance_is_to_the_nearest_axis_point_across_the_dateline():
    d = axis_distance_km([30.0, 30.0], [178.0, 182.0], [30.0, 35.0], [184.0, 178.0])
    np.testing.assert_allclose(d[1], np.deg2rad(5.0) * EARTH_RADIUS_KM, rtol=1e-6)
    np.testing.assert_allclose(d[0], np.deg2rad(2.0) * np.cos(np.deg2rad(30.0)) * EARTH_RADIUS_KM, rtol=1e-3)


def test_nearest_storm_uses_only_positions_inside_the_window():
    peak = pd.Timestamp("2020-10-07")
    axis = ([30.0, 35.0], [150.0, 155.0])
    tracks = pd.DataFrame(dict(
        sid=["A", "A", "B"], name=["ALPHA", "ALPHA", "BETA"],
        time=[peak - pd.Timedelta(hours=HALF_WINDOW_H + 3), peak + pd.Timedelta(hours=6), peak],
        lat=[30.0, 33.0, 10.0], lon=[150.0, 150.0, 150.0], nature=["TS", "ET", "TS"], wind_kt=[90.0, 50.0, 30.0],
        max_wind_kt=[100.0, 100.0, 30.0]))
    f = nearest_storm(peak, *axis, tracks, HALF_WINDOW_H)
    assert f["tc_name"] == "ALPHA" and f["tc_nature"] == "ET" and f["tc_hour"] == 6.0 and f["near_tc"]
    assert 200 < f["tc_distance_km"] < 340                                   # 3 deg north of the axis start
    far = nearest_storm(peak, *axis, tracks[tracks.sid == "B"], HALF_WINDOW_H)
    assert not far["near_tc"] and far["tc_name"] == "BETA"                   # 20 deg away: recorded, not flagged
    assert nearest_storm(peak, *axis, tracks.iloc[:1], HALF_WINDOW_H) == dict(near_tc=False)   # outside the window
