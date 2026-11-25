import numpy as np
import pandas as pd

from ar_tools.detect import MAX_HAUSDORFF_KM
from window_gaps import classify, gaps, nearest_other


def test_gaps_sides():
    assert gaps([114.0, 120.0, 126.0, 132.0, 138.0], 126.0) == []
    assert gaps([126.0, 132.0, 138.0], 126.0) == [("start", 126.0, 120.0)]
    assert gaps([114.0, 120.0, 126.0], 126.0) == [("end", 126.0, 132.0)]
    assert gaps([120.0, 126.0], 126.0) == [("start", 120.0, 114.0), ("end", 126.0, 132.0)]


def _rec(track, hour, lon0):
    lat = np.linspace(30.0, 40.0, 11)
    return dict(track=track, hour=hour, axis_y=lat, axis_x=lon0 + (lat - 30.0), j_core=500.0)


def test_nearest_other_and_classes():
    rec = pd.DataFrame([
        _rec(1, 126.0, 180.0),                      # the target's first record
        _rec(2, 120.0, 178.0), _rec(2, 126.0, 150.0),   # near at the gap time, its track goes on elsewhere
        _rec(3, 120.0, 120.0),                      # far
    ])
    near = nearest_other(rec, 1, "start", 126.0, 120.0)
    assert near["other_track"] == 2 and near["other_at_edge"] and near["n_objects"] == 2
    assert 0 < near["distance_km"] < MAX_HAUSDORFF_KM
    assert classify(near["distance_km"], near["other_at_edge"]) == "coexisting track"
    assert classify(near["distance_km"], False) == "unlinked track"
    assert classify(MAX_HAUSDORFF_KM + 1.0, True) == "no object"
    none = nearest_other(rec, 1, "end", 126.0, 132.0)
    assert none["n_objects"] == 0 and classify(none["distance_km"], none["other_at_edge"]) == "no object"
