"""Known-answer tests of the shared peak finder (ar_landfall.window_peak) and rank_ar_peaks_era5.candidates.

    cd jcm_jem_veros && python -m pytest -q test_rank_ar_peaks_era5.py
"""

import numpy as np

from ar_landfall import window_peak
from rank_ar_peaks_era5 import PEAK_ACCEPT_H, PEAK_SEARCH_H, candidates

TIMES = np.arange(np.datetime64("2015-01-01T06"), np.datetime64("2015-02-01T00"), np.timedelta64(6, "h"))


def test_window_peak_accept_bounds():
    rel = np.arange(6.0, 241.0, 6.0)
    ivt = np.full((rel.size, 2), 100.0)
    ivt[rel == 150.0, 1] = 500.0
    assert window_peak(ivt, rel, PEAK_SEARCH_H, PEAK_ACCEPT_H) == (150.0, 1, 500.0)
    ivt[rel == 234.0, 0] = 900.0                       # within 12 h of the end of day 10: rejected
    assert window_peak(ivt, rel, PEAK_SEARCH_H, PEAK_ACCEPT_H) is None


def test_candidates_find_one_storm_from_each_start():
    ivt = np.full((TIMES.size, 3), 100.0)
    peak = np.datetime64("2015-01-15T12")
    ivt[TIMES == peak, 2] = 700.0
    starts = np.array([np.datetime64("2015-01-06T00"), np.datetime64("2015-01-07T00"),   # peak at 228 h, 204 h
                       np.datetime64("2015-01-10T00")])                                    # peak at 132 h: too early
    rows = candidates(ivt, TIMES, starts)
    assert [(r["start"], r["peak_hour"], r["row"], r["peak_ivt"]) for r in rows] == [
        (starts[0], 228.0, 2, 700.0), (starts[1], 204.0, 2, 700.0)]


def test_peak_window_weights_jcm_and_samudrace():
    from ar_landfall import peak_window_weights
    w = peak_window_weights(150.0, 1, 240)                          # JCM: hourly steps ending 139..162 h
    assert np.count_nonzero(w) == 24 and w[138] == 1 / 24 and w[161] == 1 / 24 and w[137] == 0 and w[162] == 0
    w = peak_window_weights(444.0, 6, 80)                           # SamudrACE: 6-h steps ending 438..456 h
    assert np.flatnonzero(w).tolist() == [72, 73, 74, 75] and np.isclose(w.sum(), 1.0)


def test_peak_map_steps():
    from ar_landfall import peak_map_steps
    # JCM, peak at 150 h, sensitivities every 4 steps: 1, 2, 3, 5 days -> states at 124, 100, 76, 28 h; 7 days > 150 h
    assert peak_map_steps(150.0, 1, 4) == [(124, 26.0), (100, 50.0), (76, 74.0), (28, 122.0), (0, 150.0)]
    assert peak_map_steps(200.0, 1, 4)[-2:] == [(32, 168.0), (0, 200.0)]


def test_decluster_across_regions():
    import pandas as pd
    from rank_ar_peaks_era5 import decluster
    d = lambda s: np.datetime64(s)  # noqa: E731
    df = pd.DataFrame(dict(start=[d("2015-01-01"), d("2015-01-05"), d("2015-01-20")]))
    assert list(decluster(df, 5).start) == [d("2015-01-01"), d("2015-01-20")]
    assert list(decluster(df, 5, (d("2015-01-25"),)).start) == [d("2015-01-01")]


def test_pick_keeps_taken_starts_clear():
    """New starts avoid already-run ones (within DAYS days) in every region; SoCal (fewest candidates) fills first."""
    import pandas as pd
    from rank_ar_peaks_era5 import pick
    d = lambda s: np.datetime64(s)  # noqa: E731
    table = pd.DataFrame(dict(start=[d("2015-01-01"), d("2015-01-03"), d("2015-02-01"), d("2015-03-01"),
                                     d("2015-01-04")],
                              region=["pnw", "pnw", "pnw", "norcal", "socal"]))
    picked = pick(table, 2, [d("2015-03-05")])
    assert list(picked["socal"].start) == [d("2015-01-04")]
    assert picked["norcal"].empty                                    # 4 days from the taken 2015-03-05
    assert list(picked["pnw"].start) == [d("2015-02-01")]            # 01-01 and 01-03 are within 10 days of socal's


def test_parse_add_and_per_region_pick():
    import argparse
    import pandas as pd
    import pytest
    from rank_ar_peaks_era5 import parse_add, pick
    assert parse_add("5") == 5 and parse_add("pnw=4,norcal=4,socal=2") == dict(pnw=4, norcal=4, socal=2)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_add("oregon=3")
    d = lambda s: np.datetime64(s)  # noqa: E731
    table = pd.DataFrame(dict(start=[d("2015-01-01"), d("2015-02-01"), d("2015-03-01"), d("2015-04-01")],
                              region=["pnw", "pnw", "socal", "socal"]))
    picked = pick(table, dict(pnw=2), [])
    assert len(picked["pnw"]) == 2 and picked["socal"].empty         # a region left out gets none
