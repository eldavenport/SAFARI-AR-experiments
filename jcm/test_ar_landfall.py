"""Known-answer test of the coast finder and region bands (ar_landfall).

    cd jcm_jem_veros && python -m pytest -q test_ar_landfall.py
"""

import numpy as np

from ar_landfall import find_coast, region_of


def test_synthetic_coast_and_region():
    lon, lat = np.arange(220.0, 251.0, 1.0), np.arange(25.0, 56.0, 1.0)
    land = (lon[:, None] >= 236.0) * np.ones_like(lat)[None, :]         # coast at 236E on every row
    rows, ocean = find_coast(land, lon, lat)
    assert (lon[ocean] == 235.0).all() and rows.size == lat.size
    assert region_of(40.0) == "norcal" and region_of(46.0) == "pnw" and region_of(30.0) == "south"
