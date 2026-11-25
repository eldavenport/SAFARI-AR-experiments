import numpy as np

from ar_tools.detect import DETECT_PARAMS
from diagnose_detection import (cell_areas, covering_region, ipart_stage, isoperimetric_quotient, length_width,
                                reference_hour)


def test_covering_region_picks_the_region_with_most_of_the_footprint_and_wraps():
    mask = np.zeros((10, 20), bool)
    mask[2:4, 0:3] = mask[2:4, 18:20] = True        # one region across the 0/360 seam
    mask[7:9, 8:12] = True
    foot = np.zeros_like(mask)
    foot[2:4, 17:20] = True                          # 4 of its 6 cells in the seam region
    region, share = covering_region(mask, foot)
    assert region[2, 1] and region[2, 19] and not region[7, 9]
    assert np.isclose(share, 4 / 6)
    assert covering_region(mask, np.roll(foot, 5, axis=0))[1] == 0.0


def test_isoperimetric_quotient_separates_round_from_long():
    yy, xx = np.mgrid[:60, :120]
    disc = (yy - 30) ** 2 + (xx - 60) ** 2 <= 20 ** 2
    band = (np.abs(yy - 30) <= 2) & (np.abs(xx - 60) <= 50)
    assert isoperimetric_quotient(disc) > 0.8 > 0.7 > 0.3 > isoperimetric_quotient(band)
    # the same band across the seam
    assert np.isclose(isoperimetric_quotient(np.roll(band, 60, axis=1)), isoperimetric_quotient(band))


def test_length_width_of_a_tilted_band():
    lat = np.arange(20.0, 60.0, 0.5)
    lon = np.arange(0.0, 360.0, 0.5)
    areas = cell_areas(lat, lon)
    jj, ii = np.mgrid[:lat.size, :lon.size]
    # 30 deg of latitude long, 4 cells (2 deg of longitude) wide, tilted 1 cell east per cell north
    region = (jj >= 10) & (jj < 70) & (ii - jj >= 300) & (ii - jj < 304)
    area, length, width = length_width(region, areas, lat, lon)
    assert np.isclose(area, areas[region].sum())
    assert 3300 < length < 4600          # 30 deg of latitude = 3336 km, longer along the tilt
    assert length / width > 10
    assert np.isclose(width, area / length)


def test_ipart_stage_order():
    ok = DETECT_PARAMS["min_area"] * 2
    assert ipart_stage(0.0, 0.0, True, False, None, 3) == "no anomaly"
    assert ipart_stage(0.9, DETECT_PARAMS["max_area"] * 1.1, True, False, None, 3) == "area > max"
    assert ipart_stage(0.9, DETECT_PARAMS["min_area"] * 0.5, True, False, None, 3) == "area < min"
    assert ipart_stage(0.9, ok, False, False, None, 3) == "latitude"
    assert ipart_stage(0.9, ok, True, False, None, 3) == "length or L/W"
    assert ipart_stage(0.9, ok, True, True, None, 3) == "track dropped"
    assert ipart_stage(0.9, ok, True, True, 5, 3) == "other track"
    assert ipart_stage(0.9, ok, True, True, 3, 3) == "target"


def test_reference_hour_prefers_the_peak_side():
    tracked = np.array([126.0, 132.0, 144.0])
    assert reference_hour(tracked, 132.0, 132.0) == 132.0
    assert reference_hour(tracked, 120.0, 132.0) == 126.0
    assert reference_hour(tracked, 138.0, 132.0) == 132.0      # 132 and 144 equally near; 132 is the peak
