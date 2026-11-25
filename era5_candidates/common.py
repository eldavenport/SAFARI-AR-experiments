"""Shared settings of the ERA5 candidate sweep (stage 1; plan and user decisions of 2026-11-20)."""
from __future__ import annotations

import pathlib

import numpy as np

from ar_tools.detect import THR_HALF_DAYS

FIRST_START = np.datetime64("2010-01-01T00")   # "any year since 2010" (user 2026-10-21, SAFARI-DA rank_ar_peaks_era5.py:40)
COLD_MONTHS = (10, 11, 12, 1, 2, 3)            # October-March peaks (SAFARI-DA rank_ar_peaks_era5.py:41)
LEAD_H = 144                                   # start 6 days before the ERA5 peak (lead144 design, user 2026-11-16)
SCREEN_H = 240                                 # 10-day screen: peak window end 180 h + THR 2.5 d (user 2026-11-20)
# JCM's initial and verification data come from the WB2 ERA5 store, which ends 2023-01-10T18 (SAFARI-DA
# jcm_jem_veros/LESSONS_LEARNED.md:197); a screen run must end by then.
WB2_END = np.datetime64("2023-01-10T18")
FIRST_PEAK = FIRST_START + np.timedelta64(LEAD_H, "h")
LAST_PEAK = WB2_END - np.timedelta64(SCREEN_H - LEAD_H, "h")
PAD = np.timedelta64(int(THR_HALF_DAYS * 24), "h")   # load THR's half-length beyond each season's peak window
NORTH_PACIFIC_EXTENT = (140.0, 250.0, 10.0, 65.0)    # lon/lat, SAFARI-DA t255_common.py:160 (plan, 2026-11-20)
# 36 per region. History: ~70 screened for 50 valid JCM cases (approved plan, 2026-11-20) gave 39 valid; 90 gave
# 19 / 19 / 15 (user, 2026-11-21: "screen ~20 more candidates until we have 50"); 99 filled the east quota. Since the
# cyclone rule (2026-11-24) the candidates are drawn from the pool without cyclone-flagged tracks; that list of 99 gave
# 17 / 17 / 15, so it went to 108 by the same step of 3 per region (only the 3 new east cases screened).
N_CANDIDATES = 108
OUTPUT = pathlib.Path(__file__).resolve().parents[1] / "output" / "era5_candidates"


def seasons() -> list[tuple[np.datetime64, np.datetime64]]:
    """[first, last] allowed peak time of each October-March season, clipped to [FIRST_PEAK, LAST_PEAK]."""
    out = []
    for year in range(2009, 2023):
        lo = max(np.datetime64(f"{year}-10-01T00"), FIRST_PEAK)
        hi = min(np.datetime64(f"{year + 1}-03-31T18"), LAST_PEAK)
        if lo <= hi:
            out.append((lo, hi))
    return out
