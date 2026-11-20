#!/usr/bin/env python
"""ERA5 start dates for the JCM peak-centred AR suite (CPU; user, 2026-10-28).

JCM's cases are its own ARs, found in each forecast (TODO.md items 1-2); ERA5 only provides the starts, chosen so a
real AR is landing some days in (user: "it's not incredibly important if it's the exact same event, it's just a way
to initialize"). For every 00 UTC start S from FIRST_START until the store has DAYS days after it:
  * ERA5 landfall |IVT|, 6-hourly, at the coast's ocean cells (ar_landfall.find_coast on the store's 1-degree
    land-sea mask) on the rows inside the regions' latitude bands; WB2's ``integrated_vapor_transport`` (its
    13-level IVT, not the model-level formula of the run's ERA5 comparison: it only picks dates);
  * the peak: ar_landfall.window_peak over days 6-10, kept only if it falls no earlier than day 7 (user,
    2026-10-28: "earliest allowed peak should be day 7") and at least 12 h before the end of day 10, so peak
    +/- 12 h lies in the run, and only if it reaches ar_landfall.IVT_AR; peak month in October-March. Searching from
    day 6 rejects a peak at the first day-7 sample that is only the tail of a larger day-6 maximum (as the SamudrACE
    selection searches days 18-20 for a day-19 peak); the JCM run uses the same window;
  * the region: the band holding the peak's latitude.
Every start of one storm sees the same peak at a different lead. Per region the starts are ranked by peak |IVT|,
ties (one storm) broken by the latest peak lead, since JCM's coastal peak came 1-2 days before ERA5's in 10 of 15
earlier cases (LESSONS_LEARNED.md, "JCM vs ERA5 AR landfall"). The N_CASES per region of ``<out>/ar_cases.json`` are
declustered across all regions (no two starts within DAYS days, so no two forecasts overlap and no storm is picked
for two regions), filling the region with the fewest candidates first. ``ranking.csv`` lists the top TOP_CSV per
region, declustered within the region. JCM's own peak and region are found in the run.

    python rank_ar_peaks_era5.py --out-dir output/ar_cases_peak      # see rank_ar_peaks_era5.sbatch
    python rank_ar_peaks_era5.py --out-dir output/ar_cases_peak --add 5   # keep the cases, append 5 per region
    python rank_ar_peaks_era5.py --out-dir output/ar_cases_peak --add pnw=4,norcal=4,socal=2   # or per region
"""

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import xarray as xr

from ar_landfall import IVT_AR, find_coast, region_of, window_peak
from prefetch_02_t255_data import WB2_SST_STORE   # the ERA5 store every input of the run comes from
from t255_common import AR_DAYS as DAYS, AR_REGIONS

FIRST_START = "2010-01-01"        # "any year since 2010" (user, 2026-10-21)
COLD_MONTHS = (10, 11, 12, 1, 2, 3)   # October-March (approved plan, 2026-10-21)

N_CASES = 5                          # per region: 15 JCM cases (user, 2026-10-28)
PEAK_SEARCH_H = (120.0, 24.0 * DAYS)   # days 6-10, hours from the start: one day before the earliest accepted peak
PEAK_ACCEPT_H = (144.0, 24.0 * DAYS - 12.0)   # day 7 or later, and +12 h still inside the run
BANDS = (min(b["land"]["lat"][0] for b in AR_REGIONS.values()), max(b["land"]["lat"][1] for b in AR_REGIONS.values()))
# WB2's integrated_vapor_transport has no units attribute and is 1/100 of kg m-1 s-1 (pressure integrated in hPa):
# against |IVT| from the model formula on ERA5 q, u, v, p_s (T255_ERA5_ATMOS_FILE of socal_2017-02-09, 40 6-h fields
# of 30-50N, 220-235E), ours = 99.9 x WB2 + 4.7 kg m-1 s-1, r = 0.994 (2026-10-28, LESSONS_LEARNED.md).
WB2_IVT_TO_SI = 100.0
TOP_CSV = 20                         # starts per region written to ranking.csv


def candidates(ivt: np.ndarray, times: np.ndarray, starts: np.ndarray) -> list[dict]:
    """One row per start with an accepted peak: (start, peak hour, coast-row position, |IVT|)."""
    rows = []
    for s in starts:
        i0, i1 = np.searchsorted(times, [s + np.timedelta64(int(PEAK_SEARCH_H[0]), "h"),
                                         s + np.timedelta64(int(PEAK_SEARCH_H[1]), "h")], side="right")
        rel = (times[i0:i1] - s) / np.timedelta64(1, "h")
        found = window_peak(ivt[i0:i1], rel, PEAK_SEARCH_H, PEAK_ACCEPT_H)
        if found is not None and found[2] >= IVT_AR:
            rows.append(dict(start=s, peak_hour=found[0], row=found[1], peak_ivt=found[2]))
    return rows


def decluster(df: pd.DataFrame, n: int, taken: tuple = ()) -> pd.DataFrame:
    """Greedy, best first: skip starts within DAYS days of an accepted one or of one in ``taken``
    (greedy, on a column instead of the index)."""
    accepted = []
    for i, s in zip(df.index, df["start"]):
        if len(accepted) >= n:
            break
        if all(abs(s - t) >= np.timedelta64(DAYS, "D") for t in [*taken, *df.loc[accepted, "start"]]):
            accepted.append(i)
    return df.loc[accepted]


def pick(table: pd.DataFrame, n: int | dict[str, int], taken: list) -> dict[str, pd.DataFrame]:
    """n starts per region (or n[region]), declustered across regions and against ``taken`` (already-run starts), filling the
    region with the fewest candidates first."""
    picked, taken = {}, list(taken)
    for name in table.region.value_counts(ascending=True).index.intersection(list(AR_REGIONS)):
        want = n.get(name, 0) if isinstance(n, dict) else n
        picked[name] = decluster(table[table.region == name], want, tuple(taken))
        taken += list(picked[name].start)
        if len(picked[name]) < want:
            print(f"WARNING: {name} has only {len(picked[name])} starts (wanted {want})")
    return picked


def parse_add(text: str) -> int | dict[str, int]:
    """``--add``: one count for every region, or ``region=N,...``."""
    if "=" not in text:
        return int(text)
    counts = {k: int(v) for k, v in (item.split("=") for item in text.split(","))}
    if unknown := set(counts) - set(AR_REGIONS):
        raise argparse.ArgumentTypeError(f"unknown regions {sorted(unknown)}; expected {list(AR_REGIONS)}")
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--add", type=parse_add, default=0, help="keep <out>/ar_cases.json's cases and append this many "
                   "new starts per region (N, or region=N,... as pnw=4,norcal=4,socal=2; user, 2026-10-29), declustered against them (user, 2026-10-29: 'only do the first 15 new cases')")
    args = p.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    existing = json.loads((out / "ar_cases.json").read_text())["cases"] if args.add else []

    store = xr.open_zarr(WB2_SST_STORE, storage_options={"token": "anon"}).sortby("latitude")
    lon, lat = store.longitude.values, store.latitude.values
    land = store["land_sea_mask"].transpose("longitude", "latitude").values
    rows, ocean_cols = find_coast(land, lon, lat)
    keep = (lat[rows] >= BANDS[0]) & (lat[rows] <= BANDS[1])
    rows, ocean_cols = rows[keep], ocean_cols[keep]
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, ocean_cols.min(), ocean_cols.max() + 1
    ivt_da = store["integrated_vapor_transport"].sel(time=slice(np.datetime64(FIRST_START), None)).isel(
        latitude=slice(r0, r1), longitude=slice(c0, c1)).transpose("time", "longitude", "latitude")
    print(f"reading integrated_vapor_transport: {ivt_da.time.size} times x {c1 - c0} x {r1 - r0} cells; "
          f"coast rows {lat[rows[0]]:.0f}-{lat[rows[-1]]:.0f}N", flush=True)
    block = WB2_IVT_TO_SI * ivt_da.values.astype(np.float64)
    times = ivt_da.time.values
    if not (np.diff(times) == np.timedelta64(6, "h")).all():
        raise ValueError("the IVT time axis is not 6-hourly without gaps")
    ivt = block[:, ocean_cols - c0, rows - r0]                                   # (time, coast row)

    first, last = np.datetime64(FIRST_START), times[-1] - np.timedelta64(DAYS, "D")
    starts = np.arange(first, last + np.timedelta64(1, "D"), np.timedelta64(1, "D")).astype(times.dtype)
    table = pd.DataFrame(candidates(ivt, times, starts))
    if table.empty:
        raise ValueError(f"no start has an accepted peak >= {IVT_AR:.0f}; landfall |IVT| max {ivt.max():.1f}")
    table["peak_time"] = table.start + pd.to_timedelta(table.peak_hour, "h")
    table = table[table.peak_time.dt.month.isin(COLD_MONTHS)].copy()
    table["peak_lat"] = lat[rows[table.row]]
    table["peak_lon"] = lon[ocean_cols[table.row]]
    table["region"] = [region_of(x) for x in table.peak_lat]
    table = table.sort_values(["peak_ivt", "peak_hour"], ascending=False).drop(columns="row")

    ranking = pd.concat([top.assign(rank=np.arange(1, len(top) + 1))
                         for top in (decluster(table[table.region == name], TOP_CSV) for name in AR_REGIONS)])
    n_new, old = (args.add, existing) if args.add else (N_CASES, [])
    picked = pick(table, n_new, [np.datetime64(c["start"]) for c in old])
    cases = old + [dict(id=f"{name}_{r.start:%Y-%m-%d}", region=name, start=f"{r.start:%Y-%m-%d}",
                  era5_peak_hour=float(r.peak_hour), era5_peak_lat=round(float(r.peak_lat), 2),
                  era5_peak_lon=round(float(r.peak_lon), 2), era5_peak_ivt=round(float(r.peak_ivt), 1))
             for name in AR_REGIONS for r in picked.get(name, table.iloc[:0]).itertuples()]
    ranking.to_csv(out / "ranking.csv", index=False, float_format="%.3f")
    (out / "ar_cases.json").write_text(json.dumps(dict(
        source="rank_ar_peaks_era5.py", days=DAYS, peak_search_hours=list(PEAK_SEARCH_H),
        peak_accept_hours=list(PEAK_ACCEPT_H), regions=AR_REGIONS, cases=cases), indent=1))
    print(pd.concat([picked[n] for n in AR_REGIONS if n in picked]).to_string(index=False, float_format="%.2f"))
    print(f"{starts.size} candidate starts; {len(table)} with an accepted cold-season peak (per region: "
          f"{table.region.value_counts().to_dict()}); wrote {out}/ranking.csv, {out}/ar_cases.json")


if __name__ == "__main__":
    main()
