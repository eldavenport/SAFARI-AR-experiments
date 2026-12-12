"""Stage 3: collect the JCM screens of the ERA5 candidates and choose the suite's cases (plan and user decisions of 2026-11-20).

Valid screens (select_screen.py: a target AR peaking at accepted hours) are taken N_CASES in all, split equally over
the ERA5 regions that stratified the candidates (remainder to the western ones, as select_candidates.py), in the
candidates' order within each region (strongest ERA5 AR first).

Writes OUTPUT/cases.json (the chosen cases with their ERA5 and JCM fields) and OUTPUT/screen_summary.csv (every candidate).
The candidates carry no cyclone-flagged ERA5 AR (era5_candidates/tc_flag.py); a JCM target that is not the ERA5 AR
(``jcm_matched_era5`` false) is kept and flagged, not rejected (user, 2026-11-24).
"""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "output" / "era5_candidates" / "ar_cases.json"
OUTPUT = ROOT / "output" / "jcm_screen"
N_CASES = 50          # "closer to 50 cases (e.g. 50 with a valid peak)" (user, 2026-11-20)
REGIONS = ("west", "central", "east")


def choose(summary: pd.DataFrame, n: int = N_CASES) -> pd.DataFrame:
    """summary in candidate order with columns valid, era5_region; the first valid cases per region up to its quota."""
    quota = {r: n // len(REGIONS) + (k < n % len(REGIONS)) for k, r in enumerate(REGIONS)}
    valid = summary[summary.valid.astype(bool)]
    out = pd.concat([valid[valid.era5_region == r].head(quota[r]) for r in REGIONS])
    short = {r: quota[r] - int((out.era5_region == r).sum()) for r in REGIONS}
    if any(short.values()):
        print(f"WARNING: fewer valid cases than the quota in {short}")
    return out


def load_screen(cand: dict, output: pathlib.Path = OUTPUT) -> dict:
    """The candidate's screen.json, or a "no screen result" row. Screens are stored by case id (the ERA5 peak time),
    and two ERA5 ARs can peak at the same time: a screen made for the other one (a different ``era5_peak_ivt``) is
    not this candidate's."""
    f = output / cand["id"] / "screen.json"
    if f.exists():
        s = json.loads(f.read_text())
        if s["era5_peak_ivt"] == cand["era5_peak_ivt"]:
            return s
    return dict(case=cand["id"], era5_region=cand["era5_region"], valid=False, reason="no screen result")


def main() -> None:
    global CANDIDATES, OUTPUT
    east = sys.argv[1:] == ["east"]     # the eastern suite (user 2026-12-09): every valid case, in candidate order
    if east:
        CANDIDATES, OUTPUT = ROOT / "output" / "era5_east" / "ar_cases.json", ROOT / "output" / "jcm_screen_east"
    cands = json.loads(CANDIDATES.read_text())["cases"]
    rows = []
    for c in cands:
        rows.append(load_screen(c, OUTPUT))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "screen_summary.csv", index=False)
    print(summary.groupby("era5_region", sort=False).agg(candidates=("case", "size"), valid=("valid", "sum"),
                                                          matched=("matched_era5", lambda x: int(x.fillna(False).sum()))))
    print(summary[~summary.valid.astype(bool)][["case", "reason"]].to_string(index=False))
    chosen = summary[summary.valid.astype(bool)] if east else choose(summary)
    by_id = {c["id"]: c for c in cands}
    cases = [{**by_id[r.case], **{f"jcm_{k}": r[k] for k in ("peak_hour", "peak_time", "peak_lat", "peak_lon",
                                                                "peak_j", "peak_threshold", "peak_core_area_km2",
                                                                "peak_object_max", "peak_core_inside_mask",
                                                                "peak_at_track_end", "matched_era5",
                                                                "mid_lon_window", "hours_since_genesis")},
              "jcm_region": r.jcm_region, "weights": str((OUTPUT / r.case / "weights.npz").relative_to(ROOT)),
              "peak": str((OUTPUT / r.case / "peak.npz").relative_to(ROOT))}
             for _, r in chosen.iterrows()]
    (OUTPUT / "cases.json").write_text(json.dumps(
        {"source": "screen/collect_screen.py", "n_cases": len(cases), "regions": list(REGIONS), "cases": cases},
        indent=1, default=float))
    print(f"chose {len(cases)}: {chosen.era5_region.value_counts().reindex(list(REGIONS)).tolist()} per region, "
          f"{int(chosen.matched_era5.sum())} matched to ERA5 -> {OUTPUT / 'cases.json'}")


if __name__ == "__main__":
    main()
