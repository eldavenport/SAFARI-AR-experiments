"""ERA5 ARs east of Hawaii (redesign, user 2026-12-09; FUTURE_CHANGES.md item 4): which tracked records are valid
cost times by position, and what they look like, so the strength and shape thresholds can be chosen from the data.

A record is valid if its core's centre (sweep_season.core_centre) lies east of EAST_OF and inside
NORTH_PACIFIC_EXTENT, in an October-March season within [FIRST_PEAK, LAST_PEAK], and the record is non-relaxed
(select_candidates.pool's rules, with the position test on the core at that time instead of the track's overall
peak). A track's main peak is its valid record with the largest excess integral (the one peak definition). Tracks
are kept if coherent and not near a tropical cyclone at the main peak (select_candidates' rules A and TC), and one
track per AR (its de-duplication). No strength or shape threshold is applied here.

    python select_east.py            # select_east.sbatch; reads one ERA5 time per panel from the ARCO store

Writes output/era5_east/east_peaks.pkl (one row per kept track: the main-peak record, core_mean = c + J, n_valid,
hours_since_genesis) and supporting_info/S12_era5_east_cases.png, S12_era5_east_distributions.png.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ar_tools.detect import MAX_HAUSDORFF_KM, link_distance, track_coherence  # noqa: E402
from ar_tools.era5 import load  # noqa: E402
from ar_tools.straighten import EARTH_RADIUS_KM  # noqa: E402
from common import COLD_MONTHS, FIRST_PEAK, LAST_PEAK, NORTH_PACIFIC_EXTENT, OUTPUT  # noqa: E402
from select_candidates import HALF_WINDOW_H, case_id, load_records  # noqa: E402
from tc_flag import load_tracks, nearest_storm  # noqa: E402

EAST_OF = 200.0          # 160 W: "east of Hawaii" (user 2026-12-09)
N_SHOW = 100             # panels: evenly spaced through the ranked list, so the weak end is visible too
HALF_LON, HALF_LAT = 25.0, 16.0     # panel half-size (deg), as review/make_figures.fig_cases
OUT = OUTPUT.parent / "era5_east"
FIG = OUTPUT.parents[1] / "supporting_info"


def east_peaks(rec: pd.DataFrame, storms: pd.DataFrame | None) -> pd.DataFrame:
    """One row per kept track (see the module docstring), strongest core-mean |IVT| first."""
    rec = rec.copy()
    rec["j_excess"] = rec.excess / rec.core_area_km2
    rec["core_mean"] = rec.threshold + rec.j_excess            # mean |IVT| over the core: c + mean excess
    _, east, south, north = NORTH_PACIFIC_EXTENT
    valid = rec[rec.core_lon.between(EAST_OF, east) & rec.core_lat.between(south, north)
                & rec.time.dt.month.isin(COLD_MONTHS)
                & rec.time.between(pd.Timestamp(FIRST_PEAK), pd.Timestamp(LAST_PEAK)) & ~rec.is_relaxed.astype(bool)]
    peaks = valid.loc[valid.groupby("track").excess.idxmax()].set_index("track")
    peaks["n_valid"] = valid.groupby("track").size()
    tr = rec[rec.track.isin(peaks.index)].sort_values(["track", "time"])
    peaks["hours_since_genesis"] = (peaks.time - tr.groupby("track").time.min()).dt.total_seconds() / 3600
    peaks["coherent"] = track_coherence(tr, EARTH_RADIUS_KM).reindex(peaks.index) <= MAX_HAUSDORFF_KM
    peaks["near_tc"] = [bool(storms is not None and nearest_storm(p.time, p.axis_y, p.axis_x, storms,
                                                                  HALF_WINDOW_H)["near_tc"]) for p in peaks.itertuples()]
    by_time = rec.set_index(["track", "time"]).sort_index()
    chosen = []
    for track, p in peaks[peaks.coherent & ~peaks.near_tc].sort_values("core_mean", ascending=False).iterrows():
        same = any((c, p.time) in by_time.index and link_distance(
            by_time.loc[(c, p.time)].axis_y, by_time.loc[(c, p.time)].axis_x, p.axis_y, p.axis_x) <= MAX_HAUSDORFF_KM
            for c in chosen)
        if not same:
            chosen.append(track)
    print(f"{rec.track.nunique()} NH tracks; {len(valid)} valid records on {len(peaks)} tracks; "
          f"{int(peaks.coherent.sum())} coherent, {int((peaks.coherent & peaks.near_tc).sum())} of them near a cyclone; "
          f"{len(chosen)} kept after de-duplication")
    return peaks.loc[chosen].reset_index()


def summary(p: pd.DataFrame) -> None:
    q = [0, 5, 25, 50, 75, 95, 100]
    for name in ("core_mean", "j_excess", "object_max", "threshold", "LW_ratio", "length", "width", "core_area_km2",
                 "n_valid", "hours_since_genesis", "core_lon"):
        print(f"{name:20s} percentiles {q}: " + " ".join(f"{v:9.1f}" for v in np.percentile(p[name].astype(float), q)))
    for level in (400, 500, 600, 700, 800):
        print(f"core_mean > {level}: {int((p.core_mean > level).sum())} of {len(p)}")
    for ratio in (2, 3, 4):
        print(f"LW_ratio < {ratio}: {int((p.LW_ratio < ratio).sum())} of {len(p)}")


def fig_cases(p: pd.DataFrame) -> None:
    show = p.iloc[np.unique(np.linspace(0, len(p) - 1, min(N_SHOW, len(p))).round().astype(int))]
    n_col = 10
    n_row = -(-len(show) // n_col)
    fig, axes = plt.subplots(n_row, n_col, figsize=(13, 1.3 * n_row + 0.8), squeeze=False)
    fig.subplots_adjust(top=0.93, hspace=0.42)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_visible(False)
    for ax, (rank, r) in zip(axes.ravel(), show.iterrows()):
        ax.set_visible(True)
        u, v = load(str(r.time), str(r.time))
        f, lat, lon = np.hypot(u.values[0], v.values[0]), u.lat.values, u.lon.values
        rel = lambda x: (np.asarray(x, float) - r.core_lon + 180.0) % 360.0 - 180.0      # noqa: E731
        order = np.argsort(rel(lon))
        x, f = rel(lon)[order], f[:, order]
        i, j = np.abs(x) <= HALF_LON, np.abs(lat - r.core_lat) <= HALF_LAT
        m = ax.pcolormesh(x[i], lat[j] - r.core_lat, f[np.ix_(j, i)], cmap="Blues", vmin=0, vmax=1500,
                          shading="auto", rasterized=True)
        ax.contour(x[i], lat[j] - r.core_lat, f[np.ix_(j, i)], [r.threshold], colors="#D55E00", linewidths=0.7)
        cx = rel(r.contour_x)
        cx[1:][np.abs(np.diff(cx)) > 180.0] = np.nan                      # no line across the panel's seam
        ax.plot(cx, np.asarray(r.contour_y) - r.core_lat, color="#555555", linewidth=0.5)
        ax.plot(0, 0, marker="+", color="#222222", markersize=4, markeredgewidth=0.6)
        ax.axvline(EAST_OF - r.core_lon, color="#222222", linewidth=0.4, linestyle=":")
        ax.set_xlim(-HALF_LON, HALF_LON), ax.set_ylim(-HALF_LAT, HALF_LAT)
        ax.set_title(f"#{rank + 1}  {case_id(r.time)[5:15]}\n{r.core_mean:.0f}, L/W {r.LW_ratio:.1f}", fontsize=5.5, pad=1.5,
                     linespacing=1.0)
        print(f"panel {rank + 1}: {case_id(r.time)}", flush=True)
    fig.colorbar(m, ax=axes, shrink=0.6, pad=0.01, label="ERA5 |IVT| at the main peak (kg m$^{-1}$ s$^{-1}$)", extend="max")
    fig.suptitle(f"ERA5 ARs whose core centre (+) is east of 160 W (dotted line): {len(show)} of {len(p)}, evenly spaced "
                 "through the ranking by core-mean |IVT|; 50 x 32 degrees about the core centre.\n"
                 "Orange: |IVT| = c (half the track maximum); grey: IPART object. "
                 "Title: rank, peak date, core-mean |IVT| (kg m$^{-1}$ s$^{-1}$), length/width", y=0.95,
                 fontsize=8, va="bottom")
    fig.savefig(FIG / "S12_era5_east_cases.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_distributions(p: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    blue = "#0072B2"
    axes[0].hist(p.core_mean, bins=np.arange(0, p.core_mean.max() + 50, 50), color=blue, edgecolor="white", linewidth=0.5)
    axes[0].set(xlabel="core-mean |IVT| at the main peak (kg m$^{-1}$ s$^{-1}$)", ylabel="tracks")
    axes[1].scatter(p.core_mean, p.LW_ratio, s=9, color=blue, linewidths=0)
    axes[1].set(xlabel="core-mean |IVT| (kg m$^{-1}$ s$^{-1}$)", ylabel="IPART length / width")
    axes[2].scatter(p.core_lon, p.core_mean, s=9, color=blue, linewidths=0)
    axes[2].set(xlabel="core-centre longitude (deg E)", ylabel="core-mean |IVT| (kg m$^{-1}$ s$^{-1}$)")
    for ax in axes:
        ax.grid(color="#d0d0d0", linewidth=0.5)
        ax.set_axisbelow(True)
    fig.suptitle(f"The {len(p)} ERA5 tracks with a valid time east of 160 W, at their main peak", fontsize=9)
    fig.savefig(FIG / "S12_era5_east_distributions.png", dpi=170)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 8})
    peaks = east_peaks(load_records(), load_tracks())
    OUT.mkdir(parents=True, exist_ok=True)
    peaks.to_pickle(OUT / "east_peaks.pkl")
    summary(peaks)
    fig_distributions(peaks)
    fig_cases(peaks)


if __name__ == "__main__":
    main()
