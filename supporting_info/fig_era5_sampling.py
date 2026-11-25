"""Supporting figures S1-S4 for the ERA5 candidate sampling decisions (stage 1, 2026-11-20); see README.md here.

Reads era5_candidates' pool.pkl (every eligible track at its peak) and candidates.pkl (the chosen ones), written by
select_candidates.py. Writes PNG + PDF next to this script.
"""
from __future__ import annotations

import pathlib
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "era5_candidates"))
from common import NORTH_PACIFIC_EXTENT, OUTPUT  # noqa: E402
from select_candidates import REGION_NAMES  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
# Colours from the dataviz reference palette (light mode): ink, muted, grid, sequential blue ramp, categorical slots
# 1-3 (validated together: CVD dE 9.2; aqua < 3:1 contrast, so regions also get marker shapes and direct labels).
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUES = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
REGION_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
REGION_MARKERS = ("o", "s", "^")
MONTHS = (10, 11, 12, 1, 2, 3)
MONTH_NAMES = ("Oct", "Nov", "Dec", "Jan", "Feb", "Mar")
BAND_EDGES = np.arange(140, 251, 20)     # 20-deg exploration bands of the 2026-11-20 analysis (last band 220-250)
BAND_EDGES[-1] = 250
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}")


def band_labels(edges) -> list[str]:
    lab = lambda x: f"{x:.0f}E" if x <= 180 else f"{360 - x:.0f}W"   # noqa: E731
    return [f"{lab(a)}-{lab(b)}" for a, b in zip(edges[:-1], edges[1:])]


def lon_fmt(x: float) -> str:
    return f"{x:.0f}°E" if x <= 180 else f"{360 - x:.0f}°W"


def map_axes(fig, pos):
    ax = fig.add_subplot(pos, projection=ccrs.PlateCarree(central_longitude=180))
    w, e, s, n = NORTH_PACIFIC_EXTENT
    ax.set_extent([w, e, s, n], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f0efec", edgecolor="none")
    ax.coastlines(linewidth=0.4, color=MUTED)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color=GRID)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 8, "color": INK2}
    return ax


def s1_intensity(pool: pd.DataFrame) -> None:
    """Strength J (excess per unit core area at the peak) by peak-centroid longitude band, and monthly counts per band."""
    band = pd.cut(pool.centroid_x, BAND_EDGES, include_lowest=True, labels=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
    data = [pool.j_excess[band == k].to_numpy() for k in range(len(BAND_EDGES) - 1)]
    bp = a.boxplot(data, whis=(10, 90), widths=0.5, showfliers=False, patch_artist=True,
                   medianprops={"color": INK, "linewidth": 1.5})
    for box in bp["boxes"]:
        box.set(facecolor="#cde2fb", edgecolor=BLUES[2], linewidth=0.8)
    for part in ("whiskers", "caps"):
        for line in bp[part]:
            line.set(color=BLUES[2], linewidth=0.8)
    a.set_xticks(range(1, len(data) + 1), band_labels(BAND_EDGES), rotation=20)
    a.set_ylabel("strength $J$: peak excess per unit core area (kg m$^{-1}$ s$^{-1}$)")
    a.set_title("(a) Intensity by peak-centroid longitude\n(box 25–75 %, whiskers 10–90 %)", loc="left", color=INK)
    a.yaxis.grid(True, color=GRID, linewidth=0.5)
    for k, d in enumerate(data):
        a.text(k + 1, a.get_ylim()[0], f"n={len(d)}", ha="center", va="bottom", fontsize=7, color=MUTED)

    counts = pd.crosstab(band, pool.time.dt.month).reindex(columns=list(MONTHS), fill_value=0)
    im = b.imshow(counts.to_numpy(), cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#f0efec"] + BLUES), aspect="auto")
    for (i, j), v in np.ndenumerate(counts.to_numpy()):
        b.text(j, i, int(v), ha="center", va="center", fontsize=7, color="#ffffff" if v > counts.values.max() * .55 else INK)
    b.set_xticks(range(len(MONTHS)), MONTH_NAMES)
    b.set_yticks(range(len(BAND_EDGES) - 1), band_labels(BAND_EDGES))
    b.set_title("(b) Eligible tracks per month and band", loc="left", color=INK)
    fig.colorbar(im, ax=b, shrink=0.8, label="tracks")
    save(fig, "S1_intensity_by_longitude")


def s2_motion_map(pool: pd.DataFrame, cand: pd.DataFrame, bounds) -> None:
    """Window-mean axis-midpoint positions coloured by midpoint motion within the cost window."""
    fig = plt.figure(figsize=(10, 4.4))
    ax = map_axes(fig, 111)
    norm = plt.matplotlib.colors.BoundaryNorm([0, 5, 10, 15, 20, 30, 60], len(BLUES))
    cmap = plt.matplotlib.colors.ListedColormap(BLUES)
    sc = ax.scatter(pool.mid_lon_window, pool.mid_lat_window, c=pool.mid_span_window.clip(upper=59.9), cmap=cmap,
                    norm=norm, s=10, linewidths=0, transform=ccrs.PlateCarree(), zorder=3)
    ax.scatter(cand.mid_lon_window, cand.mid_lat_window, s=40, facecolors="none", edgecolors=INK, linewidths=0.8,
               transform=ccrs.PlateCarree(), zorder=4, label="chosen candidates")
    for b in bounds:
        ax.plot([b, b], NORTH_PACIFIC_EXTENT[2:], color=INK2, linewidth=0.8, linestyle="--",
                transform=ccrs.PlateCarree(), zorder=5)
        ax.text(b, NORTH_PACIFIC_EXTENT[3] - 1, f" {lon_fmt(b)}", color=INK2, fontsize=8, va="top",
                transform=ccrs.PlateCarree())
    fig.colorbar(sc, ax=ax, shrink=0.8, extend="max",
                 label="axis-midpoint motion in peak ± 12 h (° longitude)")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title(f"Eligible North Pacific ARs (n={len(pool)}) at their window-mean axis midpoint; dashed: region "
                 "tercile bounds", loc="left", color=INK, fontsize=9)
    save(fig, "S2_motion_map")


def s3_motion_distributions(pool: pd.DataFrame, bounds) -> None:
    """How far ARs move over their lives and within the cost window, against the region width."""
    width = bounds[1] - bounds[0]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3), sharey=False)
    panels = [(pool.life_shift_lon, "(a) centroid shift over track life", np.arange(-60, 151, 10)),
              (pool.centroid_span_window, "(b) centroid span in peak ± 12 h", np.arange(0, 81, 4)),
              (pool.mid_span_window, "(c) axis-midpoint span in peak ± 12 h", np.arange(0, 81, 4))]
    for a, (x, title, bins) in zip(axs, panels):
        a.hist(x.clip(bins[0], bins[-1]), bins=bins, color=BLUES[2], edgecolor="#fcfcfb", linewidth=1)
        a.axvline(width, color=INK2, linestyle="--", linewidth=0.8)
        a.text(width, a.get_ylim()[1] * 0.95, f" central region\n width {width:.0f}°", fontsize=7, color=INK2, va="top")
        a.axvline(x.median(), color=INK, linewidth=1)
        a.set_title(f"{title}\nmedian {x.median():.0f}°", loc="left", color=INK, fontsize=9)
        a.set_xlabel("° longitude (eastward +)")
        a.yaxis.grid(True, color=GRID, linewidth=0.5)
    axs[0].set_ylabel("tracks")
    fig.text(0.0, -0.08, "End bins hold all values beyond the axis range. Spans >= 40 deg in 24 h and large westward shifts "
             "are IPART centroid/track artefacts (README, S3); none is among the chosen candidates.",
             fontsize=7, color=MUTED, ha="left")
    save(fig, "S3_motion_distributions")


def s4_candidates(cand: pd.DataFrame, bounds) -> None:
    """The chosen candidates: peak axes and window-mean midpoints by region, and their months."""
    fig = plt.figure(figsize=(10, 6.6))
    ax = map_axes(fig, 211)
    for r, (name, col, mk) in enumerate(zip(REGION_NAMES, REGION_COLORS, REGION_MARKERS)):
        sub = cand[cand.region == r]
        for _, p in sub.iterrows():
            ax.plot(p.axis_x, p.axis_y, color=col, linewidth=0.6, alpha=0.5, transform=ccrs.PlateCarree(), zorder=3)
        ax.scatter(sub.mid_lon_window, sub.mid_lat_window, color=col, marker=mk, s=28, edgecolors="#fcfcfb",
                   linewidths=0.8, transform=ccrs.PlateCarree(), zorder=4, label=f"{name} (n={len(sub)})")
    for b in bounds:
        ax.plot([b, b], NORTH_PACIFIC_EXTENT[2:], color=INK2, linewidth=0.8, linestyle="--",
                transform=ccrs.PlateCarree(), zorder=5)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8)
    ax.set_title("(a) Chosen ERA5 candidates: axis at peak (lines) and window-mean axis midpoint (markers)",
                 loc="left", color=INK, fontsize=9)

    b = fig.add_subplot(212)
    x = np.arange(len(MONTHS))
    wbar = 0.26
    for r, (name, col) in enumerate(zip(REGION_NAMES, REGION_COLORS)):
        n = cand[cand.region == r].time.dt.month.value_counts().reindex(list(MONTHS), fill_value=0)
        bars = b.bar(x + (r - 1) * wbar, n.to_numpy(), width=wbar - 0.02, color=col, label=name)
        b.bar_label(bars, fontsize=7, color=INK2, padding=1)
    b.set_xticks(x, MONTH_NAMES)
    b.set_ylabel("candidates")
    b.yaxis.grid(True, color=GRID, linewidth=0.5)
    b.legend(frameon=False, fontsize=8, ncols=3)
    b.set_title("(b) Peak month by region", loc="left", color=INK, fontsize=9)
    fig.subplots_adjust(hspace=0.35)
    save(fig, "S4_candidates")


def main() -> None:
    pool = pd.read_pickle(OUTPUT / "pool.pkl")
    pool = pool[pool.coherent]                      # coherent tracks only (S6); the selection uses these
    cand = pd.read_pickle(OUTPUT / "candidates.pkl")
    bounds = pool.mid_lon_window.quantile([1 / 3, 2 / 3]).to_numpy()
    s1_intensity(pool)
    s2_motion_map(pool, cand, bounds)
    s3_motion_distributions(pool, bounds)
    s4_candidates(cand, bounds)
    print(f"pool {len(pool)}, candidates {len(cand)}, region bounds {bounds.round(1)}")


if __name__ == "__main__":
    main()
