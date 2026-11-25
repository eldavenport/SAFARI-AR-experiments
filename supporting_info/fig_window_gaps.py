"""Supporting figure S8 (stage 4, 2026-11-23): the target ARs without records through the JCM peak +/- 12 h.

One map per gap of screen/window_gaps.py (output/jcm_screen/window_gaps.csv, written first by figures_s8.sbatch): the
JCM |IVT| at the gap time (the first 6-h time without a target record), every IPART object then, the one nearest the
target by IPART's linking distance, and the target's edge record 6 h later (start gap) or earlier (end gap).
Writes S8_window_gaps (PNG + PDF); README.md here.
"""
from __future__ import annotations

import json
import pathlib
import sys

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_era5_sampling import BLUES, INK, INK2, MUTED, REGION_COLORS, save

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "screen"))
from window_gaps import OUTPUT, nearest_other  # noqa: E402

HALF_LON, HALF_LAT = 40.0, 22.0     # panel half-extent (deg) about the target's edge centroid: ~2 AR lengths
IVT_MAX = 1000.0                    # colour scale top (kg m-1 s-1), about the suite's median core mean (S7)
NCOLS = 6


def main() -> None:
    g = pd.read_csv(OUTPUT / "window_gaps.csv").rename(columns={"class": "kind"})   # itertuples: no keyword names
    g = g.sort_values(["side", "kind", "case"], ascending=[False, True, True])
    nrows = int(np.ceil(len(g) / NCOLS))
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(2.7 * NCOLS, 2.05 * nrows + 0.6))
    mesh = None
    for n, row in enumerate(g.itertuples()):
        d = OUTPUT / row.case
        s = json.loads((d / "screen.json").read_text())
        rec = pd.read_pickle(d / "records.pkl")
        z = np.load(d / "screen_ivt.npz")
        edge = rec[(rec.track == s["target_track"]) & (rec.hour == row.edge_hour)].iloc[0]
        ax = fig.add_subplot(nrows, NCOLS, n + 1, projection=ccrs.PlateCarree(central_longitude=180))
        ax.set_extent([edge.centroid_x - HALF_LON, edge.centroid_x + HALF_LON,
                       max(edge.centroid_y - HALF_LAT, 0.0), min(edge.centroid_y + HALF_LAT, 85.0)], crs=pc)
        hours = z["hours"].astype(float)
        if row.gap_hour in hours:
            i = int(np.flatnonzero(hours == row.gap_hour)[0])
            mesh = ax.pcolormesh(z["lon"], z["lat"], np.hypot(z["ivt_u"][i], z["ivt_v"][i]), transform=pc,
                                 cmap="Blues", vmin=0.0, vmax=IVT_MAX, rasterized=True)
        ax.coastlines(linewidth=0.3, color=MUTED)
        near = nearest_other(rec, s["target_track"], row.side, row.edge_hour, row.gap_hour)
        for r in rec[(rec.track != s["target_track"]) & (rec.hour == row.gap_hour)].itertuples():
            hit = r.Index == near["other_row"]
            # break the outline where it crosses the 0/360 seam, or a line is drawn across the map
            cx = np.asarray(r.contour_x, float).copy()
            cx[1:][np.abs(np.diff(cx)) > 180.0] = np.nan
            ax.plot(cx, r.contour_y, transform=pc, color=REGION_COLORS[1] if hit else INK,
                    linewidth=1.3 if hit else 0.6, zorder=3 if hit else 2)
        ax.plot(edge.contour_x, edge.contour_y, transform=pc, color=BLUES[5], linewidth=1.3, linestyle="--", zorder=4)
        dist = "none" if not np.isfinite(row.distance_km) else f"{row.distance_km:.0f} km"
        ax.set_title(f"{row.case[5:]}  {row.side} gap, h {row.gap_hour:.0f}\n{row.kind}, nearest {dist}, "
                     f"core IVT {row.core_ivt_ratio:.2f}", fontsize=6.5, color=INK2)
    handles = [plt.Line2D([], [], color=BLUES[5], linestyle="--", linewidth=1.3, label="target, edge record (6 h away)"),
               plt.Line2D([], [], color=REGION_COLORS[1], linewidth=1.3, label="nearest other object at the gap time"),
               plt.Line2D([], [], color=INK, linewidth=0.6, label="other objects at the gap time")]
    fig.legend(handles=handles, loc="lower left", ncols=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.07, wspace=0.05, hspace=0.32)
    if mesh is not None:
        cb = fig.colorbar(mesh, cax=fig.add_axes([0.72, 0.03, 0.25, 0.012]), orientation="horizontal")
        cb.set_label("|IVT| at the gap time (kg m$^{-1}$ s$^{-1}$)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    save(fig, "S8_window_gaps")


if __name__ == "__main__":
    main()
