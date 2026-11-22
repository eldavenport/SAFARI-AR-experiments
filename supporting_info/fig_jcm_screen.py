"""Supporting figure S7 (stage 3, 2026-11-20): outcome of the JCM screen of the 70 ERA5 candidates; README.md here.

Reads output/jcm_screen/screen_summary.csv and cases.json (screen/collect_screen.py) and the candidates'
ar_cases.json. Writes S7_jcm_screen (PNG + PDF).
"""
from __future__ import annotations

import json
import pathlib

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_era5_sampling import BLUES, GRID, INK, INK2, MUTED, REGION_COLORS, map_axes, save

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGIONS = ("west", "central", "east")
ERA5_PEAK_H = 144          # each run starts 144 h before its ERA5 peak (era5_candidates/common.py: LEAD_H)


def main() -> None:
    s = pd.read_csv(ROOT / "output/jcm_screen/screen_summary.csv")
    s = s[s.reason.ne("no screen result")]       # candidates beyond a full region's quota were never screened
    era5 = {c["id"]: c for c in json.loads((ROOT / "output/era5_candidates/ar_cases.json").read_text())["cases"]}
    chosen = {c["id"] for c in json.loads((ROOT / "output/jcm_screen/cases.json").read_text())["cases"]}
    s["valid"] = s.valid.astype(bool)
    s["matched"] = s.valid & s.matched_era5.fillna(False).astype(bool)
    s["chosen"] = s.case.isin(chosen)

    fig = plt.figure(figsize=(10, 7.6))
    a = fig.add_subplot(2, 2, 1)
    stats = [("screened", np.ones(len(s), bool)), ("valid", s.valid), ("matched to ERA5", s.matched),
             ("chosen", s.chosen)]
    x = np.arange(len(REGIONS))
    w = 0.2
    for k, (name, sel) in enumerate(stats):
        n = [int(sel[s.era5_region == r].sum()) for r in REGIONS]
        bars = a.bar(x + (k - 1.5) * w, n, width=w - 0.02, color=BLUES[1 + k], label=name)
        a.bar_label(bars, fontsize=7, color=INK2, padding=1)
    a.set_xticks(x, REGIONS)
    a.set_ylabel("cases")
    a.yaxis.grid(True, color=GRID, linewidth=0.5)
    a.set_ylim(top=a.get_ylim()[1] * 1.3)                # headroom so the legend clears the bar labels
    a.legend(frameon=False, fontsize=7, ncols=4, loc="upper center")
    a.set_title("(a) Screen outcome by ERA5 region", loc="left", color=INK, fontsize=9)

    b = fig.add_subplot(2, 2, 2)
    bins = np.arange(-30, 31, 6)
    for name, sel, col in (("matched to ERA5", s.matched, REGION_COLORS[0]),
                           ("not matched", s.valid & ~s.matched, REGION_COLORS[1])):
        b.hist(s.peak_hour[sel] - ERA5_PEAK_H, bins=bins, histtype="step", linewidth=1.5, color=col,
               label=f"{name} (n={int(sel.sum())})")
    b.axvline(0, color=INK2, linestyle="--", linewidth=0.8)
    b.set_xlabel("JCM target peak minus ERA5 peak (h)")
    b.set_ylabel("cases")
    b.yaxis.grid(True, color=GRID, linewidth=0.5)
    b.legend(frameon=False, fontsize=7)
    b.set_title("(b) Timing of the JCM target peak", loc="left", color=INK, fontsize=9)

    ax = map_axes(fig, 212)
    for _, r in s.iterrows():
        e = era5[r.case]
        ex, ey = e["era5_mid_lon_window"], e["era5_mid_lat_window"]
        if not r.valid:
            ax.scatter(ex, ey, marker="x", color=MUTED, s=20, linewidths=0.9, transform=ccrs.PlateCarree(), zorder=4)
            continue
        col = REGION_COLORS[0] if r.matched else REGION_COLORS[1]
        ax.plot([ex, r.mid_lon_window], [ey, r.mid_lat_window], color=col, linewidth=0.7, alpha=0.7,
                transform=ccrs.PlateCarree(), zorder=3)
        ax.scatter(r.mid_lon_window, r.mid_lat_window, color=col, s=22, edgecolors=INK if r.chosen else "#fcfcfb",
                   linewidths=0.8, transform=ccrs.PlateCarree(), zorder=4)
    for lab, kw in (("JCM target, matched to ERA5", dict(color=REGION_COLORS[0], marker="o")),
                    ("JCM target, not matched", dict(color=REGION_COLORS[1], marker="o")),
                    ("no valid JCM target (at the ERA5 AR)", dict(color=MUTED, marker="x"))):
        ax.scatter([], [], s=22, label=lab, **kw)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    ax.set_title("(c) ERA5 AR (line start) to JCM target (marker), window-mean axis midpoints; black edge = chosen",
                 loc="left", color=INK, fontsize=9)
    fig.subplots_adjust(hspace=0.3, wspace=0.25)
    save(fig, "S7_jcm_screen")


if __name__ == "__main__":
    main()
