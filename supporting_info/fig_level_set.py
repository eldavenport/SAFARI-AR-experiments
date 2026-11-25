"""Supporting figure S10 (2026-11-25): the level-set core of the cost ivt_ar_excess on the 50 screens; README.md here.

Reads output/jcm_screen/level_set.csv (screen/level_set.py, written first by figures_s10.sbatch). Writes
S10_level_set (PNG + PDF).
"""
from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import pandas as pd

from fig_era5_sampling import GRID, INK, INK2, MUTED, REGION_COLORS, save

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGIONS = ("west", "central", "east")


def per_hour(ax, t: pd.DataFrame, column: str) -> None:
    """One thin line per case against the relative hour, and the median over cases."""
    wide = t.pivot(index="case", columns="rel_hour", values=column)
    for _, row in wide.iterrows():
        ax.plot(wide.columns, row.values, color=MUTED, linewidth=0.5, alpha=0.6)
    ax.plot(wide.columns, wide.median(), color=REGION_COLORS[0], linewidth=2, marker="o", markersize=4,
            label=f"median of the {len(wide)} cases")
    ax.set_xticks(wide.columns)
    ax.set_xlabel("time relative to the screen's peak (h)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.legend(frameon=False, fontsize=7)


def main() -> None:
    t = pd.read_csv(ROOT / "output/jcm_screen/level_set.csv")
    p = t[t.rel_hour == 0]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.8))
    for region, col in zip(REGIONS, REGION_COLORS):
        q = p[p.region == region]
        a.scatter(q.seed_area_km2 / 1e6, q.base_area_km2 / 1e6, s=22, color=col, edgecolor="white", linewidth=0.5,
                  label=f"{region} (n={len(q)})")
    top = float(p.seed_area_km2.max() / 1e6) * 1.05
    a.plot([0, top], [0, top], color=INK2, linestyle="--", linewidth=0.8)
    a.set_xlim(0, top)
    a.set_ylim(0, top / 2)
    a.set_xlabel("straightened IPART core footprint ($10^6$ km$^2$)")
    a.set_ylabel("level-set core area $A_0$ ($10^6$ km$^2$)")
    a.grid(True, color=GRID, linewidth=0.5)
    a.legend(frameon=False, fontsize=7)
    a.set_title("(a) Core area at the peak (dashed: equal)", loc="left", color=INK, fontsize=9)

    per_hour(b, t, "overlap")
    b.set_ylabel("share of the peak core's area still covered")
    b.set_ylim(0, 1.05)
    b.set_title("(b) The core moves: overlap with the peak core", loc="left", color=INK, fontsize=9)

    per_hour(c, t, "excess_ratio")
    c.axhline(1, color=INK2, linestyle="--", linewidth=0.8)
    c.set_ylabel("excess relative to the peak's")
    n_peak = int((p.best_rel_hour == 0).sum())
    c.set_title(f"(c) Followed excess; largest at the peak in {n_peak} of {len(p)}", loc="left", color=INK, fontsize=9)
    fig.tight_layout()
    save(fig, "S10_level_set")


if __name__ == "__main__":
    main()
