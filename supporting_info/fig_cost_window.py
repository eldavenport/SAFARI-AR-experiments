"""Supporting figure S9 (2026-11-24): does the averaging window of the AR-core cost change its adjoint sensitivities?

From jcm/window_sensitivity.py's table for one case (output/ar_core_window/window_sensitivity_<case>.csv): for the
SST and surface-pressure sensitivities at every recorded state before the peak, per window (1, 6, 18 h about the peak;
30 h is the suite's cost): the cosine of the angle to the 30-h sensitivity, the norm relative to the 30-h one, and the
power-weighted mean zonal wavenumber. Writes S9_cost_window (PNG + PDF); README.md here.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd

from fig_era5_sampling import BLUES, GRID, INK, INK2, save

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIELDS = {"sst": "SST sensitivity", "surface_pressure": "surface-pressure sensitivity"}
COLORS = {1: BLUES[0], 6: BLUES[2], 18: BLUES[4], 30: INK}       # one hue, light to dark with the window length


def main(case: str) -> None:
    t = pd.read_csv(ROOT / "output" / "ar_core_window" / f"window_sensitivity_{case}.csv")
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 7.6), sharex=True)
    for col, (field, title) in enumerate(FIELDS.items()):
        g = t[t.field == field]
        norm = g.pivot(index="lead_h", columns="window_h", values="norm")
        panels = (g.pivot(index="lead_h", columns="window_h", values="cos_w30"), norm.div(norm[30], axis=0),
                  g.pivot(index="lead_h", columns="window_h", values="mean_wavenumber"))
        labels = ("cosine to the 30-h sensitivity", "norm / 30-h norm", "mean zonal wavenumber")
        for ax, p, label in zip(axes[:, col], panels, labels):
            for w in p.columns:
                if p[w].notna().any():
                    ax.plot(p.index, p[w], color=COLORS[w], linewidth=2.0 if w < 30 else 1.2,
                            linestyle="-" if w < 30 else "--", label=f"{w} h")
            ax.grid(color=GRID, linewidth=0.6)
            ax.tick_params(colors=INK2, labelsize=8)
            if col == 0:
                ax.set_ylabel(label, fontsize=9, color=INK2)
        axes[0, col].set_title(title, fontsize=10, color=INK)
        axes[0, col].set_ylim(-0.1, 1.02)
        axes[2, col].set_xlabel("lead: hours before the peak", fontsize=9, color=INK2)
    axes[0, 0].invert_xaxis()
    axes[1, 0].legend(title="cost window", frameon=False, fontsize=8, title_fontsize=8, ncols=4, loc="upper left")
    fig.suptitle(f"{case}: AR-core cost averaged over 1, 6, 18 or 30 h about the peak", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "S9_cost_window")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "npac_2013-01-14_06")
