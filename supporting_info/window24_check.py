"""S15: does a 24 h cost window lengthen the valid lead? Antisymmetric response at 120 h (0-51 m slab) of the
half-maximum core excess averaged over 6 h and over 24 h, each perturbed along its own adjoint gradient
(user 2026-12-10). Reads the stage-B summaries only; light enough for a login node.

    python window24_check.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent
FPV = OUT.parent / "jcm" / "output"
CASES = ("npac_2010-10-31_00", "npac_2016-11-06_12", "npac_2014-11-20_18")  # npac_2014-12-20_00: core not continued over 24 h
SUITES = {"6 h": ("fpv_ar_core_east", "B_L120_t050.json", "C0"), "24 h": ("fpv_ar_core_w24_east", "B_L120_t050_window.json", "C1")}

fig, axes = plt.subplots(1, len(CASES), figsize=(13, 4), sharey=True)
for ax, case in zip(axes, CASES):
    for label, (suite, name, colour) in SUITES.items():
        d = json.loads((FPV / suite / case / name).read_text())
        a = [row["a"] for row in d["ladder"]]
        # odd part of the response, as a percentage of the base cost, against the adjoint's prediction
        ax.plot(a, [100 * row["dJ_A"] / d["J0"] for row in d["ladder"]], "o-", color=colour, label=f"{label} window, runs")
        ax.plot(a, [100 * row["dJ_pred"] / d["J0"] for row in d["ladder"]], "--", color=colour, label=f"{label} window, adjoint")
        print(case, label, " ".join(f"{row['a']:g} K: rho {row['rho']:+.2f}" for row in d["ladder"]))
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.1)  # linear inside +/-0.1 % so that sign changes show
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_title(case, fontsize=10)
    ax.set_xlabel("perturbation amplitude (K)")
axes[0].set_ylabel(r"antisymmetric $\Delta J$ (% of base $J$)")
axes[0].legend(fontsize=8)
fig.suptitle("Response at 120 h lead, 0-51 m slab: 6 h and 24 h cost windows, each along its own gradient", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "S15_window24_check.png", dpi=150)
