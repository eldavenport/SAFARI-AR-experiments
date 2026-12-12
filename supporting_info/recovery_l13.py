"""S18: recovery test (user 2026-12-11). Does the 37-level initial state or the upstream update shorten the valid
lead? rho = dJ_A / <g, dT> against amplitude (0-51 m slab, SAFARI-DA box 140-250 E, 10-65 N, cost ivt_peak) for
A (SAFARI-DA: 13 levels, old pins), R (13 levels, current pins) and D (37 levels, current pins).
Reads the stage-B summaries only; light enough for a login node.

    python recovery_l13.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent
REPO = OUT.parent
CASES = ("pnw_2012-11-11", "pnw_2011-11-14", "socal_2018-03-14")
SETS = {"A: 13 levels, old pins (SAFARI-DA)": (REPO.parent / "SAFARI-DA/jcm_jem_veros/output/fpv_lead144", "C0"),
        "R: 13 levels, current pins": (REPO / "jcm/output/fpv_lead144_l13", "C1"),
        "D: 37 levels, current pins": (REPO / "output/da_region_fpv/box", "C2")}  # D's box was run at 120 h only

fig, axes = plt.subplots(2, len(CASES), figsize=(13, 7), sharex=True, sharey=True)
for row, lead in zip(axes, (72, 120)):
    for ax, case in zip(row, CASES):
        for label, (root, colour) in SETS.items():
            path = root / case / f"B_L{lead}_t050.json"
            if not path.exists():
                continue
            d = json.loads(path.read_text())
            ladder = [r for r in d["ladder"] if r["a"] >= 0.05]  # the +/-0.001 K pair measures noise, not rho
            ax.plot([r["a"] for r in ladder], [r["rho"] for r in ladder], "o-", color=colour, label=label)
            noise = [r["dJ_A"] for r in d["ladder"] if r["a"] < 0.05]
            print(case, lead, label[0], f"J0 {d['J0']:.1f} pred/K {d['dJ_pred_per_K']:.2f}",
                  " ".join(f"{r['a']:g}: {r['rho']:+.2f}" for r in ladder), f"noise dJ_A {noise}")
        ax.axhline(1, color="0.6", lw=0.8)
        ax.set_xscale("log")
        ax.set_ylim(-0.2, 1.6)
        ax.set_title(f"{case}, {lead} h", fontsize=10)
    row[0].set_ylabel(r"$\rho$ (runs / adjoint)")
for ax in axes[-1]:
    ax.set_xlabel("amplitude (K)")
axes[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "S18_recovery_l13.png", dpi=150)
