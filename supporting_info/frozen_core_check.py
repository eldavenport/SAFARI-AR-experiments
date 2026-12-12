"""S14: does the narrow, redrawn core make the 120-h response look invalid? Eastern suite, 0-51 m slab.

Three checks from the saved perturbation runs (jcm/output/fpv_ar_core_east, no new model runs):
1. rho with the cost on the base run's frozen core against rho with the core redrawn in each run (fpv_perturb's
   ``frozen`` diagnostic, ar_core_cost.following). Equal values mean boundary motion does not carry the failure.
2. Antisymmetry of the |IVT| response itself at the peak hour, +0.5 K against -0.5 K (the only amplitude with saved
   fields), inside discs about the core centre. A linear response has d(+) = -d(-) whatever the cost region.
3. |dJ| on the frozen core against amplitude at 120 h: a linear response scales with amplitude.

    srun ... python supporting_info/frozen_core_check.py      (acompile; reads four small arrays per file)
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "jcm" / "output" / "fpv_ar_core_east"
AMPS = ("0.05", "0.15", "0.5", "1.5")                      # fpv_common amplitudes (K)
LEADS = (24, 72, 120)
FIELD_AMP = "0.5"                                          # the amplitude whose fields fpv_perturb saves
DISCS_KM = (500.0, 1000.0, 2000.0)                         # 500 km: SAFARI-DA's ivt_peak disc; 2x and 4x for scale
EARTH_RADIUS_KM = 6371.0                                   # mean radius, as ar_tools
COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7")      # Okabe-Ito, as review/make_figures.py


def frozen_ladder(z, pred_per_k: float) -> list[dict]:
    """Per amplitude: frozen-core dJ(+), dJ(-) and rho = odd part / adjoint prediction."""
    base = z["excess_base__frozen"].mean()
    out = []
    for a in AMPS:
        plus, minus = z[f"excess_p{a}__frozen"].mean() - base, z[f"excess_m{a}__frozen"].mean() - base
        out.append(dict(a=float(a), plus=plus, minus=minus, rho=(plus - minus) / 2 / (pred_per_k * float(a))))
    return out


def field_antisymmetry(z, peak_hour: float, lat0: float, lon0: float) -> list[dict]:
    """Per disc: area-mean odd and even parts of d|IVT| at +-FIELD_AMP and the pattern correlation of d(+), -d(-)."""
    k = int(np.argmin(np.abs(z["field_hours"] - peak_hour)))
    lon, lat = np.meshgrid(z["lon_atm"], z["lat_atm"], indexing="ij")
    bu, bv = z["base__ivt_u"][k], z["base__ivt_v"][k]
    change = {s: np.hypot(bu + z[f"delta_{s}{FIELD_AMP}__ivt_u"][k], bv + z[f"delta_{s}{FIELD_AMP}__ivt_v"][k])
              - np.hypot(bu, bv) for s in "pm"}
    if bu.shape != lon.shape:                              # fields saved (lat, lon)
        change = {s: x.T for s, x in change.items()}
    weight = np.cos(np.deg2rad(lat))                       # cell area on the Gaussian grid, up to a constant
    cos_d = (np.sin(np.deg2rad(lat)) * np.sin(np.deg2rad(lat0))
             + np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(lat0)) * np.cos(np.deg2rad(lon - lon0)))
    dist = EARTH_RADIUS_KM * np.arccos(np.clip(cos_d, -1.0, 1.0))
    out = []
    for radius in DISCS_KM:
        m = dist <= radius
        mp, mm = (np.sum((change[s] * weight)[m]) / weight[m].sum() for s in "pm")
        out.append(dict(radius=radius, odd=(mp - mm) / 2, even=(mp + mm) / 2,
                        corr=float(np.corrcoef(change["p"][m], -change["m"][m])[0, 1]),
                        rms=float(np.sqrt(np.mean(change["p"][m] ** 2)))))
    return out


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for color, d in zip(COLORS, sorted(RUNS.iterdir())):
        screen = json.load(open(ROOT / "output" / "jcm_screen_east" / d.name / "screen.json"))
        corr = []
        for lead in LEADS:
            j, z = json.load(open(d / f"B_L{lead}_t050.json")), np.load(d / f"B_L{lead}_t050.npz")
            frozen = frozen_ladder(z, j["dJ_pred_per_K"])
            fields = field_antisymmetry(z, screen["peak_hour"], screen["peak_core_lat"], screen["peak_core_lon"])
            corr.append(fields[1]["corr"])
            print(f"\n{d.name} {lead} h: predicted {j['dJ_pred_per_K']:.1f} per K")
            for f, lad in zip(frozen, j["ladder"]):
                print(f"  {f['a']:>4} K  redrawn dJ {lad['dJ_plus']:7.2f} {lad['dJ_minus']:7.2f} rho {lad['rho']:5.2f}"
                      f" | frozen dJ {f['plus']:7.2f} {f['minus']:7.2f} rho {f['rho']:5.2f}"
                      f" | predicted {j['dJ_pred_per_K'] * f['a']:7.2f}")
            for f in fields:
                print(f"  disc {f['radius']:5.0f} km, +-{FIELD_AMP} K: odd {f['odd']:6.2f} even {f['even']:6.2f}"
                      f" corr {f['corr']:5.2f} rms {f['rms']:6.1f}")
            axes[0].scatter([lad["rho"] for lad in j["ladder"]], [f["rho"] for f in frozen], color=color, s=36,
                            marker={24: "o", 72: "s", 120: "^"}[lead], edgecolor="white", linewidth=0.6,
                            label=d.name.removeprefix("npac_") if lead == 24 else None)
            if lead == 120:
                a = np.array([f["a"] for f in frozen])
                axes[2].plot(a, a * j["dJ_pred_per_K"], color=color, linestyle="--", linewidth=1)
                axes[2].plot(a, [abs(f["plus"]) for f in frozen], color=color, marker="^", linewidth=2)
                axes[2].plot(a, [abs(f["minus"]) for f in frozen], color=color, marker="v", linewidth=2, alpha=0.6)
        axes[1].plot(LEADS, corr, color=color, marker="o", linewidth=2)
    axes[0].plot([-0.3, 1.4], [-0.3, 1.4], color="0.5", linewidth=1, zorder=0)
    axes[0].set(xlabel=r"$\rho$, core redrawn in each run (the cost)", ylabel=r"$\rho$, base run's frozen core",
                title="Frozen against redrawn core\ncircle 24 h, square 72 h, triangle 120 h; four amplitudes each")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axhline(0, color="0.5", linewidth=1)
    axes[1].set(xlabel="lead (h)", xticks=LEADS, ylim=(-0.6, 1.0), ylabel=r"correlation of $\Delta|IVT|(+)$ and $-\Delta|IVT|(-)$",
                title=f"Antisymmetry of the |IVT| response\n$\\pm${FIELD_AMP} K, peak hour, within 1000 km of the core centre")
    axes[2].set(xscale="log", yscale="log", xlabel="amplitude (K)", ylabel=r"$|\Delta J|$ on the frozen core (kg m$^{-1}$ s$^{-1}$)",
                title="120 h: response against amplitude\ndashed: prediction; triangles up, down: +, - runs")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(ROOT / "supporting_info" / "S14_frozen_core_check.png", dpi=150)


if __name__ == "__main__":
    main()
