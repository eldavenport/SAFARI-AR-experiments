"""S17: where in latitude does the 0-51 m sensitivity of SAFARI-DA's 19 lead144 cases sit? For choosing the boundary
between the tropical and the extratropical perturbation regions (user 2026-12-11). Share of sum |dJ/dT| (the
response to a 1 K perturbation of the gradient's sign) per 5-degree latitude bin, 100-250 E, per lead; median and
range over cases. Reads the saved stage-A gradients only.

    srun ... python supporting_info/latitude_profile.py     (acompile)
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = pathlib.Path("/projects/elda9054/SAFARI-DA/jcm_jem_veros/output/fpv_lead144")
EDGES = np.arange(-30.0, 65.1, 5.0)      # 5-degree bins; 65 N is the box's northern edge (t255_common.NORTH_PACIFIC_EXTENT)
LON = (100.0, 250.0)                     # western region's first-pass edge to the box's eastern edge
SLAB_M = 51.25                           # bottom of the 0-51 m slab (A_summary.json)
LEADS = (24, 72, 120)

shares = {lead: [] for lead in LEADS}
for path in sorted(RUNS.glob("*/A_gradient.npz")):
    z = np.load(path)
    layers = np.cumsum(z["dz"]) <= SLAB_M + 0.01
    lon_ok = (z["lon_ocn"] % 360 >= LON[0]) & (z["lon_ocn"] % 360 <= LON[1])
    for lead in LEADS:
        by_lat = np.abs(z[f"gradient_{lead}"][lon_ok][:, :, layers]).sum(axis=(0, 2))
        binned = np.histogram(z["lat_ocn"], EDGES, weights=by_lat)[0]
        shares[lead].append(binned / binned.sum())

fig, ax = plt.subplots(figsize=(8, 4))
mid = (EDGES[:-1] + EDGES[1:]) / 2
for lead, colour in zip(LEADS, ("#0072B2", "#009E73", "#D55E00")):
    s = np.array(shares[lead])
    ax.plot(mid, np.median(s, 0), "o-", color=colour, label=f"{lead} h (median of {len(s)})")
    ax.fill_between(mid, np.percentile(s, 25, 0), np.percentile(s, 75, 0), color=colour, alpha=0.2, lw=0)
    print(lead, "h median share per bin:", " ".join(f"{lo:+.0f}:{v:.3f}" for lo, v in zip(EDGES[:-1], np.median(s, 0))))
    for lo, hi in ((-30, 10), (10, 15), (15, 20), (20, 25), (25, 65)):
        sel = (EDGES[:-1] >= lo) & (EDGES[:-1] < hi)
        t = s[:, sel].sum(1)
        print(f"   {lo:+d} to {hi:+d}: median {np.median(t):.2f}, range {t.min():.2f}-{t.max():.2f}")
for x in (10, 15, 20):
    ax.axvline(x, color="0.5", lw=0.8, ls=":")
ax.set_xlabel("latitude (deg N), 5-degree bins, 100-250 E")
ax.set_ylabel(r"share of $\sum |\partial J/\partial T|$, 0-51 m")
ax.legend(fontsize=8)
ax.set_title("SAFARI-DA lead144: latitude of the sensitivity (band: interquartile range)", fontsize=10)
fig.tight_layout()
fig.savefig(pathlib.Path(__file__).parent / "S17_latitude_profile.png", dpi=150)
