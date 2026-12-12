"""S16: is the adjoint's validity at 120 h related to how fast the AR moves across its own axis? (user 2026-12-11)

For every case with a 120-h, 0-51 m perturbation run, the base run's 6-hourly IVT gives one AR object by one rule:
the connected region of |IVT| >= half the largest |IVT| within SEED_RADIUS_KM of the cost's location at the last
field time at or before the cost's peak hour, followed back 12 h by largest shared area (ar_tools.cost.level_set_core).
Two motion measures over those 12 h:
  cross  centroid displacement normal to the region's mean IVT direction (km per 6 h, mean of the two intervals)
  kept   share of the peak-time region's area that was already inside the region 12 h earlier
against rho at 0.15 K (odd part of the runs' response / adjoint prediction).

Suites: A = SAFARI-DA lead144 (coastal 500-km disc, 24 h); B = western core cost; C = the B cases with the disc cost;
E = eastern core cost (review/REVIEW.md section 4).

    srun ... python supporting_info/motion_vs_validity.py     (acompile; two arrays from each of 31 files)
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from ar_tools.cost import level_set_core

ROOT = pathlib.Path(__file__).resolve().parents[1]
DA = pathlib.Path("/projects/elda9054/SAFARI-DA/jcm_jem_veros/output")
EARTH_RADIUS_KM = 6371.0          # mean radius, as ar_tools
SEED_RADIUS_KM = 500.0            # SAFARI-DA's ivt_peak disc radius (ar_landfall.py:47)
RHO_AMPLITUDE_K = 0.15            # the amplitude of REVIEW.md's validity table
STEPS_BACK = 2                    # 12 h at the 6-h field interval: the half-window of the 24-h costs
SUITES = {                        # label: (perturbation runs, {case: (lat, lon)} of the cost's location, colour, marker)
    "A: coastal disc (SAFARI-DA)": (DA / "fpv_lead144", "da", "#0072B2", "o"),
    "B: western, core cost": (ROOT / "jcm/output/fpv_ar_core", "jcm_screen", "#D55E00", "s"),
    "C: western, disc cost": (ROOT / "jcm/output/fpv_ar_core_ivt_peak", "jcm_screen", "#CC79A7", "D"),
    "E: eastern, core cost": (ROOT / "jcm/output/fpv_ar_core_east", "jcm_screen_east", "#009E73", "^"),
}                                 # Okabe-Ito colours, as review/make_figures.py


def locations(source: str) -> dict[str, tuple[float, float]]:
    """Cost location per case: the ERA5 coastal peak (A, where the disc sits) or the JCM screen's |IVT| maximum."""
    if source == "da":
        cases = json.loads((DA / "ar_cases_peak_lead144/ar_cases.json").read_text())["cases"]
        return {c["id"]: (c["era5_peak_lat"], c["era5_peak_lon"]) for c in cases}
    cases = json.loads((ROOT / "output" / source / "cases.json").read_text())["cases"]
    return {c["id"]: (c["jcm_peak_lat"], c["jcm_peak_lon"]) for c in cases}


def distance_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    cos_d = (np.sin(np.deg2rad(lat)) * np.sin(np.deg2rad(lat0))
             + np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(lat0)) * np.cos(np.deg2rad(lon - lon0)))
    return EARTH_RADIUS_KM * np.arccos(np.clip(cos_d, -1.0, 1.0))


def motion(path: pathlib.Path, peak_hour: float, lat0: float, lon0: float) -> dict:
    z = np.load(path)
    hours = z["field_hours"]
    k = int(np.flatnonzero(hours <= peak_hour)[-1])
    lon, lat = np.meshgrid(z["lon_atm"], z["lat_atm"], indexing="ij")
    u, v = z["base__ivt_u"][k - STEPS_BACK:k + 1], z["base__ivt_v"][k - STEPS_BACK:k + 1]
    if u.shape[1:] != lon.shape:                                   # fields saved (time, lat, lon)
        u, v = u.transpose(0, 2, 1), v.transpose(0, 2, 1)
    f = np.hypot(u, v)
    area = np.cos(np.deg2rad(lat))                                 # cell area up to a constant (regular in longitude)
    near = distance_km(lat, lon, lat0, lon0) <= SEED_RADIUS_KM
    top = np.unravel_index(np.argmax(np.where(near, f[-1], -np.inf)), near.shape)
    c = f[-1][top] / 2                                             # half maximum, as the core cost's threshold rule
    seed = np.zeros(near.shape, bool)
    seed[top] = True
    regions = [None] * len(f)
    for i in range(len(f) - 1, -1, -1):                            # the box is not cyclic: no seam merge is triggered
        regions[i] = level_set_core(f[i] >= c, seed if i == len(f) - 1 else regions[i + 1], area, lon_axis=0)
        if not regions[i].any():
            return dict(cross=np.nan, along=np.nan, kept=0.0, edge=False, threshold=float(c))
    cross, along = [], []
    for ia in range(len(f) - 1):
        ib = ia + 1
        a, b = regions[ia], regions[ib]
        # centroids weighted by area x excess over the threshold; displacement on the local tangent plane
        cen = [(np.average(lat[r], weights=(area * (f[i] - c))[r]), np.average(lon[r], weights=(area * (f[i] - c))[r]))
               for i, r in ((ia, a), (ib, b))]
        north = np.deg2rad(cen[1][0] - cen[0][0]) * EARTH_RADIUS_KM
        east = np.deg2rad(cen[1][1] - cen[0][1]) * EARTH_RADIUS_KM * np.cos(np.deg2rad((cen[0][0] + cen[1][0]) / 2))
        both = a | b                                               # the AR's direction: mean flux over both regions
        fu = np.average((u[ia] + u[ib])[both], weights=area[both])
        fv = np.average((v[ia] + v[ib])[both], weights=area[both])
        norm = np.hypot(fu, fv)
        along.append((east * fu + north * fv) / norm)
        cross.append(abs(east * fv - north * fu) / norm)
    edge = any(r[0].any() or r[-1].any() or r[:, 0].any() or r[:, -1].any() for r in regions)
    kept = area[regions[-1] & regions[0]].sum() / area[regions[-1]].sum()
    return dict(cross=float(np.mean(cross)), along=float(np.mean(along)), kept=float(kept), edge=bool(edge),
                threshold=float(c))


def main() -> None:
    rows = []
    for label, (runs, source, colour, marker) in SUITES.items():
        where = locations(source)
        for path in sorted(runs.glob("*/B_L120_t050.json")):
            d = json.loads(path.read_text())
            peak_hour = json.loads((path.parent / "A_summary.json").read_text())["peak_hour"]
            rho = next(r["rho"] for r in d["ladder"] if r["a"] == RHO_AMPLITUDE_K)
            m = motion(path.with_suffix(".npz"), peak_hour, *where[d["case"]])
            rows.append(dict(suite=label, case=d["case"], rho=rho, colour=colour, marker=marker, **m))
            print(f"{label[0]} {d['case']:20s} rho {rho:+.2f}  cross {m['cross']:6.0f}  along {m['along']:+6.0f} km/6h  "
                  f"kept {m['kept']:.2f}  c {m['threshold']:.0f}{'  EDGE' if m['edge'] else ''}")
    (pathlib.Path(__file__).with_suffix(".json")).write_text(json.dumps(rows, indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, xlabel in zip(axes, ("cross", "kept"),
                               ("cross-axis centroid motion before the peak (km per 6 h)",
                                "share of the peak-time region already covered 12 h earlier")):
        for label, (_, _, colour, marker) in SUITES.items():
            sel = [r for r in rows if r["suite"] == label and np.isfinite(r[key])]
            ax.scatter([r[key] for r in sel], [r["rho"] for r in sel], c=colour, marker=marker, s=45, label=label,
                       edgecolors=["k" if r["edge"] else colour for r in sel])
        ok = [r for r in rows if np.isfinite(r[key]) and not r["suite"].startswith("C")]   # C repeats B's ARs
        rs, p = stats.spearmanr([r[key] for r in ok], [r["rho"] for r in ok])
        print(f"{key}: Spearman r {rs:+.2f}, p {p:.3f}, n {len(ok)} (A, B, E)")
        for name in ("A", "B", "E"):
            sub = [r for r in ok if r["suite"].startswith(name)]
            if len(sub) > 3:
                r1, p1 = stats.spearmanr([r[key] for r in sub], [r["rho"] for r in sub])
                print(f"   {name} alone: r {r1:+.2f}, p {p1:.3f}, n {len(sub)}")
        ax.set_title(f"Spearman r = {rs:+.2f} (p = {p:.2f}, n = {len(ok)}; A, B, E)", fontsize=10)
        ax.axhline(1, color="0.6", lw=0.8)
        ax.axhline(0, color="0.6", lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(r"$\rho$ at 120 h, 0.15 K, 0-51 m slab")
    axes[0].legend(fontsize=8)
    fig.suptitle("Adjoint validity at 120 h against the AR's motion in the 12 h before the cost's peak "
                 "(black edge: region touches the saved box)", fontsize=10)
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).parent / "S16_motion_vs_validity.png", dpi=150)


if __name__ == "__main__":
    main()
