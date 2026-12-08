"""Figures and animations of review/REVIEW.md (user, 2026-12-08): the pipeline from ERA5 detection to the perturbation
runs, on the cases already run, with individual cases and composites where there are many.

    python make_figures.py [name ...]      # review/figures.sbatch; default: every figure. Writes review/fig/.

Reads only saved results: output/era5_candidates, output/jcm_screen, output/ar_core, jcm/output/fpv_ar_core, and
SAFARI-DA's jcm_jem_veros/output/fpv_lead144 (the earlier suite, for comparison). The ERA5 field of figure 1 is read
from the ARCO store (ar_tools.era5), one time per case.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import traceback

import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402

from ar_tools.cost import gaussian_cell_area  # noqa: E402
from ar_tools.straighten import EARTH_RADIUS_KM, normalize_length, straighten  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jcm"))
import fpv_common as fpv  # noqa: E402  smooth, TROPICS_LAT (review/figures.sbatch sets its environment)

FIG = ROOT / "review" / "fig"
SCREEN, CORE, FPV = ROOT / "output" / "jcm_screen", ROOT / "output" / "ar_core", ROOT / "jcm" / "output" / "fpv_ar_core"
LEAD144 = pathlib.Path("/projects") / ROOT.parts[2] / "SAFARI-DA" / "jcm_jem_veros" / "output" / "fpv_lead144"
FPV_CASES = ("npac_2013-01-14_18", "npac_2022-02-01_00", "npac_2014-11-24_00", "npac_2021-11-30_00")
DEMO = ("npac_2013-01-14_18", "npac_2014-11-24_00")       # the strong and the median case of the stage-4 check
PC = ccrs.PlateCarree()
PACIFIC = ccrs.PlateCarree(central_longitude=180)
REGION_COLOR = dict(west="#0072B2", central="#009E73", east="#D55E00")   # Okabe-Ito, as SAFARI-DA t255_common
SMOOTH_KM = 1000.0                                        # the validated pattern's smoothing length (README)
NP_BOX = (140, 250, 10, 65)                               # jcm/t255_common.NORTH_PACIFIC_EXTENT
INK, GRID = "#222222", "#d0d0d0"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "figure.dpi": 130, "savefig.bbox": "tight"})


def cases() -> list[dict]:
    return json.loads((SCREEN / "cases.json").read_text())["cases"]


def case(cid: str) -> dict:
    return {c["id"]: c for c in cases()}[cid]


def screen(cid: str) -> dict:
    """The screen forecast at the JCM peak: |IVT| (lat, lon), grid, the target's record and all records then."""
    c, z = case(cid), np.load(SCREEN / cid / "screen_ivt.npz")
    k = int(np.flatnonzero(z["hours"] == c["jcm_peak_hour"])[0])
    rec = pd.read_pickle(SCREEN / cid / "records.pkl")
    target = json.loads((SCREEN / cid / "screen.json").read_text())["target_track"]
    now = rec[rec.hour == c["jcm_peak_hour"]]
    return dict(ivt=np.hypot(z["ivt_u"][k], z["ivt_v"][k]).astype(float), lat=z["lat"].astype(float),
                lon=z["lon"].astype(float), target=now[now.track == target].iloc[0], now=now, rec=rec,
                track=rec[rec.track == target].sort_values("hour"), peak=np.load(SCREEN / cid / "peak.npz"), case=c)


def map_axes(fig, pos, extent, **kw):
    ax = fig.add_subplot(*pos, projection=PACIFIC, **kw) if isinstance(pos, tuple) else fig.add_subplot(pos, projection=PACIFIC)
    ax.set_extent(extent, PC)
    ax.coastlines(linewidth=0.4, color="#555555")
    return ax


def outline(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Contour coordinates with a gap wherever the line crosses the 0/360 seam (else it draws across the map)."""
    x, y = np.asarray(x, float).copy(), np.asarray(y, float)
    x[1:][np.abs(np.diff(x)) > 180.0] = np.nan
    return x, y


def movie(fig, frame, n_frames: int, name: str, fps: int, dpi: int) -> None:
    """MP4 (H.264, yuv420p: plays and pauses in browsers and viewers; user 2026-12-08). ffmpeg from $FFMPEG, as
    SAFARI-DA plot_02_t255.ffmpeg_path (Alpine has none on PATH); frame sizes padded to even, which yuv420p needs."""
    matplotlib.rcParams["animation.ffmpeg_path"] = os.environ["FFMPEG"]
    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
    FuncAnimation(fig, frame, frames=n_frames, blit=False).save(FIG / f"{name}.mp4", writer=writer, dpi=dpi)
    plt.close(fig)
    print(f"wrote {name}.mp4", flush=True)


def sym(x: np.ndarray, q: float = 99.5) -> float:
    """Symmetric colour limit: the q-th percentile of |x| over finite, non-zero values."""
    v = np.abs(x[np.isfinite(x) & (x != 0)])
    return float(np.percentile(v, q)) if v.size else 1.0


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)
    print(f"wrote {name}.png", flush=True)


# ---------------------------------------------------------------- 1. ERA5 detection
def fig_era5() -> None:
    from ar_tools.era5 import load
    cand = pd.read_pickle(ROOT / "output" / "era5_candidates" / "candidates.pkl")
    all_cases = json.loads((ROOT / "output" / "era5_candidates" / "ar_cases.json").read_text())["cases"]
    fig = plt.figure(figsize=(10, 4.2), layout="constrained")
    for n, cid in enumerate(DEMO):
        c = {x["id"]: x for x in all_cases}[cid]
        row = cand[cand.track == c["era5_track"]].iloc[0]
        t = pd.Timestamp(c["start"]) + pd.Timedelta(hours=c["era5_peak_hour"])
        ax = map_axes(fig, (1, 2, n + 1), (120, 250, 5, 65))
        try:
            u, v = load(str(t), str(t))
            f = np.hypot(u.values[0], v.values[0])
            m = ax.pcolormesh(u.lon, u.lat, f, cmap="Blues", vmin=0, vmax=1200, transform=PC, shading="auto")
            ax.contour(u.lon, u.lat, f, [c["era5_threshold"]], colors="#D55E00", linewidths=1.2, transform=PC)
            fig.colorbar(m, ax=ax, shrink=0.6, pad=0.03, orientation="horizontal",
                         label="|IVT| (kg m$^{-1}$ s$^{-1}$)", extend="max")
        except Exception:   # the store is remote: the detection outlines are still drawn
            traceback.print_exc()
            ax.set_title("ERA5 field not read", loc="right", color="#aa0000")
        ax.plot(*outline(row.contour_x, row.contour_y), color=INK, linewidth=1.0, transform=PC)
        ax.plot(row.axis_x, row.axis_y, color=INK, linewidth=1.0, linestyle="--", transform=PC)
        ax.set_title(f"{cid}: ERA5, {t:%Y-%m-%d %H} UTC\nJ = {c['era5_peak_ivt']:.0f}, c = "
                     f"{c['era5_threshold']:.0f} kg m$^{{-1}}$ s$^{{-1}}$, region {c['era5_region']}", loc="left")
    fig.suptitle("ERA5 at the peak: IPART object (black), its axis (dashed) and the core |IVT| >= c (orange)", fontsize=8)
    save(fig, "01_era5_detection")


# ---------------------------------------------------------------- 2. JCM forecast and redetection
def fig_jcm() -> None:
    fig = plt.figure(figsize=(10, 4.2), layout="constrained")
    for n, cid in enumerate(DEMO):
        s = screen(cid)
        c = s["case"]
        ax = map_axes(fig, (1, 2, n + 1), (120, 250, 5, 65))
        m = ax.pcolormesh(s["lon"], s["lat"], s["ivt"], cmap="Blues", vmin=0, vmax=1200, transform=PC, shading="auto")
        for _, r in s["now"].iterrows():
            mine = r.track == s["target"].track
            ax.plot(*outline(r.contour_x, r.contour_y), color=INK if mine else "#888888", linewidth=1.1 if mine else 0.6,
                    transform=PC)
        ax.plot(s["target"].axis_x, s["target"].axis_y, color=INK, linewidth=1.0, linestyle="--", transform=PC)
        ax.contour(s["peak"]["lon"], s["peak"]["lat"], s["peak"]["core"].astype(float), [0.5], colors="#D55E00",
                   linewidths=1.2, transform=PC)
        ax.plot(c["era5_peak_lon"], c["era5_peak_lat"], marker="x", color="#aa0000", markersize=6, transform=PC)
        fig.colorbar(m, ax=ax, shrink=0.6, pad=0.03, orientation="horizontal", label="|IVT| (kg m$^{-1}$ s$^{-1}$)",
                     extend="max")
        ax.set_title(f"{cid}: JCM, peak at hour {c['jcm_peak_hour']:.0f}\nJ = "
                     f"{c['jcm_peak_j']:.0f}, c = {c['jcm_peak_threshold']:.0f}, matched to ERA5: "
                     f"{c['jcm_matched_era5']}", loc="left")
    fig.suptitle("Every IPART object in JCM (grey), the target (black, axis dashed), its core (orange); x: ERA5 peak "
                 "centroid (hour 144)", fontsize=8)
    save(fig, "02_jcm_redetection")


# ---------------------------------------------------------------- 3. the cost
def fig_cost() -> None:
    cid = DEMO[0]
    s, z = screen(cid), np.load(CORE / cid / "results.npz")
    c = s["case"]
    fig = plt.figure(figsize=(10, 3.4))
    a = fig.add_subplot(1, 2, 1)
    tr = s["track"]
    a.plot(tr.hour, tr.j_excess, color="#0072B2", marker="o", markersize=3, linewidth=1.2)
    a.axvspan(c["jcm_peak_hour"] - 3, c["jcm_peak_hour"] + 3, color="#D55E00", alpha=0.18, linewidth=0)
    w = np.asarray(z["ivt_ar_excess__weights"]) > 0
    hours = np.arange(1, w.size + 1)
    a.plot(hours[w], z["ivt_ar_excess__hourly"][w], color="#D55E00", linewidth=1.5)
    a.set_xlabel("forecast hour")
    a.set_ylabel("excess per unit core area (kg m$^{-1}$ s$^{-1}$)")
    a.set_title(f"{cid}: the target's strength at its 6-hourly records (blue), the cost's\n6-h window (shaded) "
                f"and hourly integrand of the adjoint run (orange); J = {float(z['ivt_ar_excess__J']):.1f}", loc="left")
    a.grid(color=GRID, linewidth=0.5)
    lon0, lat0 = c["jcm_peak_lon"], c["jcm_peak_lat"]
    ax = map_axes(fig, (1, 2, 2), (lon0 - 22, lon0 + 22, lat0 - 14, lat0 + 14))
    m = ax.pcolormesh(s["lon"], s["lat"], s["ivt"], cmap="Blues", vmin=0, vmax=2000, transform=PC, shading="auto")
    cores = np.asarray(z["ar_excess_cores"])
    colors = plt.cm.viridis(np.linspace(0, 1, len(cores)))
    for k, core in enumerate(cores):
        ax.contour(z["lon_atm"], z["lat_atm"], core.T.astype(float), [0.5], colors=[colors[k]], linewidths=1.0,
                   transform=PC)
    fig.colorbar(m, ax=ax, shrink=0.8, pad=0.02, label="|IVT| at the peak (kg m$^{-1}$ s$^{-1}$)", extend="max")
    ax.set_title("The core at the six hourly steps of the window\n(dark to light: peak - 2 h to peak + 3 h)", loc="left")
    save(fig, "03_cost")


# ---------------------------------------------------------------- 4. the 50 cases: each, and composites
def fig_cases() -> None:
    cs = cases()
    half_lon, half_lat = 25.0, 16.0
    fig, axes = plt.subplots(5, 10, figsize=(13, 5.2), sharex=True, sharey=True)
    images, region = [], []
    for ax, c in zip(axes.ravel(), cs):
        s = screen(c["id"])
        lon, lat, f = s["lon"], s["lat"], s["ivt"]
        core = s["peak"]["core"].astype(bool)
        jj, ii = np.nonzero(core)                                   # centre of the core: mean latitude, circular
        lat0 = float(lat[jj].mean())                                # mean longitude (unweighted; for framing only)
        lon0 = float(np.rad2deg(np.angle(np.exp(1j * np.deg2rad(lon[ii])).mean())) % 360.0)
        shift = lon.size // 2 - int(np.argmin(np.abs(lon - lon0)))
        f2, core2 = np.roll(f, shift, axis=1), np.roll(core, shift, axis=1)
        x = (np.roll(lon, shift) - lon0 + 180.0) % 360.0 - 180.0
        i, j = np.abs(x) <= half_lon, np.abs(lat - lat0) <= half_lat
        m = ax.pcolormesh(x[i], lat[j] - lat0, f2[np.ix_(j, i)], cmap="Blues", vmin=0, vmax=1500,
                          shading="auto", rasterized=True)
        ax.contour(x[i], lat[j] - lat0, core2[np.ix_(j, i)].astype(float), [0.5], colors="#D55E00",
                   linewidths=0.7)
        ax.set_title(f"{c['id'][5:15]} {c['era5_region'][0]} {c['jcm_peak_j']:.0f}", fontsize=5.5, pad=1.5)
        for side in ax.spines.values():                             # region by frame colour; text stays in ink
            side.set_color(REGION_COLOR[c["era5_region"]])
        ax.set_xticks([]), ax.set_yticks([])
        t = s["target"]
        geom = straighten(np.asarray(t.axis_y), np.asarray(t.axis_x), lat, lon)
        images.append(normalize_length(np.where(geom.valid, geom.apply(f), np.nan), geom.along_km))
        region.append(c["era5_region"])
        width = geom.width_km
    fig.colorbar(m, ax=axes, shrink=0.6, pad=0.01, label="|IVT| at the JCM peak (kg m$^{-1}$ s$^{-1}$)", extend="max")
    fig.suptitle("The 50 cases: JCM |IVT| at the target's peak, 50 x 32 degrees about the core, core in "
                 "orange; title: peak date, ERA5 region (w/c/e; frame blue/green/orange), J", y=0.93, fontsize=8)
    save(fig, "04_cases_individual")

    images, region = np.stack(images), np.array(region)
    fig = plt.figure(figsize=(11, 5.6), layout="constrained")
    groups = [("all 50", np.ones(len(region), bool))] + [(f"{r} ({(region == r).sum()})", region == r)
                                                         for r in REGION_COLOR]
    x = np.linspace(0, 1, images.shape[2])
    gs = fig.add_gridspec(2, 4)     # one grid for both rows, so the constrained layout keeps them apart
    for k, (name, sel) in enumerate(groups):
        ax = fig.add_subplot(gs[0, k])
        m = ax.pcolormesh(x, width, np.nanmean(images[sel], axis=0), cmap="Blues", vmin=0, vmax=1000, shading="auto")
        ax.axhline(0, color=INK, linewidth=0.5, linestyle="--")
        ax.set_title(name, loc="left")
        ax.set_xlabel("normalized length")
        ax.tick_params(labelleft=k == 0)
        if k == 0:
            ax.set_ylabel("across-axis distance (km; > 0 cold side)")
    fig.colorbar(m, ax=fig.axes[:4], shrink=0.9, pad=0.01, label="mean |IVT| (kg m$^{-1}$ s$^{-1}$)", extend="max")
    ax = fig.add_subplot(gs[1, :])
    mid = images[:, :, images.shape[2] // 2]
    for row in mid:
        ax.plot(width, row, color="#bbbbbb", linewidth=0.4)
    for r, col in REGION_COLOR.items():
        ax.plot(width, np.nanmean(mid[region == r], axis=0), color=col, linewidth=1.8, label=r)
    ax.plot(width, np.nanmean(mid, axis=0), color=INK, linewidth=1.8, linestyle="--", label="all")
    ax.set_xlabel("across-axis distance at half length (km; > 0 cold side)")
    ax.set_ylabel("|IVT| (kg m$^{-1}$ s$^{-1}$)")
    ax.legend(frameon=False, ncol=4)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_title("Cross-section at half the axis length: each case (grey) and the means", loc="left")
    fig.suptitle("Composite of the 50 JCM targets at their peaks in AR-relative (straightened) coordinates; length 0 = upstream end",
                 fontsize=8)
    save(fig, "05_cases_composite")


# ---------------------------------------------------------------- 5. sensitivity: growth, maps, animation
def ocean(cid: str):
    a = np.load(FPV / cid / "A_gradient.npz")
    return a, a["lon_ocn"], a["lat_ocn"], a["area"], a["wet"][..., 0]


def fig_growth() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]
    for cid, col in zip(FPV_CASES, colors):
        z = np.load(CORE / cid / "results.npz")
        _, lon, lat, area, wet = ocean(cid)
        s = np.where(wet[None], np.asarray(z["ivt_ar_excess__sst"], float), 0.0)
        lead = case(cid)["jcm_peak_hour"] - np.asarray(z["ivt_ar_excess__lead_steps"])
        sq = s ** 2
        norm = np.sqrt(sq.sum(axis=(1, 2)))
        tropics = np.abs(lat) <= fpv.TROPICS_LAT
        box = ((lon >= NP_BOX[0]) & (lon <= NP_BOX[1]))[:, None] & ((lat >= NP_BOX[2]) & (lat <= NP_BOX[3]))[None, :]
        axes[0].semilogy(lead, norm / float(z["ivt_ar_excess__J"]), color=col, linewidth=1.3, label=cid[5:])
        axes[1].plot(lead, sq[:, :, tropics].sum(axis=(1, 2)) / sq.sum(axis=(1, 2)), color=col, linewidth=1.3)
        axes[2].plot(lead, sq[:, box].sum(axis=1) / sq.sum(axis=(1, 2)), color=col, linewidth=1.3)
        fit = (lead >= 48) & (lead <= 132)
        rate = np.polyfit(lead[fit], np.log(norm[fit]), 1)[0]
        print(f"{cid}: e-folding time of |dJ/dSST| over leads 48-132 h: {1 / rate:.1f} h; norm ratio 120 h / 24 h: "
              f"{np.interp(120, lead[::-1], norm[::-1]) / np.interp(24, lead[::-1], norm[::-1]):.0f}", flush=True)
    for ax, title, ylabel in zip(axes, ("(a) size", f"(b) share equatorward of {fpv.TROPICS_LAT:.0f} degrees",
                                        "(c) share inside 140-250 E, 10-65 N"),
                                 ("||dJ/dSST|| / J  (K$^{-1}$, per-cell 2-norm)", "share of the squared norm",
                                  "share of the squared norm")):
        ax.set_xlabel("lead before the peak (h)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(color=GRID, linewidth=0.5)
        for h in (24, 72, 120):
            ax.axvline(h, color="#999999", linewidth=0.6, linestyle=":")
    axes[1].set_ylim(0, 1), axes[2].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Adjoint sensitivity of the cost to SST against lead, four cases (dotted: the leads tested with "
                 "perturbation runs)", y=1.02, fontsize=8)
    fig.tight_layout()
    save(fig, "06_sensitivity_growth")


def slab_density(cid: str, lead: int) -> tuple[np.ndarray, np.ndarray]:
    """(raw, smoothed) 0-51 m mean sensitivity per unit volume (lon, lat); the smoothing is fpv_common.smooth at
    SMOOTH_KM on the layer mean with the surface wet mask (the runs smooth each layer; for display)."""
    a, lon, lat, area, wet = ocean(cid)
    n = json.loads(str(a["summary"]))["slabs"]["t050"]["layers"]
    g = np.asarray(a[f"gradient_{lead}"], float)[..., :n]
    dens = np.where(a["wet"][..., :n], g / (area[..., None] * a["dz"][None, None, :n]), 0.0).mean(axis=-1)
    sm = fpv.smooth(dens[..., None], wet[..., None], area, lon, lat, SMOOTH_KM / EARTH_RADIUS_KM)[..., 0]
    return np.where(wet, dens, np.nan), np.where(wet, sm, np.nan)


def fig_sensitivity_maps() -> None:
    for kind in (0, 1):
        fig = plt.figure(figsize=(12, 4.6), layout="constrained")
        for r, cid in enumerate(DEMO):
            for k, lead in enumerate((24, 72, 120)):
                d = slab_density(cid, lead)[kind]
                _, lon, lat, _, _ = ocean(cid)
                ax = map_axes(fig, (2, 3, 3 * r + k + 1), (30, 290, -40, 70))
                v = sym(d)
                m = ax.pcolormesh(lon, lat, d.T / v, cmap="RdBu_r", vmin=-1, vmax=1, transform=PC, shading="auto",
                                  rasterized=True)
                c = case(cid)
                ax.plot(c["jcm_peak_lon"], c["jcm_peak_lat"], marker="*", color=INK, markersize=7, transform=PC)
                ax.plot([NP_BOX[0], NP_BOX[1], NP_BOX[1], NP_BOX[0], NP_BOX[0]],
                        [NP_BOX[2], NP_BOX[2], NP_BOX[3], NP_BOX[3], NP_BOX[2]], color="#555555", linewidth=0.6,
                        linestyle="--", transform=PC)
                for y in (-fpv.TROPICS_LAT, fpv.TROPICS_LAT):
                    ax.plot([30, 290], [y, y], color="#555555", linewidth=0.4, linestyle=":", transform=PC)
                ax.set_title(f"{cid[5:15]}, lead {lead} h, scale +/- {v:.1e}", loc="left")
        fig.colorbar(m, ax=fig.axes, shrink=0.6, pad=0.01, label="sensitivity / its colour scale")
        what = f"smoothed at {SMOOTH_KM:.0f} km" if kind else "as computed"
        fig.suptitle(f"dJ/dT of the 0-51 m slab per unit volume ({what}; kg m$^{{-1}}$ s$^{{-1}}$ K$^{{-1}}$ "
                     f"m$^{{-3}}$).\nStar: the AR peak; dashed: the earlier perturbation box; dotted: +/- "
                     f"{fpv.TROPICS_LAT:.0f} degrees", fontsize=8)
        save(fig, "07_sensitivity_maps_smoothed" if kind else "07_sensitivity_maps_raw")


def anim_sensitivity() -> None:
    cid = DEMO[0]
    z = np.load(CORE / cid / "results.npz")
    _, lon, lat, area, wet = ocean(cid)
    s = np.where(wet[None], np.asarray(z["ivt_ar_excess__sst"], float) / area[None], np.nan)
    lead = case(cid)["jcm_peak_hour"] - np.asarray(z["ivt_ar_excess__lead_steps"])
    order = np.argsort(lead)
    fig = plt.figure(figsize=(7.5, 3.6))
    ax = map_axes(fig, (1, 1, 1), (30, 290, -40, 70))
    c = case(cid)
    ax.plot(c["jcm_peak_lon"], c["jcm_peak_lat"], marker="*", color=INK, markersize=8, transform=PC)
    mesh = ax.pcolormesh(lon, lat, s[order[0]].T, cmap="RdBu_r", vmin=-1, vmax=1, transform=PC, shading="auto")
    fig.colorbar(mesh, ax=ax, shrink=0.7, pad=0.02, label="dJ/dSST per unit area / frame scale")

    def frame(i):
        k = order[i]
        v = sym(s[k])
        mesh.set_array((s[k].T / v).ravel())
        when = f"{lead[k]:.0f} h before" if lead[k] >= 0 else f"{-lead[k]:.0f} h after"
        ax.set_title(f"{cid}: sensitivity of the cost to SST {when} the AR peak; scale +/- {v:.1e}",
                     loc="left")
        return (mesh,)

    movie(fig, frame, len(order), "A1_sensitivity_vs_lead", fps=3, dpi=110)


# ---------------------------------------------------------------- 6. validation against perturbation runs
# four hues validated with the dataviz palette script (2026-12-08); the two box patterns share one, split by dash
PATTERNS = (("", "box, as computed", "#CC79A7", ":"), ("_smooth1", "box, smoothed at the core radius", "#CC79A7", "--"),
            ("_smooth1000km_global", "whole ocean, 1000 km", "#0072B2", "-"),
            ("_smooth1000km_tropics", "tropics part", "#D55E00", "-"),
            ("_smooth1000km_extratropics", "extratropics part", "#009E73", "-"))


def fig_validation() -> None:
    fig, axes = plt.subplots(3, 4, figsize=(11, 6.6), sharex=True, sharey=True)
    for r, lead in enumerate((24, 72, 120)):
        old = np.array([[x["rho"] for x in json.loads(f.read_text())["ladder"]]
                        for f in sorted(LEAD144.glob(f"*/B_L{lead}_t050.json"))])
        for k, cid in enumerate(FPV_CASES):
            ax = axes[r, k]
            ax.axhspan(0.5, 1.5, color="#eeeeee", linewidth=0)
            ax.axhline(1, color="#888888", linewidth=0.5)
            ax.axhline(0, color="#888888", linewidth=0.5)
            amp = np.array(fpv.AMPLITUDES_K)
            if len(old):
                q1, q3 = np.percentile(old, [25, 75], axis=0)
                ax.fill_between(amp, q1, q3, color="#f0c0a0", alpha=0.6, linewidth=0,
                                label=f"earlier suite, quartiles ({len(old)} cases)")
            for tag, name, col, ls in PATTERNS:
                f = FPV / cid / f"B_L{lead}_t050{tag}.json"
                if f.exists():
                    d = json.loads(f.read_text())
                    if abs(d["dJ_pred_per_K"]) * amp[1] < 0.5:   # predicted response below 0.5 kg m-1 s-1 at 0.15 K
                        continue
                    ax.plot(amp, np.clip([x["rho"] for x in d["ladder"]], -0.6, 2.1), color=col, linestyle=ls,
                            marker="o", markersize=2.5, linewidth=1.2, label=name)
            ax.set_xscale("log")
            ax.set_ylim(-0.6, 2.1)
            ax.set_xticks(amp, [f"{a:g}" for a in amp])
            ax.minorticks_off()
            if r == 0:
                ax.set_title(f"{cid[5:]} ({case(cid)['era5_region']}, J {case(cid)['jcm_peak_j']:.0f})", loc="left")
            if k == 0:
                ax.set_ylabel(f"lead {lead} h\nrealized / predicted")
            if r == 2:
                ax.set_xlabel("maximum |dT| (K)")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Antisymmetric response of the cost over the adjoint's prediction, 0-51 m temperature patterns "
                 "\n(grey band: 0.5-1.5; values clipped to the axis; patterns with a prediction below 0.5 kg m$^{-1}$ "
                 "s$^{-1}$ at 0.15 K left out)", y=0.95, fontsize=8)
    save(fig, "08_validation")


# ---------------------------------------------------------------- 7. the response
RESPONSE = (("sst", "SST (K)", 1), ("latent_heat_flux", "LHF (W m$^{-2}$)", 0),
            ("tcwv", "TCWV (kg m$^{-2}$)", 0), ("geopotential_height_500", "Z500 (m)", 0),
            ("ivt", "|IVT| (kg m$^{-1}$ s$^{-1}$)", 0))


def response(cid: str, lead: int, tag: str) -> dict:
    """Antisymmetric part (plus - minus) / 2 of the +/- FIELD_AMPLITUDE_K runs' fields, and the base |IVT|."""
    z = np.load(FPV / cid / f"B_L{lead}_t050{tag}.npz")
    a = f"{fpv.FIELD_AMPLITUDE_K:g}"
    out = {n: 0.5 * (z[f"delta_p{a}__{n}"] - z[f"delta_m{a}__{n}"]).astype(float)
           for n, _, _ in RESPONSE if n != "ivt"}
    bu, bv = z["base__ivt_u"].astype(float), z["base__ivt_v"].astype(float)
    mag = lambda s: np.hypot(bu + z[f"delta_{s}{a}__ivt_u"], bv + z[f"delta_{s}{a}__ivt_v"])   # noqa: E731
    out["ivt"] = 0.5 * (mag("p") - mag("m"))
    out.update(base_ivt=np.hypot(bu, bv), hours=np.asarray(z["field_hours"]), lon_atm=z["lon_atm"],
               lat_atm=z["lat_atm"], lon_ocn=z["lon_ocn"], lat_ocn=z["lat_ocn"],
               summary=json.loads(str(z["summary"])))
    return out


def response_axes(fig, pos, r, name, ocean_grid, field, v, threshold):
    ax = map_axes(fig, pos, NP_BOX)
    lon, lat = (r["lon_ocn"], r["lat_ocn"]) if ocean_grid else (r["lon_atm"], r["lat_atm"])
    m = ax.pcolormesh(lon, lat, np.where(field == 0, np.nan, field).T if ocean_grid else field.T, cmap="RdBu_r",
                      vmin=-v, vmax=v, transform=PC, shading="auto", rasterized=True)
    return ax, m


def fig_response() -> None:
    cid = DEMO[0]
    c = case(cid)
    for lead in (72, 120):
        r = response(cid, lead, "_smooth1000km_global")
        idx = [0, len(r["hours"]) // 2, int(np.flatnonzero(r["hours"] == c["jcm_peak_hour"])[0])]
        fig = plt.figure(figsize=(11, 10), layout="constrained")
        for i, (name, label, ocean_grid) in enumerate(RESPONSE):
            v = sym(r[name][idx], 99.8)
            for j, t in enumerate(idx):
                ax, m = response_axes(fig, (len(RESPONSE), 3, 3 * i + j + 1), r, name, ocean_grid, r[name][t], v,
                                      c["jcm_peak_threshold"])
                ax.contour(r["lon_atm"], r["lat_atm"], r["base_ivt"][t].T, [500, c["jcm_peak_threshold"]],
                           colors=["#666666", INK], linewidths=[0.4, 0.8], transform=PC)
                if i == 0:
                    ax.set_title(f"forecast hour {r['hours'][t]} ({r['hours'][t] - c['jcm_peak_hour']:+.0f} h from "
                                 f"the peak)", loc="left")
            fig.colorbar(m, ax=fig.axes[-3:], shrink=0.8, pad=0.01, label=label)
        d = r["summary"]
        lad = {x["a"]: x for x in d["ladder"]}[fpv.FIELD_AMPLITUDE_K]
        fig.suptitle(f"{cid}: response to the whole-ocean 0-51 m pattern smoothed at 1000 km, applied {lead} h before "
                     f"the peak with max |dT| = {fpv.FIELD_AMPLITUDE_K:g} K: (warm - cool) / 2. Contours: base |IVT| "
                     f"500 and c.\nCost: predicted {lad['dJ_pred']:+.1f}, realized {lad['dJ_A']:+.1f} kg m$^{{-1}}$ "
                     f"s$^{{-1}}$ (ratio {lad['rho']:.2f}). Fields are saved over 140-250 E, 10-65 N only.",
                     fontsize=8)
        save(fig, f"09_response_lead{lead}")


def anim_response() -> None:
    cid = DEMO[0]
    c = case(cid)
    r = response(cid, 72, "_smooth1000km_global")
    show = [x for x in RESPONSE if x[0] != "latent_heat_flux"]
    fig = plt.figure(figsize=(9, 5.4))
    meshes, axes, lines = [], [], []
    for i, (name, label, ocean_grid) in enumerate(show):
        v = sym(r[name], 99.8)
        ax, m = response_axes(fig, (2, 2, i + 1), r, name, ocean_grid, r[name][0], v, c["jcm_peak_threshold"])
        fig.colorbar(m, ax=ax, shrink=0.75, pad=0.02)
        ax.set_title(label, loc="left")
        meshes.append((m, name, ocean_grid)), axes.append(ax)
    title = fig.suptitle("", fontsize=8, y=0.98)

    def frame(t):
        for m, name, ocean_grid in meshes:
            f = r[name][t]
            m.set_array((np.where(f == 0, np.nan, f) if ocean_grid else f).T.ravel())
        for q in lines:
            q.remove()
        lines.clear()
        for ax in axes:
            lines.append(ax.contour(r["lon_atm"], r["lat_atm"], r["base_ivt"][t].T, [c["jcm_peak_threshold"]],
                                    colors=[INK], linewidths=0.8, transform=PC))
        title.set_text(f"{cid}: (warm - cool) / 2 response to the 1000-km whole-ocean pattern applied 72 h before\n"
                       f"the peak, max |dT| = {fpv.FIELD_AMPLITUDE_K:g} K; forecast hour {r['hours'][t]} "
                       f"({r['hours'][t] - c['jcm_peak_hour']:+.0f} h from the peak); contour: base |IVT| = c")
        return [m for m, _, _ in meshes]

    movie(fig, frame, len(r["hours"]), "A2_response_lead72", fps=2, dpi=110)


def anim_forecast() -> None:
    cid = DEMO[0]
    c, z = case(cid), np.load(CORE / cid / "results.npz")
    s = screen(cid)
    hours, f = np.asarray(z["frames_hours"]), np.asarray(z["frames_ivt"], float)
    fig = plt.figure(figsize=(7.5, 3.8))
    ax = map_axes(fig, (1, 1, 1), NP_BOX)
    mesh = ax.pcolormesh(z["frames_lon"], z["frames_lat"], f[0].T, cmap="Blues", vmin=0, vmax=1200, transform=PC,
                         shading="auto")
    fig.colorbar(mesh, ax=ax, shrink=0.75, pad=0.02, label="|IVT| (kg m$^{-1}$ s$^{-1}$)", extend="max")
    drawn = []

    def frame(i):
        mesh.set_array(f[i].T.ravel())
        for q in drawn:
            q.remove()
        drawn.clear()
        now = s["track"][s["track"].hour == hours[i]]
        for _, r in now.iterrows():
            drawn.extend(ax.plot(*outline(r.contour_x, r.contour_y), color=INK, linewidth=1.0, transform=PC))
        in_window = abs(hours[i] - c["jcm_peak_hour"]) <= 3
        ax.set_title(f"{cid}: JCM forecast hour {hours[i]}" + ("  -- the cost window" if in_window else "")
                     + ("; black: the target as IPART tracks it" if len(now) else ""), loc="left")
        return (mesh,)

    movie(fig, frame, len(hours), "A3_forecast", fps=6, dpi=100)


FIGURES = dict(era5=fig_era5, jcm=fig_jcm, cost=fig_cost, cases=fig_cases, growth=fig_growth,
               sensitivity_maps=fig_sensitivity_maps, anim_sensitivity=anim_sensitivity, validation=fig_validation,
               response=fig_response, anim_response=anim_response, anim_forecast=anim_forecast)

if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in sys.argv[1:] or FIGURES:
        try:
            FIGURES[name]()
        except Exception:
            traceback.print_exc()
            failed.append(name)
    if failed:
        raise SystemExit(f"failed: {failed}")
