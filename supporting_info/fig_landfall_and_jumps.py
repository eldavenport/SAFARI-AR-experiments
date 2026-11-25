"""Supporting analysis S5-S6 (2026-11-20): do the candidate ARs make landfall, where are the earlier SAFARI-DA cases,
and which tracks have non-physical centroid jumps. See README.md here.

Reads the season sweeps (all NH tracked records) and pool.pkl / candidates.pkl; the SAFARI-DA case list is read from
SAFARI_DA_CASES. Prints the numbers quoted in the README and writes S5/S6 (PNG + PDF), plus track_qc.pkl with the
per-track landfall and jump diagnostics for select_candidates.py.
"""
from __future__ import annotations

import json
import pathlib
import sys

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.path import Path
from shapely.ops import unary_union

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "era5_candidates"))
from common import OUTPUT  # noqa: E402
from select_candidates import REGION_NAMES, load_records  # noqa: E402

from ar_tools.detect import MAX_HAUSDORFF_KM  # noqa: E402
from ar_tools.straighten import EARTH_RADIUS_KM  # noqa: E402
from fig_era5_sampling import (BLUES, GRID, INK, INK2, MUTED, REGION_COLORS, REGION_MARKERS, map_axes,  # noqa: E402
                               save)

SAFARI_DA_CASES = pathlib.Path("/projects/elda9054/SAFARI-DA/jcm_jem_veros/output/ar_cases_peak/ar_cases.json")
NA_BOX = (190.0, 300.0, 15.0, 75.0)   # lon/lat box selecting North American land from the global land polygons


def north_america_land():
    """Natural Earth 110 m land, clipped to NA_BOX (longitudes -180..180 as in the shapefile)."""
    geoms = shpreader.Reader(shpreader.natural_earth("110m", "physical", "land")).geometries()
    w, e, s, n = NA_BOX
    box = shapely.box(w - 360, s, e - 360, n)
    land = unary_union([g.intersection(box) for g in geoms if g.intersects(box)])
    shapely.prepare(land)
    return land


def touches_land(land, lat, lon) -> bool:
    lon = np.where(np.asarray(lon) > 180, np.asarray(lon) - 360, lon)
    return bool(shapely.contains_xy(land, lon, np.asarray(lat)).any())


def gc_km(lat1, lon1, lat2, lon2):
    p1, l1, p2, l2 = map(np.deg2rad, (lat1, lon1, lat2, lon2))
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(l2 - l1)
    return EARTH_RADIUS_KM * np.arccos(np.clip(c, -1, 1))


def track_qc(rec: pd.DataFrame, land) -> pd.DataFrame:
    rec = rec.sort_values(["track", "time"])
    rec["land"] = [touches_land(land, np.r_[a, c], np.r_[b, d])
                   for a, b, c, d in zip(rec.axis_y, rec.axis_x, rec.contour_y, rec.contour_x)]
    out = {}
    for tr, g in rec.groupby("track"):
        step = gc_km(g.centroid_y.to_numpy()[:-1], g.centroid_x.to_numpy()[:-1], g.centroid_y.to_numpy()[1:],
                     g.centroid_x.to_numpy()[1:])
        peak_t = g.time.iloc[int(np.argmax(g.excess.to_numpy()))]   # the one peak definition (ar_tools.cost.excess_peak)
        land_t = g.time[g.land.to_numpy()]
        out[tr] = {"max_step_km": float(step.max()) if len(step) else 0.0,
                   "landfall": bool(len(land_t)), "land_at_peak": bool(g.land[g.time == peak_t].iloc[0]),
                   "landfall_minus_peak_h": float((land_t.iloc[0] - peak_t).total_seconds() / 3600) if len(land_t)
                   else np.nan}
    return pd.DataFrame.from_dict(out, orient="index")


def match_old_cases(rec: pd.DataFrame) -> pd.DataFrame:
    """Track whose AR contour contains each SAFARI-DA case's ERA5 coastal peak point at its peak time."""
    cases = json.loads(SAFARI_DA_CASES.read_text())["cases"]
    rows = []
    for c in cases:
        t = pd.Timestamp(np.datetime64(c["start"]) + np.timedelta64(int(c["era5_peak_hour"]), "h"))
        hit = None
        for _, r in rec[rec.time == t].iterrows():
            if Path(np.c_[r.contour_x, r.contour_y]).contains_point((c["era5_peak_lon"], c["era5_peak_lat"])):
                hit = r.track
                break
        rows.append({"id": c["id"], "time": t, "lat": c["era5_peak_lat"], "lon": c["era5_peak_lon"], "track": hit})
    return pd.DataFrame(rows)


def main() -> None:
    rec = load_records()
    allpool = pd.read_pickle(OUTPUT / "pool.pkl").set_index("track")    # eligible, incl. incoherent tracks (S6)
    pool = allpool[allpool.coherent]
    cand = pd.read_pickle(OUTPUT / "candidates.pkl").set_index("track")
    land = north_america_land()
    qc = track_qc(rec[rec.track.isin(pool.index)].copy(), land).drop(columns="max_step_km")  # pool has its own
    qc.to_pickle(OUTPUT / "track_qc.pkl")
    pool = pool.join(qc)
    cand = cand.join(qc)

    print(f"pool {len(pool)}: landfall at any time {pool.landfall.mean():.0%}, at peak {pool.land_at_peak.mean():.0%}")
    for r, name in enumerate(REGION_NAMES):
        p, c = pool[pool.region == r], cand[cand.region == r]
        d = p[p.landfall].landfall_minus_peak_h
        print(f"  {name}: pool landfall {p.landfall.mean():.0%} (at peak {p.land_at_peak.mean():.0%}); chosen "
              f"{int(c.landfall.sum())}/{len(c)} landfall, {int(c.land_at_peak.sum())} at peak; landfall - peak "
              f"median {d.median():.0f} h, IQR {d.quantile(.25):.0f} to {d.quantile(.75):.0f} h; contact before peak "
              f"{(d < 0).mean():.0%}, same step {(d == 0).mean():.0%}, after {(d > 0).mean():.0%} (pool)")
    jumpy = ~allpool.coherent
    plain = allpool.max_step_km > MAX_HAUSDORFF_KM
    print(f"rule A (step - |dL|/2 > {MAX_HAUSDORFF_KM} km): {int(jumpy.sum())} of {len(allpool)} eligible tracks "
          f"excluded; plain step > {MAX_HAUSDORFF_KM} km would exclude {int(plain.sum())}; excess quantiles (km) "
          f"{allpool.max_excess_km.quantile([.5, .75, .9, .95]).round().tolist()}")

    old = match_old_cases(rec)
    old["eligible"] = old.track.isin(pool.index)
    old["incoherent"] = old.track.isin(allpool.index[~allpool.coherent])
    old["chosen"] = old.track.isin(cand.index)
    m = old[old.eligible].copy()
    m["region"] = m.track.map(pool.region)
    m["track_peak"] = m.track.map(pool.time)
    m["peak_minus_coastal_h"] = (m.track_peak - m.time).dt.total_seconds() / 3600
    m["j_peak"] = m.track.map(pool.j_excess)
    cut = {r: cand[cand.region == r].j_excess.min() for r in range(3)}
    m["j_cut"] = m.region.map(cut)
    print(f"SAFARI-DA cases: {len(old)}; matched to a stored NH track {old.track.notna().sum()}; eligible "
          f"{old.eligible.sum()}; chosen {old.chosen.sum()}")
    print(m[["id", "region", "peak_minus_coastal_h", "j_peak", "j_cut", "chosen"]].round(0).to_string())
    print("not eligible (incoherent marked):", old[~old.eligible][["id", "track", "incoherent"]].to_string())
    old.to_pickle(OUTPUT / "safari_da_matches.pkl")

    # S5: landfall timing and the SAFARI-DA cases
    fig = plt.figure(figsize=(10, 7.4))
    a = fig.add_subplot(211)
    bins = np.arange(-96, 145, 12)
    for r, (name, col) in enumerate(zip(REGION_NAMES, REGION_COLORS)):
        x = pool[(pool.region == r) & pool.landfall].landfall_minus_peak_h.clip(bins[0], bins[-1])
        a.hist(x, bins=bins, histtype="step", color=col, linewidth=1.5,
               label=f"{name}: {pool[pool.region == r].landfall.mean():.0%} of tracks reach land")
    a.axvline(0, color=INK2, linewidth=0.8, linestyle="--")
    a.set_xlabel("first contact with North American land minus track peak (h)")
    a.set_ylabel("tracks")
    a.legend(frameon=False, fontsize=8)
    a.yaxis.grid(True, color=GRID, linewidth=0.5)
    a.set_title("(a) When eligible ARs reach North America relative to their core-IVT peak (end bins hold the tails)",
                loc="left", color=INK, fontsize=9)
    ax = map_axes(fig, 212)
    for _, o in m.iterrows():
        p = pool.loc[o.track]
        ax.plot([p.mid_lon_window, o.lon], [p.mid_lat_window, o.lat], color=MUTED, linewidth=0.6,
                transform=ccrs.PlateCarree())
        ax.scatter(p.mid_lon_window, p.mid_lat_window, color=REGION_COLORS[p.region], marker=REGION_MARKERS[p.region],
                   s=26, edgecolors=INK if o.chosen else "#fcfcfb", linewidths=0.9, transform=ccrs.PlateCarree(),
                   zorder=4)
    ax.scatter(old.lon, old.lat, color=INK, marker="x", s=18, linewidths=0.9, transform=ccrs.PlateCarree(), zorder=5,
               label="SAFARI-DA case: ERA5 coastal |IVT| peak")
    ax.scatter([], [], color=MUTED, marker="o", s=26, label="its IPART track at the core-IVT peak (window-mean axis "
               "midpoint; region colour; black edge = chosen)")
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    ax.set_title(f"(b) The {len(old)} SAFARI-DA coastal cases and where their ARs peak "
                 f"({int(old.eligible.sum())} eligible tracks)", loc="left", color=INK, fontsize=9)
    fig.subplots_adjust(hspace=0.3)
    save(fig, "S5_landfall")

    # S6: centroid jumps
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    bins = np.arange(0, 4001, 200)
    for a, col, lab, n in [(axs[0], "max_step_km", "(a) largest 6-h centroid step", int(plain.sum())),
                           (axs[1], "max_excess_km", "(b) largest step minus half the length change (rule A)",
                            int(jumpy.sum()))]:
        a.hist(allpool[col].clip(bins[0], bins[-1]), bins=bins, color=BLUES[2], edgecolor="#fcfcfb")
        a.axvline(MAX_HAUSDORFF_KM, color=INK, linestyle="--", linewidth=0.9)
        a.text(MAX_HAUSDORFF_KM, a.get_ylim()[1] * 0.95, f" {MAX_HAUSDORFF_KM} km (IPART link limit)\n {n} of "
               f"{len(allpool)} tracks beyond", fontsize=7, color=INK2, va="top")
        a.set_xlabel("km per 6 h along the track (end bins hold the tails)")
        a.yaxis.grid(True, color=GRID, linewidth=0.5)
        a.set_title(lab, loc="left", color=INK, fontsize=9)
    axs[0].set_ylabel("tracks")
    fig.text(0.0, -0.06, "Rule A (b) is used: it excludes centroid/linking artefacts but keeps ARs whose centroid moves "
             "because they grow or merge (e.g. pnw_2022-12-18: 1301 km step while lengthening by 3875 km).",
             fontsize=7, color=MUTED)
    save(fig, "S6_centroid_jumps")


if __name__ == "__main__":
    main()
