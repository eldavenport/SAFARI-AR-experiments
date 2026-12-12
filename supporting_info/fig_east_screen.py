"""S13: the JCM targets of the eastern suite's screens, for the check by eye for cyclone-like or circular targets
(FUTURE_CHANGES.md items 1, 2; user 2026-12-09).

One row per valid screen of output/jcm_screen_east (candidate order), JCM |IVT| at the main peak - 6 h, the main peak
and + 6 h; the contour |IVT| = c (the cost's level), the core at the main peak (peak.npz, the cost's seed) and the
target's IPART axis at each time.

    python fig_east_screen.py        # ~1 GB, 1 min: acompile

Writes supporting_info/S13_east_jcm_targets.png.
"""
from __future__ import annotations

import json
import pathlib

import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCREEN = ROOT / "output" / "jcm_screen_east"
EXTENT = (150.0, 250.0, 15.0, 62.0)     # the eastern North Pacific with room west of 160 W
EAST_OF = 200.0                         # era5_candidates/select_east.py: EAST_OF (160 W)
OFFSETS_H = (-6.0, 0.0, 6.0)            # screen_forecast.SCREEN_INTERVAL_H about the main peak


def main() -> None:
    plt.rcParams.update({"font.size": 7})
    cands = json.loads((ROOT / "output" / "era5_east" / "ar_cases.json").read_text())["cases"]
    valid = [(i, c, s) for i, c in enumerate(cands)
             if (s := json.loads((SCREEN / c["id"] / "screen.json").read_text()))["valid"]]
    pc = ccrs.PlateCarree()
    fig, axes = plt.subplots(len(valid), len(OFFSETS_H), figsize=(10, 1.75 * len(valid)), layout="constrained",
                             subplot_kw=dict(projection=ccrs.PlateCarree(central_longitude=180)))
    for row, (i, c, s) in zip(axes, valid):
        z = np.load(SCREEN / c["id"] / "screen_ivt.npz")
        p = np.load(SCREEN / c["id"] / "peak.npz")
        rec = pd.read_pickle(SCREEN / c["id"] / "records.pkl")
        tr = rec[rec.track == s["target_track"]].set_index("hour")
        lon, lat, hours = z["lon"], z["lat"], z["hours"].astype(float)
        for ax, dh in zip(row, OFFSETS_H):
            h = s["peak_hour"] + dh
            k = int(np.flatnonzero(hours == h)[0])
            f = np.hypot(z["ivt_u"][k].astype(float), z["ivt_v"][k].astype(float))
            ax.set_extent(EXTENT, crs=pc)
            m = ax.pcolormesh(lon, lat, f, cmap="Blues", vmin=0, vmax=1500, shading="auto", rasterized=True, transform=pc)
            ax.contour(lon, lat, f, [float(p["threshold"])], colors="#555555", linewidths=0.5, linestyles="--", transform=pc)
            ax.contour(lon, lat, p["core"].astype(float), [0.5], colors="#D55E00", linewidths=0.9, transform=pc)
            if h in tr.index:
                r = tr.loc[h]
                ax.plot(r.axis_x, r.axis_y, color="#222222", linewidth=0.6, transform=pc)
                note = f"core mean {r.core_mean:.0f}, share {r.core_share:.2f}" + ("" if r.valid_time else ", not valid")
            else:
                note = "target not detected"
            ax.plot([EAST_OF, EAST_OF], EXTENT[2:], color="#222222", linewidth=0.5, linestyle=":", transform=pc)
            ax.coastlines(linewidth=0.3, color="#777777")
            ax.set_title(f"#{i} {c['id'][5:]}  h{h:.0f}: {note}" if dh else
                         f"main peak h{h:.0f} ({'matched' if s['matched_era5'] else 'unmatched'}): {note}", fontsize=6, pad=2)
    fig.colorbar(m, ax=axes, shrink=0.4, pad=0.01, label="JCM |IVT| (kg m$^{-1}$ s$^{-1}$)", extend="max")
    fig.suptitle("Eastern suite, valid JCM screens: |IVT| at the main peak and 6 h either side. Orange: the core at the main "
                 "peak; dashed: |IVT| = c; line: the target's IPART axis; dotted: 160 W", fontsize=8)
    fig.savefig(pathlib.Path(__file__).parent / "S13_east_jcm_targets.png", dpi=170)


if __name__ == "__main__":
    main()
