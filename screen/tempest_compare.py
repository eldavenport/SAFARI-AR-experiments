"""A second, independent AR detector on the screen forecasts: TempestExtremes against IPART (user, 2026-11-24).

TempestExtremes DetectBlobs (v2.4.2, conda env `tempest`: SAFARI-AR-tools scripts/setup_tempest_env.sbatch) with the
AR recipe of its reference paper [citation to insert: Ullrich et al. 2021, GMD 14, 5023, Sect. 3.5.1; the values are
as retrieved on 2026-11-24 and are to be checked against the paper]: the Laplacian of |IVT| from eight points at
10 degrees of great-circle distance <= -2e4 kg m-1 s-1 rad-2, |latitude| >= 15 degrees, area >= 4e5 km2. It works on
each time slice alone: no climatology, no time filter, no tracking here.

One chosen case per call. At each 6-h time of the JCM peak +/- 12 h, with the footprint F of diagnose_detection.py
(the target's IPART mask at the nearest time it is tracked): the share of F tagged by TempestExtremes, and the tagged
4-connected region holding most of F: its area, length, width, L/W and isoperimetric quotient (diagnose_detection's
definitions) and the share of its area inside F.

    python tempest_compare.py <case id>      # tempest_compare.sbatch; writes OUTPUT/<case>/tempest.{npz,json}
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from ar_tools.detect import detect
from diagnose_detection import (HALF_WINDOW_H, OUTPUT, RECORD_H, cell_areas, covering_region,
                                isoperimetric_quotient, length_width, load_ivt, reference_hour)

DETECT_BLOBS = pathlib.Path(f"/projects/{os.environ['USER']}/software/anaconda/envs/tempest/bin/DetectBlobs")
WORK = pathlib.Path(f"/scratch/alpine/{os.environ['USER']}/safari_ar/tempest")
# Ullrich et al. (2021) Sect. 3.5.1 (module docstring)
THRESHOLD = "_LAPLACIAN{8,10}(_VECMAG(ivt_u,ivt_v)),<=,-20000,0"
MIN_ABS_LAT = 15
GEOFILTER = "area,>=,4e5km2"


def tempest_tags(u: xr.DataArray, v: xr.DataArray, work: pathlib.Path) -> np.ndarray:
    """DetectBlobs' binary tag (time, lat, lon) for the IVT components; the NetCDF files are removed afterwards."""
    work.mkdir(parents=True, exist_ok=True)
    src, dst = work / "ivt.nc", work / "tags.nc"
    enc = dict(dtype="float32", _FillValue=None)
    xr.Dataset(dict(ivt_u=u, ivt_v=v)).to_netcdf(
        src, format="NETCDF4_CLASSIC", unlimited_dims=["time"],
        encoding=dict(ivt_u=enc, ivt_v=enc, lat=dict(_FillValue=None), lon=dict(_FillValue=None),
                      time=dict(units=f"hours since {pd.Timestamp(u.time.values[0]):%Y-%m-%d %H:%M:%S}",
                                calendar="standard", dtype="float64", _FillValue=None)))
    try:
        run = subprocess.run([str(DETECT_BLOBS), "--in_data", str(src), "--out", str(dst), "--thresholdcmd", THRESHOLD,
                              "--minabslat", str(MIN_ABS_LAT), "--geofiltercmd", GEOFILTER, "--logdir", str(work)],
                             capture_output=True, text=True)
        print(run.stdout[-3000:], run.stderr[-3000:], sep="\n", flush=True)
        run.check_returncode()
        with netCDF4.Dataset(dst) as d:
            tag = np.asarray(d["binary_tag"][:])
            if d["binary_tag"].dimensions != ("time", "lat", "lon") or not np.allclose(d["lat"][:], u.lat.values):
                raise ValueError(f"unexpected DetectBlobs output layout {d['binary_tag'].dimensions}")
    finally:
        for f in (src, dst):
            f.unlink(missing_ok=True)
    if tag.shape != u.shape:
        raise ValueError(f"DetectBlobs returned {tag.shape}, input {u.shape}")
    return tag > 0


def run(case_id: str, output: pathlib.Path = OUTPUT) -> list[dict]:
    out = output / case_id
    s = json.loads((out / "screen.json").read_text())
    rec = pd.read_pickle(out / "records.pkl")
    hours, u, v = load_ivt(out)
    lat, lon = u.lat.values, u.lon.values
    t0 = time.time()
    tags = tempest_tags(u, v, WORK / case_id)
    seconds = time.time() - t0
    np.savez_compressed(out / "tempest.npz", tag=tags, hours=hours, lat=lat, lon=lon)
    labels = detect(u, v)[0].values
    areas = cell_areas(lat, lon)
    tr = rec[rec.track == int(s["target_track"])].set_index("hour")
    tracked = np.array(sorted(h for h in tr.index if abs(h - s["peak_hour"]) <= HALF_WINDOW_H))
    rows = []
    for h in s["peak_hour"] + RECORD_H * np.arange(-2, 3):
        if h not in hours:
            continue
        i = int(np.flatnonzero(hours == h)[0])
        ref = reference_hour(tracked, h, s["peak_hour"])
        footprint = labels[int(np.flatnonzero(hours == ref)[0])] == int(tr.loc[ref].id)
        if not footprint.any():
            raise ValueError(f"{case_id}: IPART rerun has no object {tr.loc[ref].id} at hour {ref}")
        region, share = covering_region(tags[i], footprint)
        area, length, width = length_width(region, areas, lat, lon)
        rows.append(dict(
            case=case_id, hour=float(h), rel_hour=float(h - s["peak_hour"]), tracked=bool(h in tracked),
            footprint_area_km2=float(areas[footprint].sum()),
            tagged_share=float(areas[footprint & tags[i]].sum() / areas[footprint].sum()), region_share=share,
            region_area_km2=area, region_length_km=length, region_width_km=width,
            region_lw=length / width if width > 0 else float("nan"), region_q=isoperimetric_quotient(region),
            region_inside_footprint=float(areas[region & footprint].sum() / area) if area > 0 else float("nan"),
            tagged_fraction_of_globe=float(areas[tags[i]].sum() / areas.sum()), detect_blobs_seconds=seconds))
    (out / "tempest.json").write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    print(pd.DataFrame(run(sys.argv[1])).round(2).to_string(index=False))
