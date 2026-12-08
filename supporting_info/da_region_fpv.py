"""Is the saved SAFARI-DA lead144 gradient valid outside the North Pacific box? SAFARI-DA's own fpv_perturb.py,
unchanged, restarted from its saved states with the saved gradient kept on another region.

SAFARI-DA's patterns were confined to NORTH_PACIFIC_EXTENT (fpv_common.write_stage_a); its A_gradient.npz holds the
global gradient. This copies a case's A_gradient.npz with the task's pattern rebuilt on REGIONS[region] by the same
rule (fpv_common.pattern: unsmoothed, unit maximum on the region) and points fpv_common.OUTPUT at the copy, so
nothing in SAFARI-DA is written. "box" rebuilds the saved pattern (asserted) and is the control: the states predate
SAFARI-DA's 2026-11-19 upstream update, so a control rho equal to the saved one shows the restart is faithful.

    python da_region_fpv.py <region>      # da_region_fpv.sbatch; cwd SAFARI-DA/jcm_jem_veros, task SLURM_ARRAY_TASK_ID
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys

import numpy as np

sys.path.insert(0, os.getcwd())      # SAFARI-DA/jcm_jem_veros: fpv_common, fpv_perturb
import fpv_common as f  # noqa: E402

TROPICS_LAT = 15.0                   # jcm/fpv_common.py TROPICS_LAT (user, 2026-12-06)
WEST_LON = 100.0                     # shortcut: first-pass western edge (Gulf of Thailand coast), confirm before a suite
SCRATCH = pathlib.Path(f"/scratch/alpine/{os.environ['USER']}/safari_ar/da_region_fpv")
RESULTS = pathlib.Path(__file__).resolve().parents[1] / "output" / "da_region_fpv"


def region_mask(name: str, lon: np.ndarray, lat: np.ndarray, box: np.ndarray) -> np.ndarray:
    """(lon, lat) mask: "box" (the saved one), "tropics" (|lat| <= TROPICS_LAT, every longitude) or "west" (from
    WEST_LON to the box's western edge, poleward of the tropics up to the box's northern edge)."""
    L, P = (lon % 360.0)[:, None], lat[None, :]
    in_box_lon, in_box_lat = box.any(1), box.any(0)
    west = (L >= WEST_LON) & (L < (lon % 360.0)[in_box_lon].min()) & (P > TROPICS_LAT) & (P <= lat[in_box_lat].max())
    return dict(box=box, tropics=np.broadcast_to(np.abs(P) <= TROPICS_LAT, box.shape), west=west)[name]


def main(region: str) -> None:
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    case, lead, slab = f.task(task)
    src = np.load(f.OUTPUT / case / "A_gradient.npz")
    summary = json.loads(str(src["summary"]))
    g = src[f"gradient_{lead}"]
    mask = region_mask(region, src["lon_ocn"], src["lat_ocn"], src["region"])
    unit = f.pattern(g, src["area"], src["dz"], src["wet"], mask, summary["slabs"][slab]["layers"], 1.0)
    if region == "box":
        assert np.array_equal(unit.astype(np.float32), src[f"pattern_{lead}_{slab}"]), "box pattern not reproduced"
    summary["leads"][str(lead)][f"dJ_pred_per_K_{slab}"] = f.predicted(g, unit)      # as write_stage_a
    arrays = {k: src[k] for k in src.files}
    arrays.update({f"pattern_{lead}_{slab}": unit.astype(np.float32), "summary": np.array(json.dumps(summary)),
                   "region": mask})
    out = SCRATCH / region / f"L{lead}_{slab}"       # one directory per task: tasks of a case never share a file
    (out / case).mkdir(parents=True, exist_ok=True)
    np.savez(out / case / "A_gradient.npz", **arrays)
    print(f"{region}: {case} L{lead} {slab}, {int(mask.sum())} columns, dJ_pred per K "
          f"{summary['leads'][str(lead)][f'dJ_pred_per_K_{slab}']:.4g} "
          f"(box: {json.loads(str(src['summary']))['leads'][str(lead)][f'dJ_pred_per_K_{slab}']:.4g})", flush=True)
    if os.environ.get("DA_REGION_DRY"):              # pattern check only (compile node)
        return

    f.OUTPUT = out
    sys.argv = [sys.argv[0], "--task", str(task)]
    import fpv_perturb
    fpv_perturb.main()
    (RESULTS / region / case).mkdir(parents=True, exist_ok=True)
    shutil.copy(out / case / f"B_L{lead}_{slab}.json", RESULTS / region / case)


if __name__ == "__main__":
    main(sys.argv[1])
