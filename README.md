# SAFARI-AR-experiments

AR-centric adjoint-sensitivity experiments with JCM-JEM-Veros: ~50 North Pacific ARs detected with IPART, cost =
mean |IVT| over the half-maximum core of the straightened AR (Xu et al. 2022), adjoint and forward-perturbation
validation (FPV) runs, analysis in straightened AR coordinates. Tools: `SAFARI-AR-tools` (`ar_tools`).

**Status (2026-12-12): archive.** The AR-core cost was set aside in favour of SAFARI-DA's coastal `ivt_peak` cost
(reasons: `review/REVIEW.md` sections 3-4; `supporting_info/README.md` S13-S18). New work is in
`SAFARI-DA/jcm_jem_veros` (the 37-level "l37" suite; its `LESSONS_LEARNED.md`, last section). This repository is the
record of what was tried; the drivers are left as they ran so that each kept result can be traced to its code.
- **Kept:** the ERA5 rankings (`output/era5_candidates`, its 2026-12-09 backup, `output/era5_east`); every adjoint
  gradient and summary (`jcm/output/fpv_*/<case>/A_gradient.npz`, `A_summary.json`); the perturbation ladders
  (`B_*.json`); the screens' tracked tables (`output/jcm_screen/cases.json`, `*.csv`, per-case `screen.json`); the
  13-level recovery test (`jcm/output/*_l13`); notes and figures (`review/`, `supporting_info/`).
- **Deleted 2026-12-12 (58 GB, user-approved):** the screens' global IVT (`output/jcm_screen*/<case>/*.npz`), the
  perturbation fields (`B_*.npz`) of the four AR-core suites, the per-case forecast output (`output/ar_core*`,
  `jcm/output/ar_cases_peak_lead144`) and the hourly oscillation probes (`output/oscillation_probe*`). Scripts that
  read them (`screen/collect_screen.py`, `diagnose_detection.py`, `window_gaps.py`, `tempest_compare.py`, most
  `supporting_info/fig_*.py`, `oscillation_series.py`, `zonal_modes.py`, `compare_probe.py`,
  `motion_vs_validity.py`, `frozen_core_check.py`) need those runs repeated before they can be rerun; the saved
  carries on scratch (`/scratch/alpine/$USER/safari_ar/`) are purged after 90 days.
- Stage 5 below was not done here.

| Stage | Directory | Content |
|---|---|---|
| 1 | `era5_candidates/` | IPART on ERA5 (Oct-Mar, 2010-2023), North Pacific candidates (108), strongest first within 3 longitude regions, none with an IBTrACS cyclone within 8 deg of its axis at the peak (`tc_flag.py`, `data/ibtracs/`) -> `output/era5_candidates/ar_cases.json` |
| 2 | `jcm/` | JCM-JEM-Veros drivers ported from SAFARI-DA 66fd8dc (`jcm/README.md`), port check on lead144 case pnw_2022-12-18 |
| 3 | `jcm/screen_forecast.py`, `screen/` | 10-day JCM forward screen, IPART on JCM, frozen cost weights; 50 cases (17 / 17 / 16) -> `output/jcm_screen/cases.json` |
| 3b | `screen/diagnose_detection.py`, `window_gaps.py`, `tempest_compare.py` | diagnostics behind the 2026-11-24 decisions: where IPART loses a target, window gaps, TempestExtremes as a second detector |
| 4 | `jcm/run_ar_peak.sbatch ar_core`, `jcm/fpv_perturb.sbatch ar_core` | adjoint and perturbation runs with the cost `ivt_ar_excess` (level-set core excess over the 6 h about the peak, `jcm/ar_core_cost.py`; reasoning in `supporting_info/README.md`). Implemented and unit-tested, not yet run on a GPU. The runs also save 6-hourly surface pressure for cyclone identification. The earlier frozen-core cost and its window test (S9, `jcm/window_sensitivity.py`) are at commit bbd6431 |
| 5 | (to come) | FPV; straightened-space analysis |

Stage 1: `sbatch --export=NONE --array=0-13 era5_candidates/sweep.sbatch`, then `era5_candidates/select.sbatch`.
Stage 3 (task i = case i of `ar_cases.json`; only cases without `output/jcm_screen/<id>/screen.json` need a run):
`cd jcm && sbatch --export=NONE --array=<i>%6 prefetch_screen.sbatch`,
then `screen.sbatch` and `screen/select_screen.sbatch` with `--dependency=aftercorr:<previous>`, then
`screen/collect.sbatch` (collect_screen.py + figure S7).
Tests: `cd era5_candidates && python -m pytest`; `cd screen && python -m pytest` (safari-ar env).
The diagnostics' tables (`output/jcm_screen/detection_diag.csv`, `tempest_compare.csv`) are the concatenated per-case
JSON written by `diagnose.sbatch` and `tempest_compare.sbatch` (per-case files are not tracked).

Analyses behind design decisions, with figures, reasoning and how they were used: `supporting_info/README.md`
(the decisions of 2026-11-24 on cyclones, case choice and the cost window are its last section).
