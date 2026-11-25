# SAFARI-AR-experiments

AR-centric adjoint-sensitivity experiments with JCM-JEM-Veros: ~50 North Pacific ARs detected with IPART, cost =
mean |IVT| over the half-maximum core of the straightened AR (Xu et al. 2022), adjoint and forward-perturbation
validation (FPV) runs, analysis in straightened AR coordinates. Tools: `SAFARI-AR-tools` (`ar_tools`).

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
