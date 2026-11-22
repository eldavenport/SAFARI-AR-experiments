# SAFARI-AR-experiments

AR-centric adjoint-sensitivity experiments with JCM-JEM-Veros: ~50 North Pacific ARs detected with IPART, cost =
mean |IVT| over the half-maximum core of the straightened AR (Xu et al. 2022), adjoint and forward-perturbation
validation (FPV) runs, analysis in straightened AR coordinates. Tools: `SAFARI-AR-tools` (`ar_tools`).

| Stage | Directory | Content |
|---|---|---|
| 1 | `era5_candidates/` | IPART on ERA5 (Oct-Mar, 2010-2023), North Pacific candidates (99; 93 screened), strongest first within 3 longitude regions -> `output/era5_candidates/ar_cases.json` |
| 2 | `jcm/` | JCM-JEM-Veros drivers ported from SAFARI-DA 66fd8dc (`jcm/README.md`), port check on lead144 case pnw_2022-12-18 |
| 3 | `jcm/screen_forecast.py`, `screen/` | 10-day JCM forward screen, IPART on JCM, frozen cost weights; 50 cases (17 / 17 / 16) -> `output/jcm_screen/cases.json` |
| 4-5 | (to come) | adjoint + FPV with the AR-core cost; straightened-space analysis |

Stage 1: `sbatch --export=NONE --array=0-13 era5_candidates/sweep.sbatch`, then `era5_candidates/select.sbatch`.
Stage 3 (task i = case i of `ar_cases.json`): `cd jcm && sbatch --export=NONE --array=<i>%6 prefetch_screen.sbatch`,
then `screen.sbatch` and `screen/select_screen.sbatch` with `--dependency=aftercorr:<previous>`, then
`screen/collect.sbatch` (collect_screen.py + figure S7).
Tests: `cd era5_candidates && python -m pytest test_select.py`; `cd screen && python -m pytest` (safari-ar env).

Analyses behind design decisions, with figures and how they were used: `supporting_info/README.md`.
