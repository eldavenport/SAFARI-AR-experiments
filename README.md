# SAFARI-AR-experiments

AR-centric adjoint-sensitivity experiments with JCM-JEM-Veros: ~50 North Pacific ARs detected with IPART, cost =
mean |IVT| over the half-maximum core of the straightened AR (Xu et al. 2022), adjoint and forward-perturbation
validation (FPV) runs, analysis in straightened AR coordinates. Tools: `SAFARI-AR-tools` (`ar_tools`).

| Stage | Directory | Content |
|---|---|---|
| 1 | `era5_candidates/` | IPART on ERA5 (Oct-Mar, 2010-2023), 70 North Pacific candidates, strongest first within 3 longitude regions -> `output/era5_candidates/ar_cases.json` |
| 2 | `jcm/` | JCM-JEM-Veros drivers ported from SAFARI-DA 66fd8dc (`jcm/README.md`), port check on lead144 case pnw_2022-12-18 |
| 3 | (to come) | 10-day JCM forward screen, IPART on JCM, 50 valid cases, frozen cost weights |
| 4-5 | (to come) | adjoint + FPV with the AR-core cost; straightened-space analysis |

Stage 1: `sbatch --export=NONE --array=0-13 era5_candidates/sweep.sbatch`, then `era5_candidates/select.sbatch`.
Tests: `cd era5_candidates && python -m pytest test_select.py` (safari-ar env).

Analyses behind design decisions, with figures and how they were used: `supporting_info/README.md`.
