# jcm/ — JCM-JEM-Veros drivers ported from SAFARI-DA (stage 2, 2026-11-20)

Copied from SAFARI-DA `jcm_jem_veros/` at commit 66fd8dc. Run from this directory (relative `output/` paths), with
the `jcm-jem-veros` env, whose editable installs are SAFARI-DA's upstream checkouts; `check_upstream.sh` (called by
the GPU batch scripts) stops a run unless they are clean and at the pins jax-gcm f3c49175, jax-esm cf47bf0,
veros-jittable 1536cdf.

Differences from SAFARI-DA 66fd8dc (everything else is byte-identical):
- `fpv_common.STATE_ROOT`: `/scratch/alpine/$USER/safari_ar/fpv_states<suite>` (SAFARI-DA: `.../fpv_states<suite>`),
  so these runs never overwrite SAFARI-DA's saved carries.
- `run_ar_peak.sbatch`, `fpv_perturb.sbatch`: call `check_upstream.sh` (SAFARI-DA printed `upstream/*` heads).
- `test_fpv.py`: the 13 tests of SAFARI-DA analysis scripts not ported here were removed (header comment).
- Reference tables for the ported tests and the port check, copied unchanged: `output/ar_cases_peak/ar_cases.json`,
  `output/ar_cases_peak/comparison/summary.csv`, `output/ar_cases_peak_lead144/ar_cases.json`.

New: `check_upstream.sh`. The stage-2 comparison script `fidelity_check.py` / `.sbatch` and the lead144 prefetch
`forecast_compare_prefetch.sbatch` were removed on 2026-11-24 (one-off, done; last in commit 7bdfd77).

Inputs (ERA5, GLORYS, Hugging Face and Veros assets) are read from SAFARI-DA's prefetch cache
(`data_paths.sh`: `/scratch/alpine/$USER/jcm_jem_veros_data`, purged periodically: rerun the prefetch if missing).

## Stage-2 result (2026-11-20)
Closed on the static diff above plus one clean run (user decision): job 36049141, lead144 case pnw_2022-12-18, full
RTX PRO 6000, 46 min; tests 9 + 11 passed, all fields finite, J_sweep = J_forecast = 508.3531 exactly, JCM peak hour
137 at 45.18N 235.78E, stage-A dJ_pred per K (0-50 m) 2.40 / 15.0 / 101 at 1 / 3 / 5 days. This run
(`output/ar_cases_peak_lead144/pnw_2022-12-18/results.npz`, `output/fpv_lead144/pnw_2022-12-18/A_gradient.npz`, carries
under STATE_ROOT) is the current-stack reference. `fidelity_check.py` against SAFARI-DA's 2026-11-16 run failed
(job 36049142) because the 2026-11-19 upstream update changes the 6-day forecast (LESSONS_LEARNED.md); the numbers
are in LESSONS_LEARNED.md (Stage 2 port).
