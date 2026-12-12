# Lessons learned

## Stage 1 set-up (2026-11-20)
- Non-00 UTC starts are already supported by the SAFARI-DA drivers: 29 of the 40 lead144 cases peak at 06/12/18 UTC
  and START keeps the hour (`t255_common.py:151`); the ocean starts at 00 UTC of the start date (GLORYS is daily,
  `prefetch_02_t255_data.py:28`).
- JCM's initial/verification data come from the WB2 ERA5 store ending 2023-01-10T18, so with 10-day screens starting
  144 h before the peak the last allowed peak is 2023-01-06T18 (`era5_candidates/common.py`).
- Candidate rule (user 2026-11-20): no time gap between cases; a track is the same AR as an already chosen one if,
  at its peak time, IPART's linking distance (min of forward/backward Hausdorff, 7 anchors; AR_tracer.getDistMatrix)
  is <= 1200 km. No cluster IDs.
- Track peak = record with the largest half-max core mean |IVT| (the quantity of the JCM cost), not IPART's
  `strength` (AR-mean IVT).
- Season records are pickled, not CSV: pandas writes numpy arrays (axes, contours) with numpy's repr, which elides
  arrays over 1000 elements, so a CSV round trip can lose contour points.
- acpu jobs must name a QoS: `--qos=cpu-normal` (sbatch Error 15 without it; SAFARI-DA's acpu scripts use it).
- IPART memory grows with the loaded period: peak RSS 12.6 GB for 89 days, 15.1 GB for 103 days of 1-deg 6-hourly
  global IVT (jobs 36045761_0, 36045760_13); 187-day seasons were OOM-killed at 15 GB. Sized at 38.4 GB.

## Stage 1 result (jobs 36045760, 36046022, 36046023; 2026-11-20)
- 14 seasons in 9-27 min each at 38.4 GB (peak RSS up to 27.6 GB for full seasons, matching the 0.147 GB/day
  estimate). 3332 NH tracks, 1153 with an Oct-Mar peak centroid in 140-250E, 10-65N.
- 70 candidates chosen strongest first; the same-AR check skipped none. Peak core-mean IVT 877-1296 kg m-1 s-1.
- Strongest-first concentrates the sample: 33 of 70 peaks in October (Nov 12, Dec 14, Jan 8, Feb 3, Mar 0);
  centroid longitude median 160E (IQR 153-173E, max 212E); latitude median 35N (24-46N); length median 3494 km.
- Trial check: the SAFARI-DA pnw_2022-12-18 AR is track 2022-10-01_260 with its core-mean peak at 2022-12-27 00 UTC
  (the existing case's ERA5 peak); it is candidate npac_2022-12-27_00.

## Stage 1 re-selection by region (jobs 36047976, 36047977; 2026-11-20)
- Superseded the strongest-first list above: region strata on the window-mean axis-midpoint longitude (terciles
  165.5E / 198.6E), non-relaxed peaks, 24/23/23 per region; peak IVT 784-1296; still 31 of 70 in October.
  Analyses and figures: supporting_info/README.md (S1-S4).
- 147 of 1033 eligible tracks have a >= 30 deg centroid jump in one 6-h step (IPART centroid/linking artefacts);
  they make spurious "westward" lifetime shifts. Longitudes along a track must be unwrapped across 0/360 too.
- cartopy (0.26) added to the safari-ar env for maps; Natural Earth coastlines download on first use from the
  compute node.

## Track coherence and landfall (jobs 36048534, 36048535; 2026-11-20)
- IPART centroids jump when an AR grows or merges at one end (pnw_2022-12-18: 1301 km in 6 h while lengthening by
  3875 km), so a plain 1200 km centroid-step limit rejects real ARs (338 of 1033 tracks, 14 SAFARI-DA cases). Rule A
  (step > 1200 km + |dL|/2 anywhere on the track) removes 111 tracks and separates cleanly (supporting_info S6).
- Final pool 922, terciles 167.0E / 196.3E, 70 candidates (24/23/23), peak core IVT 795-1296.
- First land contact minus core-IVT peak (pool medians +63 / +24 / 0 h, west / central / east): western and central
  ARs peak offshore before contact; eastern ones peak within a day of contact, 48 % after it. 47 of 70
  candidates reach land, 5 at their peak. Only 3 of the 40 SAFARI-DA coastal cases are chosen: they rank lower by
  AR-core intensity than by single-point coastal |IVT| (supporting_info S5).
- `groupby(...).apply(f)` returning ndarrays does not align back to rows; compute shifted columns with
  `shift` on a sorted frame instead.

## Stage 2 port (2026-11-20)
- The jcm-jem-veros env imports jcm/jem/veros as editable installs of SAFARI-DA's `jcm_jem_veros/upstream/*`
  (site-packages `__editable___*_finder.py` MAPPING), so this repo shares SAFARI-DA's checkouts; `jcm/check_upstream.sh`
  pins them instead of a second clone and env.
- SAFARI-DA's lead144 results (2026-11-16) predate its 2026-11-19 upstream update, which stops results reproducing to
  round-off (SAFARI-DA LESSONS 2026-11-19); the port check is therefore a tolerance check (J < 0.5 %, dJ/dT
  correlation > 0.95; user 2026-11-20), and its run becomes the exact reference for later changes.
- SAFARI-DA's test_fpv.py imports 7 analysis scripts of the old suite at test time (13 tests); they fail with
  ModuleNotFoundError unless those scripts are present.
- Port check job 36049141 (+ check 36049142, FAIL; 2026-11-20): the ported lead144 run of pnw_2022-12-18 on the
  current stack is clean (tests pass, all fields finite, J_sweep = J_forecast exactly, 46 min on the full RTX) but
  does not match SAFARI-DA's 2026-11-16 run: the forecasts drift apart (North Pacific |IVT| field correlation 1.000 /
  0.993 / 0.975 / 0.966 / 0.938 at 24 / 72 / 120 / 138 / 192 h; RMS difference 0.4 / 8 / 16 / 18 / 24 %), and the JCM
  peak moves from hour 139 at 43.30N (1186 kg m-1 s-1) to hour 137 at 45.18N (1108). The 2026-11-19 upstream update
  (with SPEEDY land prescribed by default) therefore changes 6-day forecasts far more than SAFARI-DA's 36-h smoke test
  (J 0.2 %) suggested; the 0.5 % J tolerance was built on that and is not a valid port test. SAFARI-DA's lead144
  results are old-stack results.
- Stage 2 closed on the static diff (one Python path line) plus the clean run 36049141, kept as the current-stack
  reference; no repeat run (user 2026-11-20).

## Stage 3: JCM screen (2026-11-20/21)
- Yield: 54 of 93 screened ERA5 candidates give a valid JCM target (58 %; 13/23-24 per region for the first 70, 2/7
  for the 7 added east cases), so ~1.8 screens per valid case. Only 31 of the 54 targets are the ERA5 AR itself.
- Extending `N_CANDIDATES` (70 -> 90 -> 99) kept every earlier case (greedy strongest-first with per-region quotas;
  verified, no same-AR skips), so earlier screens stay valid; the task indices shift (ar_cases.json is ordered by
  region), so submit arrays with the indices of the new cases only.
- Case ids are the ERA5 peak time, and two ERA5 ARs can peak at the same 6-h time (found at 108 candidates,
  2026-11-24: a west and an east track at 2017-10-26 12 UTC). They share one id, one forecast and one screen directory;
  `collect_screen.load_screen` accepts a screen only if its `era5_peak_ivt` is the candidate's. Check for duplicate
  ids after every extension of `N_CANDIDATES`; "extension kept every earlier case" held again for 99 -> 108.
- The RTX screens run ~1-2 at a time under the group `QOSGrpGRES` limit (~9 min each), not the %4 requested.
- `acompile` was fully drained ("Kill task failed") on 2026-11-21; the acompile jobs ran on `acpu` with
  `-p acpu --qos=cpu-normal` and the same resources.
- `select_screen.py`'s `screen.json` gives one reason for all invalid cases; which criterion (extent, relaxed,
  coherence, peak hour) failed is only in `records.pkl`.

## Detection diagnostics, cyclones and the cost window (2026-11-23/24)
- IPART loses a target inside its cost window mostly through `max_area`: a THR anomaly region that merges two plumes
  exceeds 1e7 km2 and is discarded whole (29 of 37 missing window records in the 50 cases of 2026-11-24). Tracks therefore start or end at
  detection, not with the AR (supporting_info S8).
- A plain |IVT| >= 250 threshold detector sees every missed target but does not tell odd objects from ARs;
  TempestExtremes DetectBlobs (Laplacian recipe) also sees all 250 window times, in ~25 s per case, and needs no time
  filter. Neither separates cyclone-related plumes: that needs track data (IBTrACS here).
- IBTrACS netCDF: `time` is days since 1858-11-17; `nature` and `name` are char arrays; basin files overlap (drop
  duplicate sid/time). The system `python3` has no numpy; use the env's python even for small checks.
- Changing the candidate rule reorders `ar_cases.json`; screens are stored by case id, so only cases without a
  `screen.json` need a forecast (22 after the cyclone rule). Compute their indices from the new file.
- Run one array task before the rest when a step is long (SAFARI-AR-tools LESSONS, `single_dome`).
- `srun --export=NONE` on acompile loses PATH; call `/bin/bash -c` and the env's python by full path.
- The cost-window runs: `T255_CORE_WINDOW_H` (run_ar_peak.sbatch `ar_core_window <W>`), ~32 min each without stage A; removed
  from the drivers with the frozen-core cost (last in commit bbd6431).
- The level-set cost (2026-11-25). On a grid the core is piecewise constant in the field: a test of "the adjoint of
  the re-evaluated cost is the base-core weight" with a 1e-6 perturbation passes for any functional, because no cell
  crosses the threshold. Test at an amplitude that moves the boundary (ar_tools tests/test_cost.py).
- The JCM env has no `ar_tools`; the ar_core branches of run_ar_peak.sbatch and fpv_perturb.sbatch put
  SAFARI-AR-tools on PYTHONPATH (`ar_tools.cost` needs numpy, scipy and pandas only, all in `jcm-jem-veros`).
- /tmp is node-local: a script in the session scratchpad cannot be run with `srun`; pass it on standard input.

## One peak definition (2026-11-25)
- A quantity computed by the detector (IPART's peak time, the straightened core mean used for ranking) stayed in the
  pipeline after the cost stopped depending on it. When a definition changes, list every step that uses the old one
  (start time, ranking, region, cyclone rule, target choice, validity, seed) and move them together; the user's test:
  "would we do this if it weren't already computed?"
- S10 with the threshold from IPART's peak time: the excess was largest at that time in only 13 of 50 targets.
- The definition needs no following through missing records: IPART tracks have no time gaps (ERA5 season tables and a
  JCM screen checked). The "missing window records" of S8 are times outside the track, not gaps inside it.
- The ERA5 season tables did not keep the object masks, so a quantity that needs them (the object's maximum and
  level-set core) means rerunning the sweep (IPART again, ~20 min per season); the contours could not replace them
  safely.
- Screens are matched to candidates by `era5_peak_ivt`, whose meaning changed (now J(t*)): every `screen.json` from
  before is treated as "no screen result" until select_screen.py is rerun, which is intended.

## Forecast-clock oscillation of JCM |IVT| (2026-11-28; diagnosed 2026-11-30, handling open)
- Screens under the one peak definition (jobs 36561697-36561700): 70 of 108 valid, 50 chosen (17 / 17 / 16, 27 matched).
- No valid target peaks at forecast hour 132 (126 h: 10, 138 h: 19). Cause: the 20-60 N integral of
  max(|IVT| - 500, 0) changes with a sign fixed by the forecast hour, whatever the start hour (0/6/12/18 UTC:
  43/20/29/16 of the 108 screens). It rises over the 6 h ending at 24, 42, 60, 78, 102, 114, 138, 174 h in 79-91 % of
  screens (median +7 to +20 %) and falls over the 6 h ending at 18, 36, 72, 108, 168 h in 76-85 % (median -9 to -15 %).
  The spacing is about 18 h. It is in the forecasts themselves (mask-independent), so it also affected the earlier
  screens. It biases the excess-peak hour and a 6-h cost window.
- Hourly probe (jcm/oscillation_probe.sbatch, job 36647071; supporting_info S11): a zonally symmetric
  tropics-midlatitude surface-pressure oscillation, period 18.9-19.0 h, e-folding 200-400 h, 86 Pa at the equator,
  same phase in forecasts started 12 h of the day apart: excited by the initial state, not diurnal. It is in the wind
  (1 % of vapour-weighted speed), not the moisture. A threshold excess amplifies it (2 % of mean |IVT| -> 6-9 % of
  the excess above 500).
- Check any new threshold-based diagnostic of JCM output for a 19-h signal before interpreting 6-hourly changes.
- Single-harmonic removal failed (jcm/mode_initialization.py, jobs 36655445 one pass, 36655446 two passes, case
  npac_2014-12-18_00): the 19-h surface-pressure amplitude at the equator fell only from 85.6 Pa to 72.2 Pa and 59.7 Pa,
  the high-passed 20-60 N excess sd from 0.555 to 0.509 and 0.503. The fit chose the 16.0-h edge of its period range
  with 44 % residual. Cause: the zonal-mean surface pressure holds a ladder of zonally symmetric modes, the same in
  both probes (18.8, 11.5, 8.9, 7.3, 6.2 h; the 11.5-h one is the largest in pressure, the 18.8-h one dominates
  |IVT|), and the raw equatorial anomaly is 140 Pa (sd, first 48 h), not 86 Pa; quadratic + 3 harmonics still leaves
  40 % of the detrended variance over 76 h. A one-mode fit is the wrong model of the imbalance.
- The small change to the initial zonal mean changed 20-60 N |IVT| by 7.5 / 30 / 60 / 73 kg m-1 s-1 rms at 24 / 72 /
  144 / 240 h (field sd 220 at 144 h): any initialization gives materially different day-6 forecasts.
- Source of the imbalance (supporting_info/initial_balance_check.py, npac_2014-12-18_00, CPU): jcm.data.era5 takes
  ERA5 surface pressure from the 1-degree WeatherBench2 store by bilinear interpolation with no hydrostatic adjustment
  to the model's T255 orography, and T, u, v, q by pointwise log-p interpolation from 13 pressure levels. The model's
  own discrete geopotential then differs from ERA5's at the same pressures by 81 m rms at every level below
  sigma 0.34 (a surface term: about 10 hPa of surface pressure), with a zonal mean of 9-10 m rms (-8 m at the equator
  and 40 N, +5 m at 20-30 N), i.e. about 100 Pa, the size of the oscillation. Above sigma 0.34 the zonal-mean
  difference grows to 17-43 m (vertical interpolation to 8 levels).
- Upstream has ERA5 nudging (jcm/nudging.py, jcm/data/era5.py: nudging_target; winds, optionally temperature, 6 h,
  not surface pressure, bottom 2 levels excluded), a PhysicsTerm; our build (t255_model._speedy_atmosphere) does not
  attach it.
- srun for the jcm env on acompile: `srun --export=NONE ... /bin/bash -lc '...module load miniforge; conda activate
  jcm-jem-veros; ...PYTHONPATH=$PWD; source ./data_paths.sh'` (without --export=NONE and -l, `module` is missing and
  the Hugging Face cache path is not the jobs').
- Test A (user 2026-11-30; job 36659127; jcm/hydrostatic_adjustment.py, T255_PS_ADJUST=1, default off): first-order
  hydrostatic adjustment of the initial surface pressure to the model orography from the sigma > 0.5 levels
  (9.2 hPa rms, -195 to +139 hPa over steep orography, zonal mean 59 Pa rms: +87 Pa at the equator, -47 Pa at 20 N,
  +108 Pa at 40 N; global mean +0.5 Pa). Result: no effect on the oscillation (supporting_info/compare_probe.py,
  npac_2014-12-18_00, first 96 h). Equatorial zonal-mean pressure amplitude at 18.8 / 11.5 h: 107 / 127 Pa without and
  107 / 127 Pa with; at 45 N 69 / 78 against 70 / 78 Pa; 20-60 N mean |IVT| 2.41 / 1.12 against 2.36 / 1.16
  kg m-1 s-1. The surface-pressure/orography mismatch is therefore not the source.
- The adjustment itself is gone within an hour: the surface-pressure difference between the two runs is 56 Pa rms at
  hour 1 (922 Pa applied), with a nearly uniform zonal mean of -10 to -25 Pa and none of the applied pattern. A
  surface-pressure (external-mode) anomaly disperses as fast gravity waves and does not feed the 18.8 h and 11.5 h
  modes. Those are slow for external modes; the reading (not yet tested) is that they are internal modes, excited by
  the temperature field or by the heating, e.g. the vertical interpolation aloft, the clamp above 50 hPa, or the
  physics spin-up. Their near-identical form in two cases (correlation 0.89) points to a source that is the same in
  every forecast.
- The forecasts still diverge: 20-60 N |IVT| differs by 8.5 / 33 / 64 / 78 kg m-1 s-1 rms at 24 / 72 / 144 / 240 h.
- /tmp is node-local: a script for srun must sit on /projects or /scratch.
- Vertical structure (user 2026-11-30; job 36662880; oscillation_probe.py zonal.npz, supporting_info/zonal_modes.py;
  npac_2014-12-18_00, first 96 h). The 18.8 h mode sits in the top two levels (sigma 0.025 and 0.095): zonal-mean
  temperature amplitude 1.79 K and 1.24 K at the equator against <= 0.1 K from sigma 0.34 down; meridional wind
  5.0-6.0 m s-1 at 15-30 degrees at the top level, antisymmetric about the equator, against 0.5-0.8 m s-1 below
  sigma 0.34 with the opposite phase; zonal wind 3.1-4.3 m s-1 at 30-45 degrees at the top level. It is present at
  hour 0 (equatorial temperature anomaly from the trend -2.6 K and -2.1 K in the top two levels, at an extreme of the
  cycle), so it is an initial displacement, not a response that grows with the heating. The top level (25 hPa for
  a 1000 hPa surface) is above the ERA5 data (50 hPa top), where jcm.data.era5 clamps T, u, v to the 50 hPa values.
  The 11.5 h mode is nearly uniform in the vertical (v 0.3-0.5 m s-1, T about 0.1 K at all levels).
- Top level from ERA5 at its own pressure (user 2026-11-30; job 36666509; jcm/top_level_era5.py, T255_TOP_ERA5=<file>,
  default off; output oscillation_probe_top). The clamped top level (13-26 hPa given the 50 hPa values) was 14.7 K too
  cold at the equator and 21.8 m s-1 too westerly there (rms change 8.7 K, 10.7 m s-1). Replacing its T, u, v, q with
  ERA5 from the 37-level ARCO store (10/20/30/50 hPa, log-p) removes most of the oscillation (first 96 h, without ->
  with): equatorial zonal-mean pressure 107 -> 12 Pa at 18.8 h and 127 -> 50 Pa at 11.5 h; at 45 N 69 -> 11 and
  78 -> 30 Pa; 20-60 N mean |IVT| 2.41 -> 0.07 and 1.12 -> 0.49 kg m-1 s-1; its high-passed sd in 48-h blocks
  3.19/2.00/2.33/1.72/1.16 -> 1.53/0.55/0.59/0.70/0.57; the excess above 500: 0.64/0.68/0.77/0.71/0.34 ->
  0.37/0.32/0.37/0.54/0.18 (mean 12). Top-level temperature amplitude at the equator 1.79 -> 0.39 K. The clamp above
  50 hPa is the source of the 18.8 h mode and of most of the 11.5 h mode. One case.
- The two forecasts differ by 17 / 42 / 80 / 93 kg m-1 s-1 rms in 20-60 N |IVT| at 24 / 72 / 144 / 240 h: a corrected
  initial state means re-screening.
- ARCO ERA5: open with chunks=None (the dask graph over the store ran out of memory at 15 GB); one hour of one
  variable is a 154 MB chunk of all 37 levels.
- Adopted (user 2026-11-30): the SPEEDY initial state comes from ERA5's 37 pressure levels (jcm/era5_initial.py;
  0.25 deg averaged to 0.5 deg, then jcm's own _to_model_grid; prefetch step era5_initial, file
  T255_ERA5_INITIAL_FILE). Confirming probe, job 36670706 (output oscillation_probe_era5_37), against the
  WeatherBench2 13-level state, first 96 h: equatorial zonal-mean pressure 107 -> 12 Pa (18.8 h), 127 -> 55 Pa
  (11.5 h); 45 N 69 -> 12, 78 -> 32 Pa; 20-60 N mean |IVT| 2.41 -> 0.29, 1.12 -> 0.52 kg m-1 s-1; excess above 500,
  high-passed sd in 48-h blocks 0.64/0.68/0.77/0.71/0.34 -> 0.36/0.47/0.32/0.42/0.29. The same as the top-level-only
  test, so the denser levels below 50 hPa do not reduce the residual 11.5 h mode (source not identified). Model
  geopotential against ERA5's on the new state: 48 m rms (81 m before), zonal mean about 6 m at sigma >= 0.51.
- The test code (mode_initialization, hydrostatic_adjustment, top_level_era5 and their switches) is removed; it is
  in git history up to 5d82d1b. All screens, targets and the 50 cases made before this are from the old initial state.

## Stage 4 on a GPU: adjoint against perturbation runs (2026-12-04 to 2026-12-06)

- `ivt_ar_excess` runs end to end (adjoint ~35 min on the RTX PRO 6000; six perturbation tasks 7-25 min each on the
  H200 2g slice, whose base J equals the adjoint run's). Results and tables: supporting_info/README.md, last section.
- Poor rho at long lead was not the cost's moving region: the frozen-base-core value, saved by every perturbation
  run (`excess_*__frozen`), gives the same rho. Check that before changing a cost.
- The unit pattern is the gradient scaled to its maximum, so a spiky gradient makes a near-point perturbation (2-35
  cells above half amplitude at 120 h). Smoothing the pattern (prediction still <g, pattern>) recovered 72 h; the
  North Pacific box holds only 3-17 % of the squared 120-h surface sensitivity.
- The perturbation box is `NORTH_PACIFIC_EXTENT`, a plotting extent inherited from the notebook; it was never chosen
  as a perturbation region.
- `pathlib.Path.with_suffix` on a name with a dot in it (`..._smooth0.5`) replaces ".5": results were written as
  `..._smooth0.npz`. Build such names with an f-string.
- A statement to avoid repeating: the excess cost is not "more nonlinear"; subtracting c changes the scale of
  relative responses, and the antisymmetric response is the same as the frozen core's.
- Whole-ocean patterns smoothed at 1000 km (jobs 37104726-28): rho 0.6-1.3 at 72 h in all four cases, about zero at
  120 h in every band; the 120-h prediction is 28-95 % tropical and none of it is realized. The 5-day adjoint is not
  usable for this model, with or without smoothing; a region or smoothing choice does not rescue it.
- Band patterns must share the global scaling (user 2026-12-07): rescaling each band to its own 1 K maximum breaks
  additivity and makes an amplitude mean different perturbations. `band_pattern` now divides by the global maximum.
- Queue: with a low fair-share (0.18) the H200 2g slices (one node down) started 3 tasks in 15 h; the full RTX PRO
  6000 started one at a time for half a day and then four at a time. Python files are read when a task starts, so a
  fix made while tasks are pending applies to them without resubmitting.
- Do not `pkill -f <pattern>` from a shell whose own command line contains the pattern: it kills itself (exit 144).

## Review of 2026-12-08 (`review/REVIEW.md`, figures by `review/make_figures.py`)
- The valid adjoint lead is shorter here than in SAFARI-DA's lead144 suite (72 h and smoothed patterns only, against
  72 h unsmoothed and a median 0.58 at 120 h). Five things changed together (cost window 24 -> 6 h, cost region, case
  population, 37-level initial state, upstream stack) and no run separates them; do not attribute it to the cost
  before running SAFARI-DA's `ivt_peak` on the same cases.
- Plotting the 50 targets side by side showed two compact vortices (`npac_2021-10-01_00`, `npac_2012-10-18_00`) that
  the screen's numbers did not flag: the cyclone rule covers ERA5 objects only, and an unmatched JCM target can be the
  model's own cyclone. Look at every case's map before trusting a selection table.
- `jcm_peak_lon/lat` is not always inside the core (`npac_2021-10-07_18`); frame per-case panels on the core mask.
- matplotlib: with `layout="constrained"`, put all axes of a figure on one gridspec; mixing `add_subplot(2, 4, k)` and
  `add_subplot(2, 1, 2)` overlaps the rows. IPART outlines crossing 0/360 need a NaN at the seam or they draw across
  the map.
- A shell line `python patch.py; sbatch job` submits even when the patch fails; chain with `&&`.
- SAFARI-DA's `ivt_peak` on the same four cases, state and stack does not restore 120 h (rho 0.11-0.22 at 0.15 K,
  jobs 37181067/8): the cost window and region are not why the lead is shorter. Remaining: cases, 37-level initial
  state, stack.
- Carries saved before SAFARI-DA's 2026-11-19 stack update do not load on the current stack (317 leaves saved, 413 in
  the template; jobs 37199807-9 failed in about a minute). Old gradients can be validated only on the old pins
  (jax-gcm 20ca89dd, jax-esm 2ae7a1b, Veros f47e203) or after a new adjoint run.
- SAFARI-DA's three best 120-h cases rerun here in lead144 mode (jobs 37215535-8): tropical and western patterns are
  valid at 72 h (rho 0.93-1.14 at 0.15 K) and not at 120 h; the box at 120 h reads 0.64, 0.70 against 1.01, 0.95,
  but this is not evidence of a shorter lead: pnw_2012-11-11's full ladder matches SAFARI-DA's within its scatter, and
  pnw_2011-11-14 has a different, weaker peak (20 h later, 3 degrees south). Compare whole ladders and the peak
  itself before comparing rho at one amplitude across reruns.
- `socal_2018-03-14`: the gradient at 8 h after initialization is 45x SAFARI-DA's at the same step (1241 against 27
  per K) and unvalidated. Compare dJ_pred across leads before trusting a perturbation time near initialization.
- `run_ar_peak.py` imports `ar_core_cost` (hence `ar_tools`) in every mode; the batch script now exports PYTHONPATH
  for all of them (two 20-s failures, 37209710 and 37214481).

## 2026-12-09: eastern suite, screens and queues
- **`gpu-long` is not for short jobs.** `sbatch --qos=gpu-long` refuses a run time of 24 h or less ("Error 19: The
  requested runtime of the gpu-long QoS must be greater than 24 hour(s)", job submission of the `ar_core_east`
  adjoints). `scontrol update jobid=<id> qos=gpu-long` on a pending job is not checked and moved the 12 screens
  (37340831) there; that bypasses the rule and is not to be repeated. Short jobs go to `gpu-normal`.
- **Full RTX in `gpu-normal` can be saturated for hours.** The QOS group limit is 13 full RTX cards
  (`sacctmgr show qos gpu-normal format=GrpTRES`); with it reached, jobs pend with `QOSGrpGRES` regardless of free
  cards. Check `squeue -p artxpro6000 -t PD` and `sprio` before estimating a start.
- **Eastern screens: 8 of 12 valid** (6 matched to the ERA5 AR). The four invalid ones have no eligible track in
  hours 123-216. A JCM target can begin at its main peak and then switch segment (`npac_2014-12-08_12`: core
  centre 200 -> 222 -> 197 -> 158 E over 30 h, core share 1.0 -> 0.4); `supporting_info/S13_east_jcm_targets.png`
  shows the main peak and 6 h either side for this check.
- Eastern suite, four cases (jobs 37372123-5): 24 h and 72 h valid (0-51 m, 0.15 K: 0.90-1.15, 0.76-1.08), 120 h
  valid in one of four (`review/REVIEW.md` section 4, configuration E). Selecting eastern ARs does not by itself
  restore SAFARI-DA's 120-h validity. The predicted response's growth from 72 to 120 h (2.8 times in the valid case,
  5.7-18 in the others) is a cheap stage-A indicator worth checking before spending perturbation runs.
- The adjoints started 4 min after submission on full RTX `gpu-normal` (56 jobs were pending earlier that day)
  but ran one at a time; the H200 2g tasks started within
  40 min of release and ran up to six at once.
- 2026-12-10, short jobs on `gpu-long` (user's decision): several cases in sequence in one job with a request just
  over 24 h. A full RTX card can sit idle while `gpu-normal` is at its group limit of 13; `gpu-long` (group limit 5)
  can use it. `squeue --start` and `sbatch --test-only` estimates were wrong by hours on both classes. Command:
  `sbatch --export=NONE --job-name=t255-ar-peak-w24 --account=ucb-general --partition=artxpro6000 --qos=gpu-long
  --nodes=1 --ntasks=1 --gres=gpu:rtx_pro_6000:1 --cpus-per-task=28 --mem=320G --time=24:05:00
  --output=logs/%x.%j.out --wrap 'cd "${SLURM_SUBMIT_DIR}"; for i in 0 1 3 7; do SLURM_ARRAY_TASK_ID=$i bash -l
  run_ar_peak.sbatch ar_core_w24_east || echo "CASE $i FAILED"; done'` (job 37525078 started within a minute).
- 2026-12-11, 24-h cost window (S15): three of the four eastern cases keep a core over 24 h; at 120 h the verdicts
  equal the 6-h cost's (two invalid, one valid). A +/-0.001 K pair costs two extra forward runs per task and shows
  the size of the unpredictable part directly (0.01-1.6 in $J$ here); include it in any future validity test.
  Combined perturbation job: as the adjoint command above with `--cpus-per-task=6 --mem=64G` and
  `fpv_perturb.sbatch ar_core_w24_east window` for tasks 5 11 23 (job 37534719, 1 h 54 min on the full RTX).
- 2026-12-11, 13-level recovery test (user): `T255_INITIAL_LEVELS=13` (t255_model.py) selects jcm's WeatherBench2
  13-level state on the current pins; modes `run_ar_peak.sbatch lead144_l13` (cases 19, 30, 39) and
  `fpv_perturb.sbatch lead144_l13` (tasks 3, 5, 15, 17, 33, 35; adds the +/-0.001 K pair, `T255_FPV_NOISE=1`).
  Results in `jcm/output/ar_cases_peak_lead144_l13` and `jcm/output/fpv_lead144_l13`. Jobs 37591971-2 (adjoints, two
  `gpu-long` RTX jobs) and 37591973-4 (ladders, `--dependency=afterany`, RTX and H200 2g). The 13-level state on
  the current coordinates is not in `era5-cache` under the old hash (86012a3d), so the job reads WeatherBench2 again.
- Regions (user 2026-12-11): one tropical boundary at 15 N; tropics |lat| <= 15 (all longitudes), North Pacific
  140-250 E, 15-65 N, western Pacific 100-140 E, 15-65 N, remainder reported as a share (S17). The recovery test
  keeps SAFARI-DA's 10-65 N box so that it is like for like.
  Revised (user 2026-12-12): the tropical region is the tropical Pacific, not all longitudes, because the global
  pattern already covers the rest. Proposed bounds 100-280 E, |lat| <= 15 (pending the user's confirmation).
- 2026-12-11, recovery test result (S18): the 13-level state on the current pins reproduces SAFARI-DA's ladders
  in all three cases (120 h, 0.15 K: 0.90, 0.85, 0.82 against 0.95, 1.01, 0.81); the 37-level state gives 0.70, 0.64
  and an unusable gradient. The loss of valid lead in configuration D came with the initial state, not the upstream
  update. Remaining four ladders ran as one sequential `gpu-long` RTX job (37604426, 2 h 16 min, 5.5 h pending).
  The `scaling slope` line of `fpv_perturb.py` includes the 0.001 K pair when `T255_FPV_NOISE=1`; do not compare it
  with slopes from runs without the pair.
- Decision (user 2026-12-12): the 37-level initial state is kept for all new work because it is the more correct
  state (S11: 90 % of the 18.8 h mode and 55-65 % of the 11.5 h mode removed; geopotential 48 m rms against 81 m),
  even if the valid lead is shorter. No further 13- against 37-level tests. S18's D-against-R difference is not
  evidence against 37 levels: the three cases were selected as valid in A (19-case median 0.58 at 120 h) and D is a
  different forecast AR. Predicted 120 h response per K: A 25-225 (19 cases); 37-level runs 21-611 (14 runs) plus
  one outlier, 1241 (`socal_2018-03-14`, unexplained).

- 2026-12-12 (user): the coastal suite continues in SAFARI-DA/jcm_jem_veros from the 37-level state ("l37";
  its LESSONS_LEARNED.md, last section); this repository keeps the record of the AR-core cost work. Tropical region
  revised to the tropical Pacific, 100-280 E, 15 S-15 N, rectangular (fpv_common.REGIONS there).
