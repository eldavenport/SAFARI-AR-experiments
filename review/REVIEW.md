# Review, 2026-12-08: what the AR-centric suite has established, and the adjoint's valid lead

Scope (user, 2026-12-08): lessons from this repository and from SAFARI-DA; why the adjoint holds for a shorter
lead here; a figure sequence for the pipeline (ERA5 detection, JCM simulation, redetection with IPART,
perturbation). Figures are written by `review/make_figures.py` (`review/figures.sbatch`) to `review/fig/`.
Numbers are from
`supporting_info/README.md` (this repository) and from SAFARI-DA `jcm_jem_veros/FORWARD_VALIDATION.md` (FV) and
`LESSONS_LEARNED.md` (LL), cited by line.

## 1. The pipeline in figures

**Step 1. Detection in ERA5.** IPART [citation: Xu et al. 2020, GMD] on 1°, 6-hourly ERA5 IVT gives objects, axes
and tracks. One definition of the peak serves every stage (`ar_tools.cost.excess_peak`): threshold
$c=\tfrac12\max|\mathrm{IVT}|$ over the track, core $\Omega$ = the connected part of $\{|\mathrm{IVT}|\ge c\}$
holding the maximum, strength $J=E/A$ with $E=\int_\Omega(|\mathrm{IVT}|-c)\,dA$.

![ERA5 detection](fig/01_era5_detection.png)

**Step 2. Simulation in JCM and redetection.** Each run starts 144 h before the ERA5 peak from ERA5's 37 pressure
levels and GLORYS. IPART is run on the JCM output with the same parameters; the target is the JCM track matching
ERA5's, otherwise the strongest North Pacific track; a case is valid if its peak falls at 123–168 h.

![JCM redetection](fig/02_jcm_redetection.png)

Animation of one forecast with the tracked target: `fig/A3_forecast.mp4`.

**Step 3. The cost.** $J=\frac{1}{A_0T}\int_T\int_{\Omega(t)}(|\mathrm{IVT}|-c)\,dA\,dt$ over the 6 h at the base
peak, the core re-evaluated hourly in every run (`jcm/ar_core_cost.py`).

![Cost](fig/03_cost.png)

**Step 4. The 50 cases, individually and composited.** 108 screened, 71 valid, 50 chosen (17 west, 17 central,
16 east), 35 matched to the ERA5 object. The composite uses the straightening of [citation: Xu et al. 2022, JGR].

![50 cases](fig/04_cases_individual.png)

Two of the 50 targets are compact vortices, not filaments: `npac_2021-10-01_00` ($J$ = 740, core
$0.23\times10^6$ km², object maximum 3836 kg m⁻¹ s⁻¹, at 148° E, 39° N) and `npac_2012-10-18_00` ($J$ = 545,
core $0.21\times10^6$ km², at 142° E, 34° N) (`output/jcm_screen/cases.json`). Both are unmatched to their ERA5
object and look like tropical cyclones in JCM; the cyclone rule was applied to the ERA5 objects only. Not checked
against IBTrACS positions. A third, `npac_2021-10-07_18`, peaks at the first record of its track
(`jcm_peak_at_track_end` true).
![Composite](fig/05_cases_composite.png)

**Step 5. Adjoint sensitivity.** One backward sweep per case gives $\partial J/\partial T$ of the upper ocean at
every 4-h block. Panel (a) below is its growth with lead, (b) and (c) where it lies. The norm of
$\partial J/\partial\mathrm{SST}$ grows with an e-folding time of 14.6–18.2 h over leads 48–132 h and by a factor
of 148–296 from 24 to 120 h (job 37176254 log). At 120 h the tropics hold roughly 40–65 % of the squared norm in two
cases and about 90 % in the other two (read from panel b; surface layer only).

![Growth](fig/06_sensitivity_growth.png)
![Raw maps](fig/07_sensitivity_maps_raw.png)
![Smoothed maps](fig/07_sensitivity_maps_smoothed.png)

Animation over lead: `fig/A1_sensitivity_vs_lead.mp4`.

**Step 6. Perturbation runs.** The ocean temperature is perturbed by $\pm a\,\hat g$ ($a$ = 0.05, 0.15, 0.5,
1.5 K; $\hat g$ the sensitivity per unit volume scaled to unit maximum) and the realized antisymmetric change
of $J$ is divided by the adjoint's prediction, $\rho=\Delta J_A/\langle g,\delta T\rangle$.

![Validation](fig/08_validation.png)
![Response, 72 h](fig/09_response_lead72.png)
![Response, 120 h](fig/09_response_lead120.png)

Animation of the 72-h response: `fig/A2_response_lead72.mp4`.

Demonstration cases: `npac_2013-01-14_18` (west, strongest, $J$ = 400; tropics carry 27 % of its 72-h prediction)
and `npac_2014-11-24_00` (west, median strength, $J$ = 262; tropics 4 %). Figures 8 and 6 show all four
stage-4 cases.

## 2. What was learned

### SAFARI-DA (coastal `ivt_peak`: mean |IVT| in a fixed 500-km disc, 24-h window)
1. The adjoint is exact. One-step transpose mismatch $9\times10^{-13}$ to $2\times10^{-9}$; a tangent-linear run
   pinned to the nonlinear base reproduces the adjoint to $4\times10^{-6}$ at 5 days in 11 cases (FV:78). Loss of
   validity is therefore a property of the linearization, not a coding error.
2. Valid lead, 22 cases, 0–51 m slab at 0.15 K, median $\rho$: 0.99 (1 d), 0.99 (2 d), 1.05 (3 d), 0.57 (5 d),
   0.01 (7 d) (FV:183-188). The lead144 suite (19 cases) repeats this: 0.99, 0.97, 0.58 at 24, 72, 120 h
   (reduction of `fpv_lead144/*/B_L*.json`; not summarized in SAFARI-DA's documents).
3. At 5 days the result varies by case: $\rho\ge0.85$ in 8 of 22 and $\le0.35$ in 6 (FV:192-194).
4. The predicted response grows about 100-fold from 1 to 7 days (LL:511-513); the upstream 7-day gradient also
   fails (LL:761-763).
5. Runs compare only within one GPU type and compiled program (FV:46-49). No null ensemble was run (FV:197-202).

### This repository
1. **Initial state.** The 13-level WeatherBench2 state excited an 18.8-h global mode; ERA5's 37 levels remove
   most of it (106 → 13 Pa). An 11.5-h mode remains at about 40 % (130 → 45 Pa), unexplained.
2. **One peak definition** removes the mismatches between screen, cost and analysis; the hourly maximum lies
   2–4 h from the 6-hourly pick and 2.3–2.5 % above it.
3. **Following the core costs nothing in linearity** in the three stronger cases ($\rho$ within 0.05 of the
   frozen-core cost); the weak case differs at small amplitude, unexplained.
4. **24 h is valid** in all four cases (0–51 m: $\rho$ 0.94–1.01 at 0.15 K). The SST-only slab is 10–35 % above
   the prediction, unexplained.
5. **72 h is valid only for smooth patterns.** As computed, $\rho$ = 0.71, 1.13, 0.77, 0.64 at 0.15 K; with the
   whole-ocean pattern smoothed at 1000 km, 0.95, 1.29, 0.87, 0.79, and the extratropical part alone 1.05, 1.14,
   0.90, 0.86.
6. **120 h is not valid** in any form tested: global $\rho$ within ±0.3 of zero in all four cases; the tropical
   part, which carries 28–95 % of the prediction, gives no response.
7. **Structure of the gradient.** Surface-layer rms grows 8–12× from 24 to 72 h and 140–300× to 120 h; the
   grid-scale share rises from 0.07–0.15 to 0.2–0.4; at 120 h only 3–17 % lies in 140–250° E, 10–65° N, with
   maxima in the tropics and far western Pacific.
8. **Regional attribution is additive**: band predictions sum exactly to the global one, and realized band
   responses sum to 0.87–1.15 of the global response at 72 h (three cases).

## 3. Why the valid lead is shorter here

Observed difference, 0–51 m slab, 0.15 K, unsmoothed box pattern (the like-for-like comparison):

| lead | SAFARI-DA lead144, median of 19 | here, four cases |
|---|---|---|
| 24 h | 0.99 | 1.01, 0.97, 0.96, 0.94 |
| 72 h | 0.97 | 0.71, 1.13, 0.77, 0.64 |
| 120 h | 0.58 (3 of 19 below 0.25) | −0.04, −0.03, 0.51, −0.15 |

If the earlier failure rate at 120 h (3/19) applied here, three or more failures in four independent cases would
have probability $\approx 0.014$; sampling alone is an unlikely explanation. Five things changed between the
suites, and **no run separates them**:

| change | SAFARI-DA lead144 | here | expected effect on the valid lead |
|---|---|---|---|
| time window of the cost | 24 h | 6 h | shorter averaging admits faster, smaller-scale adjoint modes; consistent with the rising grid-scale share. Hypothesis. |
| region of the cost | 500-km disc at the coast | the AR's own core (0.8–1.2 × 10⁶ km², similar area), open ocean | elongated, sharp-edged weight; effect unknown |
| cases | eastern-Pacific landfalls | whole North Pacific, half of them western | closer to the warm pool; tropical sensitivity is where the adjoint fails most. Hypothesis. |
| initial state | 13 levels | 37 levels | unknown; the removed 18.8-h mode would, if anything, have hurt the old suite |
| upstream stack | before 2026-11-19 | after | $\partial J/\partial\mathrm{SST}$ extrema within 6 % on the cases compared (LL:866-869); validity not retested |

What the evidence does say:
- The failure is in the linearization, not the code (lesson 1 of SAFARI-DA; consistency checks pass here).
- It is not finite-amplitude saturation of the usual kind: at 120 h, $\rho\approx0$ already at 0.05 K, and the
  antisymmetric response does not scale toward the prediction as $a$ decreases. Either the linear range is below
  0.05 K, or the gradient is dominated by growth along directions the nonlinear model does not follow
  (switches in the moist physics; SPEEDY is differentiated as run, kinks included, LL:136-139). Amplitudes below
  0.05 K cannot test this in a float32 atmosphere (spacing $3\times10^{-5}$ K at 290 K, LL:117-125).
- The gradient grows faster here: 140–300× in rms from 24 to 120 h, against about 100× in predicted response from
  1 to 7 days in SAFARI-DA (different measures; indicative only).
- Smoothing restores 72 h and not 120 h: at 72 h the invalid part is small-scale; at 120 h the large-scale
  tropical part is itself wrong.

**What it means.**
1. With this cost, the usable adjoint lead is 72 h, for patterns smoothed at about 1000 km, and the validated
   signal is extratropical. Sensitivities at 120 h, and tropical sensitivities beyond 72 h, should not be
   interpreted.
2. **The cost is not the cause (tested 2026-12-08).** SAFARI-DA's `ivt_peak` (24-h window, 500-km disc about the
   core's |IVT| maximum; `T255_AR_COST=ivt_peak`) on the same four cases, initial state and stack gives, at 0.15 K
   with the unsmoothed box pattern: 24 h 1.03, 1.05, 0.82, 1.07; 72 h 0.89, 1.17, 0.65, 0.43; 120 h 0.22, 0.18,
   0.17, 0.11 (jobs 37181067, 37181068; `jcm/output/fpv_ar_core_ivt_peak`). 120 h fails in all four cases, as with
   `ivt_ar_excess`; the cause is therefore among the cases, the initial state and the stack. One difference in
   character: with `ivt_peak`, $\rho$ at 120 h is 0.33-0.57 at 0.05 K and falls with amplitude, which is
   finite-amplitude saturation with a linear range below 0.05 K; with `ivt_ar_excess` it is near zero already at
   0.05 K in three cases. The cost choice can rest on interpretability, not on lead.
3. For the ocean-to-atmosphere pathway, the perturbation runs are the primary evidence and the adjoint selects
   where to perturb. The response fields are saved only over 140–250° E, 10–65° N; a pathway study needs them
   globally (a change to `fpv_perturb.py` output, not to the experiment).

## 4. What is valid where, and how the set-ups differ

$\rho$ at 0.15 K, 0-51 m slab; "valid" means $\rho$ within about 0.3 of 1 in most cases. No null ensemble exists,
so the tolerance is a judgement, not a test.

| configuration | pattern and region | 24 h | 72 h | 120 h |
|---|---|---|---|---|
| **A.** SAFARI-DA lead144 (19 cases) | box 140-250 E, 10-65 N, unsmoothed | valid (median 0.99) | valid (0.97) | mixed (0.58; 3 of 19 below 0.25) |
| A | tropics, west of 140 E | not tested | not tested | not tested |
| **B.** this repository, `ivt_ar_excess` (4 cases) | box, unsmoothed | valid (0.94-1.01) | marginal (0.64-1.13) | not valid (-0.15 to 0.51) |
| B | whole ocean, 1000 km | not run | valid (0.79-1.29) | not valid |
| B | extratropics (poleward of 15), 1000 km | not run | valid (0.86-1.14) | not valid (one case 0.85, three near 0) |
| B | tropics (within 15), 1000 km | not run | valid in the 2 cases with a testable share (0.78-0.94, 1.23-1.60) | not valid (no response) |
| **C.** this repository, `ivt_peak` (same 4 cases) | box, unsmoothed | valid (0.82-1.07) | marginal (0.43-1.17) | not valid (0.11-0.22) |
| **D.** SAFARI-DA's cases and cost, rerun here (3 cases) | box, unsmoothed | not run | not run | reduced: 0.64, 0.70 (A: 1.01, 0.95); third case unusable (below) |
| D | tropics (within 15), unsmoothed | not run | **valid: 0.96, 1.14, 1.10** | not valid: -0.06, 0.30 |
| D | west (100-140 E, 15-65 N), unsmoothed | not run | **valid: 0.93, 0.93** (third case: prediction negligible) | mixed: 0.46, 0.90 |
| **E.** this repository, `ivt_ar_excess`, eastern suite (4 cases, 2026-12-09) | box, unsmoothed | valid (0.90-1.15) | valid (0.76-1.08) | not valid in 3 of 4 (-0.08, 0.00, 0.12); 0.94 in `npac_2014-11-20_18` |

Configuration D (jobs 37215535-8, 2026-12-08; cases `pnw_2011-11-14`, `pnw_2012-11-11`, `socal_2018-03-14`, chosen
because their box pattern was valid at 120 h in A) is A's experiment with the 37-level initial state and the
current stack. What it shows:
- **Tropical and western sensitivity is real at 72 h.** The tropical pattern's predicted response is 1.2, 1.5 and
  2.9 kg m-1 s-1 per K against 6.3, 6.6 and 6.8 for the box (0.2-0.4 of it), and the perturbation runs return it
  ($\rho$ 0.88-1.14 at 0.05-0.5 K in two cases; 0.57-1.42 in `pnw_2011-11-14`). The western pattern is smaller
  (0.6, 1.9, 0.05) and also returned.
- **At 120 h the tropical part fails where the box part still partly holds** (-0.06, 0.30 against 0.64, 0.70);
  the western part lies between. In every 120-h run $\rho$ falls with amplitude from near 1 at 0.05 K in the box
  and west, i.e. the linear range is below about 0.1 K.
- **The box control does not establish a shorter lead than A's** (corrected 2026-12-09). The peak, mask and
  window are recomputed on the new forecast, so the cost is not stale. Ladders at 0.05, 0.15, 0.5, 1.5 K:
  - `pnw_2012-11-11`: 0.90, 0.70, 0.56, 0.24 here against 1.43, 0.95, 0.50, 0.37 in A. Mask within 0.5 degrees,
    window 5 h earlier, hourly cost in the window 339-541 against 331-491. Same event, similar validity; the
    0.15-K difference is within A's own scatter across amplitudes.
  - `pnw_2011-11-14`: 1.05, 0.64, 0.41, 0.25 against 0.64, 1.01, 0.77, 0.55. The window is 20 h later, the mask
    about 3 degrees south and 2 degrees east, and the hourly cost 232-448 against 347-503: a different and weaker
    peak, so the lower values at 0.5 and 1.5 K cannot be assigned to the initial state or stack.
  The initial state and stack changed together in any case.
- **`socal_2018-03-14` at 120 h is unusable.** Its perturbation time is 8 h after initialization, and the
  predicted response there is 1241 per K (box) and 10 700 (tropics), against 6.8 at 72 h and 27 in A at the same
  step; the runs give no response. The adjoint blows up when carried back into the first hours after the
  37-level initialization in this case. Whether this affects other cases with early perturbation times
  (`npac_2013-01-14_18` and `npac_2022-02-01_00` are perturbed 16 and 12 h after initialization) is not tested.

Configuration E (jobs 37372123-5, 2026-12-09; `jcm/output/fpv_ar_core_east/*/B_L*_t050.json`) is B with the cases
selected as in `FUTURE_CHANGES.md` item 4: ERA5 core centre east of 160 W, core mean above 700 kg m-1 s-1,
length/width >= 3, core share >= 0.9; the 12 strongest screened, 8 valid, the four strongest matched and stable
targets run (`supporting_info/README.md`, S13). Each adjoint repeats its screen (core mean within 2e-9) and each
perturbation run's base $J$ equals the adjoint's.

| case | JCM peak (h), maximum at | $J$ | 24 h | 72 h | 120 h | predicted $\Delta J$ per K, 72 h -> 120 h |
|---|---|---|---|---|---|---|
| `npac_2010-10-31_00` | 180, 202 E | 298 | 0.90 | 1.08 | 0.12 | 21 -> 120 |
| `npac_2016-11-06_12` | 144, 193 E | 276 | 0.93 | 0.99 | -0.08 | 37 -> 301 |
| `npac_2014-11-20_18` | 132, 216 E | 204 | 1.02 | 0.94 | 0.94 | 29 -> 82 |
| `npac_2014-12-20_00` | 150, 198 E | 100 | 1.15 | 0.76 | 0.00 | 33 -> 611 |

Configuration E with a 24-h cost window (jobs 37525078 and 37534719, 2026-12-11; own adjoint and own pattern;
`jcm/output/fpv_ar_core_w24_east`, `supporting_info/README.md` S15) leaves the 120-h result unchanged: $\rho$ at
0.15 K is -0.11, -0.19 and 0.98 against 0.12, -0.08 and 0.94 for the 6-h window (`npac_2014-12-20_00` has no 24-h
cost: its core does not persist over the window). A 0.001 K perturbation along the gradient changes $J$ by
0.01-1.6 kg m-1 s-1, the same order as the 0.05-0.5 K responses of the two invalid cases.

- **72 h improves on B**: 0.76-1.08 unsmoothed against 0.64-1.13, and three of four within 0.1 of 1. In
  `npac_2014-12-20_00` the ladder is not flat (0.31, 0.76, 0.62, 0.11 at 0.05-1.5 K), so that case is marginal.
- **120 h is not recovered**: three of four at or below 0.22 at 0.15-1.5 K. In A, 6 of 22 cases
  are at or below 0.35 (section 2); three or more of four at that rate has probability 0.06, so the difference from
  A is suggestive, not established, with four cases.
- **The one valid 120-h case has the smallest growth of the predicted response** from 72 to 120 h (2.8 times,
  against 5.7, 8.0 and 18), the easternmost maximum (216 E) and the earliest peak. In the failing cases the
  predicted response at 120 h is 0.4-6 times $J$ per K, which the runs do not return. One case does not separate
  these three properties.
- In two cases the |IVT| maximum is west of 160 W (193 and 198 E) although the core centre is east of it.

Sensitivity outside the box in configuration A itself is predicted but unvalidated: over the 19 saved gradients the
tropical pattern's predicted response is 0.1-0.5 of the box's at 72 h and 0.1-0.8 at 120 h (2.7 in one case); west
of the box (100-140 E, 15-65 N) it is mostly below 0.2 at 72 h and 0.02-3.8 at 120 h. The direct test
(`supporting_info/da_region_fpv.py`, jobs 37199807-9) failed at load: the saved states have 317 leaves and the
current stack's state 413, so states saved before 2026-11-19 cannot be restarted on the current stack.

Set-up components, for choosing among them later:

| component | A: SAFARI-DA lead144 | B, C: this repository | what is known about its effect |
|---|---|---|---|
| atmosphere initial state | WeatherBench2 ERA5, 13 levels | ERA5, 37 levels (`jcm/t255_model.py:121`) | 37 levels remove the 18.8-h mode (106 to 13 Pa); effect on the valid lead untested |
| upstream stack | jax-gcm `20ca89dd`, jax-esm `2ae7a1b`, Veros `f47e203` | `f3c49175`, `cf47bf0`, `1536cdf` | $J$ within 0.05 %, $\partial J/\partial\mathrm{SST}$ extrema within 6 % on one case; state layout differs; validity not retested |
| cases | 19 eastern-Pacific landfalls (coastal peak) | 50 North Pacific ARs by IPART track, any longitude; 4 run | untested; now a leading candidate for the shorter lead |
| start and peak | start 6 d before the ERA5 peak; JCM coastal peak | same start; peak = maximum of the tracked core's excess, 120-168 h | - |
| cost region | 500-km disc on the peak coast cell | B: the AR's half-maximum core, re-evaluated hourly; C: 500-km disc on the core maximum | B against C: no gain in lead from the disc |
| cost window | 24 h (peak +/- 12 h) | B: 6 h; C: 24 h | B against C: no gain in lead from 24 h |
| perturbation pattern | box only, unsmoothed | box; box smoothed; whole ocean at 1000 km with tropical split | 1000-km smoothing makes 72 h valid in B; not tried in A or C |
| land | prescribed climatology | prescribed climatology | same |
| slabs, amplitudes | 0-10 m and 0-51 m; 0.05-1.5 K | same | same |

**Recovery test (2026-12-11, `supporting_info` S18).** A's experiment was rerun for the three D cases with the
13-level state on the current stack (R). R reproduces A: at 72 h $\rho$ agrees within 0.07 at all but one
amplitude, and at 120 h and 0.15 K R gives 0.90, 0.85, 0.82 against A's 0.95, 1.01, 0.81 and D's 0.70, 0.64, 0.00.
The upstream update therefore does not shorten the valid lead; the 37-level initial state changes the forecast AR
(base cost 12-13 % different in the two `pnw` cases) and lowers the 120 h agreement, on three cases. The two
effects of the 37-level state (a different trajectory, a different adjoint) are not separated.

## 5. Not established
- The cause of the shorter lead: the cost window and region are excluded (section 3); cases, initial state and stack remain,
  confounded. Configuration E (eastern cases, same initial state and stack) leaves 120 h invalid in 3 of 4,
  which points away from longitude alone, on four cases. Configuration D's box control (one case unchanged, one a different peak) does not separate them.
- Whether perturbation times within about a day of initialization are usable with the 37-level state.
- Tropical and western validity with smoothed patterns in configuration D, and anything at 120 h.
- The residual 11.5-h mode; the 24-h SST-slab offset; the weak case's small-amplitude behaviour.
- A noise floor for $\rho$ (no null ensemble in either repository).
- Citations for the 1000-km smoothing length [citation needed].
