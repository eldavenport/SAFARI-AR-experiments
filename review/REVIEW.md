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
2. The priority is the longest valid lead, not this cost. The cost is the cheapest of the five changes to test:
   run SAFARI-DA's `ivt_peak` (24-h window, 500-km disc centred on the core; still in `jcm/run_ar_peak.py:87`) on
   the same four cases with the same initial state and stack. If 120 h recovers toward 0.6, the window and region
   are the cause and the suite should use the longer window; if not, the cause is the cases, state or stack, and
   the cost can stay.
3. For the ocean-to-atmosphere pathway, the perturbation runs are the primary evidence and the adjoint selects
   where to perturb. The response fields are saved only over 140–250° E, 10–65° N; a pathway study needs them
   globally (a change to `fpv_perturb.py` output, not to the experiment).

## 4. Not established
- The cause of the shorter lead (section 3 lists hypotheses only).
- The residual 11.5-h mode; the 24-h SST-slab offset; the weak case's small-amplitude behaviour.
- A noise floor for $\rho$ (no null ensemble in either repository).
- Citations for the 1000-km smoothing length [citation needed].
