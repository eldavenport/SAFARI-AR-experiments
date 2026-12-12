# Notes and changes for later

Changes the user has asked for but deferred. Nothing here is implemented; each entry says what to change, why, and
where the evidence is. Open scientific questions are in `review/REVIEW.md` section 5, not here.

## 1. Apply the cyclone rule to the JCM detections (user, 2026-12-09)
- **Change:** the stage-3 screen must apply the cyclone rule to the JCM target, not only to the ERA5 object.
  "We don't want the sensitivities of a cyclone."
- **Why:** the rule currently covers ERA5 objects only (`review/REVIEW.md:40`), so a JCM target that is not matched
  to the ERA5 AR can be the model's own cyclone.
- **Known affected cases:** `npac_2021-10-01_00` ($J$ = 740, core $0.23\times10^6$ km², 148° E, 39° N) and
  `npac_2012-10-18_00` ($J$ = 545, core $0.21\times10^6$ km², 142° E, 34° N). Both are unmatched to ERA5 and look
  like tropical cyclones in `review/fig/04_cases_individual.png`. Neither is among the four cases run in stage 4.
- **Decision (user, 2026-12-09):** such cases are thrown out. A JCM cyclone is the model's own and may have no
  counterpart in an observed-track database, so rejection cannot depend on a database match; the rule has to work
  on the JCM fields themselves.
- **To settle when implementing:** the criterion on JCM output (the screens save sea-level pressure for this
  purpose, `supporting_info/README.md` "Sea-level pressure in the JCM runs"); whether rejected cases are replaced
  from the ranked candidate list to keep 50.

## 2. Reject circular JCM targets (user, 2026-12-09)
- **Change:** targets whose object at the peak is circular rather than filamentary are thrown out. This is the
  shape side of item 1: the two cyclone-like cases are compact (core $0.21$-$0.23\times10^6$ km² against
  $0.4$-$1.4\times10^6$ km² for the weakest dozen ARs).
- **To settle when implementing:** the shape measure and its threshold [citation needed]. `cases.json` records
  length and width for the ERA5 object (`era5_length_km`, `era5_width_km`) but only the core area for the JCM
  target, so the JCM object's length and width (IPART's own geometry) have to be written by the screen first.

## 3. Raise the strength threshold for targets (user, 2026-12-09)
- **Change proposed:** consider only targets whose peak IVT exceeds 500 kg m⁻¹ s⁻¹, because some targets look
  weak.
- **Check against the current 50 (2026-12-09, `output/jcm_screen/cases.json`):** the maximum |IVT| in the target
  at the peak (`jcm_peak_object_max`) is 950-3836 kg m⁻¹ s⁻¹ (median 1536), so a threshold of 500 on the maximum
  rejects none. The quantity that is small in the weak-looking cases is the cost $J$, the core-mean excess over
  the half-maximum level (`jcm_peak_j`): 135-740 kg m⁻¹ s⁻¹; the weakest are `npac_2013-03-20_18` (135),
  `npac_2011-11-01_12` (142) and `npac_2016-01-13_06` (156).
- **To settle:** which quantity the threshold applies to (object maximum, core mean |IVT|, or $J$) and its value.
  Of the four stage-4 cases, the weak one (`npac_2021-11-30_00`, $J$ = 154, maximum 1327) is the one with
  unexplained small-amplitude behaviour (`review/REVIEW.md` section 2).

## 4. Redesign of case selection: eastern Pacific, valid cost times (user, 2026-12-09; decided in outline)
- **Decision:** the redesign goes ahead whatever a pilot shows: "we do not scientifically care about cases that
  haven't been over the ocean for at least several (maybe 5) days". SAFARI-DA selected such cases implicitly by
  requiring landfall; landfall itself is not required here.
- **Outline (user):** identify the case in ERA5; run it in JCM; every time at which the tracked storm is east of
  Hawaii, has IVT above 500 kg m⁻¹ s⁻¹ and lies at simulation time >= 120 h is a valid cost time. The largest
  valid time is the storm's peak and its main result. The other valid times of the same storm are only
  categorized and flagged on the forward run in the first pass, for possible later analysis.
- **Background, current 50 (`output/jcm_screen/cases.json`):** JCM peak longitude 142-228 E, median 166 E; 19
  east of 180 E, 11 east of 205 E (Hawaii, about 155 W). Hours since genesis at the JCM peak: median 15 h, lower
  quartile 0 h. The one eastern stage-4 case (`npac_2021-11-30_00`, 207 E) is invalid at 120 h but is the weak one.
- **Decided (user, 2026-12-09):**
  - ERA5 is screened first and western ERA5 cases are not used; JCM is then rescreened as now.
  - A valid cost time lies at simulation time >= 144 h (6 d, not 5), leaving a day between initialization and
    the 5-day perturbation.
  - Strength: core-mean IVT above 500 kg m⁻¹ s⁻¹, unless that proves rare and removes many valid candidates.
  - Position: the core's centre is east of Hawaii, not the whole core.
  - The cyclone and circular rules (items 1, 2) are checked in ERA5 and again in the JCM forward run.
  - The IPART object's age is recorded as a flag; no age is required. The reasoning behind the criteria is loose
    and need not be quantified: the AR should peak where the air feeding it has been over the ocean for some time
    and has not interacted with land recently.
- **Note on the strength threshold:** the core is the set of cells at or above half the track's maximum, so its
  mean exceeds that level by construction. In the current 50 the level is 475-1918 kg m⁻¹ s⁻¹ (below 500 in one
  case), so core-mean > 500 would almost never bind there; it binds only for storms whose track maximum is below
  about 1000. Eastern ERA5 candidates may be weaker; to be checked on the ERA5 screen.
- **Decided (user, 2026-12-09, later):**
  - Hawaii's longitude for the criterion is 160 W (200 E); the test is on the core's centre (area-weighted
    centroid of the core, `sweep_season.core_centre`).
  - Thresholds for rejection (strength, shape) are chosen after looking at the ERA5 detections: a figure like
    `review/fig/04_cases_individual.png` for the ERA5 candidates comes first. Selection resting mostly on position
    and simulation time is acceptable.
  - Among valid candidates the ranking is by intensity.
- **Details still to work out:**
  - start time: with valid times from 144 h, a start 6 d before the ERA5 eastern peak makes a JCM peak that comes
    early invalid; 7 d before (expected peak at 168 h, +/- 24 h inside 144-192 h) with the 10-day forecast as now
    is the proposal, unconfirmed;
  - what the screen writes per storm: the list of valid times with position, strength, core and object age, and
    the main peak.
- **Deferred (user):** a pilot on a few existing eastern cases; not to be run yet.
- **Later analysis of the extra valid times:** one adjoint sweep per cost time (about 40 GPU-min); times of one
  storm are not independent samples.
- **Thresholds chosen from the ERA5 detections (user, 2026-12-09; `supporting_info/README.md` S12):** these
  replace the 500 kg m⁻¹ s⁻¹ above. A track's main peak is kept if
  - core-mean |IVT| exceeds 700 kg m⁻¹ s⁻¹ ("start with a threshold of 700");
  - IPART length/width is at least 3;
  - core share is at least 0.9. Core share is the core's fraction of the object's area at or above the level c
    (`sweep_season.strong_part`). The cost is always one connected region (`ar_tools.cost.level_set_core`); a low
    share means the cost leaves out a second strong segment of the same object, which is not wanted.
  - Detection: IPART identifies and tracks the object in ERA5; the level-set core is then taken inside it.
  - Constants: `era5_candidates/select_east.py` (`CORE_MEAN_MIN`, `LW_MIN`, `CORE_SHARE_MIN`).
  - Not covered: core share is tested at the main peak only; a ring around a vortex can pass length/width
    (2022-10-08, ratio 9.5, share 0.75, caught here by the share), so the circular rule (item 2) is still needed.
- **Start and accepted peak times (user, 2026-12-09, later):** runs start 6 d before the ERA5 peak as now; the JCM
  peak is accepted from a day earlier to 2-3 d later (120 h to about 192-216 h). This replaces the 144-h minimum
  above. Consequence to keep in mind: for a peak near 120 h the 5-day perturbation falls at or near
  initialization, so the longest usable lead is shorter for early peaks.

## 5. Clean up the western-Pacific output (user, 2026-12-09; after the next plan is decided)
- Keep the old report (`review/`); remove the data and by-products of the current 50-case analysis, which is not
  expected to be kept. Not before the redesign is agreed. Deleting needs the user's confirmation of the list.
- `output/era5_candidates_backup_2026-12-09/` (season files before the core-centre columns) goes with it.

## 6. One format per figure (user, 2026-12-09)
- Figures are saved as PNG only; a PDF next to a PNG is redundant. Keep a PDF only where there is a reason (for
  example a vector figure for a manuscript).
- To do with the clean-up (item 5): remove the 11 tracked PDF figures in `supporting_info/` that have a PNG twin,
  and the PDF `savefig` calls in the scripts that write them. New figure scripts write PNG only.
