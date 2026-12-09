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
- **To settle when implementing:** how the rule is evaluated on JCM output (the screens save sea-level pressure for
  this purpose, `supporting_info/README.md` "Sea-level pressure in the JCM runs"); whether rejected cases are
  replaced from the ranked candidate list to keep 50.
