"""Stage-2 port check (user decision 2026-11-20): the ported run_ar_peak.py (lead144, one case) against SAFARI-DA's
saved lead144 results of the same case.

Those were made on 2026-11-16, before SAFARI-DA's 2026-11-19 upstream update, which by its LESSONS_LEARNED.md
(2026-11-19 entries) stops earlier results reproducing to round-off: J moved 0.20-0.25 % and dJ/dSST extrema up to 6 %
in its smoke test. So the check is a tolerance, not equality:
- the same JCM peak (hour, grid cell);
- |dJ| / J < J_TOL for J_forecast and J_sweep;
- pattern correlation of stage A's dJ/dT (each lead, upper 50 m, ocean points) > CORR_TOL;
- every saved field finite.

    python fidelity_check.py <case>        # prints a table and PASS / FAIL; exit status 1 on FAIL
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

J_TOL = 5e-3         # twice the documented 0.20-0.25 % J change of the upstream update (user-approved 2026-11-20)
CORR_TOL = 0.95      # user-approved 2026-11-20
NEW = pathlib.Path(__file__).resolve().parent / "output"
OLD = pathlib.Path("/projects/elda9054/SAFARI-DA/jcm_jem_veros/output")


def corr(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> float:
    x, y = a[where] - a[where].mean(), b[where] - b[where].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def main() -> int:
    case = sys.argv[1]
    ok = True
    r_new = np.load(NEW / "ar_cases_peak_lead144" / case / "results.npz")
    r_old = np.load(OLD / "ar_cases_peak_lead144" / case / "results.npz")
    c_new, c_old = json.loads(str(r_new["config"])), json.loads(str(r_old["config"]))
    for k in ("peak_hour", "peak_lat", "peak_lon"):
        same = c_new[k] == c_old[k]
        ok &= same
        print(f"{k:22s} new {c_new[k]!s:>12}  old {c_old[k]!s:>12}  {'ok' if same else 'DIFFERENT'}")
    for k in ("ivt_peak__J", "ivt_peak__J_sweep"):
        a, b = float(r_new[k]), float(r_old[k])
        rel = abs(a - b) / abs(b)
        ok &= rel < J_TOL
        print(f"{k:22s} new {a:12.4f}  old {b:12.4f}  rel diff {rel:.2e}  {'ok' if rel < J_TOL else 'FAIL'}")
    finite = all(np.isfinite(r_new[k]).all() for k in r_new.files if r_new[k].dtype.kind == "f")
    ok &= finite
    print(f"results.npz all finite: {finite}")

    a_new = np.load(NEW / "fpv_lead144" / case / "A_gradient.npz")
    a_old = np.load(OLD / "fpv_lead144" / case / "A_gradient.npz")
    s_new, s_old = json.loads(str(a_new["summary"])), json.loads(str(a_old["summary"]))
    n50 = s_new["slabs"]["t050"]["layers"]
    for h in sorted(s_old["leads"], key=int):
        g_new, g_old = a_new[f"gradient_{h}"], a_old[f"gradient_{h}"]
        wet = a_new["wet"].astype(bool)[..., :n50]
        r = corr(g_new[..., :n50], g_old[..., :n50], wet)
        ok &= r > CORR_TOL and np.isfinite(g_new).all()
        p_new, p_old = s_new["leads"][h]["dJ_pred_per_K_t050"], s_old["leads"][h]["dJ_pred_per_K_t050"]
        print(f"lead {h:>3} h  dJ/dT 0-50 m corr {r:.4f} {'ok' if r > CORR_TOL else 'FAIL'};  dJ_pred per K (0-50 m) "
              f"new {p_new:.4g} old {p_old:.4g} ({(p_new - p_old) / p_old:+.1%})")
    print(f"J_forecast new {s_new['J_forecast']:.4f} old {s_old['J_forecast']:.4f}; sweep vs forecast new "
          f"{s_new['sweep_vs_forecast']:.1e}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
