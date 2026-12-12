"""The AR cost ``ivt_ar_excess`` of the AR-centric suite (user decisions 2026-11-24/25), model-free parts.

Level-set core excess (supporting_info/README.md, "The cost region and functional"; ar_tools.cost): with f = |IVT|,
the threshold c, the peak hour and the target AR's core at the peak come from the screen by the one peak definition
(ar_tools.cost.excess_peak, screen/select_screen.py: peak.npz; c = HALF_MAX x the target's largest f over its track,
the peak at its largest excess integral). The core Omega_k at step k is the connected region of {f_k >= c} that
continues the AR's core, and

    J = (1 / n) sum_k (1 / A0) sum_{Omega_k} a (f_k - c),      A0 = area of the core at the peak step,

over the n hourly steps whose interval lies in (peak - WINDOW_H / 2, peak + WINDOW_H / 2]; a = grid-cell area.
- Base run and adjoint (run_ar_peak.py): the cores are found once (base_cores), from the screen's core at the peak
  step outwards by largest shared area. J = sum_k w_k (W_k . f_k - b_k) with W_k = a Omega_k / A0 and b_k = c A_k / A0
  (excess_weights). f - c vanishes on the core's boundary, so this frozen-core gradient is the exact gradient of J
  re-evaluated on a perturbed run's own cores.
- Perturbation runs (fpv_perturb.py): the cores are re-evaluated (following): at step k the region of {f'_k >= c}
  sharing the most area with the base core of that step. The frozen-core value W_k . f'_k - b_k, the core area and
  the core mean are kept as diagnostics (dJ = (A / A0) dJ1 + ((J1 - c) / A0) dA).
The screen's frozen straightened-core weights (screen/select_screen.py: weights.npz) remain the check that a forecast
repeats the screen's trajectory (model_weights).
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np

from ar_tools.cost import core_integrals, gaussian_cell_area, level_set_core   # PYTHONPATH: run_ar_peak.sbatch, fpv_perturb.sbatch

# The screen's directory under output/ (screen/collect_screen.py OUTPUT): jcm_screen, or with
# T255_AR_SCREEN=jcm_screen_east the eastern suite's (user 2026-12-09); its suffix names the suite's result directories.
SCREEN = pathlib.Path(__file__).resolve().parents[1] / "output" / (os.environ.get("T255_AR_SCREEN") or "jcm_screen")
SUITE_SUFFIX = SCREEN.name.removeprefix("jcm_screen")
# T255_AR_COST=ivt_peak (user, 2026-12-08: "the cost SAFARI-DA on the same 4 cases"): SAFARI-DA's cost on this suite's
# cases, trajectories and peaks, to separate the cost from the other changes between the suites (review/REVIEW.md,
# section 3). Mean |IVT| over the cells within ar_landfall.MASK_RADIUS_KM of the core's |IVT| maximum at the peak
# (SAFARI-DA centres on its peak cell), over the hourly steps in peak +/- ar_landfall.HALF_WINDOW_H. In this module's
# terms: the same fixed region at every step ("cores") with c = 0, so W_k . f_k is the area-weighted mean and b_k = 0;
# the region does not follow the AR (fpv_perturb.py keeps the fixed-region value).
COSTS = ("ivt_ar_excess", "ivt_peak")
COST = os.environ.get("T255_AR_COST") or COSTS[0]
if COST not in COSTS:
    raise ValueError(f"T255_AR_COST={COST!r}; choose from {COSTS}")
DISC = COST == "ivt_peak"
# "6h window at the peak" (user, 2026-11-24; supporting_info S9); ivt_peak: 2 x ar_landfall.HALF_WINDOW_H (12 h)
# T255_AR_WINDOW_H (user, 2026-12-10: a cost that integrates over more of the AR's passage; 24 = SAFARI-DA's window):
# another window length for the same cost, into its own result directories (WINDOW_SUFFIX)
_WINDOW_H = os.environ.get("T255_AR_WINDOW_H")
WINDOW_H = float(_WINDOW_H) if _WINDOW_H else (24.0 if DISC else 6.0)
WINDOW_SUFFIX = f"_w{WINDOW_H:g}" if _WINDOW_H else ""
RECORD_H = 6.0   # spacing of the IPART records = screen_forecast.SCREEN_INTERVAL_H (IPART's 6-hourly time step)
RESULTS = SCREEN.parent / (("ar_core_ivt_peak" if DISC else "ar_core") + WINDOW_SUFFIX + SUITE_SUFFIX)   # run_ar_peak's results.npz per case (run_ar_peak.sbatch ar_core: T255_OUTPUT)


def screen_ids(screen: pathlib.Path = SCREEN) -> tuple[str, ...]:
    """The chosen cases' ids in cases.json order: run_ar_peak.sbatch ar_core's array index and fpv_common.CASES."""
    return tuple(c["id"] for c in json.loads((screen / "cases.json").read_text())["cases"])


def screen_case(case_id: str, screen: pathlib.Path = SCREEN) -> dict:
    """The case's entry of the chosen suite (collect_screen.py: cases.json), with its jcm_* fields."""
    cases = {c["id"]: c for c in json.loads((screen / "cases.json").read_text())["cases"]}
    if case_id not in cases:
        raise ValueError(f"{case_id} is not one of the {len(cases)} chosen cases in {screen / 'cases.json'}")
    return cases[case_id]


def _latitude_order(z, path: pathlib.Path, alon: np.ndarray, alat: np.ndarray) -> np.ndarray:
    """Row of each model latitude in a screen file's grid. The screen files are (..., lat, lon) with latitude
    increasing (select_screen.py, from screen_forecast.py's output); the model's fields are (lon, lat) in its own
    latitude order, so each model latitude is looked up exactly."""
    if not np.array_equal(z["lon"], alon):
        raise ValueError(f"{path}: longitudes differ from the model's")
    row = {float(v): i for i, v in enumerate(z["lat"])}
    try:
        return np.array([row[float(v)] for v in alat])
    except KeyError as e:
        raise ValueError(f"{path}: model latitude {e} not in the file's grid") from None


def model_weights(path: pathlib.Path, alon: np.ndarray, alat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(W (time, lon, lat) on the model's own grid order, their hours after the start, the screen's straightened core
    means) from the screen's weights.npz."""
    z = np.load(path)
    order = _latitude_order(z, path, alon, alat)
    return np.moveaxis(z["weights"][:, order, :], 1, 2), z["hours"].astype(float), z["j_core"].astype(float)


def screen_peak(path: pathlib.Path, alon: np.ndarray, alat: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(c, peak hour, the target AR's core at the peak (lon, lat) on the model's own grid order) from the screen's
    peak.npz."""
    z = np.load(path)
    order = _latitude_order(z, path, alon, alat)
    return float(z["threshold"]), float(z["peak_hour"]), z["core"][order, :].T


def window_steps(peak_hour: float, n_steps: int, step_h: float) -> tuple[np.ndarray, np.ndarray]:
    """(w_k, row per step k) for the steps k = 0 .. n_steps - 1, step k covering (k step_h, (k + 1) step_h]: w_k = 1/n
    on the n steps inside (peak - WINDOW_H / 2, peak + WINDOW_H / 2], else 0; the row is the step's position in the
    window (clipped to it elsewhere: a valid index for the integrand, which the sweep multiplies by w_k = 0)."""
    end = (np.arange(n_steps) + 1.0) * step_h
    on = (end - step_h >= peak_hour - WINDOW_H / 2.0) & (end <= peak_hour + WINDOW_H / 2.0)
    if on.sum() * step_h != WINDOW_H or not np.any(end[on] == peak_hour):
        raise ValueError(f"the {WINDOW_H:g} h about the peak at {peak_hour:g} h are not whole {step_h:g}-h steps, one "
                         f"ending at the peak, within the run's {end[-1]:g} h")
    first = int(np.flatnonzero(on)[0])
    return on / on.sum(), np.clip(np.arange(n_steps) - first, 0, int(on.sum()) - 1).astype(np.int32)


def cell_area(alon: np.ndarray, alat: np.ndarray) -> np.ndarray:
    """(lon, lat) grid-cell areas (km2) of the model's Gaussian grid (ar_tools.cost.gaussian_cell_area)."""
    return np.ones((alon.size, 1)) * gaussian_cell_area(alon.size, alat.size)[None, :]


def base_cores(fields: np.ndarray, peak_index: int, seed: np.ndarray, c: float, area: np.ndarray) -> np.ndarray:
    """Cores (n, lon, lat) bool of the base run: ``fields`` are |IVT| (lon, lat) at the window's steps, ``seed`` the
    target AR's screen core at the peak step and ``c`` the screen's threshold (screen_peak). Each step's core is the
    region of {f >= c} sharing the most area with the neighbouring step's core, outwards from the peak step, whose
    own neighbour is the seed (on the screen's trajectory that step's core is the seed). Raises if the AR leaves
    {f >= c} inside the window."""
    cores = np.zeros(fields.shape, bool)
    for i in list(range(peak_index, len(fields))) + list(range(peak_index - 1, -1, -1)):
        near = seed if i == peak_index else cores[i - 1 if i > peak_index else i + 1]
        cores[i] = level_set_core(fields[i] >= c, near, area, lon_axis=0)
        if not cores[i].any():
            raise ValueError(f"no region of |IVT| >= {c:.0f} continues the core at window step {i}")
    return cores


def excess_weights(cores: np.ndarray, c: float, area: np.ndarray, peak_index: int
                   ) -> tuple[np.ndarray, np.ndarray, float]:
    """(W (n, lon, lat), b (n,), A0): the step's excess per unit base area is W_k . f_k - b_k (module docstring)."""
    a0 = float(area[cores[peak_index]].sum())
    return cores * area / a0, c * (cores * area).sum(axis=(1, 2)) / a0, a0


def following(field: np.ndarray, base_core: np.ndarray, c: float, area: np.ndarray, a0: float) -> dict:
    """One step of a (perturbed) run with its core re-evaluated: the region of {field >= c} sharing the most area with
    the base core of that step. excess = the step's J term; frozen = the same on the base core (what a region that
    does not follow gives); area_ratio = A / A0; core_mean = J1 (NaN if the AR has left {field >= c})."""
    core = level_set_core(field >= c, base_core, area, lon_axis=0)
    excess, a, mean = core_integrals(field, core, c, area)
    return dict(excess=excess / a0, frozen=core_integrals(field, base_core, c, area)[0] / a0, area_ratio=a / a0,
                core_mean=mean)
