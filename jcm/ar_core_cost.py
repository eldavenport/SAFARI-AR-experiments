"""The AR-core cost ``ivt_ar_core`` of the AR-centric suite (plan of 2026-11-20, stage 4), model-free parts.

J = sum_k w_k W_{i(k)} . |IVT_k|, with the frozen model-grid core weights W_t of screen/select_screen.py (W_t . |IVT_t| is
the half-max core mean of the straightened target AR at the 6-hourly time t; ar_tools.cost.grid_weights). The times t
are the target AR's IPART records within the JCM peak +/- 12 h (weights.npz ``hours``). Each record stands for the 6 h
centred on it (plan: "Hourly integrand: the nearest 6-h weights"; user, 2026-11-22): a step k is in the cost if its
interval lies in (t - 3 h, t + 3 h] for a record t, and then uses W_t. The w_k are equal and sum to 1, so every record
counts equally (the plan's mean over the window times) and no step counts where the target AR is not tracked; a fully
tracked case integrates peak - 15 h to peak + 15 h, one first detected at its peak peak - 3 h to peak + 15 h.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

SCREEN = pathlib.Path(__file__).resolve().parents[1] / "output" / "jcm_screen"   # screen/collect_screen.py OUTPUT
COST = "ivt_ar_core"
RECORD_H = 6.0   # spacing of the IPART records = screen_forecast.SCREEN_INTERVAL_H (IPART's 6-hourly time step)
RESULTS = SCREEN.parent / "ar_core"   # run_ar_peak's results.npz per case (run_ar_peak.sbatch ar_core: T255_OUTPUT)


def screen_ids(screen: pathlib.Path = SCREEN) -> tuple[str, ...]:
    """The chosen cases' ids in cases.json order: run_ar_peak.sbatch ar_core's array index and fpv_common.CASES."""
    return tuple(c["id"] for c in json.loads((screen / "cases.json").read_text())["cases"])


def screen_case(case_id: str, screen: pathlib.Path = SCREEN) -> dict:
    """The case's entry of the chosen suite (collect_screen.py: cases.json), with its jcm_* fields."""
    cases = {c["id"]: c for c in json.loads((screen / "cases.json").read_text())["cases"]}
    if case_id not in cases:
        raise ValueError(f"{case_id} is not one of the {len(cases)} chosen cases in {screen / 'cases.json'}")
    return cases[case_id]


def model_weights(path: pathlib.Path, alon: np.ndarray, alat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(W (time, lon, lat) on the model's own grid order, their hours after the start, the screen's core means).

    weights.npz is (time, lat, lon) with latitude increasing (select_screen.py, from screen_forecast.py's output); the
    model's fields are (lon, lat) in its own latitude order, so each model latitude is looked up exactly.
    """
    z = np.load(path)
    if not np.array_equal(z["lon"], alon):
        raise ValueError(f"{path}: longitudes differ from the model's")
    row = {float(v): i for i, v in enumerate(z["lat"])}
    try:
        order = np.array([row[float(v)] for v in alat])
    except KeyError as e:
        raise ValueError(f"{path}: model latitude {e} not in the weights' grid") from None
    return np.moveaxis(z["weights"][:, order, :], 1, 2), z["hours"].astype(float), z["j_core"].astype(float)


def step_weights(hours: np.ndarray, n_steps: int, step_h: float) -> tuple[np.ndarray, np.ndarray]:
    """(w_k, row of W per step k) for the steps k = 0 .. n_steps - 1, step k covering ((k) step_h, (k + 1) step_h].

    w_k = 1/n on the n steps inside a record's (t - RECORD_H/2, t + RECORD_H/2], else 0. Steps outside every record get
    the nearest record's row (a valid index for the integrand, which the sweep multiplies by w_k = 0).
    """
    hours = np.asarray(hours, dtype=float)
    if hours.size == 0 or np.any(np.diff(hours) != RECORD_H):
        raise ValueError(f"record hours {hours.tolist()} are not consecutive {RECORD_H:g}-hourly times")
    end = (np.arange(n_steps) + 1.0) * step_h
    half = RECORD_H / 2.0
    inside = (end[:, None] - step_h >= hours[None, :] - half) & (end[:, None] <= hours[None, :] + half)
    on = inside.any(axis=1)
    # each record must cover its full 6 h of whole steps within the run
    if on.sum() * step_h != hours.size * RECORD_H:
        raise ValueError(f"records at {hours.tolist()} h do not each cover {RECORD_H:g} h of whole {step_h:g}-h steps "
                         f"within the run's {end[-1]:g} h")
    index = np.where(on, inside.argmax(axis=1), np.abs(end[:, None] - hours[None, :]).argmin(axis=1))
    return on / on.sum(), index.astype(np.int32)


def window_step_weights(hours: np.ndarray, peak_hour: float, window_h: float, n_steps: int,
                        step_h: float) -> tuple[np.ndarray, np.ndarray]:
    """step_weights restricted to the cost steps whose interval lies in (peak - window_h/2, peak + window_h/2]
    (window_h = step_h: the one step ending at the peak), for the averaging-window test (user, 2026-11-24): equal
    weights summing to 1 on those steps, the same row of W per step. Raises unless the target AR's records cover the
    whole window."""
    w, index = step_weights(hours, n_steps, step_h)
    end = (np.arange(n_steps) + 1.0) * step_h
    half = max(window_h / 2.0, step_h)          # a one-step window is the step ending at the peak
    on = (w > 0) & (end - step_h >= peak_hour - half) & (end <= peak_hour + window_h / 2.0)
    if on.sum() * step_h != window_h:
        raise ValueError(f"the target AR's records (hours {np.asarray(hours).tolist()}) do not cover the {window_h:g} h "
                         f"about the peak at {peak_hour:g} h")
    return on / on.sum(), index

