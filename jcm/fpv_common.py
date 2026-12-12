"""Shared pieces of the forward-perturbation validation (FPV) pilot (plan of 2026-11-02, FORWARD_VALIDATION.md).

Question: does a forward perturbation along the adjoint pattern dJ/dT change the peak cost ``ivt_peak``
(run_ar_peak.py) by what the gradient predicts, and how does it reach the atmosphere? This module holds the
configuration and the model-free algebra (perturbation patterns, metrics, carry save/load, log-p interpolation,
leaf-group partition) so test_fpv.py checks it on CPU. Model-dependent stages: fpv_benchmark.py (stage 0) and the
fpv_gradient (A; for the lead144 suite run_ar_peak.py, write_stage_a) and fpv_perturb (B).

Ocean arrays follow run_ar_peak's results.npz convention: (lon, lat, layer), surface first, Veros interior grid.
"""

import json
import os
import pathlib

import numpy as np

from ar_landfall import PEAK_MAP_LEADS_H
from t255_common import EXPERIMENT

# Pilot (user, 2026-11-02): one case per JCM-peak region of output/ar_cases_peak, each with a JCM peak late enough
# that the 7-day mapped state exists (comparison/summary.csv: peak hours 214, 207, 187).
PILOT_CASES = ("pnw_2012-11-11", "norcal_2012-01-12", "socal_2018-03-14")
# Expansion (user, 2026-11-03): 13 more JCM-peak cases whose peak is at hour >= 187 (comparison/summary.csv), so
# every lead of LEADS_H has a mapped state (test_fpv.test_cases_have_every_lead).
EXPANSION_CASES = (
    "pnw_2022-12-18", "pnw_2017-02-07", "pnw_2011-11-14", "pnw_2014-03-01",
    "pnw_2016-10-05", "pnw_2021-10-15", "norcal_2014-12-02", "pnw_2015-12-01", "pnw_2016-01-04",
    "norcal_2016-12-06",
    "norcal_2017-01-14", "norcal_2021-12-15", "pnw_2014-02-19",
)
# Late additions (user, 2026-11-03: at least test whether these adjoints hold to 5 days): the remaining JCM-peak
# cases. Peaks at 181-183 h have every lead; peaks at 150-168 h start < 7 days before the peak, so 1-5 days only.
LATE_CASES = ("pnw_2012-10-07", "pnw_2021-10-26", "norcal_2022-12-31")
SHORT_CASES = ("norcal_2019-01-24", "norcal_2011-09-26", "pnw_2015-12-13")
# Stage-A array index = position here; stage-B tasks: fpv_common.task. Append only: queued jobs use the indices.
CASES = PILOT_CASES + EXPANSION_CASES + LATE_CASES + SHORT_CASES
COST = "ivt_peak"                 # cost validated (user, 2026-11-02)
# Leads before the peak (h): the peak suite's mapped leads of 1-7 days (ar_landfall.PEAK_MAP_LEADS_H); the 10- and
# 15-day ones lie before every pilot start.
LEADS_H = tuple(h for h in PEAK_MAP_LEADS_H if h <= 168)
# The "lead144" suite (t255_common; user, 2026-11-16): runs started 6 days before the ERA5 peak, perturbed 1, 3 and
# 5 days before JCM's peak ("lead time 1,3,5 days"; the 7-day adjoint is not used).
if EXPERIMENT in ("lead144", "ar_core"):
    LEADS_H = (24, 72, 120)
if EXPERIMENT == "ar_core":       # AR-centric suite: the AR-core cost (ar_core_cost.py; user decision 2026-11-20)
    from ar_core_cost import COST, SUITE_SUFFIX, WINDOW_SUFFIX, screen_ids
    # its 50 cases in the screen's order (stage-A array index = position); every one has the 1, 3 and 5-day mapped
    # states (screen peaks 123-168 h)
    CASES = screen_ids()


def case_leads(case: str) -> tuple[int, ...]:
    """The leads (h) tested for ``case``: LEADS_H, without 7 days for SHORT_CASES."""
    return tuple(h for h in LEADS_H if case not in SHORT_CASES or h <= 120)
# Perturbed slabs (user, 2026-11-02): every layer whose T-point centre is <= the depth (m), the rule run_ar_peak
# uses for its 0-200 m temperature_upper layers. Veros' centres are 5, 15, 25, 35, 45, 57.5 m ...
# (global_latlon.stretched_layer_centres) and its interfaces 10, 20, 30, 40, 51.25, 65.3 m ... (job 35217969 log), so
# "sst" is the top layer (0-10 m, the SST the atmosphere sees) and "t050" the five upper layers (0-51.25 m);
# slab_layers reports each slab's true bottom interface. The 0-200 m slab was dropped (user, 2026-11-03): in the
# pilot its rho and dJ per K matched 0-50 m's (FORWARD_VALIDATION.md, stage B results).
SLABS = {"sst": 10.0, "t050": 50.0}
# Amplitudes a = max |dT| (K): half-decade steps around the 0.5 K of the earlier perturbation test
# (MODEL_SETUPS.md, shared experiment); 0.05 K is 1.6e3 x the float32 spacing at 290 K, 3.05e-5 K
# (LESSONS_LEARNED.md 2026-10-15), so no amplitude is lost to the float32 atmosphere's rounding of SST.
AMPLITUDES_K = (0.05, 0.15, 0.5, 1.5)
# Window test (user, 2026-12-10; T255_FPV_WINDOW=1, fpv_perturb.py): every run's hourly |IVT| over the 24 h about the
# peak, so that candidate costs (longer window, other regions or thresholds) are evaluated offline, and one pair at an
# amplitude that only seeds divergence: 33 x the float32 spacing at 290 K quoted above, 50 x below the ladder.
NOISE_AMPLITUDE_K = 1e-3
WINDOW_HALF_H = 12.0              # as ar_landfall.HALF_WINDOW_H, SAFARI-DA's 24-h cost window
FIELD_AMPLITUDE_K = 0.5           # the ladder member whose fields are saved (the earlier test's amplitude)
FIELD_INTERVAL_H = 6                # hours between saved perturbation fields (user, 2026-11-02)
PRESSURE_LEVELS_HPA = (850.0, 500.0, 300.0)   # maps of Z, T, u, v, q (user, 2026-11-02: start simple)
_SUITE = f"_{EXPERIMENT}" if EXPERIMENT in ("lead144", "ar_core") else ""   # these suites keep their own results and states
if EXPERIMENT == "ar_core" and COST != "ivt_ar_excess":   # T255_AR_COST=ivt_peak (ar_core_cost.py): its own directories
    _SUITE += f"_{COST}"
if EXPERIMENT == "ar_core":
    _SUITE += WINDOW_SUFFIX + SUITE_SUFFIX            # the eastern suite (ar_core_cost.SCREEN): its own directories
if os.environ.get("T255_INITIAL_LEVELS") == "13":      # the 13-level initial state (t255_model): its own directories
    _SUITE += "_l13"
OUTPUT = pathlib.Path(f"output/fpv{_SUITE}")
# SAFARI-AR-experiments port: own scratch root, so these runs never overwrite SAFARI-DA's saved carries
STATE_ROOT = pathlib.Path(f"/scratch/alpine/{os.environ['USER']}/safari_ar/fpv_states{_SUITE}")   # carries at the perturbation steps (large)


def window_field_steps(peak_hour: float, step_h: float) -> range:
    """The steps k (step k ends at (k + 1) step_h) whose end lies in (peak - WINDOW_HALF_H, peak + WINDOW_HALF_H]."""
    peak, half = round(peak_hour / step_h) - 1, round(WINDOW_HALF_H / step_h)
    return range(peak - half + 1, peak + half + 1)


def perturbation_steps(mapped: list[tuple[int, float]], block_hours: float,
                       leads: tuple[int, ...] = LEADS_H) -> dict[int, int]:
    """Nominal lead (h, ``leads``) -> step of its mapped state, from ar_landfall.peak_map_steps' (step, lead) list:
    the state whose lead lies within one block ([h, h + block_hours)) of the nominal lead."""
    out = {h: k for h in leads for k, lead in mapped if k > 0 and h <= lead < h + block_hours}
    if len(out) != len(leads):
        raise ValueError(f"leads {sorted(set(leads) - set(out))} h have no mapped state in {mapped}")
    return out


def correlation(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> float:
    """Pearson correlation of two fields over the cells ``where``."""
    return float(np.corrcoef(np.asarray(a)[where].ravel(), np.asarray(b)[where].ravel())[0, 1])


def task(index: int) -> tuple[str, int, str]:
    """(case, lead h, slab) of stage-B array task ``index``: cases x case_leads x slabs, slab fastest."""
    tasks = [(c, h, s) for c in CASES for h in case_leads(c) for s in SLABS]
    if not 0 <= index < len(tasks):
        raise IndexError(f"task {index} outside 0-{len(tasks) - 1}")
    return tasks[index]


def field_steps(start: int, stop: int, step_h: int) -> list[int]:
    """Steps in [start, stop] whose end, (k + 1) * step_h h after the run's start, is a multiple of
    FIELD_INTERVAL_H: the same clock times for every lead."""
    return [k for k in range(start, stop + 1) if (k + 1) * step_h % FIELD_INTERVAL_H == 0]


def interfaces(dz: np.ndarray) -> np.ndarray:
    """Layer bottom depths (m), surface first, from the layer thicknesses (surface first)."""
    return np.cumsum(np.asarray(dz, float))


def slab_layers(dz: np.ndarray, layer_depth: np.ndarray, depth: float) -> tuple[int, float]:
    """(number of layers, bottom interface in m) of the slab of every layer whose centre is <= ``depth``, surface
    first (run_ar_peak's temperature_upper rule)."""
    n = int(np.count_nonzero(np.asarray(layer_depth) <= depth))
    if n == 0:
        raise ValueError(f"no layer centre lies above {depth} m")
    return n, float(interfaces(dz)[n - 1])


TROPICS_LAT = 15.0   # "the tropics should be equatorward of 15 latitude" (user, 2026-12-06)
BANDS = ("global", "tropics", "extratropics")


def smooth(density: np.ndarray, keep: np.ndarray, area: np.ndarray, lon: np.ndarray, lat: np.ndarray,
           sigma_rad: float, chunk: int = 2048) -> np.ndarray:
    """``density`` (lon, lat, layer) smoothed layer by layer over its ``keep`` cells with a Gaussian of great-circle
    distance (standard deviation ``sigma_rad`` radians of arc), weighted by cell ``area`` and normalized over the
    kept cells, so a constant stays constant up to the coast and the region's edge; zero elsewhere. ``chunk`` rows
    of the distance matrix at a time (the global ocean has ~37 000 wet cells per layer)."""
    y, x = np.deg2rad(lat)[None, :], np.deg2rad(lon)[:, None]
    xyz = np.stack(np.broadcast_arrays(np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)), -1)
    out = np.zeros(density.shape)
    for k in range(density.shape[-1]):
        m = keep[..., k]
        if m.any():
            p, a, d, s = xyz[m], area[m], density[..., k][m], np.zeros(int(m.sum()))
            for i in range(0, s.size, chunk):
                w = np.exp(-0.5 * (np.arccos(np.clip(p[i:i + chunk] @ p.T, -1.0, 1.0)) / sigma_rad) ** 2) * a
                s[i:i + chunk] = (w @ d) / w.sum(axis=1)
            out[..., k][m] = s
    return out


def band_pattern(gradient: np.ndarray, area: np.ndarray, dz: np.ndarray, wet: np.ndarray, n_layers: int,
                 lon: np.ndarray, lat: np.ndarray, sigma_rad: float, band: str) -> np.ndarray:
    """Pattern of a slab from the sensitivity per unit volume smoothed over the whole wet ocean (``smooth``) and
    scaled to a unit maximum over the whole ocean, then kept on ``band``: "global", "tropics" (|lat| <=
    TROPICS_LAT) or "extratropics" (the rest). The tropical and extratropical patterns are the two parts of the
    global one, with its scaling (user, 2026-12-07: regional attribution, no rescaling per band), so their
    predictions add up to the global one and an amplitude a means the same perturbation in the three runs."""
    keep = wet.copy()
    keep[..., n_layers:] = False
    density = smooth(np.where(keep, gradient / (area[..., None] * dz[None, None, :]), 0.0), keep, area, lon, lat,
                     sigma_rad)
    peak = np.abs(density).max()
    tropics = np.abs(lat) <= TROPICS_LAT
    rows = dict(zip(BANDS, (np.ones(lat.size, bool), tropics, ~tropics)))[band]
    density = np.where(rows[None, :, None], density, 0.0)
    if not np.abs(density).max() > 0:
        raise ValueError(f"the smoothed gradient is zero on the {band} slab")
    return density / peak


def pattern(gradient: np.ndarray, area: np.ndarray, dz: np.ndarray, wet: np.ndarray, region: np.ndarray,
            n_layers: int, amplitude: float, lon: np.ndarray | None = None, lat: np.ndarray | None = None,
            sigma_rad: float | None = None) -> np.ndarray:
    """The perturbation a * g_hat of a slab, (lon, lat, layer) like ``gradient``, zero below the slab.

    With ``sigma_rad`` (and ``lon``, ``lat`` in degrees) the density is smoothed first (``smooth``): the large-scale
    part of the sensitivity, for the smoothed-pattern test (user, 2026-12-06); dJ_pred stays <g, pattern>.

    g_hat = (dJ/dT_k / (A dz_k)) / max|...| on wet cells of ``region`` in the top ``n_layers``: the sensitivity per
    unit volume, i.e. the steepest-ascent direction under the volume-weighted norm sum dT^2 A dz (heat-content
    norm; a per-cell gradient scales with the cell's volume, LESSONS_LEARNED.md 2026-10-30). max |dT| = amplitude.
    """
    density = gradient / (area[..., None] * dz[None, None, :])
    keep = wet & region[..., None]
    keep[..., n_layers:] = False
    density = np.where(keep, density, 0.0)
    if sigma_rad is not None:
        density = smooth(density, keep, area, lon, lat, sigma_rad)
    peak = np.abs(density).max()
    if not peak > 0:
        raise ValueError("the gradient is zero on the slab")
    return amplitude * density / peak


def predicted(gradient: np.ndarray, delta: np.ndarray) -> float:
    """dJ_pred = <dJ/dT, dT>: the recorded gradient is per cell (summed over Veros' time levels), so the plain sum."""
    return float(np.sum(gradient * delta))


def write_stage_a(out_dir: pathlib.Path, case: str, peak_h: float, step_h: float, at: dict[int, int],
                  gradients: dict[int, np.ndarray], hourly: np.ndarray, weights: np.ndarray, J_sweep: float,
                  carry_bytes: dict[int, int], area: np.ndarray, dz: np.ndarray, wet: np.ndarray, lon: np.ndarray,
                  lat: np.ndarray, layer_depth: np.ndarray, extent: list) -> dict:
    """Stage A's products from one job's forecast and gradient: ``out_dir``/A_gradient.npz and A_summary.json, as
    fpv_gradient.py writes them (its steps 3-4, without the comparison against another job's gradient), for
    run_ar_peak.py's lead144 runs, whose own sweep supplies the gradient (user, 2026-11-16: one sweep per case).

    ``at``: perturbation step -> nominal lead (h). ``gradients[k]``: dJ/dT at step k, (lon, lat, upper layers), with
    ``dz``, ``layer_depth`` and ``wet`` on those layers; ``hourly`` and ``weights`` run to peak + 12 h; ``extent``
    (west, east, south, north) bounds the patterns. Returns the summary.
    """
    slab = {name: slab_layers(dz, layer_depth, depth) for name, depth in SLABS.items()}
    west, east, south, north = extent
    region = ((lon % 360.0 >= west) & (lon % 360.0 <= east))[:, None] & ((lat >= south) & (lat <= north))[None, :]
    arrays, leads = {}, {}
    for k, h in sorted(at.items(), reverse=True):
        lead = dict(step=k, lead_h=peak_h - k * step_h)
        arrays[f"gradient_{h}"] = gradients[k]
        for name, (n, _) in slab.items():
            unit = pattern(gradients[k], area, dz, wet, region, n, 1.0)
            arrays[f"pattern_{h}_{name}"] = unit.astype(np.float32)
            lead[f"dJ_pred_per_K_{name}"] = predicted(gradients[k], unit)
        leads[h] = lead
    J_forecast = float(np.dot(weights, hourly))
    summary = dict(case=case, job=os.environ.get("SLURM_JOB_ID"), peak_hour=peak_h, last_step=weights.size - 1,
                   J_forecast=J_forecast, J_sweep=J_sweep, sweep_vs_forecast=(J_sweep - J_forecast) / J_forecast,
                   slabs={n: dict(layers=s[0], bottom_m=s[1]) for n, s in slab.items()}, carry_bytes=carry_bytes,
                   leads=leads)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "A_gradient.npz", summary=np.array(json.dumps(summary)), area=area, dz=dz, wet=wet,
             region=region, lon_ocn=lon, lat_ocn=lat, layer_depth=layer_depth, hourly_J=hourly, weights=weights,
             **arrays)
    (out_dir / "A_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def ladder_metrics(J0: float, J_plus: float, J_minus: float, dJ_pred: float) -> dict:
    """Antisymmetric (linear-order) and symmetric (second-order) parts of a +/- pair, and their ratios.

    dJ_A = (J+ - J-)/2, dJ_S = (J+ + J-)/2 - J0; rho = dJ_A / dJ_pred; eta = |dJ_S| / |dJ_A|. For J smooth in a,
    dJ_A = a g.h + O(a^3) and dJ_S = a^2 h.H.h / 2 + O(a^4).
    """
    dA = 0.5 * (J_plus - J_minus)
    dS = 0.5 * (J_plus + J_minus) - J0
    return dict(dJ_plus=J_plus - J0, dJ_minus=J_minus - J0, dJ_A=dA, dJ_S=dS, dJ_pred=dJ_pred,
                rho=dA / dJ_pred if dJ_pred else np.nan, eta=abs(dS) / abs(dA) if dA else np.nan)


def scaling_slope(amplitudes, dJ_A) -> float:
    """Least-squares slope of log|dJ_A| against log a; 1 in the linear range."""
    return float(np.polyfit(np.log(np.asarray(amplitudes, float)), np.log(np.abs(np.asarray(dJ_A, float))), 1)[0])


def interp_log_p(field: np.ndarray, sigma: np.ndarray, surface_pressure: np.ndarray, p_target: float) -> np.ndarray:
    """(lev, ...) field on sigma levels -> one pressure level, linear in ln p; NaN where p_target lies outside the
    column's sigma levels (below the lowest centre or above the highest). p = sigma * p_s; sigma increasing."""
    lnp = np.log(np.asarray(sigma)[:, None, None] * surface_pressure[None])      # (lev, lon, lat), increasing
    x = np.log(p_target)
    k = np.clip((lnp < x).sum(0), 1, sigma.size - 1)                             # lnp[k-1] < x <= lnp[k]
    lo = np.take_along_axis(lnp, (k - 1)[None], 0)[0]
    hi = np.take_along_axis(lnp, k[None], 0)[0]
    f_lo = np.take_along_axis(field, (k - 1)[None], 0)[0]
    f_hi = np.take_along_axis(field, k[None], 0)[0]
    w = (x - lo) / (hi - lo)
    out = f_lo + w * (f_hi - f_lo)
    return np.where((x >= lnp[0]) & (x <= lnp[-1]), out, np.nan)


def interp_log_p_tl(field: np.ndarray, d_field: np.ndarray, sigma: np.ndarray, surface_pressure: np.ndarray,
                    d_surface_pressure: np.ndarray, p_target: float) -> np.ndarray:
    """Tangent of interp_log_p at (field, surface_pressure) along (d_field, d_surface_pressure): the TLM's change on
    a pressure level. ln p = ln sigma + ln p_s, so the bracket and hi - lo are fixed and only w moves:
    dw = -d(ln p_s) / (hi - lo). Exact away from the bracket switches (a measure-zero set)."""
    lnp = np.log(np.asarray(sigma)[:, None, None] * surface_pressure[None])
    x = np.log(p_target)
    k = np.clip((lnp < x).sum(0), 1, sigma.size - 1)
    pick = lambda a, i: np.take_along_axis(a, i[None], 0)[0]  # noqa: E731
    lo, hi = pick(lnp, k - 1), pick(lnp, k)
    f_lo, f_hi, d_lo, d_hi = pick(field, k - 1), pick(field, k), pick(d_field, k - 1), pick(d_field, k)
    w = (x - lo) / (hi - lo)
    dw = -(d_surface_pressure / surface_pressure) / (hi - lo)
    out = d_lo + w * (d_hi - d_lo) + dw * (f_hi - f_lo)
    return np.where((x >= lnp[0]) & (x <= lnp[-1]), out, np.nan)


# ---------------- carries: save, load, leaf groups (need JAX) ----------------

def leaf_names(tree) -> list[str]:
    """'/'-joined key paths of a pytree's leaves, in jax.tree flatten order."""
    import jax

    return ["/".join(str(getattr(k, "key", getattr(k, "name", getattr(k, "idx", k)))) for k in path)
            for path, _ in jax.tree_util.tree_flatten_with_path(tree)[0]]


def save_carry(path: pathlib.Path, carry) -> int:
    """Write a carry's leaves (host copies, dtype kept) to ``path`` (.npz); returns the bytes written."""
    import jax

    leaves = [np.asarray(x) for x in jax.device_get(jax.tree.leaves(carry))]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, *leaves)
    return int(sum(x.nbytes for x in leaves))


def load_carry(path: pathlib.Path, template):
    """A carry with ``template``'s structure and the leaves saved in ``path``; refuses any shape or dtype mismatch."""
    import jax

    leaves, treedef = jax.tree.flatten(template)
    with np.load(path) as z:
        saved = [z[f"arr_{i}"] for i in range(len(z.files))]
    if len(saved) != len(leaves):
        raise ValueError(f"{path}: {len(saved)} leaves saved, template has {len(leaves)}")
    for i, (s, t) in enumerate(zip(saved, leaves)):
        if s.shape != np.shape(t) or s.dtype != np.asarray(t).dtype:
            raise ValueError(f"{path}: leaf {i} is {s.shape} {s.dtype}, template {np.shape(t)} {np.asarray(t).dtype}")
    return jax.tree.unflatten(treedef, [jax.numpy.asarray(s) for s in saved])


def partition(names: list[str], products: list[float], groups: dict[str, str]) -> dict[str, float]:
    """Sum per-leaf inner products <g, dx> into groups: a leaf goes to the first group whose substring its name
    contains (``groups``: label -> substring, in order), else to 'other'. The groups sum to the total."""
    out = dict.fromkeys(list(groups) + ["other"], 0.0)
    for name, value in zip(names, products):
        out[next((label for label, key in groups.items() if key in name), "other")] += float(value)
    return out
