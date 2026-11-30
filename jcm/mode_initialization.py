"""Initialization against the forecast-clock oscillation (user, 2026-11-30: "option 1"; supporting_info/README.md, S11).

The forecasts start from ERA5 interpolated to the model with no initialization step, and every one carries a weakly
damped, zonally symmetric tropics-midlatitude oscillation of period ~19 h locked to the start. Here its initial
amplitude is estimated and removed from the initial state:

1. A preliminary forecast of FIT_HOURS from the uninitialized state; the zonal-mean (zonal wavenumber 0) spectral
   coefficients of vorticity, divergence, temperature and log surface pressure are kept at the start and after each
   coupling step.
2. Each coefficient's series is fitted by least squares with a quadratic in time (the slow evolution of the zonal-mean
   state) plus one harmonic, C cos(wt) + S sin(wt); the period is the one of PERIODS_H with the smallest residual of
   the log-surface-pressure coefficients.
3. C, the oscillation's value at t = 0 in every fitted coefficient, is subtracted from the initial state.

Only zonal wavenumber 0 is changed: it holds the oscillation (86 Pa of surface pressure at the equator against <= 15 Pa
in each of wavenumbers 1-4, S11) and evolves slowly otherwise, so the synoptic state, which is in the other
wavenumbers, stays the ERA5 analysis. Humidity is not changed (the oscillation is in the wind: S11).
"""
from __future__ import annotations

import dataclasses

import numpy as np

# Two periods of the ~19-h oscillation (S11: 18.98 h and 18.87 h): the shortest window that separates one harmonic from
# a quadratic trend with a full period to spare. PERIODS_H brackets the S11 values by +/- 3 h in 0.1-h steps.
FIT_HOURS = 38
PERIODS_H = np.arange(16.0, 22.01, 0.1)
FIELDS = ("vorticity", "divergence", "temperature_variation", "log_surface_pressure")


def harmonic_fit(hours: np.ndarray, series: np.ndarray, period_h: float) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit of ``series`` (time, n) by 1, t, t^2, cos(wt), sin(wt): (cosine coefficients (n,), i.e. the
    harmonic at t = 0, and the residual sum of squares (n,))."""
    t = np.asarray(hours, float)
    w = 2.0 * np.pi / period_h
    s = t / t.max()                                    # scaled time keeps the design matrix well conditioned
    design = np.stack([np.ones_like(t), s, s * s, np.cos(w * t), np.sin(w * t)], axis=1)
    coef, *_ = np.linalg.lstsq(design, series, rcond=None)
    resid = series - design @ coef
    return coef[3], (resid * resid).sum(0)


def best_period(hours: np.ndarray, series: np.ndarray, periods_h: np.ndarray = PERIODS_H) -> float:
    """The period with the smallest total residual of the harmonic fit to ``series`` (time, n)."""
    return float(periods_h[int(np.argmin([harmonic_fit(hours, series, p)[1].sum() for p in periods_h]))])


def zonal_mean_part(state) -> dict[str, np.ndarray]:
    """The zonal-wavenumber-0 coefficients of FIELDS: dinosaur's modal arrays are (level, m, l) with m = 0 first
    (dinosaur/spherical_harmonic.py, RealSphericalHarmonics: m = [0, +1, -1, ...])."""
    return {n: getattr(state, n)[:, 0, :] for n in FIELDS}


def remove_mode(model, step, initial=None, fit_hours: int = FIT_HOURS, coupling_hours: int = 1) -> tuple[object, dict]:
    """``initial`` (default ``model.initial``) with the oscillation's initial amplitude removed, and a record of the
    fit. ``step`` is a jitted ``carry -> (carry, ...)`` coupled step."""
    import jax
    import jax.numpy as jnp

    initial = model.initial if initial is None else initial
    carry = initial
    state0 = carry.components["atm"]["state"]
    # m = 0 is the zonal mean: a state holding only those coefficients must be uniform in longitude
    only = jnp.zeros_like(state0.log_surface_pressure).at[:, 0, :].set(state0.log_surface_pressure[:, 0, :])
    nodal = np.asarray(model.coords.horizontal.to_nodal(only))[0]
    if not np.allclose(nodal, nodal[:1], rtol=0, atol=1e-10 * np.abs(nodal).max()):
        raise ValueError("modal index 0 of the second-to-last axis is not zonal wavenumber 0")

    series = [jax.device_get(zonal_mean_part(state0))]
    for _ in range(fit_hours // coupling_hours):
        carry = step(carry)[0]
        series.append(jax.device_get(zonal_mean_part(carry.components["atm"]["state"])))
    hours = np.arange(len(series)) * float(coupling_hours)
    stacked = {n: np.stack([np.asarray(s[n], float) for s in series]) for n in FIELDS}
    lsp = stacked["log_surface_pressure"].reshape(len(hours), -1)
    period = best_period(hours, lsp)
    removed = {}
    for n in FIELDS:
        c, _ = harmonic_fit(hours, stacked[n].reshape(len(hours), -1), period)
        removed[n] = c.reshape(stacked[n].shape[1:])
    new_state = dataclasses.replace(state0, **{
        n: getattr(state0, n).at[:, 0, :].add(-jnp.asarray(removed[n], getattr(state0, n).dtype)) for n in FIELDS})
    atm = dict(initial.components["atm"], state=new_state)
    initial = dataclasses.replace(initial, components=dict(initial.components, atm=atm))
    # the removed zonal-mean surface pressure (Pa) by latitude, for the record: p_s d(ln p_s)
    d_lsp = jnp.zeros_like(state0.log_surface_pressure).at[:, 0, :].set(jnp.asarray(removed["log_surface_pressure"]))
    to_nodal = model.coords.horizontal.to_nodal
    ps0 = np.exp(np.asarray(to_nodal(state0.log_surface_pressure))[0])
    removed_ps = (ps0 * np.asarray(to_nodal(d_lsp))[0]).mean(0)       # (lat,), in the model's pressure unit x 1
    _, rss = harmonic_fit(hours, lsp, period)
    info = dict(period_h=period, fit_hours=float(hours[-1]), removed_ps_zonal_mean=removed_ps,
                lsp_residual_fraction=float(rss.sum() / ((lsp - lsp.mean(0)) ** 2).sum()))
    return initial, info
