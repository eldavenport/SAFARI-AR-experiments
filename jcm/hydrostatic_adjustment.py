"""Test A (user, 2026-11-30): first-order hydrostatic adjustment of the ERA5 initial surface pressure to the model
orography (LESSONS_LEARNED.md, "Forecast-clock oscillation of JCM |IVT|"; supporting_info/initial_balance_check.py).

jcm.data.era5 takes ERA5's surface pressure, which belongs to ERA5's orography, and the model uses it over its own. The
model's discrete geopotential on sigma level k, phi_model_k (from the state's T, q and the model orography), does not
depend on the surface pressure; ERA5's geopotential at the level's pressure sigma_k p_s does, with
d(phi)/d(ln p) = -R_d T_v. Asking phi_era5(sigma_k p_s') = phi_model_k to first order gives, per level,

    ln p_s' - ln p_s = (phi_era5_k - phi_model_k) / (R_d T_v,k),

and the adjustment is its mean over the lower-tropospheric levels inside ERA5's pressure range. T, u, v and q stay on
their old sigma levels (a shift of about 1 % in pressure), so this is a test of the cause, not the final method.
"""
from __future__ import annotations

import numpy as np

# Levels used: the sigma levels below 0.5, where the balance check found the zonal-mean geopotential difference uniform
# in the vertical (9-10 m at sigma 0.51-0.95, growing above; LESSONS_LEARNED.md), i.e. a surface term.
LOWER_SIGMA = 0.5
ERA5_P_RANGE = (5.0e3, 1.0e5)   # Pa; the WeatherBench2 levels span 50-1000 hPa and jcm.data.era5 clamps outside them


def log_pressure_shift(phi_era5: np.ndarray, phi_model: np.ndarray, virtual_temperature: np.ndarray,
                       surface_pressure: np.ndarray, sigma: np.ndarray, gas_constant: float) -> np.ndarray:
    """ln p_s' - ln p_s, shape of ``surface_pressure``. Level arrays are (level, ...); ``sigma`` (level,) centres.
    Points with no usable level are left unchanged."""
    s = np.asarray(sigma, float).reshape((-1,) + (1,) * np.ndim(surface_pressure))
    p = s * surface_pressure
    use = (s > LOWER_SIGMA) & (p > ERA5_P_RANGE[0]) & (p < ERA5_P_RANGE[1])
    shift = np.where(use, (phi_era5 - phi_model) / (gas_constant * virtual_temperature), 0.0)
    n = use.sum(axis=0)
    return shift.sum(axis=0) / np.maximum(n, 1)


def adjust_state(state, coords, orography: np.ndarray):
    """``state`` (jcm PhysicsState from jcm.data.era5.initial_state) with the adjusted surface pressure, and the shift."""
    import jax.numpy as jnp
    import jcm.constants as c
    from dinosaur import primitive_equations

    T, q = np.asarray(state.temperature, float), np.asarray(state.specific_humidity, float)
    ps = np.asarray(state.normalized_surface_pressure, float) * c.p0
    phi_model = np.asarray(primitive_equations.get_geopotential_on_sigma(
        T, q, nodal_orography=np.asarray(orography), sigma=coords.vertical, gravity_acceleration=c.grav,
        ideal_gas_constant=c.rd, water_vapor_gas_constant=c.rv))
    tv = T * (1.0 + (c.rv / c.rd - 1.0) * q)   # the virtual temperature get_geopotential_on_sigma uses
    shift = log_pressure_shift(np.asarray(state.geopotential, float), phi_model, tv, ps,
                               np.asarray(coords.vertical.centers), c.rd)
    new = jnp.asarray(ps * np.exp(shift) / c.p0, dtype=state.normalized_surface_pressure.dtype)
    return state.copy(normalized_surface_pressure=new), shift
