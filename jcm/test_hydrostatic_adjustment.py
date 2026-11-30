"""log_pressure_shift on an isothermal atmosphere, where the first-order relation is exact."""
import numpy as np

from hydrostatic_adjustment import log_pressure_shift

R, T, G = 287.0, 260.0, 9.81
SIGMA = np.array([0.025, 0.095, 0.2, 0.34, 0.51, 0.685, 0.835, 0.95])   # SPEEDY's 8 level centres


def test_isothermal_shift_matches_orography_difference():
    era5_height = np.array([[0.0, 500.0, 1500.0]])      # ERA5 surface height (m) under the surface pressure given
    model_height = np.array([[0.0, 650.0, 1200.0]])     # model orography (m)
    ps = np.array([[1.0e5, 9.4e4, 8.3e4]])
    s = SIGMA[:, None, None]
    phi_era5 = G * era5_height - R * T * np.log(s)      # ERA5 geopotential at pressure sigma * ps
    phi_model = G * model_height - R * T * np.log(s)
    shift = log_pressure_shift(phi_era5, phi_model, np.full(phi_era5.shape, T), ps, SIGMA, R)
    np.testing.assert_allclose(shift, G * (era5_height - model_height) / (R * T), rtol=1e-12, atol=1e-15)


def test_levels_outside_era5_range_are_ignored():
    ps = np.array([[1.06e5]])                           # sigma 0.95 lies below 1000 hPa: clamped ERA5 values
    s = SIGMA[:, None, None]
    phi_model = -R * T * np.log(s)
    phi_era5 = phi_model + 100.0
    phi_era5[-1] += 1.0e4                               # a wrong (clamped) lowest level must not enter
    shift = log_pressure_shift(phi_era5, phi_model, np.full(phi_era5.shape, T), ps, SIGMA, R)
    np.testing.assert_allclose(shift, 100.0 / (R * T))
