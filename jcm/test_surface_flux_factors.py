"""ar_landfall.flux_state_increment against the factors SPEEDY's surface-flux term applies (jcm's own code)."""

import jcm.constants as c
import numpy as np
from jcm.physics.speedy.physical_constants import alhc as speedy_alhc   # J/g
from jcm.physics.speedy.speedy_coords import get_speedy_coords

from ar_landfall import flux_state_increment


def test_flux_state_increment_matches_speedy_tendencies():
    """One W m-2 of SHF, and of LHF, held for an hour changes the lowest level by what get_surface_fluxes' tendencies
    give (speedy_surface_flux.py:507-516): shf * grdscp / (p_s/p0) in K/s; evap * grdsig / (p_s/p0) in g/kg/s for
    evap = LHF / alhc in g m-2 s-1, converted to kg/kg (speedy_terms.py: _KG_PER_KG_TO_G_PER_KG = 1000)."""
    boundaries = np.asarray(get_speedy_coords(spectral_truncation=21).vertical.boundaries, float)   # SPEEDY L8
    dsigma = float(boundaries[-1] - boundaries[-2])
    assert boundaries[-1] == 1.0                                     # the last layer is the lowest
    grdsig = c.grav / (dsigma * c.p0)                                # speedy_coords.py:163-164
    grdscp = grdsig / c.cpd
    surface_pressure, seconds = np.array([97000.0, 101325.0]), 3600.0
    rps = c.p0 / surface_pressure
    dt_per_flux, dq_per_flux = flux_state_increment(surface_pressure, dsigma, seconds, c.grav, c.cpd, c.alhc)
    np.testing.assert_allclose(dt_per_flux, 1.0 * rps * grdscp * seconds, rtol=1e-12)
    np.testing.assert_allclose(dq_per_flux, (1.0 / speedy_alhc) * rps * grdsig * seconds / 1000.0, rtol=1e-12)
    # Magnitude: an hour of 100 W m-2 warms a ~75 hPa layer by ~0.5 K.
    assert 0.3 < 100.0 * dt_per_flux[0] < 0.7
