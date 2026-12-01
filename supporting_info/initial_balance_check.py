"""Diagnostic (user, 2026-11-30): how far the interpolated ERA5 initial state (jcm/era5_initial.py) is from
hydrostatic consistency with the model. Compares, on the model's sigma levels and grid,
  phi_model = the model's own discrete geopotential from the state's T, q and the model orography
              (dinosaur.primitive_equations.get_geopotential_on_sigma), with
  phi_era5  = ERA5 geopotential interpolated to the same level pressures (the state's ``geopotential``),
and prints the zonal mean of (phi_model - phi_era5) / g in metres by level and latitude. Run from jcm/ with the job
environment (PYTHONPATH=jcm).
"""
import os

import numpy as np

import jcm.constants as c
from dinosaur import primitive_equations
from jcm.data.remote import fetch
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.terrain import TerrainData

from era5_initial import initial_state
from t255_common import START

coords = get_speedy_coords(spectral_truncation=255)
terrain = TerrainData.from_coords(coords, terrain_file=fetch("bundles/t255/terrain.nc"), interpolate=True)
s = initial_state(os.environ["T255_ERA5_INITIAL_FILE"])
lat = np.degrees(np.asarray(coords.horizontal.latitudes))
sigma = np.asarray(coords.vertical.centers)
orog = np.asarray(terrain.orog)
T, q, ps = np.asarray(s.temperature, float), np.asarray(s.specific_humidity, float), np.asarray(s.normalized_surface_pressure, float) * c.p0
phi_model = np.asarray(primitive_equations.get_geopotential_on_sigma(
    T, q, nodal_orography=orog, sigma=coords.vertical, gravity_acceleration=c.grav, ideal_gas_constant=c.rd,
    water_vapor_gas_constant=c.rv))
phi_era5 = np.asarray(s.geopotential, float)
print("START", START, "shapes", T.shape, "sigma centres", np.round(sigma, 3))
print("phi_era5 range (m)", phi_era5.min() / c.grav, phi_era5.max() / c.grav, " phi_model range (m)", phi_model.min() / c.grav, phi_model.max() / c.grav)
d = (phi_model - phi_era5) / c.grav                         # (lev, lon, lat) metres
p = sigma[:, None, None] * ps[None]
d = np.where((p < 1.0e5) & (p > 1.0e2), d, np.nan)         # ERA5 levels span 1-1000 hPa; outside it is clamped
zm = np.nanmean(d, axis=1)                                  # (lev, lat)
rows = [int(np.abs(lat - L).argmin()) for L in range(-80, 81, 10)]
print("zonal mean of (phi_model - phi_era5) / g, metres; rows = level (sigma), columns = latitude")
print("sigma   " + " ".join(f"{lat[r]:7.0f}" for r in rows))
for k in range(len(sigma)):
    print(f"{sigma[k]:5.3f}   " + " ".join(f"{zm[k, r]:7.1f}" for r in rows))
print("rms over the globe of the zonal mean (m), by level:", np.round(np.sqrt(np.nanmean(zm ** 2, axis=1)), 1))
print("rms of the full difference (m), by level:", np.round(np.sqrt(np.nanmean(d ** 2, axis=(1, 2))), 1))
# surface: ERA5 surface pressure against the model orography. Hydrostatic height of the ERA5 1000-hPa-to-surface layer is
# not available here; report the orography the lowest-level ERA5 geopotential implies.
k = int(np.argmax(sigma))
tv = T[k] * (1 + 0.608 * q[k])
implied = (phi_era5[k] - c.rd * tv * np.log(1.0 / sigma[k])) / c.grav
diff = np.where(sigma[k] * ps < 1.0e5, implied - orog, np.nan)
print("ERA5-implied surface height minus model orography (m): zonal mean at the rows above")
print("        " + " ".join(f"{np.nanmean(diff, axis=0)[r]:7.1f}" for r in rows))
print("rms (m):", float(np.sqrt(np.nanmean(diff ** 2))), " in surface-pressure terms ~ x 12 Pa/m")
