"""Shared helpers of the peak-centred AR suites (JCM-Veros and SamudrACE): the coast finder, the AR peak in a
search window, the 500 km cost mask, the cost's time weights and map leads, and the region of a latitude.

The fixed-box landfall analysis of the 3-degree suite (this file's former main, output/ar_cases/landfall) was
removed on 2026-11-05 with that suite; its results are in git history (LESSONS_LEARNED.md 2026-10-28).
"""

import numpy as np

from t255_common import AR_REGIONS

R_EARTH = 6.371e6        # m (upstream/jax-gcm/jcm/constants.py:43)
# The North American Pacific coast from Baja California (25N, ~112W) to Haida Gwaii / the Alaska panhandle (55N,
# ~133W): every coast row lies within 220-250E, west of which there is no land at these latitudes but the coast.
COAST_LAT = (25.0, 55.0)
COAST_LON = (220.0, 250.0)
LAND = 0.5               # land-fraction threshold of a land cell (the same 0.5 as the suite's land masks)
IVT_AR = 250.0           # kg m-1 s-1, the AR threshold of Rutz et al. (2014) and the lower bound of the Ralph et al.
                         # (2019) AR scale [citations to be inserted]
MASK_RADIUS_KM = 500.0   # the peak-centred cost's radius (user, 2026-10-28: "within an X km radius, maybe 500km")


def find_coast(land: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coast rows (lat indices) and, per row, the lon index of the ocean cell west of the first land cell east of
    COAST_LON[0]. ``land`` is (lon, lat)."""
    rows = np.flatnonzero((lat >= COAST_LAT[0]) & (lat <= COAST_LAT[1]))
    cols = np.flatnonzero(((lon % 360) >= COAST_LON[0]) & ((lon % 360) <= COAST_LON[1]))
    is_land = land[np.ix_(cols, rows)] >= LAND
    assert is_land.any(0).all(), "a coast row has no land in COAST_LON"
    first = is_land.argmax(0)
    assert (first > 0).all(), "a coast row starts on land: COAST_LON[0] is not offshore"
    return rows, cols[first - 1]


def window_peak(ivt: np.ndarray, rel_h: np.ndarray, search: tuple[float, float],
                accept: tuple[float, float]) -> tuple[float, int, float] | None:
    """Peak-centred cost (TODO.md item 2): (hour, coast-row position, |IVT|) of the largest landfall |IVT| of
    ``ivt`` (time, coast row) over the samples with ``rel_h`` in (search[0], search[1]] (hours from the forecast
    start), or None unless that maximum lies in (accept[0], accept[1]]. Used by the ERA5 start selection
    (rank_ar_peaks_era5.py), the JCM run and the SamudrACE selection, so all find the peak alike."""
    sel = np.flatnonzero((rel_h > search[0]) & (rel_h <= search[1]))
    t, r = np.unravel_index(np.argmax(ivt[sel]), (sel.size, ivt.shape[1]))
    h = float(rel_h[sel[t]])
    return (h, int(r), float(ivt[sel[t], r])) if accept[0] < h <= accept[1] else None


def peak_mask(lat0: float, lon0: float, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """(lon, lat) mask of the cells within MASK_RADIUS_KM (great circle) of (lat0, lon0): the peak-centred cost's
    region (TODO.md item 2), shared by the JCM run and the SamudrACE selection."""
    p0, p, dl = np.radians(lat0), np.radians(lat)[None, :], np.radians(np.asarray(lon) - lon0)[:, None]
    cosd = np.clip(np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(dl), -1.0, 1.0)
    return R_EARTH * np.arccos(cosd) <= 1e3 * MASK_RADIUS_KM


HALF_WINDOW_H = 12.0     # the cost averages peak +/- 12 h (user, 2026-10-28)
# Mapped leads before the peak: the suites' 1, 2, 3, 5, 10 and 15 days (t255_common.MAP_LEAD_HOURS) and 7 days; those
# longer than the peak's own lead are dropped (JCM: 10 and 15 days), the initial state is always mapped (user,
# 2026-10-28: "show as many of the lead times plots as are valid").
PEAK_MAP_LEADS_H = (24, 48, 72, 120, 168, 240, 360)


def peak_window_weights(peak_h: float, step_h: int, n_steps: int) -> np.ndarray:
    """Equal weights, summing to 1, on the steps whose end (k + 1) * step_h lies in (peak - 12 h, peak + 12 h]."""
    end = (np.arange(n_steps) + 1) * step_h
    on = (end > peak_h - HALF_WINDOW_H) & (end <= peak_h + HALF_WINDOW_H)
    if end[-1] < peak_h + HALF_WINDOW_H:
        raise ValueError(f"peak {peak_h} h + {HALF_WINDOW_H:g} h runs past the end of the run ({end[-1]} h)")
    return on / on.sum()


def peak_map_steps(peak_h: float, step_h: int, block: int) -> list[tuple[int, float]]:
    """(step, lead before the peak in h) of each mapped state, lead growing: for each PEAK_MAP_LEADS_H shorter than
    the peak's lead, the latest state on the block grid (sensitivities exist every ``block`` steps) at least that
    long before the peak; then the initial state."""
    out = []
    for h in PEAK_MAP_LEADS_H:
        k = int((peak_h - h) // (step_h * block)) * block
        if k > 0 and all(k != s for s, _ in out):
            out.append((k, peak_h - k * step_h))
    return out + [(0, float(peak_h))]


def flux_state_increment(surface_pressure, dsigma: float, seconds: float, grav: float, cpd: float,
                         latent_heat: float) -> tuple:
    """Lowest-level (dT in K, dq in kg/kg) per W m-2 of sensible and of latent heat flux held for ``seconds``.

    SPEEDY applies the surface fluxes as tendencies of its lowest level only: dT/dt = SHF g / (c_p dsigma p_s) and
    dq/dt = E g / (dsigma p_s), with LHF = L_v E (upstream/jax-gcm/jcm/physics/surface/speedy_surface_flux.py:507-516;
    grdsig, grdscp: jcm/physics/speedy/speedy_coords.py:163-164). ``surface_pressure`` in Pa, ``dsigma`` the lowest
    layer's sigma thickness; test_surface_flux_factors.py checks this against jcm's own factors.
    """
    layer_mass = dsigma * surface_pressure / grav    # kg m-2
    return seconds / (cpd * layer_mass), seconds / (latent_heat * layer_mass)


def region_of(lat: float) -> str:
    for name, boxes in AR_REGIONS.items():
        if boxes["land"]["lat"][0] <= lat <= boxes["land"]["lat"][1]:
            return name
    north = max(b["land"]["lat"][1] for b in AR_REGIONS.values())
    return "north" if lat > north else "south"
