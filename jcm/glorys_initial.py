"""GLORYS12V1 ocean initial state on the one-degree Veros grid (local to this experiment; JEM is unchanged).

The ocean is started from the GLORYS12V1 reanalysis (CMEMS ``GLOBAL_MULTIYEAR_PHY_001_030``,
1/12 degree, 50 z-levels) instead of the Levitus annual mean with ERA5's SST blended into a fixed
50 m mixed layer (``global_latlon.blend_observed_sst``). Two halves:

* :func:`regrid_to_veros` (NumPy only; run by ``prefetch_02_t255_data.py``): GLORYS fields at
  their native points -> area averages over one-degree boxes centred on Veros' T, U or V points
  -> linear interpolation in depth onto the Veros layer centres -> nearest-column fill wherever
  GLORYS has no water.
* :func:`with_initial_state` (run by the model set-up): a subclass of JEM's
  ``global_latlon_setup`` class whose ``set_initial_conditions`` writes the prefetched fields.
  Veros derives density, N^2 and enthalpy from T and S right after ``set_initial_conditions``
  (``veros/veros.py:221-222``, ``numerics.calc_initial_conditions``), so this is the one place a
  new initial T/S stays consistent with the rest of the state.

Veros' staggering (``veros/variables.py:70-72``; ``veros/core/numerics.py:9-22``,
``u_centered_grid``, which puts each U/V point midway between two T points): u is at
(xu, yt) with xu = xt + dlon/2, the east face of a T cell; v at (xt, yu) with yu = yt + dlat/2.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
from scipy import ndimage

# CMEMS GLOBAL_MULTIYEAR_PHY_001_030 daily means. The reanalysis proper ("my") ends some time
# before present; later dates are in its interim extension ("myint"), produced the same way
# (CMEMS-GLO-QUID-001-030, revision 1.6: "interim production"). The prefetch takes the first
# dataset whose time axis covers the requested days. Dataset ids: CMEMS help article
# "Using the Copernicus Marine Toolbox Python API in R" (my); the myint id is to be confirmed
# with `copernicusmarine describe` -- the prefetch fails with that advice if it does not exist.
GLORYS_DATASETS = ("cmems_mod_glo_phy_my_0.083deg_P1D-m", "cmems_mod_glo_phy_myint_0.083deg_P1D-m")
# Variable names in those datasets (CMEMS-PUM-001-030 product user manual): potential temperature
# (degC), practical salinity (1e-3), eastward and northward velocity (m/s).
GLORYS_VARIABLES = {"temperature": "thetao", "salinity": "so", "u": "uo", "v": "vo"}
# Where each field lives on the Veros grid (module docstring).
STAGGER = {"temperature": "T", "salinity": "T", "u": "U", "v": "V"}
# Two-dimensional fields, on T points: sea surface height above the geoid (m; CMEMS-PUM-001-030), for the
# glorys_tsuv_ssh start (user, 2026-10-30).
GLORYS_SURFACE_VARIABLES = {"ssh": "zos"}
# GLORYS12V1 is a 1/12-degree grid with points at multiples of 1/12 degree (CMEMS-PUM-001-030; the "0.083deg"
# in the dataset ids above).
GLORYS_POINTS_PER_DEGREE = 12


def snap_axis(stored: np.ndarray, points_per_degree: int = GLORYS_POINTS_PER_DEGREE) -> np.ndarray:
    """The exact float64 coordinates of an axis stored at reduced precision.

    CMEMS stores GLORYS longitude and latitude as float32 (read 2026-10-16), so the stored 1/12-degree
    steps differ from 1/12 by up to ~1e-5 degree, which :func:`cell_bounds` rightly rejects as non-uniform.
    Each value is rounded to the nearest multiple of 1/points_per_degree; a value further from it than
    one unit in the last place of its stored dtype is not a rounded grid point, and is refused.
    """
    stored = np.asarray(stored)
    values = stored.astype(float)
    snapped = np.round(values * points_per_degree) / points_per_degree
    tolerance = np.spacing(np.abs(stored).max()).astype(float) if np.issubdtype(stored.dtype, np.floating) else 0.0
    error = np.abs(values - snapped).max()
    if error > tolerance:
        raise ValueError(f"axis is not on a 1/{points_per_degree}-degree grid: off by {error:.3g} "
                         f"> {tolerance:.3g} ({stored.dtype} resolution)")
    return snapped


def cell_bounds(centres: np.ndarray) -> np.ndarray:
    """Bounds of cells centred on a uniform 1-D axis: midpoints, and half a step beyond each end."""
    centres = np.asarray(centres, dtype=float)
    steps = np.diff(centres)
    if not np.allclose(steps, steps[0], rtol=0.0, atol=1e-6 * abs(steps[0])):
        raise ValueError("axis is not uniform")
    half = steps[0] / 2
    return np.concatenate([centres - half, centres[-1:] + half])


def overlap_matrix(dst_bounds: np.ndarray, src_bounds: np.ndarray, *, period: float | None = None,
                   measure=lambda x: x) -> np.ndarray:
    """``W[i, j]`` = measure of the overlap of destination cell ``i`` with source cell ``j``.

    ``measure`` maps a coordinate to the quantity whose differences are the cell sizes: the
    identity for longitude, sin(latitude) for latitude, since the area of a lat-lon cell is
    R^2 * dlon * d(sin lat). With ``period`` (360 for longitude) the source cells are also
    compared shifted by +/- one period, so the two axes may start at different longitudes.
    """
    d0, d1 = dst_bounds[:-1, None], dst_bounds[1:, None]
    weights = np.zeros((d0.size, src_bounds.size - 1))
    for shift in ((-period, 0.0, period) if period else (0.0,)):
        s0, s1 = src_bounds[None, :-1] + shift, src_bounds[None, 1:] + shift
        lo, hi = np.maximum(d0, s0), np.minimum(d1, s1)
        weights += np.where(hi > lo, measure(hi) - measure(lo), 0.0)
    return weights


def sin_degrees(latitude):
    return np.sin(np.radians(np.clip(latitude, -90.0, 90.0)))


@dataclasses.dataclass(frozen=True)
class BoxAverage:
    """Area averages of a source lat-lon grid over destination lat-lon boxes (separable weights)."""
    lon_weights: np.ndarray   # (dst lon, src lon), degrees of longitude
    lat_weights: np.ndarray   # (dst lat, src lat), difference of sin(latitude)

    @classmethod
    def build(cls, src_lon, src_lat, dst_lon, dst_lat) -> "BoxAverage":
        return cls(overlap_matrix(cell_bounds(dst_lon), cell_bounds(src_lon), period=360.0),
                   overlap_matrix(cell_bounds(dst_lat), cell_bounds(src_lat), measure=sin_degrees))

    def __call__(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Average ``(..., src lat, src lon)`` over the wet (finite) source area of each box.

        Returns the average, NaN where a box holds no water, and the wet fraction of each box,
        both ``(..., dst lon, dst lat)``. Averaging over the wet part only is right for an
        intensive quantity (T, S, velocity): a coastal box gets the mean of its water.
        """
        wet = np.isfinite(field)
        filled = np.where(wet, field, 0.0)
        # sum_jk  Wlat[b, j] * f[j, k] * Wlon[a, k]  ->  (..., a = dst lon, b = dst lat)
        total = np.einsum("bj,...jk,ak->...ab", self.lat_weights, filled, self.lon_weights, optimize=True)
        area = np.einsum("bj,...jk,ak->...ab", self.lat_weights, wet.astype(float), self.lon_weights, optimize=True)
        full = self.lon_weights.sum(1)[:, None] * self.lat_weights.sum(1)[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(area > 0, total / area, np.nan), area / full


def interpolate_depth(field: np.ndarray, source_depth: np.ndarray, target_depth: np.ndarray) -> np.ndarray:
    """Linear interpolation of ``(..., nz_source)`` columns onto ``target_depth``; NaN marks no water.

    The same rule as JEM's Levitus columns (``global_latlon.interpolate_columns``): a target level
    above the first or below the deepest wet source level takes that level's value, so a layer that
    Veros' bathymetry makes wet but GLORYS' does not gets the value at the bottom of its own
    column. A column with no wet level stays NaN. Here dry levels are NaN rather than 0, because
    0 is a valid temperature and velocity. Vectorised: the deepest wet value is carried down first,
    after which every column shares the source depths and one set of interpolation weights.
    """
    source_depth, target_depth = np.asarray(source_depth, float), np.asarray(target_depth, float)
    if np.any(np.diff(source_depth) <= 0):
        raise ValueError("source depths must increase")
    wet = np.isfinite(field)
    # GLORYS is a z-level model: a column's wet levels are its top n levels.
    if np.any(wet[..., 1:] & ~wet[..., :-1]):
        raise ValueError("a column has water below a dry level")
    n_wet = wet.sum(-1)
    deepest = np.take_along_axis(field, np.maximum(n_wet - 1, 0)[..., None], -1)
    carried = np.where(wet, field, deepest)
    upper = np.clip(np.searchsorted(source_depth, target_depth), 1, source_depth.size - 1)
    w = np.clip((target_depth - source_depth[upper - 1]) / (source_depth[upper] - source_depth[upper - 1]), 0.0, 1.0)
    out = carried[..., upper - 1] * (1.0 - w) + carried[..., upper] * w
    return np.where(n_wet[..., None] > 0, out, np.nan)


def fill_nearest_column(field: np.ndarray, periodic_lon: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Give every all-NaN ``(lon, lat, z)`` column the values of the nearest column with data.

    "Nearest" is in grid-index distance, the rule the earlier ERA5-SST start used at the coasts
    (nearest ERA5 ocean value on the regular grid). Land columns get filled too; the Veros set-up
    multiplies by its own wet mask, so only the columns Veros calls ocean but GLORYS does not use
    the filled values. The longitude axis is treated as periodic by tiling it three times.
    Returns the filled field and the (lon, lat) mask of filled columns.
    """
    empty = ~np.isfinite(field).any(-1)
    if empty.all():
        raise ValueError("no column has data")
    nx = field.shape[0]
    tiled = np.concatenate([empty] * 3, 0) if periodic_lon else empty
    _, (ix, iy) = ndimage.distance_transform_edt(tiled, return_indices=True)
    if periodic_lon:
        ix, iy = ix[nx:2 * nx] % nx, iy[nx:2 * nx]
    return field[ix, iy], empty


def regrid_to_veros(field: np.ndarray, src_lon, src_lat, src_depth, veros_lon, veros_lat,
                    layer_centres: Sequence[float], stagger: str) -> dict[str, np.ndarray]:
    """One GLORYS field ``(depth, lat, lon)`` -> ``(veros lon, veros lat, layer)``, surface first.

    ``veros_lon``/``veros_lat`` are the T-point centres (the climatology file's ``xt``/``yt``);
    ``stagger`` is "T", "U" or "V" and shifts the boxes to the matching Veros points.
    Returns ``values`` (fully filled), ``filled`` (columns with no GLORYS water) and
    ``wet_fraction`` (GLORYS wet area fraction of each surface box).
    """
    dlon, dlat = float(np.diff(veros_lon)[0]), float(np.diff(veros_lat)[0])
    shift = {"T": (0.0, 0.0), "U": (dlon / 2, 0.0), "V": (0.0, dlat / 2)}[stagger]
    boxes = BoxAverage.build(src_lon, src_lat, np.asarray(veros_lon) + shift[0], np.asarray(veros_lat) + shift[1])
    averaged, wet_fraction = boxes(field)                               # (depth, lon, lat)
    columns = interpolate_depth(np.moveaxis(averaged, 0, -1), src_depth, np.asarray(layer_centres, float))
    values, filled = fill_nearest_column(columns)
    return dict(values=values, filled=filled, wet_fraction=wet_fraction[0])


def regrid_surface_to_veros(field: np.ndarray, src_lon, src_lat, veros_lon, veros_lat) -> dict[str, np.ndarray]:
    """One GLORYS surface field ``(lat, lon)`` -> ``(veros lon, veros lat)`` on the T points: box average over the
    wet source area and nearest-column fill, as :func:`regrid_to_veros` without the depth step."""
    averaged, wet_fraction = BoxAverage.build(src_lon, src_lat, veros_lon, veros_lat)(field)
    values, filled = fill_nearest_column(averaged[..., None])
    return dict(values=values[..., 0], filled=filled, wet_fraction=wet_fraction)


def with_initial_state(setup_class: type, temperature: np.ndarray, salinity: np.ndarray,
                       layer_centres: np.ndarray, u: np.ndarray | None = None, v: np.ndarray | None = None,
                       ssh: np.ndarray | None = None) -> type:
    """Subclass a ``global_latlon_setup`` class so the ocean starts from the given T and S (and u, v).

    ``temperature``/``salinity`` are ``(lon, lat, layer)`` on the T points, surface first, at
    ``layer_centres`` (m), which must be the setup's own T-point depths; ``u``/``v`` likewise on the
    U/V points (STAGGER), or None for Veros' default of rest. Only ``set_initial_conditions`` is
    replaced; it writes all three Veros time levels and masks to wet cells (maskT, maskU, maskV), as
    the parent's does (``global_latlon.py``, ``set_initial_conditions``). ``ssh`` ``(lon, lat)`` on the
    T points sets the free surface, psi = g ssh (veros/core/external/solve_pressure.py:181), after
    removing its area mean over Veros' wet surface: GLORYS' zos is height above the geoid, while
    Veros' linear free surface conserves volume around zero. Without it psi starts at 0 and the
    first step's solve starts from there (solve_pressure.py:30-40).
    """
    # Veros imports switch jax_enable_x64 on (veros/backend.py:34-35); deferred so the NumPy
    # half of this module (and its tests) needs none of it.
    import jax.numpy as jnp
    from veros import veros_routine
    from veros.core.operators import at, update

    temperature, salinity = np.asarray(temperature, float), np.asarray(salinity, float)
    if not (np.isfinite(temperature).all() and np.isfinite(salinity).all()):
        raise ValueError("initial temperature/salinity must be finite everywhere (fill before passing)")
    if (u is None) != (v is None):
        raise ValueError("give both u and v, or neither")
    currents = None if u is None else (np.asarray(u, float), np.asarray(v, float))
    if currents and not all(np.isfinite(c).all() and c.shape == temperature.shape for c in currents):
        raise ValueError(f"initial u/v must be finite and shaped like T {temperature.shape}")
    if ssh is not None:
        ssh = np.asarray(ssh, float)
        if not np.isfinite(ssh).all() or ssh.shape != temperature.shape[:2]:
            raise ValueError(f"initial ssh must be finite and shaped {temperature.shape[:2]}")

    class GlorysInitialSetup(setup_class):
        @veros_routine
        def set_initial_conditions(self, state):
            vs = state.variables
            depth = -np.asarray(vs.zt)[::-1]
            if depth.shape != np.shape(layer_centres) or not np.allclose(depth, layer_centres, atol=1e-6):
                raise ValueError(f"initial state is on layers {layer_centres}, Veros' T points are at {depth}")
            if temperature.shape != tuple(vs.maskT[2:-2, 2:-2, :].shape):
                raise ValueError(f"initial state shape {temperature.shape} != Veros interior {vs.maskT[2:-2, 2:-2, :].shape}")
            mask = vs.maskT[2:-2, 2:-2, :]
            initial_temperature = jnp.asarray(temperature[..., ::-1]) * mask
            initial_salinity = jnp.asarray(salinity[..., ::-1]) * mask
            for level in range(3):
                vs.temp = update(vs.temp, at[2:-2, 2:-2, :, level], initial_temperature)
                vs.salt = update(vs.salt, at[2:-2, 2:-2, :, level], initial_salinity)
            if currents:
                initial_u = jnp.asarray(currents[0][..., ::-1]) * vs.maskU[2:-2, 2:-2, :]
                initial_v = jnp.asarray(currents[1][..., ::-1]) * vs.maskV[2:-2, 2:-2, :]
                for level in range(3):
                    vs.u = update(vs.u, at[2:-2, 2:-2, :, level], initial_u)
                    vs.v = update(vs.v, at[2:-2, 2:-2, :, level], initial_v)
            if ssh is not None:
                wet = vs.maskT[2:-2, 2:-2, -1]
                area = vs.area_t[2:-2, 2:-2] * wet
                anomaly = (jnp.asarray(ssh) - jnp.sum(area * jnp.asarray(ssh)) / jnp.sum(area)) * wet
                vs.ssh = update(vs.ssh, at[2:-2, 2:-2], anomaly)
                for level in range(3):
                    vs.psi = update(vs.psi, at[2:-2, 2:-2, level], state.settings.grav * anomaly)

    return GlorysInitialSetup


def glorys_ts_setup(climatology: str, olon: np.ndarray, olat: np.ndarray, start: np.datetime64,
                    currents: bool = False, ssh: bool = False) -> type:
    """The Veros setup class of the T255 experiment, started from the prefetched GLORYS T and S.

    Reads ``$T255_GLORYS_FILE`` (``prefetch_02_t255_data.py: glorys_initial_state``) and refuses a
    file for another start or another grid. Velocity is left at rest unless ``currents``, which
    starts it from the file's GLORYS u and v too (t255_common.OCEAN_INITIAL "glorys_tsuv"); ``ssh`` sets the
    free surface from its GLORYS zos ("glorys_tsuv_ssh"; files prefetched before 2026-10-30 have none).
    """
    import os

    import xarray as xr
    from jem.components.veros.setups.global_latlon import GLOBAL_LATLON_LAYER_CENTRES, global_latlon_setup

    path = os.environ.get("T255_GLORYS_FILE")
    if not path:
        raise RuntimeError("T255_GLORYS_FILE is not set: source data_paths.sh (and run prefetch_02_t255.sbatch)")
    with xr.open_dataset(path) as ds:
        if ds.attrs.get("valid_time", "")[:10] != str(start)[:10]:
            raise ValueError(f"{path} is valid at {ds.attrs.get('valid_time')}, not {start}: re-run prefetch_02_t255.sbatch")
        if not (np.allclose(ds.xt, olon) and np.allclose(ds.yt, olat)
                and np.allclose(ds.zt, GLOBAL_LATLON_LAYER_CENTRES)):
            raise ValueError(f"{path} is not on this run's Veros grid and layers: re-run prefetch_02_t255.sbatch")
        temperature = ds.temperature.transpose("x", "y", "z").to_numpy()
        salinity = ds.salinity.transpose("x", "y", "z").to_numpy()
        layers = ds.zt.to_numpy()
        uv = dict(u=ds.u.transpose("x", "y", "z").to_numpy(), v=ds.v.transpose("x", "y", "z").to_numpy()) if currents else {}
        if ssh:
            if "ssh" not in ds:
                raise ValueError(f"{path} has no ssh (prefetched before zos was added): re-run prefetch_02_t255.sbatch")
            uv["ssh"] = ds.ssh.transpose("x", "y").to_numpy()
        print(f"ocean initial T/S: {path} ({ds.attrs.get('source')}, days {ds.attrs.get('days_averaged')})")
    # No sea_surface_temperature: the parent's Levitus columns are computed but replaced in full.
    return with_initial_state(global_latlon_setup(climatology=climatology), temperature, salinity, layers, **uv)
