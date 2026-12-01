"""The T255 SPEEDY + one-degree Veros coupled model of ``run_02_t255_veros_ar_sensitivity.py``, as a function.

:func:`build_model` repeats that script's set-up sections ("The atmosphere", "The ocean",
"Regridding, the exchange and the coupler", "The objectives") and its ``perturbed`` function
statement for statement, so a second experiment (formerly ``grad_check_t255.py``, removed 2026-10-23) runs exactly the same
model. The analysis script still has its own copy of the set-up; any change to one must be made
to the other until it is switched to this module.

Importing this module imports JEM's Veros adapter first, which puts Veros on the JAX backend
and switches ``jax_enable_x64`` on for the whole process (``veros/backend.py:34-35``).
"""

import dataclasses
import os
from collections.abc import Callable

# Importing JEM's Veros adapter first is what puts Veros on the JAX backend
# (and on the same device as everything else) before anything binds it.
from jem.components import veros_component  # noqa: F401

import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
import xarray as xr

import jcm
import jcm.constants as c
from jcm.data.remote import fetch
from jcm.forcing import ForcingData
from jcm.initial_states import era5_state
from jcm.physics.speedy.params import Parameters
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.terrain import TerrainData

from jem import Coupler
from jem.components import JCMComponent, VerosComponent
from jem.components.jcm.forcing_window import restrict_forcing_to_window
from jem.components.veros.setups.global_latlon import climatology_file, global_latlon_setup
from jem.fluxes import VerosExchange
from jem.utils.esmf_regrid import ESMFRegridder
from jem.utils.latlon_weights import (
    conservative_weights, gaussian_latitude_bounds, masked_bilinear_weights,
    regular_bounds, write_esmf_weights,
)

from glorys_initial import glorys_ts_setup
from t255_common import (
    ATMOSPHERE_DT_MINUTES, BOX, COUPLING_HOURS, DAYS, INTEGRAND_UNITS, LAND_BOX, OCEAN_INITIAL, OCEAN_INITIAL_CHOICES,
    START, in_box, start,
)

# Veros' halo: the interior of an ocean field is [2:-2, 2:-2] (run_02_t255_veros_ar_sensitivity.py, "interior").
INTERIOR = slice(2, -2)


@dataclasses.dataclass(frozen=True)
class T255Model:
    coords: object
    atm_model: object
    setup: object
    alon: np.ndarray            # atmosphere longitudes, degrees east
    alat: np.ndarray            # atmosphere (Gaussian) latitudes, degrees north
    olon: np.ndarray            # ocean T-point longitudes
    olat: np.ndarray            # ocean T-point latitudes
    ocean_mask: np.ndarray      # (olon, olat), wet surface cells
    land_fraction: np.ndarray   # (alon, alat)
    orography: np.ndarray       # (alon, alat), mean orography height (m; jcm TerrainData.orog)
    layer_depth: np.ndarray     # ocean T-point depths (m), surface first
    wet: np.ndarray             # (olon, olat, layer), wet cells, surface first
    initial: object             # the coupled carry at the start
    step: Callable              # one coupled step, carry -> (new carry, diagnostics); not jitted
    integrands: dict            # name -> (new carry, diagnostics) -> box mean (t255_common.INTEGRAND_UNITS)
    precipitation: Callable     # new carry -> precipitation (alon, alat), mm/day
    column_moisture: Callable   # diagnostics -> dict(ivt_u, ivt_v, tcwv, surface_pressure), (alon, alat)
    magnitude: Callable         # (u, v) -> |(u, v)| with a finite gradient at 0

    def perturbed(self, carry, delta):
        """Add a (lon, lat, depth) temperature perturbation, surface first, to the ocean state and its published SST.

        ``delta`` is in K on the ocean interior grid. It is added to all three of Veros' time
        levels (the initial condition sets all three), masked to wet cells, and its top layer to
        the published SST, a second carry leaf made from the top-layer temperature.
        """
        ocean = carry.components["ocn"]
        state = jax.tree.map(lambda a: a, ocean["state"])     # a copy: Veros variables are mutable
        variables = state.variables
        with variables.unlock():
            variables.temp = variables.temp.at[INTERIOR, INTERIOR, :, :].add(
                jnp.asarray(delta[..., ::-1])[..., None] * variables.maskT[INTERIOR, INTERIOR, :, None])
        derived = ocean["derived"].replace(
            sea_surface_temperature=ocean["derived"].sea_surface_temperature + delta[..., 0] * self.ocean_mask)
        return dataclasses.replace(carry, components=dict(carry.components, ocn=dict(ocean, state=state, derived=derived)))


# SPEEDY's land (jax-gcm 041820dc): "prescribed", the stl_am climatology as in every run before 2026-11-19, or
# "slab", upstream's default since that commit (land_model.f90's slab, a prognostic anomaly on the climatology;
# jcm/physics/speedy/speedy_terms.py:920-923). Prescribed by default (user, 2026-11-19: "leaving land off for
# now"): the slab costs +30 % per adjoint step (jobs 35994419 vs 35988428, LESSONS_LEARNED.md).
SPEEDY_LAND = os.environ.get("T255_SPEEDY_LAND", "prescribed")
# Test A (user, 2026-11-30): T255_PS_ADJUST=1 adjusts the ERA5 initial surface pressure hydrostatically to the model
# orography (hydrostatic_adjustment.py). Default off: the suite's runs so far use the unadjusted state.
PS_ADJUST = os.environ.get("T255_PS_ADJUST", "0") == "1"
# Test (user, 2026-11-30): T255_TOP_ERA5=<file from top_level_era5.py> replaces the clamped top level. Default off.
TOP_ERA5 = os.environ.get("T255_TOP_ERA5") or None


def _speedy_atmosphere(condensation: dict | None):
    """SPEEDY at T255 from ERA5 (notebook cell 4): (coords, model, terrain, component)."""
    coords = get_speedy_coords(spectral_truncation=255)
    terrain = TerrainData.from_coords(coords, terrain_file=fetch("bundles/t255/terrain.nc"), interpolate=True)
    parameters = None   # speedy_physics' default, Parameters.default()
    if condensation:
        default = Parameters.default()
        parameters = dataclasses.replace(default, condensation=dataclasses.replace(
            default.condensation, **{k: jnp.array(v) for k, v in condensation.items()}))
    physics = speedy_physics(parameters=parameters, land_model=SPEEDY_LAND)
    atm_model = jcm.model.Model(
        coords=coords, terrain=terrain, physics=physics, time_step=ATMOSPHERE_DT_MINUTES,
        start_time=jdt.to_datetime(START),
    )
    forcing = restrict_forcing_to_window(
        ForcingData.from_bundles(coords, surface="pd"), start, start + np.timedelta64(DAYS, "D"))
    initial = era5_state(coords, START)
    if PS_ADJUST:
        from hydrostatic_adjustment import adjust_state
        initial, shift = adjust_state(initial, coords, terrain.orog)
        print(f"hydrostatic surface-pressure adjustment: rms d(ln p_s) {np.sqrt((shift ** 2).mean()):.3e}, "
              f"zonal-mean rms {np.sqrt((shift.mean(axis=0) ** 2).mean()):.3e}", flush=True)
    if TOP_ERA5:
        from top_level_era5 import replace_top
        initial, diff = replace_top(initial, coords, TOP_ERA5)
        print("top level from ERA5 at its own pressure: rms change " + ", ".join(
            f"{n} {np.sqrt((d ** 2).mean()):.3g}" for n, d in diff.items()), flush=True)
    atm = JCMComponent(atm_model, forcing=forcing, initial_state=initial)
    return coords, atm_model, terrain, atm


# jax-gcm's T106L47 ECHAM preset (1-moment microphysics, RRTMGP; release-matrix member,
# jcm/config/configuration/t106-echam-1m.yaml) with the ERA5 initial state and ERA5 transient surface forcing of
# run_echam_t106_era5.sbatch (its header gives the source of each override).
ECHAM_CONFIGURATION = "t106-echam-1m"
# Grid and surface forcing of the ECHAM atmosphere (user, 2026-11-10: "we should do T127 ... we want something tuned").
# T106 is not an ECHAM truncation: jcm gives it an untuned blend of ECHAM's T63 and T127 parameters
# (upstream/jax-gcm/docs/source/release_notes.rst:3900-3902). ECHAM6's T127 runs on 95 levels: jcm's ECHAM
# level-dependent diffusion table has (127, 95) and no (127, 47) (jcm/diffusion.py:56-62).
# T63L47 (user, 2026-11-19: the adjoint-growth probe at T63) is ECHAM6-LR: the grid override alone selects ECHAM's
# T63 rows (jcm/physics/clouds/echam_cloud_defaults.py:84, jcm/diffusion.py:58) and keeps the 1M preset's prescribed
# land, so it differs from T106 only in resolution. (jax-gcm's own t63-echam-1m preset runs SLIM land instead.)
#   T255_ECHAM_RESOLUTION: t106 (T106L47, the default), t63 (T63L47) or t127 (T127L95).
#   T255_ECHAM_FORCING: era5 (the yearly ERA5 surface forcing and AMIP ozone of run_echam_t106_era5.sbatch; on jcm's
#     data mirror for T106 only) or pd (the preset's present-day climatological forcing and ozone, the only ones the
#     mirror has at T63 and T127). In the coupled model the SST comes from Veros either way.
ECHAM_GRIDS = {"t63": "echam_t63_l47_hybrid", "t106": "echam_t106_l47_hybrid", "t127": "echam_t127_l95_hybrid"}
ECHAM_RESOLUTION = os.environ.get("T255_ECHAM_RESOLUTION", "t106")
ECHAM_FORCING = os.environ.get("T255_ECHAM_FORCING", "era5")


def echam_atmosphere():
    """ECHAM physics in JCM (ECHAM_RESOLUTION, ECHAM_FORCING above), from ERA5 at START: (model, component).

    Built by jax-gcm's own Hydra builders (jcm.runners), as JEM's ``jem.runners.build_atmosphere`` does, so it is
    the model ``python -m jcm.main +configuration=t106-echam-1m`` runs; the forcing is cut to the run's window as
    the SPEEDY atmosphere's is.
    """
    from hydra import compose, initialize_config_module
    from jcm.runners import apply_constants_overrides, build_forcing
    from jcm.runners import build_model as build_jcm_model

    if ECHAM_RESOLUTION not in ECHAM_GRIDS or ECHAM_FORCING not in ("era5", "pd"):
        raise ValueError(f"T255_ECHAM_RESOLUTION={ECHAM_RESOLUTION!r} (choose {sorted(ECHAM_GRIDS)}), "
                         f"T255_ECHAM_FORCING={ECHAM_FORCING!r} (choose era5, pd)")
    if ECHAM_FORCING == "era5" and ECHAM_RESOLUTION != "t106":
        raise ValueError("ERA5 surface forcing and AMIP ozone are on jcm's data mirror at T106 only; use pd")
    end = start + np.timedelta64(DAYS, "D")
    years = f"[{str(start)[:4]},{str(end)[:4]}]"
    if ECHAM_FORCING == "era5":
        forcing_overrides = [
            "forcing=era5", f"forcing.years={years}", "forcing.file='hf://bundles/t106/forcing_era5/{year}.nc'",
            "forcing.ozone_file='hf://bundles/t106_l47/ozone_amip/{year}.nc'", "forcing.align=by_date_interp"]
    else:   # the preset's own from_file forcing (align wrap_year) at this grid, ozone resolved by the preset (auto)
        forcing_overrides = [f"forcing.file='hf://bundles/{ECHAM_RESOLUTION}/forcing_pd.nc'"]
    with initialize_config_module("jcm.config", version_base=None):
        cfg = compose("config", overrides=[
            f"+configuration={ECHAM_CONFIGURATION}", f"grid={ECHAM_GRIDS[ECHAM_RESOLUTION]}", "init=era5",
            *forcing_overrides, f"run.start_time={START}",
            # No MACv2 natural aerosol background (user, 2026-11-19: not needed for these studies). jax-gcm added it
            # to the echam physics on by default in #1208 (upstream/jax-gcm/jcm/config/physics/echam.yaml:43);
            # removing the term also stops the forcing loading its bundle (jcm/forcing_assembly.py:448-469), so the
            # model has the term list the earlier ECHAM runs had. The MACv2-SP anthropogenic plumes stay.
            "~physics.terms.macv2_natural_aerosol",
            # Extra Hydra overrides, space-separated (echam_nan_probe.py: the derivative-only surrogate cutoffs).
            *os.environ.get("T255_ECHAM_OVERRIDES", "").split()])
    apply_constants_overrides(cfg)
    atm_model = build_jcm_model(cfg)
    atm_model.physics.require_surface_exchange()
    forcing = restrict_forcing_to_window(build_forcing(cfg, atm_model.coords, dycore=atm_model.dycore), start, end)
    atm = JCMComponent(atm_model, forcing=forcing, initial_state=era5_state(atm_model.coords, START))
    return atm_model, atm


def _drop_unsaved_diagnostics(carry):
    """The initial carry with jax-gcm's carry-only slots removed from the atmosphere's saved-diagnostics template.

    shortcut: JEM's _diagnostics_template (upstream/jax-esm/jem/components/jcm/component.py:209) drops only
    "_sampler_state" from physics.get_empty_data, but jax-gcm dev also leaves "_post_physics_state" out of the saved
    diagnostics (jcm/model.py:550, _UNSAVED_CARRY_SLOTS), so the first coupled step changed the carry's structure
    (job 35501765_1). The slot stays in the physics carry, which the cloud schemes read; only the copy in
    derived.physics, which nothing reads, is removed. Upgrade: fix JEM's template to use jcm's own list.
    """
    from jcm.model import _UNSAVED_CARRY_SLOTS

    atm = carry.components["atm"]
    physics = {k: v for k, v in atm["derived"].physics.items() if k not in _UNSAVED_CARRY_SLOTS}
    atm = dict(atm, derived=dataclasses.replace(atm["derived"], physics=physics))
    return dataclasses.replace(carry, components=dict(carry.components, atm=atm))


def build_model(output_dir: str, ocean_initial: str = OCEAN_INITIAL, condensation: dict | None = None,
                atmosphere: str = "speedy") -> T255Model:
    """Set up the coupled model; the regridding weights are written to ``output_dir``.

    ``ocean_initial`` is one of ``t255_common.OCEAN_INITIAL_CHOICES`` (default: ``OCEAN_INITIAL``).
    ``condensation``: SPEEDY large-scale condensation parameters to override (``CondensationParameters`` field ->
    value, e.g. ``dict(rhlsc=0.85)``); None keeps jcm's defaults, the model of run_02.
    ``atmosphere``: "speedy" (SPEEDY T255L8, the model of run_02 and every FPV run) or "echam" (jax-gcm's
    ECHAM_CONFIGURATION, see :func:`echam_atmosphere`); the ocean, regridding, coupler and objectives are shared.
    """
    if ocean_initial not in OCEAN_INITIAL_CHOICES:
        raise ValueError(f"ocean_initial={ocean_initial!r}; choose from {OCEAN_INITIAL_CHOICES}")
    if atmosphere not in ("speedy", "echam"):
        raise ValueError(f"atmosphere={atmosphere!r}; choose 'speedy' or 'echam'")
    if condensation and atmosphere != "speedy":
        raise ValueError("condensation overrides are SPEEDY parameters")
    if atmosphere == "echam":
        atm_model, atm = echam_atmosphere()
        coords, terrain = atm_model.coords, atm_model.terrain
    else:
        coords, atm_model, terrain, atm = _speedy_atmosphere(condensation)
    # The one boundary condition the ocean supplies; see JCMComponent.set_exchanged_forcing.
    atm.set_exchanged_forcing(["sea_surface_temperature"])

    alat = np.degrees(np.asarray(coords.horizontal.latitudes))
    alon = np.degrees(np.asarray(coords.horizontal.longitudes))
    land_fraction = np.asarray(terrain.fmask)
    orography = np.asarray(terrain.orog)
    print(atm_model.coords.nodal_shape, f"dt = {atm_model.dt_si.to_timedelta()}")
    # ------------------------------------------------------------------
    # The ocean: one-degree Veros on the Levitus grid, started per ocean_initial (notebook cell 6)
    # ------------------------------------------------------------------
    climatology = climatology_file()
    with xr.open_dataset(climatology) as ds:
        olon, olat = ds.xt.to_numpy().astype(float), ds.yt.to_numpy().astype(float)

    if ocean_initial.startswith("glorys_"):
        # GLORYS12V1 T/S (and u/v, SSH per the choice) at the start, prefetched onto this grid (glorys_initial.py).
        setup = glorys_ts_setup(climatology, olon, olat, start, currents=ocean_initial != "glorys_ts",
                                ssh=ocean_initial == "glorys_tsuv_ssh")()
    else:   # "levitus_era5_sst": Levitus T/S with that day's ERA5 SST in the mixed layer
        if os.environ.get("T255_ERA5_SST_FILE"):
            # The same slice, saved by prefetch_02_t255_data.py, so the GPU job needs no network.
            era5 = xr.open_dataarray(os.environ["T255_ERA5_SST_FILE"]).load()
        else:
            era5 = xr.open_zarr(
                "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr",
                storage_options={"token": "anon"},
            )["sea_surface_temperature"].sel(time=start).load()   # 00 UTC on the start date
        if era5.time.values != start:
            raise ValueError(f"ERA5 SST file is for {era5.time.values}, not {start}: re-run prefetch_02_t255.sbatch")
        era5 = xr.concat([era5, era5.isel(longitude=[0]).assign_coords(longitude=[360.0])], "longitude")
        target = dict(longitude=xr.DataArray(olon % 360, dims="x"), latitude=xr.DataArray(olat, dims="y"))
        linear, nearest = era5.interp(**target), era5.interp(**target, method="nearest")
        # ERA5 is undefined over its own land; at the coasts of the Veros grid take the nearest ERA5 ocean value.
        observed_sst = (xr.where(linear.isnull(), nearest, linear) - 273.15).clip(min=-1.9).transpose("x", "y").to_numpy()

        setup = global_latlon_setup(climatology=climatology, sea_surface_temperature=observed_sst)()
    setup.setup()
    ocn = VerosComponent(setup)
    ocean_mask = np.asarray(ocn.mask_T[:, :, -1]) > 0
    layer_depth = -np.asarray(setup.state.variables.zt)[::-1]     # T-point depths, surface first
    wet = np.asarray(ocn.mask_T)[:, :, ::-1] > 0                  # surface first, like layer_depth
    print(ocn.horizontal_shape, "layers", layer_depth.size, "to", round(layer_depth[-1]), "m")

    # ------------------------------------------------------------------
    # Regridding, the exchange and the coupler (notebook cell 8)
    # ------------------------------------------------------------------
    a2o = write_esmf_weights(
        f"{output_dir}/weights_a2o_conservative.nc",
        conservative_weights(regular_bounds(alon), gaussian_latitude_bounds(alat), regular_bounds(olon), regular_bounds(olat)),
        src_lon=alon, src_lat=alat, dst_lon=olon, dst_lat=olat, method="conservative")
    o2a = write_esmf_weights(
        f"{output_dir}/weights_o2a_bilinear.nc",
        masked_bilinear_weights(olon, olat, ocean_mask, alon, alat),
        src_lon=olon, src_lat=olat, dst_lon=alon, dst_lat=alat,
        method="bilinear from wet points, nearest-wet fill", src_mask=ocean_mask)
    exchange = VerosExchange(regrid={"a2o_flux": ESMFRegridder(a2o), "o2a_state": ESMFRegridder(o2a)})

    coupler = Coupler(
        {"atm": atm, "ocn": ocn}, {"exchange": exchange},
        coupling_timestep=jdt.to_timedelta(COUPLING_HOURS, "h"),
        start_date=atm_model.start_time,
        workflow=["exchange", "atm", "ocn"],
    )
    initial = coupler.initialize()
    if atmosphere == "echam":
        initial = _drop_unsaved_diagnostics(initial)
    step = coupler.generate_step_function()
    print(repr(coupler))

    # ------------------------------------------------------------------
    # The objectives
    # ------------------------------------------------------------------
    gauss_area = np.polynomial.legendre.leggauss(alat.size)[1]
    vertical = atm_model.coords.vertical
    if atmosphere == "echam":
        # Hybrid levels: layer k spans p = a + b p_s between its interfaces, so dp_k = da_k + db_k p_s, with a in Pa
        # (jcm/dycore/dinosaur/dycore.py, "a_boundaries in Pa"; the dycore's own air mass, its _layer_dp). The
        # interfaces run top first, the order of the dynamics' level axis (as sigma's do for SPEEDY).
        a, b = np.asarray(vertical.a_boundaries, float), np.asarray(vertical.b_boundaries, float)
        if not (b[0] == 0.0 and b[-1] == 1.0):
            raise ValueError(f"hybrid interfaces are not top first: b = {b[0]} ... {b[-1]}")
        da, db = jnp.asarray(np.diff(a))[:, None, None], jnp.asarray(np.diff(b))[:, None, None]

        def layer_pressure(surface_pressure):
            return da + db * surface_pressure[None]
    else:
        sigma_thickness = jnp.asarray(vertical.layer_thickness)

        def layer_pressure(surface_pressure):
            return sigma_thickness[:, None, None] * surface_pressure[None]

    def area_weights(box, surface_fraction):
        """Normalised Gaussian-area weights over ``box``, times the land or ocean fraction of each cell."""
        w = np.broadcast_to(gauss_area[None, :], (alon.size, alat.size)) * in_box(box, alon, alat) * surface_fraction
        return jnp.asarray(w / w.sum())

    ocean_box_weight = area_weights(BOX, 1.0 - land_fraction)
    land_box_weight = area_weights(LAND_BOX, land_fraction)

    def column_moisture(diagnostics):
        """IVT components and column water vapour (kg m-1 s-1, kg m-2) and surface pressure (Pa); sigma layers hold
        mass dsigma * p_s / g per unit area (notebook cell 12; run_02's column_moisture)."""
        dynamics = diagnostics["atm"].dynamics
        surface_pressure = jnp.squeeze(dynamics.normalized_surface_pressure) * c.p0
        mass = layer_pressure(surface_pressure) / c.grav
        q = jnp.squeeze(dynamics.specific_humidity)
        return dict(ivt_u=(mass * q * jnp.squeeze(dynamics.u_wind)).sum(0),
                    ivt_v=(mass * q * jnp.squeeze(dynamics.v_wind)).sum(0),
                    tcwv=(mass * q).sum(0), surface_pressure=surface_pressure)

    def magnitude(u, v):
        # |(u, v)| with a finite gradient where u = v = 0 (sqrt'(0) is infinite):
        # the inner where only replaces the argument of the branch that is discarded.
        m2 = u * u + v * v
        positive = m2 > 0
        return jnp.where(positive, jnp.sqrt(jnp.where(positive, m2, 1.0)), 0.0)

    def precipitation(new_carry):
        return 86400.0 * new_carry.components["atm"]["derived"].precipitation   # kg m-2 s-1 -> mm/day

    integrands = {
        "precip_ocean": lambda new, diagnostics: jnp.sum(ocean_box_weight * precipitation(new)),
        "precip_land": lambda new, diagnostics: jnp.sum(land_box_weight * precipitation(new)),
        "ivt_ocean": lambda new, diagnostics: jnp.sum(
            ocean_box_weight * magnitude(*(column_moisture(diagnostics)[k] for k in ("ivt_u", "ivt_v")))),
    }
    if set(integrands) != set(INTEGRAND_UNITS):
        raise ValueError(f"integrands {sorted(integrands)} differ from t255_common's {sorted(INTEGRAND_UNITS)}")

    return T255Model(coords=coords, atm_model=atm_model, setup=setup, alon=alon, alat=alat, olon=olon, olat=olat,
                     ocean_mask=ocean_mask, land_fraction=land_fraction, orography=orography, layer_depth=layer_depth, wet=wet,
                     initial=initial, step=step, integrands=integrands, precipitation=precipitation,
                     column_moisture=column_moisture, magnitude=magnitude)


def wind_vjp(grid, vorticity: jax.Array, divergence: jax.Array, n_lon: int, n_lat: int) -> tuple:
    """dJ/d(u, v) on the grid (per m/s, per level) from dJ/d(modal vorticity, divergence): the transpose of
    dinosaur's uv_nodal_to_vor_div_modal, the linear map by which JCM turns grid winds into its state
    (jcm/dycore/dinosaur/state_bridge.py:207)."""
    from dinosaur.spherical_harmonic import uv_nodal_to_vor_div_modal

    zeros = jnp.zeros((vorticity.shape[0], n_lon, n_lat), vorticity.dtype)
    _, vjp = jax.vjp(lambda u, v: uv_nodal_to_vor_div_modal(grid, u, v), zeros, zeros)
    return vjp((vorticity, divergence))


def era5_daily(alon: np.ndarray, alat: np.ndarray, sigma_thickness: np.ndarray) -> dict:
    """ERA5 daily tcwv, ivt_u, ivt_v and precipitation (DAYS, alon, alat) on the T255 grid, for the comparison
    figures: run_02_t255_veros_ar_sensitivity.py's "ERA5 on the model grid" section, statement for statement.
    Reads T255_ERA5_ATMOS_FILE and T255_ERA5_PRECIP_FILE (prefetch_02_t255_data.py: era5_verification)."""
    # q, u, v and p_s on the T255 grid and the model's sigma levels, 6-hourly, so ERA5 column water vapour and IVT
    # use exactly the model's formula.
    with xr.open_dataset(os.environ["T255_ERA5_ATMOS_FILE"]) as ds:
        ds = ds.load()
    era5_mass = (np.asarray(sigma_thickness)[None, :, None, None] * ds["sp"].values[:, None] / c.grav)
    era5_6h = dict(tcwv=(era5_mass * ds["q"].values).sum(1),
                   ivt_u=(era5_mass * ds["q"].values * ds["u"].values).sum(1),
                   ivt_v=(era5_mass * ds["q"].values * ds["v"].values).sum(1))
    era5_day = ((ds.time.values - start) // np.timedelta64(1, "D")).astype(int)   # 0-based day of each sample
    if not np.array_equal(np.bincount(era5_day, minlength=DAYS)[:DAYS], np.full(DAYS, 4)):
        raise ValueError(f"expected four 6-hourly ERA5 samples per day, got times {ds.time.values}")
    out = {name: np.stack([v[era5_day == d].mean(0) for d in range(DAYS)]) for name, v in era5_6h.items()}
    # Precipitation: WB2 total_precipitation_6hr (m), accumulated over the 6 h ending at the time stamp; day d is
    # the sum of the accumulations ending at 06, 12, 18 UTC on d and 00 UTC on d + 1.
    tp = xr.open_dataarray(os.environ["T255_ERA5_PRECIP_FILE"]).load()
    tp_day = ((tp.time.values - np.timedelta64(1, "s") - start) // np.timedelta64(1, "D")).astype(int)
    if not np.array_equal(np.bincount(tp_day, minlength=DAYS)[:DAYS], np.full(DAYS, 4)):
        raise ValueError(f"expected four 6-hourly ERA5 accumulations per day, got times {tp.time.values}")
    tp_daily = xr.concat([tp.isel(time=tp_day == d).sum("time") for d in range(DAYS)], "day") * 1000.0   # mm/day
    tp_daily = xr.concat([tp_daily, tp_daily.isel(longitude=[0]).assign_coords(longitude=[360.0])], "longitude")
    out["precipitation"] = tp_daily.interp(longitude=xr.DataArray(alon, dims="lon"),
                                           latitude=xr.DataArray(alat, dims="lat")).transpose("day", "lon", "lat").values
    return out
