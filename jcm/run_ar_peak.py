#!/usr/bin/env python
"""JCM-Veros sensitivity of one AR at its own peak: the peak-centred cost (GPU; user, 2026-10-28; TODO.md items 1-2).

One case of the peak suite (rank_ar_peaks_era5.py: ERA5 start dates only). In one job, so the GPU queue is met once:
1. A DAYS-day forecast (t255_model.build_model, the run_02 model) with hourly landfall |IVT| at the coast's ocean
   cells (ar_landfall.find_coast) on the rows inside the regions' latitude bands.
2. JCM's peak: ar_landfall.window_peak with the selection's window (no earlier than day 7, peak + 12 h inside the
   run; rank_ar_peaks_era5.PEAK_SEARCH_H/PEAK_ACCEPT_H). No peak there, or one below ar_landfall.IVT_AR: the case is
   dropped (user, 2026-10-28): the forecast is saved with ``peak_found = False`` and no adjoint is run.
3. Two costs over the mask of cells within ar_landfall.MASK_RADIUS_KM of the peak cell (land and ocean together,
   Gaussian-area weights; its land share is saved) and the hourly steps ending in peak +/- 12 h
   (ar_landfall.peak_window_weights): ``precip_peak`` (mm/day) and ``ivt_peak`` (|IVT|, kg m-1 s-1). The mask is
   fixed from this forecast; the gradient is that of the integrand over this fixed region.
4. One adjoint sweep per cost (jem.adjoint.checkpointed_value_and_grad, as run_02): dJ/d(SST, SSS, p_s) and the
   0-30 m current (CURRENT_SLAB_M) at every block start, upper-ocean T/S and the grid u, v at the WIND_SIGMA levels
   at the mapped states (ar_landfall.peak_map_steps: 1, 2, 3, 5 and 7 days before the
   peak where the run reaches back that far, and the initial state). No perturbed runs (user, 2026-10-28).
5. Surface-flux sensitivities at the mapped states (user, 2026-11-16), keys ``<cost>__<field>_<step>``:
   * ``surface_u/v/t/q``: dJ/d(u, v, T, q) of the lowest sigma level (per m/s, K, kg/kg), the state inputs of
     SPEEDY's bulk formulae besides the SST (speedy_surface_flux.py: _extrapolate_to_surface).
   * ``heat_flux``, ``freshwater_flux``: dJ/d of the net upward heat flux (per W m-2) and of E - P (per kg m-2 s-1)
     the exchange hands the ocean in the next coupled step (carry leaves atm derived.total_heat_flux,
     .total_freshwater_flux; upstream/jax-esm/jem/fluxes.py:356-410). The ocean path only; SHF and LHF enter it
     through the net flux, so dJ/dSHF|ocean = heat_flux and dJ/dLHF|ocean = heat_flux + freshwater_flux / L_v.
   * ``shf_atm``, ``lhf_atm``: the atmosphere path by the chain rule, per W m-2 held for one coupling step:
     surface_t and surface_q times ar_landfall.flux_state_increment (the adjoint at the step's start stands for
     its atmosphere sub-steps). ``shf_total``, ``lhf_total``: atmosphere + ocean path.
   The forecast's daily means gain the surface exchange (latent/sensible heat flux, evaporation, near-surface
   wind) and the lowest-level T and q, read from the new carry so the compiled coupled step is unchanged.
Everything goes to ``OUTPUT/results.npz`` (keys listed at the end); the ERA5 daily fields are saved for comparison
as run_02 does.

With T255_EXPERIMENT=lead144 (user, 2026-11-16; t255_common): the run starts 144 h before the case's ERA5 peak, the
peak is JCM's largest landfall |IVT| within t255_common.PEAK_SHIFT_H of ERA5's (and late enough for a 5-day state),
the only cost is ``ivt_peak``, and no ERA5 daily fields are saved (their prefetched files follow the 00 UTC starts).
The job then writes stage A of the perturbation runs itself (fpv_perturb.py, fpv_echam.py; user, 2026-11-16: one
sweep per case): the carries at the 1, 3 and 5-day states to fpv_common.STATE_ROOT/<case> and, from this sweep's
dJ/dT, fpv_common.OUTPUT/<case>/A_gradient.npz (fpv_common.write_stage_a), which fpv_gradient.py did in a second job.

With T255_EXPERIMENT=ar_core (AR-centric suite, plan 2026-11-20, stage 4) and T255_AR_SUITE=../output/era5_candidates:
one of the 50 cases of ../output/jcm_screen/cases.json, as lead144 but the peak, the target AR and the cost come from
the stage-3 screen (screen/select_screen.py). The cost is ``ivt_ar_excess`` (ar_core_cost.py; user, 2026-11-24/25):
the excess of |IVT| over half the target AR's peak-time maximum, integrated over the connected region above that
threshold (the level-set core, found at each hourly step of the 6 h about the peak) per unit core area at the peak;
its adjoint uses the base run's cores, which is the exact gradient of the cost re-evaluated on a perturbed run's own
cores. The run stops (ValueError) unless its straightened-core means equal the screen's at the screen's 6-h times
(SCREEN_RTOL), i.e. unless it repeats the screen's trajectory. results.npz holds the cores, threshold and base area
(``ar_excess_*``) instead of ``peak_mask``, and 6-hourly global surface pressure and lowest-level temperature with the
orography (``sixhourly_*``, ``orography``) for identifying cyclones afterwards; stage A goes to fpv_common's
``_ar_core`` directories.

    T255_AR_SUITE=output/ar_cases_peak T255_CASE=<id> python run_ar_peak.py      # see run_ar_peak.sbatch
"""

import os

# Bit-reproducible GPU kernels, as run_02 (its comment): XLA's GPU scatter-add is otherwise nondeterministic.
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import json  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402

from t255_model import INTERIOR, build_model, era5_daily, wind_vjp  # noqa: E402  first: Veros on JAX, x64 on

import fpv_common  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jcm.constants as c  # noqa: E402
import numpy as np  # noqa: E402
from jem.adjoint import checkpointed_value_and_grad  # noqa: E402

from ar_landfall import (  # noqa: E402
    HALF_WINDOW_H, IVT_AR, MASK_RADIUS_KM, find_coast, flux_state_increment, peak_map_steps, peak_mask,
    peak_window_weights, region_of, window_peak,
)
from ar_core_cost import (  # noqa: E402
    DISC, WINDOW_H, base_cores, cell_area, excess_weights, following, model_weights, screen_case, screen_peak,
    window_steps,
)
from rank_ar_peaks_era5 import BANDS, PEAK_ACCEPT_H, PEAK_SEARCH_H  # noqa: E402
from t255_common import (  # noqa: E402
    AR_SUITE, ANIMATION_HOURS, BLOCK_SIZE, CASE, COUPLING_HOURS, DAYS, DEPTH_MAX, EXPERIMENT, LEAD144_HOURS, N_STEPS,
    NORTH_PACIFIC_EXTENT, OCEAN_INITIAL, OUTPUT, PEAK_SHIFT_H, START, STEPS_PER_DAY,
)

COSTS = {"precip_peak": "mm/day", "ivt_peak": "kg m-1 s-1"}
# ar_core: global surface pressure and lowest-level temperature every PRESSURE_INTERVAL_H (the screens' and IPART's
# 6 h), with the model orography, to identify cyclones on the target AR afterwards (user, 2026-11-25)
PRESSURE_INTERVAL_H = 6
if EXPERIMENT in ("lead144", "ar_core"):
    COSTS = {"ivt_peak": COSTS["ivt_peak"]}                      # user, 2026-11-16: "ivt peak only"
    if EXPERIMENT == "ar_core":                                  # the AR-core cost only (ar_core_cost.py)
        COSTS = {fpv_common.COST: "kg m-1 s-1"}
    PEAK_SEARCH_H = (LEAD144_HOURS - PEAK_SHIFT_H, LEAD144_HOURS + PEAK_SHIFT_H)
    # no earlier than one adjoint block after hour 120, so a state on the block grid lies >= 5 days (fpv_common's
    # longest lead144 lead) before the peak (ar_landfall.peak_map_steps)
    PEAK_ACCEPT_H = (120.0 + BLOCK_SIZE * COUPLING_HOURS - 1.0, PEAK_SEARCH_H[1])
# Wind sensitivity near 850 and 300 hPa (user, 2026-10-30): the sigma level centres nearest these (p / p_s).
WIND_SIGMA = (0.85, 0.30)
# Upper-ocean current sensitivity: to a uniform u or v change over 0-30 m (user, 2026-10-30), the sum of dJ/du_k
# over its layers; 30 m is a layer interface of Veros' grid (layers 0-10, 10-20, 20-30 m; checked in main).
CURRENT_SLAB_M = 30.0
# Surface-flux sensitivities saved at the mapped states (docstring, step 5).
SURFACE_FIELDS = ("surface_u", "surface_v", "surface_t", "surface_q", "heat_flux", "freshwater_flux",
                  "shf_atm", "lhf_atm", "shf_total", "lhf_total")
# ar_core: the forecast must be the screen's trajectory, for which the core weights were frozen. The screen saved
# |IVT| as float32 (screen_forecast.py), so its core means agree with this run's to float32 rounding (2^-24 ~ 6e-8
# relative per term, a weighted mean of positive terms keeps that bound); 16 such units. A different trajectory
# differs by far more (port check job 36049141: 0.4 % |IVT| RMS after 24 h; LESSONS_LEARNED.md, stage 2).
SCREEN_RTOL = 16 * 2.0 ** -24


def main() -> None:
    suite = pathlib.Path(AR_SUITE).name
    if not CASE or not (suite.startswith("ar_cases_peak") or (EXPERIMENT == "ar_core" and suite in ("era5_candidates", "era5_east"))):
        raise SystemExit("set T255_AR_SUITE to a peak suite (output/ar_cases_peak[_lead144]; with T255_EXPERIMENT=ar_core "
                         "../output/era5_candidates or ../output/era5_east) and T255_CASE to one of its cases")
    case = {c_["id"]: c_ for c_ in json.loads((pathlib.Path(AR_SUITE) / "ar_cases.json").read_text())["cases"]}[CASE]
    screen = screen_case(CASE) if EXPERIMENT == "ar_core" else None
    pathlib.Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    model = build_model(OUTPUT)
    alon, alat = model.alon, model.alat
    rows, ocean_cols = find_coast(model.land_fraction, alon, alat)
    keep = (alat[rows] >= BANDS[0]) & (alat[rows] <= BANDS[1])
    rows, ocean_cols = rows[keep], ocean_cols[keep]
    in_np_lon = (alon >= NORTH_PACIFIC_EXTENT[0]) & (alon <= NORTH_PACIFIC_EXTENT[1])
    in_np_lat = (alat >= NORTH_PACIFIC_EXTENT[2]) & (alat <= NORTH_PACIFIC_EXTENT[3])
    np_region = np.ix_(in_np_lon, in_np_lat)
    to_nodal = model.coords.horizontal.to_nodal
    if screen is not None:
        # ar_core: the screen's frozen straightened-core weights on the model grid (trajectory check) and the
        # steps ending at the screen's times; the screen's threshold, peak hour and core at the peak (the one peak
        # definition, screen/select_screen.py); the cost's hourly steps about the peak with each step's row in the
        # window (ar_core_cost.py)
        root = pathlib.Path(__file__).resolve().parents[1]
        screen_w, screen_hours, screen_j = model_weights(root / screen["weights"], np.asarray(alon), np.asarray(alat))
        screen_step = {int(round(h / COUPLING_HOURS)) - 1: i for i, h in enumerate(screen_hours)}
        threshold, peak_h, screen_seed = screen_peak(root / screen["peak"], np.asarray(alon), np.asarray(alat))
        core_time_weights, core_row = window_steps(peak_h, N_STEPS, COUPLING_HOURS)
        area = cell_area(np.asarray(alon), np.asarray(alat))

    @jax.jit
    def surface_pressure_of(carry):
        # SPEEDY's sigma coordinates: dinosaur stores log(p_s / p0) (run_02, surface_pressure_of).
        return c.p0 * jnp.exp(to_nodal(carry.components["atm"]["state"].log_surface_pressure))[0]

    @jax.jit
    def forward_step(carry):
        new, diagnostics = model.step(carry)
        moisture = model.column_moisture(diagnostics)
        return new, dict(precipitation=model.precipitation(new), **moisture,
                         sst=new.components["ocn"]["derived"].sea_surface_temperature)

    # The lowest sigma level (index of the largest sigma centre): the level SPEEDY's surface fluxes read and change.
    sigma = np.asarray(model.atm_model.coords.vertical.centers)
    lowest = int(np.argmax(sigma))
    dsigma_low = float(np.asarray(model.atm_model.coords.vertical.layer_thickness)[lowest])
    # The atmosphere state must be in SI for the "per m/s, K" gradients below (jcm's dycore: "SI
    # nondimensionalisation", upstream/jax-gcm/jcm/dycore/dinosaur/dycore.py: physics_specs).
    from dinosaur.scales import units
    specs = model.atm_model.dycore.physics_specs
    scale = [float(specs.nondimensionalize(1.0 * u)) for u in (units.kelvin, units.meter / units.second)]
    if not np.allclose(scale, 1.0):
        raise ValueError(f"the atmosphere state is not in SI units (K, m/s scale = {scale})")
    reference_t_low = float(np.asarray(model.atm_model.dycore.primitive.reference_temperature)[lowest])

    @jax.jit
    def surface_fields(carry):
        # From the carry, not model.step's diagnostics: forward_step stays the program the suite ran, which a new
        # job repeats only as the same compiled program (COMPUTE_REFERENCE.md, "Reproducibility across jobs"). The exchange is
        # the coupling step's mean, as published to the ocean (jem/components/jcm/component.py: JCMDerived).
        atm = carry.components["atm"]
        exchange = atm["derived"].physics["surface_exchange"]
        on_grid = lambda x: jnp.reshape(x, alon.shape + alat.shape)   # noqa: E731
        state = atm["state"]
        return dict(
            latent_heat_flux=on_grid(exchange.latent_heat_flux), sensible_heat_flux=on_grid(exchange.sensible_heat_flux),
            evaporation=on_grid(atm["derived"].evaporation),
            surface_wind_u=on_grid(exchange.wind_u), surface_wind_v=on_grid(exchange.wind_v),
            lowest_temperature=to_nodal(state.temperature_variation[lowest]) + reference_t_low,
            lowest_specific_humidity=to_nodal(state.tracers["specific_humidity"][lowest]))

    # ---------------- 1. the forecast ----------------
    t0 = time.time()
    carry, daily, frames, block_ps = model.initial, {}, [], {}
    hourly_precip, hourly_ivt, coast_ivt = [], [], []    # North Pacific region (for J), coast cells (for the peak)
    screen_core, window_ivt, pressure = {}, [], []       # ar_core: screen core means, |IVT| at the cost's steps
    for k in range(N_STEPS):
        if k % BLOCK_SIZE == 0:
            block_ps[k] = np.asarray(jax.device_get(surface_pressure_of(carry)))   # dJ/d(ln p_s) -> dJ/dp_s
        carry, fields = forward_step(carry)
        fields = jax.device_get(dict(fields, **surface_fields(carry)))
        ivt = np.hypot(fields["ivt_u"], fields["ivt_v"])
        coast_ivt.append(ivt[ocean_cols, rows])
        hourly_precip.append(fields["precipitation"][np_region].astype(np.float32))
        hourly_ivt.append(ivt[np_region].astype(np.float32))
        if screen is not None:
            if k in screen_step:
                screen_core[screen_step[k]] = float((screen_w[screen_step[k]] * ivt).sum())
            if core_time_weights[k] > 0:
                window_ivt.append(ivt)
            if ((k + 1) * COUPLING_HOURS) % PRESSURE_INTERVAL_H == 0:
                pressure.append(((k + 1) * COUPLING_HOURS, fields["surface_pressure"].astype(np.float32),
                                 fields["lowest_temperature"].astype(np.float32)))
        for name, value in fields.items():
            daily.setdefault(name, np.zeros((DAYS,) + value.shape))[k // STEPS_PER_DAY] += value / STEPS_PER_DAY
        if (k + 1) % (ANIMATION_HOURS // COUPLING_HOURS) == 0:
            frames.append(dict(hours=(k + 1) * COUPLING_HOURS, precipitation=hourly_precip[-1], ivt=hourly_ivt[-1]))
    if screen is not None and int(carry.step) != int(model.initial.step) + N_STEPS:
        # the ivt_ar_excess integrand picks its W row by this counter (section 3); an out-of-range index would be
        # clamped silently by JAX
        raise ValueError(f"the carry's step counter is {int(carry.step)} after {N_STEPS} steps from "
                         f"{int(model.initial.step)}: it does not count coupling steps")
    coast_ivt = np.array(coast_ivt)                                    # (step, coast row); step k ends at k + 1 h
    print(f"{DAYS}-day forecast in {time.time() - t0:.0f} s", flush=True)
    if not all(np.isfinite(v).all() for v in daily.values()):
        raise FloatingPointError("non-finite daily fields")

    arrays = dict(
        lon_atm=alon, lat_atm=alat, lon_ocn=model.olon, lat_ocn=model.olat, ocean_mask=model.ocean_mask,
        land_fraction=model.land_fraction, layer_depth=model.layer_depth[model.layer_depth <= DEPTH_MAX],
        frames_hours=np.array([f["hours"] for f in frames]), frames_lon=alon[in_np_lon], frames_lat=alat[in_np_lat],
        frames_precipitation=np.stack([f["precipitation"] for f in frames]),
        frames_ivt=np.stack([f["ivt"] for f in frames]),
        coast_lat=alat[rows], coast_lon=alon[ocean_cols], hourly_coast_ivt=coast_ivt.astype(np.float32),
        **{f"jcm_daily_{k}": v for k, v in daily.items()},
        **({} if EXPERIMENT else {f"era5_daily_{k}": v for k, v in
                                  era5_daily(alon, alat, model.atm_model.coords.vertical.layer_thickness).items()}),
    )
    config = dict(CASE=CASE, EXPERIMENT=EXPERIMENT, START=START, DAYS=DAYS, COUPLING_HOURS=COUPLING_HOURS, BLOCK_SIZE=BLOCK_SIZE,
                  OCEAN_INITIAL=OCEAN_INITIAL, DEPTH_MAX=DEPTH_MAX, PEAK_SEARCH_H=PEAK_SEARCH_H,
                  PEAK_ACCEPT_H=PEAK_ACCEPT_H, HALF_WINDOW_H=HALF_WINDOW_H, MASK_RADIUS_KM=MASK_RADIUS_KM,
                  IVT_AR=IVT_AR, COSTS=COSTS, ERA5_PEAK={k: v for k, v in case.items() if k.startswith("era5_peak")})

    # ---------------- 2. JCM's peak ----------------
    rel_h = (np.arange(N_STEPS) + 1.0) * COUPLING_HOURS
    if screen is not None:
        # ar_core: the peak time and target are the screen's; this forecast must be the screen's trajectory.
        mismatch = float(np.abs(np.array([screen_core[i] for i in range(screen_hours.size)]) / screen_j - 1.0).max())
        print(f"{CASE}: core mean vs screen at hours {screen_hours.tolist()}: max relative difference {mismatch:.2e}",
              flush=True)
        if mismatch > SCREEN_RTOL:
            raise ValueError(f"the forecast is not the screen's trajectory ({mismatch:.2e} > {SCREEN_RTOL:.2e}): run "
                             "on the screen's GPU type with screen_forecast.py's forward_step")
        peak = dict(peak_found=True, peak_hour=peak_h, peak_lat=screen["jcm_peak_lat"],
                    peak_lon=screen["jcm_peak_lon"], peak_ivt=screen["jcm_peak_j"], region=screen["jcm_region"],
                    matched_era5=screen["jcm_matched_era5"], screen_rel_difference=mismatch, cost_window_h=WINDOW_H)
        # the level-set cores of the cost's steps (ar_core_cost.base_cores), seeded by the screen's core at the peak
        window_ivt = np.stack(window_ivt)
        peak_row = int(core_row[int(round(peak_h / COUPLING_HOURS)) - 1])
        if DISC:
            # ivt_peak (ar_core_cost.DISC): the fixed 500-km disc about the core's |IVT| maximum at the peak, c = 0
            i_max, j_max = np.unravel_index(np.where(screen_seed, window_ivt[peak_row], -np.inf).argmax(),
                                            screen_seed.shape)
            disc = peak_mask(float(alat[j_max]), float(alon[i_max]), alon, alat)
            cores, threshold = np.broadcast_to(disc, window_ivt.shape).copy(), 0.0
            peak.update(disc_lat=float(alat[j_max]), disc_lon=float(alon[i_max]),
                        disc_core_share=float((area * (disc & screen_seed)).sum() / (area * screen_seed).sum()))
        else:
            cores = base_cores(window_ivt, peak_row, screen_seed, threshold, area)
        core_w, core_offset, base_area = excess_weights(cores, threshold, area, peak_row)
        if DISC:   # a fixed region: nothing to follow; the step's term is the disc mean
            core_base = [dict(excess=float((w_k * f_k).sum()), area_ratio=1.0, core_mean=float((w_k * f_k).sum()))
                         for w_k, f_k in zip(core_w, window_ivt)]
        else:
            core_base = [following(f_k, core_k, threshold, area, base_area)
                         for f_k, core_k in zip(window_ivt, cores)]
        # this run's cost term at the peak step against the screen's strength J: equal on the screen's trajectory
        # (float32 rounding of the screen's saved |IVT| can move single cells across c)
        peak.update(excess_threshold=threshold, excess_base_area_km2=base_area,
                    excess_core_mean=core_base[peak_row]["core_mean"],
                    excess_peak_step_vs_screen=core_base[peak_row]["excess"] / screen["jcm_peak_j"] - 1.0)
        print(f"{CASE}: level-set core |IVT| >= {threshold:.0f} kg m-1 s-1, {base_area / 1e6:.2f}e6 km2 at the peak; "
              f"area ratio {[round(b['area_ratio'], 2) for b in core_base]}, core mean "
              f"{[round(b['core_mean']) for b in core_base]} over the window", flush=True)
        print(f"{CASE}: JCM target AR peak {peak['peak_ivt']:.0f} kg m-1 s-1 (excess per unit core area; peak step vs screen "
              f"{peak['excess_peak_step_vs_screen']:+.1e}) at hour {peak_h:.0f}, "
              f"{peak['peak_lat']:.2f}N {peak['peak_lon']:.2f}E ({peak['region']}); ERA5 peak {config['ERA5_PEAK']}",
              flush=True)
    found = None if screen is not None else window_peak(coast_ivt, rel_h, PEAK_SEARCH_H, PEAK_ACCEPT_H)
    if screen is None and (found is None or found[2] < IVT_AR):
        why = "no maximum inside the accepted window" if found is None else f"peak {found[2]:.0f} < {IVT_AR:.0f}"
        print(f"{CASE}: dropped ({why}); saving the forecast only", flush=True)
        np.savez(f"{OUTPUT}/results.npz", config=np.array(json.dumps(dict(config, peak_found=False, drop_reason=why))),
                 **arrays)
        return
    if screen is None:
        peak_h, r, peak_ivt = found
        plat, plon = float(alat[rows[r]]), float(alon[ocean_cols[r]])
        mask = peak_mask(plat, plon, alon, alat)
        if (mask & ~np.outer(in_np_lon, in_np_lat)).any():
            raise ValueError("the peak mask leaves the North Pacific region of the hourly fields")
        area = mask * np.polynomial.legendre.leggauss(alat.size)[1][None, :]
        weight = area / area.sum()
        land_share = float((weight * model.land_fraction).sum())
        peak = dict(peak_found=True, peak_hour=peak_h, peak_lat=plat, peak_lon=plon, peak_ivt=peak_ivt,
                    region=region_of(plat), mask_land_share=land_share)
        print(f"{CASE}: JCM peak {peak_ivt:.0f} kg m-1 s-1 at hour {peak_h:.0f}, {plat:.2f}N {plon:.2f}E "
              f"({peak['region']}); mask land share {land_share:.2f}; ERA5 peak {config['ERA5_PEAK']}", flush=True)

    # ---------------- 3. the costs ----------------
    weights = peak_window_weights(peak_h, COUPLING_HOURS, N_STEPS) if screen is None else core_time_weights
    if screen is None:
        w_np = weight[np_region]
        hourly = dict(precip_peak=np.array([(w_np * p).sum() for p in hourly_precip]),
                      ivt_peak=np.array([(w_np * i).sum() for i in hourly_ivt]))
        w_j = jnp.asarray(weight)
        integrands = {
            "precip_peak": lambda new, diagnostics: jnp.sum(w_j * model.precipitation(new)),
            "ivt_peak": lambda new, diagnostics: jnp.sum(w_j * model.magnitude(
                *(model.column_moisture(diagnostics)[k] for k in ("ivt_u", "ivt_v")))),
        }
        cost_arrays = dict(peak_mask=mask)
    else:
        # ivt_ar_excess = W_k . |IVT_k| - b_k on the base cores (ar_core_cost.py: exact gradient of the re-evaluated
        # cost). The step's row by the carry's step counter (CoupledCarry.step: steps completed), since
        # jem.adjoint.checkpointed_value_and_grad passes the objective only (new carry, diagnostics) and a scalar
        # weight per step; the counter is an integer leaf, a constant of the differentiated step.
        hourly_excess = np.zeros(N_STEPS)
        hourly_excess[core_time_weights > 0] = [(w_k * f_k).sum() - b_k
                                                for w_k, f_k, b_k in zip(core_w, window_ivt, core_offset)]
        hourly = {fpv_common.COST: hourly_excess}
        core_w_j, core_offset_j, core_row_j = jnp.asarray(core_w), jnp.asarray(core_offset), jnp.asarray(core_row)
        step0 = int(model.initial.step)

        def excess_integrand(new, diagnostics):
            row = core_row_j[new.step - step0 - 1]
            return jnp.sum(core_w_j[row] * model.magnitude(
                *(model.column_moisture(diagnostics)[k] for k in ("ivt_u", "ivt_v")))) - core_offset_j[row]

        integrands = {fpv_common.COST: excess_integrand}
        cost_arrays = dict(
            ar_excess_cores=cores, ar_excess_threshold=threshold, ar_excess_base_area_km2=base_area,
            ar_excess_cell_area_km2=area, ar_excess_step_row=core_row,
            ar_excess_area_ratio=np.array([b["area_ratio"] for b in core_base]),
            ar_excess_core_mean=np.array([b["core_mean"] for b in core_base]),
            screen_hours=screen_hours, screen_j_core=screen_j,
            pressure_hours=np.array([h for h, _, _ in pressure]), orography=model.orography.astype(np.float32),
            sixhourly_surface_pressure=np.stack([x for _, x, _ in pressure]),
            sixhourly_lowest_temperature=np.stack([x for _, _, x in pressure]))
    J0 = {name: float(np.dot(weights, hourly[name])) for name in COSTS}
    mapped = peak_map_steps(peak_h, COUPLING_HOURS, BLOCK_SIZE)
    upper_at = {k for k, _ in mapped}
    n_upper = int(np.count_nonzero(model.layer_depth <= DEPTH_MAX))
    nodal_vjp = jax.jit(lambda cot: jax.vjp(model.coords.horizontal.to_modal,
                                            jnp.zeros((cot.shape[0],) + alon.shape + alat.shape, cot.dtype))[1](cot)[0])
    wind_levels = np.array([int(np.argmin(np.abs(sigma - s))) for s in WIND_SIGMA])
    uv_vjp = jax.jit(lambda vor, div: wind_vjp(model.coords.horizontal, vor, div, alon.size, alat.size))
    # Veros' layer thicknesses top first (Veros orders depth bottom first); the slab must end on an interface.
    dz = np.asarray(model.initial.components["ocn"]["state"].variables.dzt)[::-1]
    bottom = np.flatnonzero(np.isclose(np.cumsum(dz), CURRENT_SLAB_M))
    if bottom.size != 1:
        raise ValueError(f"CURRENT_SLAB_M = {CURRENT_SLAB_M} m is not a Veros layer interface ({np.cumsum(dz)[:6]})")
    n_current = int(bottom[0]) + 1
    ocean_variables = model.initial.components["ocn"]["state"].variables
    wet = {f: np.asarray(getattr(ocean_variables, m)[INTERIOR, INTERIOR, -1]) for f, m in (("u", "maskU"), ("v", "maskV"))}

    # ---------------- 4. the gradients ----------------
    for name in COSTS:
        records = {}

        def record(k, gradient, records=records):
            # As run_02's record: Veros' three time levels summed, the published SST added to the top layer,
            # dJ/dp_s = dJ/d(ln p_s) / p_s per hPa.
            ocean = gradient.components["ocn"]
            variables = ocean["state"].variables
            temperature = np.asarray(jax.device_get(variables.temp[INTERIOR, INTERIOR])).sum(-1)[..., ::-1]
            salinity = np.asarray(jax.device_get(variables.salt[INTERIOR, INTERIOR])).sum(-1)[..., ::-1]
            temperature[..., 0] += np.asarray(jax.device_get(ocean["derived"].sea_surface_temperature))
            log_ps = gradient.components["atm"]["state"].log_surface_pressure
            # u, v at their U, V points; the 0-30 m sum is dJ/d(uniform 0-30 m current) per m/s. Zero where the top
            # U/V point is dry: Veros' u, v are always zero there, but the adjoint leaves nonzero values (case
            # pnw_2016-10-05, job 35107063: up to 1e3 per m/s at dry points)
            current = {f: np.asarray(jax.device_get(getattr(variables, f)[INTERIOR, INTERIOR])).sum(-1)[..., ::-1]
                       [..., :n_current].sum(-1) * wet[f] for f in ("u", "v")}
            entry = dict(sst=temperature[..., 0], sss=salinity[..., 0], current_u=current["u"], current_v=current["v"],
                         surface_pressure=100.0 * np.asarray(jax.device_get(nodal_vjp(log_ps)))[0] / block_ps[k])
            if k in upper_at:
                atm = gradient.components["atm"]["state"]
                du, dv = jax.device_get(uv_vjp(atm.vorticity[wind_levels], atm.divergence[wind_levels]))
                entry.update(temperature=temperature[..., :n_upper], salinity=salinity[..., :n_upper],
                             wind_u=np.moveaxis(np.asarray(du), 0, -1), wind_v=np.moveaxis(np.asarray(dv), 0, -1))
                # Step 5 of the docstring. T is the state's temperature variation plus a constant, so dJ/dT is its
                # gradient; the humidity is the mass fraction (state_bridge.py: physics_state_to_dynamics_state).
                low = slice(lowest, lowest + 1)
                du0, dv0 = jax.device_get(uv_vjp(atm.vorticity[low], atm.divergence[low]))
                surface_t = np.asarray(jax.device_get(nodal_vjp(atm.temperature_variation[low])))[0]
                surface_q = np.asarray(jax.device_get(nodal_vjp(atm.tracers["specific_humidity"][low])))[0]
                derived = gradient.components["atm"]["derived"]
                heat = np.asarray(jax.device_get(derived.total_heat_flux)).reshape(surface_t.shape)
                fresh = np.asarray(jax.device_get(derived.total_freshwater_flux)).reshape(surface_t.shape)
                dt_per_flux, dq_per_flux = flux_state_increment(
                    block_ps[k], dsigma_low, 3600.0 * COUPLING_HOURS, c.grav, c.cpd, c.alhc)
                shf_atm, lhf_atm = surface_t * dt_per_flux, surface_q * dq_per_flux
                entry.update(surface_u=np.asarray(du0)[0], surface_v=np.asarray(dv0)[0], surface_t=surface_t,
                             surface_q=surface_q, heat_flux=heat, freshwater_flux=fresh, shf_atm=shf_atm,
                             lhf_atm=lhf_atm, shf_total=shf_atm + heat, lhf_total=lhf_atm + heat + fresh / c.alhc)
            records[k] = entry

        t0 = time.time()
        J_sweep, _ = checkpointed_value_and_grad(model.step, integrands[name], model.initial, weights,
                                                 block_size=BLOCK_SIZE, on_block_gradient=record)
        print(f"J[{name}] = {J_sweep:.4f} (forecast: {J0[name]:.4f}); gradient in {(time.time() - t0) / 60:.0f} min",
              flush=True)
        steps = np.array(sorted(records))
        arrays.update({f"{name}__J": J0[name], f"{name}__J_sweep": J_sweep, f"{name}__weights": weights,
                       f"{name}__hourly": hourly[name], f"{name}__lead_steps": steps,
                       f"{name}__map_steps": np.array([k for k, _ in mapped]),
                       f"{name}__map_lead_hours": np.array([h for _, h in mapped])})
        for field in ("sst", "sss", "surface_pressure", "current_u", "current_v"):
            arrays[f"{name}__{field}"] = np.stack([records[k][field] for k in steps]).astype(np.float32)
        for k in sorted(upper_at):
            arrays[f"{name}__temperature_upper_{k}"] = records[k]["temperature"]
            arrays[f"{name}__salinity_upper_{k}"] = records[k]["salinity"]
            arrays[f"{name}__wind_u_{k}"] = records[k]["wind_u"].astype(np.float32)
            arrays[f"{name}__wind_v_{k}"] = records[k]["wind_v"].astype(np.float32)
            for field in SURFACE_FIELDS:
                arrays[f"{name}__{field}_{k}"] = records[k][field].astype(np.float32)
    arrays.update(wind_sigma=sigma[wind_levels], current_slab_m=CURRENT_SLAB_M, surface_sigma=sigma[lowest])

    np.savez(f"{OUTPUT}/results.npz", config=np.array(json.dumps(dict(config, **peak))), **cost_arrays, **arrays)
    print(f"wrote {OUTPUT}/results.npz", flush=True)

    if EXPERIMENT in ("lead144", "ar_core"):
        # ---------------- 6. stage A of the perturbation runs (docstring; fpv_gradient.py, steps 1 and 4) ----------
        if list(COSTS) != [fpv_common.COST]:
            raise ValueError(f"stage A needs the single cost {fpv_common.COST}; the costs are {list(COSTS)}")
        at = {k: h for h, k in fpv_common.perturbation_steps(mapped, COUPLING_HOURS * BLOCK_SIZE,
                                                              fpv_common.LEADS_H).items()}
        last = int(np.flatnonzero(weights)[-1])                    # J needs no step after its window
        objective_step = jax.jit(lambda carry: (lambda nd: (nd[0], integrands[fpv_common.COST](*nd)))(model.step(carry)))
        # The forecast again (the same trajectory within this process: only now are the perturbation steps known),
        # saving the carry at each and the integrand as the perturbed runs compute it.
        t0 = time.time()
        carry, hourly_j, saved = model.initial, np.zeros(last + 1), {}
        for k in range(last + 1):
            if k in at:
                saved[k] = fpv_common.save_carry(fpv_common.STATE_ROOT / CASE / f"carry_{k}.npz", carry)
            carry, value = objective_step(carry)
            hourly_j[k] = float(value)
        del carry
        summary = fpv_common.write_stage_a(
            fpv_common.OUTPUT / CASE, CASE, peak_h, COUPLING_HOURS, at, {k: records[k]["temperature"] for k in at},
            hourly_j, weights[:last + 1], float(J_sweep), saved, np.asarray(ocean_variables.area_t[INTERIOR, INTERIOR]),
            dz[:n_upper], model.wet[..., :n_upper], model.olon, model.olat, model.layer_depth[:n_upper],
            NORTH_PACIFIC_EXTENT)
        print(f"stage A in {time.time() - t0:.0f} s: carries at steps {sorted(at)}; J = {summary['J_forecast']:.6f} "
              f"(sweep {summary['J_sweep']:.6f}); dJ per K "
              + ", ".join(f"{h} h {s} {lead[f'dJ_pred_per_K_{s}']:.3g}" for h, lead in sorted(summary["leads"].items())
                          for s in fpv_common.SLABS), flush=True)


if __name__ == "__main__":
    main()
