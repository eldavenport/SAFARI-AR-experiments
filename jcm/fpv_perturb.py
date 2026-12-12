#!/usr/bin/env python
"""FPV stage B (plan of 2026-11-02, FORWARD_VALIDATION.md): the nonlinear response to one (case, lead, slab) pattern.

From the state stage A saved at lead L before the peak (STATE_ROOT/<case>/carry_<k_p>.npz), in one process (runs
repeat bit for bit only within a process; FORWARD_VALIDATION.md hardware table):
1. base: the unperturbed run from k_p to the cost window's last step, J = sum of stage A's time weights x hourly
   integrand: ivt_peak's fixed mask (as fpv_gradient). With T255_EXPERIMENT=ar_core the cost is ivt_ar_excess
   (ar_core_cost.py): J is re-evaluated on each run's own level-set cores (ar_core_cost.following, from the run's
   |IVT| at the cost's steps and run_ar_peak's base cores, threshold and base area); the base-core value (stage A's
   integrand, ``frozen``), the core area ratio and the core mean are saved per step as diagnostics;
2. zero: the same with a zero perturbation through T255Model.perturbed; J and every hourly value must equal the
   base's bit for bit, or the task stops (the perturbation path itself changes nothing). The base J is also
   recorded against stage A's forecast J (J0_stage_A): equal where this GPU type reproduces stage A's trajectory
   (LESSONS_LEARNED.md 2026-11-03), otherwise the gradient belongs to a neighbouring trajectory;
3. +/- a for a in AMPLITUDES_K: delta T = +/- a g_hat (stage A's unit pattern, fpv_common.pattern), with
   dJ_pred = a <g, g_hat> and fpv_common.ladder_metrics / scaling_slope;
4. fields of the base and the +/- FIELD_AMPLITUDE_K runs every FIELD_INTERVAL_H over NORTH_PACIFIC_EXTENT:
   Z, T, u, v, q at PRESSURE_LEVELS_HPA (fpv_common.interp_log_p from the sigma levels), p_s, TCWV, IVT, P, latent
   and sensible heat flux, evaporation; SST and T over 0-200 m on the ocean grid. The base is saved as is, the
   perturbed runs as differences from it (perturbed - base, float32).
Results: output/fpv[_<experiment>]/<case>/B_L<h>_<slab>.npz and .json.

    T255_AR_SUITE=output/ar_cases_peak python fpv_perturb.py --task i      # fpv_perturb.sbatch, i: fpv_common.task
"""

import os

# As run_ar_peak (its comment): deterministic scatter-add.
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import fpv_common as f  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)),
                   help="fpv_common.task index (default: SLURM_ARRAY_TASK_ID)")
    args = p.parse_args()
    case, lead, slab_name = f.task(args.task)
    if os.environ.get("T255_CASE") != case:   # t255_common reads it at import (start date, data files): set it first
        raise SystemExit(f"task {args.task} is case {case}; set T255_CASE={case} (fpv_perturb.sbatch does)")

    from t255_model import INTERIOR, build_model  # noqa: E402  first: Veros on JAX, x64 on

    import jax
    import jax.numpy as jnp
    import jcm.constants as c
    import numpy as np

    from t255_common import AR_SUITE, COUPLING_HOURS, EXPERIMENT, NORTH_PACIFIC_EXTENT

    ar_core = EXPERIMENT == "ar_core"
    # ar_core only. T255_FPV_SMOOTH: "" (stage A's pattern), a multiple of the core's equivalent radius (pattern
    # inside the North Pacific box) or "<length>km" with T255_FPV_BAND in fpv_common.BANDS (whole ocean)
    SMOOTH, BAND = os.environ.get("T255_FPV_SMOOTH", ""), os.environ.get("T255_FPV_BAND", "")
    if SMOOTH and not ar_core:
        raise SystemExit("T255_FPV_SMOOTH is for T255_EXPERIMENT=ar_core")
    if SMOOTH.endswith("km") != (BAND in f.BANDS) or (BAND and BAND not in f.BANDS):
        raise SystemExit(f"T255_FPV_BAND (one of {f.BANDS}) goes with T255_FPV_SMOOTH=<length>km, and only with it")
    # T255_FPV_WINDOW=1 (ar_core, user 2026-12-10): run on to peak + WINDOW_HALF_H, keep every run's hourly |IVT| over
    # the 24 h about the peak (``ivt_window``) and add the +/- NOISE_AMPLITUDE_K pair; no 6-hourly fields;
    # B_L<h>_<slab>_window
    WINDOW = bool(os.environ.get("T255_FPV_WINDOW"))
    if WINDOW and (SMOOTH or not ar_core):
        raise SystemExit("T255_FPV_WINDOW is for T255_EXPERIMENT=ar_core with stage A's pattern")
    if ar_core:   # the AR-centric suite: run_ar_peak.sbatch ar_core's results (ar_core_cost.RESULTS)
        from ar_core_cost import RESULTS
        z = np.load(RESULTS / case / "results.npz")
    elif pathlib.Path(AR_SUITE).name.startswith("ar_cases_peak"):
        z = np.load(pathlib.Path(AR_SUITE) / case / "results.npz")
    else:
        raise SystemExit("set T255_AR_SUITE to a peak suite (output/ar_cases_peak[_lead144]) or T255_EXPERIMENT=ar_core")
    a_file = np.load(f.OUTPUT / case / "A_gradient.npz")
    summary_a = json.loads(str(a_file["summary"]))
    info = summary_a["leads"][str(lead)]
    k_p = int(info["step"])
    unit = np.asarray(a_file[f"pattern_{lead}_{slab_name}"], float)            # (lon, lat, upper layers), max 1 K
    dJ_per_K = float(info[f"dJ_pred_per_K_{slab_name}"])
    weights = np.asarray(a_file["weights"], float)
    last = weights.size - 1                                     # the window's last step (stage A: weights[:last + 1])
    print(f"task {args.task}: {case}, lead {lead} h (step {k_p}, {info['lead_h']:.0f} h), slab {slab_name}; "
          f"steps {k_p}-{last}; dJ_pred per K {dJ_per_K:.4g}", flush=True)

    weights_dir = f.STATE_ROOT / case / f"weights_{os.environ.get('SLURM_JOB_ID', 'local')}_{args.task}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(str(weights_dir))
    start_carry = f.load_carry(f.STATE_ROOT / case / f"carry_{k_p}.npz", model.initial)
    n_layers = model.layer_depth.size
    n_upper = unit.shape[-1]
    full = lambda d: np.concatenate([d, np.zeros(d.shape[:-1] + (n_layers - n_upper,))], -1)  # noqa: E731

    # North Pacific windows (contiguous index ranges) on the atmosphere and ocean grids
    def window(lon, lat):
        lon = np.asarray(lon) % 360.0
        west, east, south, north = NORTH_PACIFIC_EXTENT
        i, j = np.flatnonzero((lon >= west) & (lon <= east)), np.flatnonzero((lat >= south) & (lat <= north))
        return slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)

    ai, aj = window(model.alon, model.alat)
    oi, oj = window(model.olon, model.olat)
    sigma = np.asarray(model.atm_model.coords.vertical.centers)
    if ar_core:
        # ivt_ar_excess. In the jitted step: run_ar_peak's integrand W_row(k) . |IVT| - b_row(k) on the base cores;
        # in run(): the cost on the run's own cores (ar_core_cost.following)
        from ar_core_cost import DISC, excess_weights, following
        cores, threshold = np.asarray(z["ar_excess_cores"]), float(z["ar_excess_threshold"])
        area, core_row = np.asarray(z["ar_excess_cell_area_km2"], float), np.asarray(z["ar_excess_step_row"])
        peak_row = int(core_row[int(round(float(summary_a["peak_hour"]) / COUPLING_HOURS)) - 1])
        core_w, core_offset, base_area = excess_weights(cores, threshold, area, peak_row)
        core_w_j, core_offset_j, core_row_j = jnp.asarray(core_w), jnp.asarray(core_offset), jnp.asarray(core_row)
        spatial = lambda k: core_w_j[core_row_j[k]]   # noqa: E731
        offset = lambda k: core_offset_j[core_row_j[k]]   # noqa: E731
        if SMOOTH:   # smoothed-pattern tests (user, 2026-12-06); dJ_pred stays <g, pattern>
            from ar_tools.straighten import EARTH_RADIUS_KM
            gradient = np.asarray(a_file[f"gradient_{lead}"], float)
            n_slab = summary_a["slabs"][slab_name]["layers"]
            if SMOOTH.endswith("km"):   # a fixed length over the whole ocean, kept on a latitude band
                sigma_km = float(SMOOTH[:-2])
                unit = f.band_pattern(gradient, a_file["area"], a_file["dz"], a_file["wet"], n_slab,
                                      a_file["lon_ocn"], a_file["lat_ocn"], sigma_km / EARTH_RADIUS_KM, BAND)
            else:                       # a multiple of the base core's equivalent radius, inside the North Pacific box
                sigma_km = float(SMOOTH) * np.sqrt(base_area / np.pi)
                unit = f.pattern(gradient, a_file["area"], a_file["dz"], a_file["wet"], a_file["region"], n_slab,
                                 1.0, a_file["lon_ocn"], a_file["lat_ocn"], sigma_km / EARTH_RADIUS_KM)
            dJ_per_K = f.predicted(gradient, unit)
            print(f"smoothed pattern: sigma {sigma_km:.0f} km ({SMOOTH}{', ' + BAND if BAND else ''}); dJ_pred per K "
                  f"{dJ_per_K:.4g}; cells > 0.5 K: {int((np.abs(unit) > 0.5).sum())}", flush=True)
    else:
        w = z["peak_mask"] * np.polynomial.legendre.leggauss(z["lat_atm"].size)[1][None, :]   # run_ar_peak, step 3
        w_j = jnp.asarray(w / w.sum())
        spatial = lambda k: w_j   # noqa: E731
        offset = lambda k: 0.0   # noqa: E731

    @jax.jit
    def step(carry, k):
        new, diagnostics = model.step(carry)
        m = model.column_moisture(diagnostics)
        ivt = model.magnitude(m["ivt_u"], m["ivt_v"])
        value = jnp.sum(spatial(k) * ivt) - offset(k)
        dyn = diagnostics["atm"].dynamics
        flux = diagnostics["atm"].physics["surface_exchange"]
        ocean = diagnostics["ocn"]
        atm3 = lambda x: x[0][:, ai, aj]      # noqa: E731  (1, lev, lon, lat) diagnostics (FPV benchmark json)
        atm2 = lambda x: x[0][ai, aj]         # noqa: E731  (1, lon, lat)
        fields = dict(
            geopotential_height=atm3(dyn.geopotential) / c.grav, temperature=atm3(dyn.temperature),
            u=atm3(dyn.u_wind), v=atm3(dyn.v_wind), q=atm3(dyn.specific_humidity),
            surface_pressure=m["surface_pressure"][ai, aj], tcwv=m["tcwv"][ai, aj],
            ivt_u=m["ivt_u"][ai, aj], ivt_v=m["ivt_v"][ai, aj], precipitation=model.precipitation(new)[ai, aj],
            latent_heat_flux=atm2(flux.latent_heat_flux), sensible_heat_flux=atm2(flux.sensible_heat_flux),
            evaporation=atm2(flux.evaporation),
            sst=ocean["sea_surface_temperature"][oi, oj],
            ocean_temperature=ocean["temp"][oi, oj, ::-1][..., :n_upper])              # Veros: bottom first
        return new, value, fields, ivt

    def to_pressure(fields):
        """Sigma-level fields -> PRESSURE_LEVELS_HPA (lev first); 2-D fields unchanged."""
        out = {}
        for name, x in fields.items():
            x = np.asarray(x, float)
            if x.ndim == 3 and x.shape[0] == sigma.size:
                for hpa in f.PRESSURE_LEVELS_HPA:
                    out[f"{name}_{hpa:.0f}"] = f.interp_log_p(x, sigma, np.asarray(fields["surface_pressure"], float),
                                                              100.0 * hpa)
            else:
                out[name] = x
        return out

    keep = f.field_steps(k_p, last, COUPLING_HOURS)
    window_steps = f.window_field_steps(float(summary_a["peak_hour"]), COUPLING_HOURS) if WINDOW else range(0)
    end = max(last, window_steps[-1]) if WINDOW else last      # the cost's weights stop at ``last``
    # T255_FPV_NOISE=1: the +/- NOISE_AMPLITUDE_K pair with the usual ladder and fields (any experiment)
    amplitudes = ((f.NOISE_AMPLITUDE_K,) if WINDOW or os.environ.get("T255_FPV_NOISE") else ()) + tuple(f.AMPLITUDES_K)

    def run(carry, save_fields: bool):
        """(J, hourly integrand, saved fields, ar_core diagnostics per cost step). ar_core: ``hourly`` is the cost on
        the run's own cores at the cost's steps; ``frozen`` the base-core value (stage A's integrand)."""
        hourly, saved, extra = np.zeros(last + 1 - k_p), [], {}
        for k in range(k_p, end + 1):
            carry, value, fields, ivt = step(carry, jnp.int32(min(k, last)))
            if k in window_steps:
                extra.setdefault("ivt_window", []).append(np.asarray(jax.device_get(ivt), np.float32)[ai, aj])
            if k > last:
                continue
            hourly[k - k_p] = float(value)
            if ar_core and weights[k] > 0 and not DISC:   # ivt_peak's region is fixed: the step's value stands
                own = following(np.asarray(jax.device_get(ivt), float), cores[core_row[k]], threshold, area, base_area)
                extra.setdefault("frozen", []).append(hourly[k - k_p])
                for name in ("area_ratio", "core_mean"):
                    extra.setdefault(name, []).append(own[name])
                hourly[k - k_p] = own["excess"]
            if save_fields and k in keep:
                saved.append(to_pressure(jax.device_get(fields)))
        J = float(np.dot(weights[k_p:], hourly))
        stacked = {n: np.stack([s[n] for s in saved]) for n in saved[0]} if saved else {}
        return J, hourly, stacked, {n: np.array(v) for n, v in extra.items()}

    t0 = time.time()
    J0, hourly0, fields0, extra0 = run(start_carry, not WINDOW)
    J0_stage_A = float(np.dot(weights[k_p:], np.asarray(a_file["hourly_J"], float)[k_p:]))
    print(f"base J = {J0:.6f} ({time.time() - t0:.0f} s); stage A {J0_stage_A:.6f}", flush=True)
    J_zero, hourly_zero, _, _ = run(model.perturbed(start_carry, np.zeros(unit.shape[:-1] + (n_layers,))), False)
    if hourly_zero.tobytes() != hourly0.tobytes():
        raise RuntimeError(f"a zero perturbation changed J: {J_zero!r} vs {J0!r}; the comparison is invalid")
    print("zero perturbation: J bit-identical to the base", flush=True)

    runs, arrays = {}, {f"excess_base__{n}": x for n, x in extra0.items()}   # ar_core: frozen, area_ratio, core_mean
    if extra0 and not np.allclose(extra0["frozen"], hourly0[weights[k_p:] > 0], rtol=1e-9, atol=0.0):
        # the base run's own cores are stage A's cores, on which the two forms of the excess are the same sum
        raise RuntimeError(f"the base run's cost on its own cores {hourly0[weights[k_p:] > 0]} differs from its "
                           f"base-core value {extra0['frozen']}: not stage A's trajectory or cores")
    for a in amplitudes:
        for sign in (1, -1):
            save = a == f.FIELD_AMPLITUDE_K and not WINDOW
            J, hourly, fields, extra = run(model.perturbed(start_carry, full(sign * a * unit)), save)
            runs[(a, sign)] = J
            arrays[f"hourly_{'p' if sign > 0 else 'm'}{a:g}"] = hourly
            for name, x in extra.items():
                arrays[f"excess_{'p' if sign > 0 else 'm'}{a:g}__{name}"] = x
            for name, x in fields.items():
                arrays[f"delta_{'p' if sign > 0 else 'm'}{a:g}__{name}"] = (x - fields0[name]).astype(np.float32)
            print(f"a = {sign * a:+g} K: J = {J:.6f}, dJ = {J - J0:+.5g} (pred {sign * a * dJ_per_K:+.5g})", flush=True)

    ladder = [dict(a=a, **f.ladder_metrics(J0, runs[(a, 1)], runs[(a, -1)], a * dJ_per_K)) for a in amplitudes]
    out = dict(case=case, lead=lead, lead_h=info["lead_h"], step=k_p, slab=slab_name, task=args.task,
               job=os.environ.get("SLURM_JOB_ID"), device=jax.devices()[0].device_kind, J0=J0, J0_stage_A=J0_stage_A,
               dJ_pred_per_K=dJ_per_K, smooth=SMOOTH or None, band=BAND or None, ladder=ladder,
               scaling_slope=f.scaling_slope(amplitudes, [r["dJ_A"] for r in ladder]),
               field_hours=[(k + 1) * COUPLING_HOURS for k in keep],
               window_hours=[(k + 1) * COUPLING_HOURS for k in window_steps], wall_s=time.time() - t0)
    for r in ladder:
        print(f"a {r['a']:g} K: dJ_A {r['dJ_A']:+.5g}, pred {r['dJ_pred']:+.5g}, rho {r['rho']:.3f}, "
              f"eta {r['eta']:.3f}", flush=True)
    print(f"scaling slope {out['scaling_slope']:.3f}", flush=True)
    path = f.OUTPUT / case / (f"B_L{lead}_{slab_name}" + (f"_smooth{SMOOTH}" if SMOOTH else "") + (f"_{BAND}" if BAND else "")
                                + ("_window" if WINDOW else ""))
    np.savez(f"{path}.npz", summary=np.array(json.dumps(out)), hourly_base=hourly0,
             field_hours=np.array(out["field_hours"]), lon_atm=model.alon[ai], lat_atm=model.alat[aj],
             lon_ocn=model.olon[oi], lat_ocn=model.olat[oj], pressure_hpa=np.array(f.PRESSURE_LEVELS_HPA),
             **{f"base__{n}": x.astype(np.float32) for n, x in fields0.items()}, **arrays)
    pathlib.Path(f"{path}.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {path}.npz ({out['wall_s'] / 60:.0f} min)")
    shutil.rmtree(weights_dir)


if __name__ == "__main__":
    main()
