# SAFARI-AR-experiments port (2026-11-20): the 13 tests of SAFARI-DA analysis scripts that are not ported here
# (fpv_analysis, fpv_compare, fpv_sections, fpv_column, fpv_echam_own_peak, fpv_subsurface, fpv_mld) were removed;
# the rest are SAFARI-DA 66fd8dc's, unchanged.
"""fpv_common on synthetic inputs (CPU): patterns, metrics, interpolation, carry round trip, leaf partition."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")   # as the coupled model: Veros switches x64 on (LESSONS 2026-10-15)
os.environ.setdefault("T255_AR_SUITE", "output/ar_cases_peak")   # the FPV suite, as fpv_analysis/fpv_gradient set it

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import fpv_common as f  # noqa: E402

# Veros' upper layers: centres from global_latlon.stretched_layer_centres' defaults (5 m, 10 m apart for five
# layers, then gaps x 1.25); interfaces as Veros derives them (job 35217969 log: 10, 20, 30, 40, 51.25, 65.312 ...).
CENTRES = np.array([5.0, 15.0, 25.0, 35.0, 45.0] + [45.0 + sum(10.0 * 1.25 ** j for j in range(1, i + 1))
                                                   for i in range(1, 9)])
DZ = np.diff(np.concatenate([[0.0], [10.0, 20.0, 30.0, 40.0, 51.25], 51.25 + np.cumsum(14.0625 * 1.25 ** np.arange(8))]))


def test_slab_layers():
    assert f.slab_layers(DZ, CENTRES, 10.0) == (1, 10.0)
    assert f.slab_layers(DZ, CENTRES, 50.0) == (5, 51.25)       # 0-50 m: the five layers centred above 50 m
    n, bottom = f.slab_layers(DZ, CENTRES, 200.0)
    assert CENTRES[n - 1] <= 200.0 < CENTRES[n] and bottom == pytest.approx(np.cumsum(DZ)[n - 1])
    with pytest.raises(ValueError):
        f.slab_layers(DZ, CENTRES, 1.0)


def test_perturbation_steps():
    from ar_landfall import peak_map_steps

    # pnw_2012-11-11: peak at hour 214, 1-h steps, 4-step blocks; its results.npz map steps 188, 164, 140, 92, 44
    assert f.perturbation_steps(peak_map_steps(214.0, 1, 4), 4.0) == {24: 188, 48: 164, 72: 140, 120: 92, 168: 44}
    with pytest.raises(ValueError):
        f.perturbation_steps(peak_map_steps(150.0, 1, 4), 4.0)     # no 7-day state


def test_cases_have_every_lead():
    import csv

    from ar_landfall import peak_map_steps

    peak = {r["case"]: r["peak_hour"] for r in csv.DictReader(open("output/ar_cases_peak/comparison/summary.csv"))
            if r["peak_found"] == "True"}
    assert len(set(f.CASES)) == len(f.CASES) == len(peak) == 22      # every JCM-peak case
    for case in f.CASES:     # 1-h coupling, 4-step blocks (t255_common), as test_perturbation_steps
        mapped = peak_map_steps(float(peak[case]), 1, 4)
        assert set(f.perturbation_steps(mapped, 4.0, f.case_leads(case))) == set(f.case_leads(case))
        if case in f.SHORT_CASES:
            assert f.case_leads(case) == f.LEADS_H[:-1]
            with pytest.raises(ValueError):
                f.perturbation_steps(mapped, 4.0)                       # no 7-day state


def test_task_and_field_steps():
    n = (len(f.CASES) * len(f.LEADS_H) - len(f.SHORT_CASES)) * len(f.SLABS)
    tasks = [f.task(i) for i in range(n)]
    assert len(set(tasks)) == len(tasks) == 214
    assert tasks[0] == (f.PILOT_CASES[0], f.LEADS_H[0], "sst") and tasks[-1] == (f.CASES[-1], 120, "t050")
    assert {t[0] for t in tasks[:30]} == set(f.PILOT_CASES)     # the pilot keeps tasks 0-29
    assert {t[0] for t in tasks[30:160]} == set(f.EXPANSION_CASES)   # queued job 35230597
    assert {t[0] for t in tasks[160:190]} == set(f.LATE_CASES)
    with pytest.raises(IndexError):
        f.task(n)
    assert f.field_steps(140, 160, 1) == [143, 149, 155]  # ends at hours 144, 150 and 156


def test_pattern_scaling_and_support():
    rng = np.random.default_rng(1)
    g = rng.standard_normal((6, 5, DZ.size))
    area = rng.uniform(1.0, 2.0, (6, 5))
    wet = rng.random((6, 5, DZ.size)) > 0.2
    region = np.zeros((6, 5), bool)
    region[1:5, 1:4] = True
    d = f.pattern(g, area, DZ, wet, region, 5, 0.5)
    assert np.abs(d).max() == pytest.approx(0.5)
    assert not d[..., 5:].any() and not d[~wet].any() and not d[~region].any()
    # proportional to the volume density g / (A dz) on the support
    on = d != 0
    ratio = (d / (g / (area[..., None] * DZ)))[on]
    np.testing.assert_allclose(ratio, ratio[0])
    assert f.predicted(g, d) > 0          # steepest ascent: positive inner product with g


def test_smoothed_pattern():
    lon, lat = np.arange(0.0, 40.0, 2.0), np.arange(-10.0, 12.0, 2.0)
    area = np.cos(np.deg2rad(lat))[None, :] * np.ones((lon.size, 1))
    wet = np.ones((lon.size, lat.size, 2), bool)
    wet[3, 4, 0] = False
    keep = wet.copy()
    sigma = np.deg2rad(4.0)
    # a constant stays constant on the kept cells, zero elsewhere
    s = f.smooth(np.where(keep, 3.0, 0.0), keep, area, lon, lat, sigma)
    np.testing.assert_allclose(s[keep], 3.0)
    assert s[3, 4, 0] == 0.0
    # one cell spreads as the area-weighted, normalized Gaussian of great-circle distance (haversine form here)
    def arc(i, j):
        dx, y0, y = np.deg2rad(lon - lon[i])[:, None], np.deg2rad(lat[j]), np.deg2rad(lat)[None, :]
        h = np.sin((y - y0) / 2) ** 2 + np.cos(y0) * np.cos(y) * np.sin(dx / 2) ** 2
        return 2 * np.arcsin(np.sqrt(h))

    d = np.zeros(keep.shape)
    d[10, 5, 1] = 1.0
    s = f.smooth(d, keep, area, lon, lat, sigma)[..., 1]
    for i, j in ((10, 5), (12, 5), (9, 8)):
        k = np.exp(-0.5 * (arc(i, j) / sigma) ** 2)
        assert s[i, j] == pytest.approx(k[10, 5] * area[10, 5] / (k * area).sum())
    np.testing.assert_allclose(f.smooth(d, keep, area, lon, lat, sigma, chunk=7)[..., 1], s, rtol=1e-13)   # chunking
    # band patterns: the two disjoint parts of the global pattern, with its scaling
    lat2 = np.arange(-30.0, 32.0, 4.0)
    area2 = np.cos(np.deg2rad(lat2))[None, :] * np.ones((lon.size, 1))
    wet2 = np.ones((lon.size, lat2.size, 2), bool)
    g2 = np.random.default_rng(3).standard_normal(wet2.shape)
    dz2 = np.array([10.0, 12.0])
    b = {n: f.band_pattern(g2, area2, dz2, wet2, 1, lon, lat2, sigma, n) for n in f.BANDS}
    tropics = np.abs(lat2) <= f.TROPICS_LAT
    assert np.abs(b["global"]).max() == pytest.approx(1.0) and not b["global"][..., 1].any()
    assert not b["tropics"][:, ~tropics].any() and not b["extratropics"][:, tropics].any()
    np.testing.assert_array_equal(b["tropics"] + b["extratropics"], b["global"])
    assert f.predicted(g2, b["tropics"]) + f.predicted(g2, b["extratropics"]) == pytest.approx(f.predicted(g2, b["global"]))
    # pattern: unit maximum, support unchanged, smoother than the unsmoothed one, prediction = <g, pattern>
    rng = np.random.default_rng(2)
    g = rng.standard_normal(keep.shape)
    region = np.ones(area.shape, bool)
    region[:2] = False
    p0 = f.pattern(g, area, np.array([10.0, 12.0]), wet, region, 1, 1.0)
    p1 = f.pattern(g, area, np.array([10.0, 12.0]), wet, region, 1, 1.0, lon, lat, sigma)
    assert np.abs(p1).max() == pytest.approx(1.0)
    assert not p1[..., 1].any() and not p1[~wet].any() and not p1[~region].any()
    rough = lambda p: np.abs(np.diff(p[2:, :, 0], axis=0)).mean() / np.abs(p[2:, :, 0]).mean()  # noqa: E731
    assert rough(p1) < 0.5 * rough(p0)


def test_ladder_metrics_on_a_quadratic():
    a, lin, quad, J0 = 0.3, 2.0, 5.0, 10.0
    J = lambda s: J0 + lin * s * a + quad * (s * a) ** 2  # noqa: E731
    m = f.ladder_metrics(J0, J(1), J(-1), lin * a)
    assert m["rho"] == pytest.approx(1.0)
    assert m["eta"] == pytest.approx(quad * a / lin)
    assert f.scaling_slope([0.1, 0.3, 1.0], [2 * x for x in (0.1, 0.3, 1.0)]) == pytest.approx(1.0)


def test_interp_log_p_exact_for_linear_in_log_p():
    sigma = np.array([0.025, 0.095, 0.20, 0.34, 0.51, 0.685, 0.835, 0.95])   # SPEEDY centres (LESSONS 2026-10-30)
    ps = np.array([[1.0e5, 9.0e4], [1.02e5, 7.0e4]])
    lnp = np.log(sigma[:, None, None] * ps[None])
    field = 3.0 * lnp + 1.0
    out = f.interp_log_p(field, sigma, ps, 5.0e4)
    np.testing.assert_allclose(out, 3.0 * np.log(5.0e4) + 1.0)
    below = f.interp_log_p(field, sigma, ps, 8.5e4)       # below the lowest centre where 0.95 p_s < 85 kPa
    assert np.isnan(below[1, 1]) and np.isfinite(below[0, 0])


def test_carry_round_trip_and_partition(tmp_path):
    import jax.numpy as jnp

    carry = dict(atm=dict(temperature=jnp.arange(6.0, dtype=jnp.float32).reshape(2, 3)),
                 ocn=dict(temp=jnp.ones((2, 2), jnp.float64), step=jnp.array(3)))
    nbytes = f.save_carry(tmp_path / "c.npz", carry)
    assert nbytes == 6 * 4 + 4 * 8 + 8   # float32, float64 and an int64 scalar
    back = f.load_carry(tmp_path / "c.npz", carry)
    for x, y in zip(*(f.leaf_names(t) for t in (carry, back))):
        assert x == y
    np.testing.assert_array_equal(back["atm"]["temperature"], carry["atm"]["temperature"])
    assert back["ocn"]["temp"].dtype == jnp.float64
    with pytest.raises(ValueError):
        f.load_carry(tmp_path / "c.npz", dict(carry, atm=dict(temperature=jnp.zeros((3, 2), jnp.float32))))
    names = f.leaf_names(carry)
    parts = f.partition(names, [1.0, 2.0, 4.0], {"atmosphere": "atm/", "ocean T": "ocn/temp"})
    assert parts == {"atmosphere": 1.0, "ocean T": 4.0, "other": 2.0}
    assert sum(parts.values()) == 7.0


def test_interp_log_p_tl_matches_finite_difference():
    """The tangent of interp_log_p equals its central difference along (d_field, d_p_s) to O(eps^2)."""
    rng = np.random.default_rng(0)
    sigma = np.array([0.04, 0.14, 0.26, 0.42, 0.6, 0.77, 0.89, 0.97])
    field, d_field = rng.normal(size=(2, 8, 5, 4))
    ps, d_ps = 1.0e5 + 2.0e3 * rng.normal(size=(5, 4)), 300.0 * rng.normal(size=(5, 4))
    eps = 1e-4
    fd = (f.interp_log_p(field + eps * d_field, sigma, ps + eps * d_ps, 5.0e4)
          - f.interp_log_p(field - eps * d_field, sigma, ps - eps * d_ps, 5.0e4)) / (2 * eps)
    np.testing.assert_allclose(f.interp_log_p_tl(field, d_field, sigma, ps, d_ps, 5.0e4), fd, rtol=1e-6, atol=1e-9)


def test_write_stage_a_patterns_and_summary(tmp_path):
    """write_stage_a: the files fpv_perturb and fpv_echam read, with unit patterns and <g, g_hat> per slab."""
    import json

    rng = np.random.default_rng(0)
    lon, lat = np.array([150.0, 200.0, 240.0, 300.0]), np.array([0.0, 30.0, 50.0])
    dz, depth = np.array([10.0, 10.0, 10.0]), np.array([5.0, 15.0, 25.0])
    wet = np.ones((4, 3, 3), bool)
    wet[0, 0] = False
    gradients = {8: rng.normal(size=(4, 3, 3)), 4: rng.normal(size=(4, 3, 3))}
    hourly, weights = np.arange(20.0), np.r_[np.zeros(10), np.full(10, 0.1)]
    summary = f.write_stage_a(tmp_path, "c", 30.0, 1.0, {8: 24, 4: 72}, gradients, hourly, weights, 14.5 * 1.0,
                              {8: 1, 4: 1}, np.full((4, 3), 2.0), dz, wet, lon, lat, depth, [140, 250, 10, 65])
    z = np.load(tmp_path / "A_gradient.npz")
    assert json.loads(str(z["summary"])) == json.loads(json.dumps(summary))
    assert summary["J_forecast"] == pytest.approx(14.5) and summary["last_step"] == 19
    assert summary["slabs"] == {"sst": dict(layers=1, bottom_m=10.0), "t050": dict(layers=3, bottom_m=30.0)}
    lead = summary["leads"][24]
    assert lead["step"] == 8 and lead["lead_h"] == 22.0
    sst, slab = z["pattern_24_sst"], z["pattern_24_t050"]
    assert np.abs(sst).max() == pytest.approx(1.0) and not sst[..., 1:].any() and np.abs(slab).max() == pytest.approx(1.0)
    assert not sst[3].any() and not sst[:, 0].any()               # outside the extent: 300E and the equator row
    assert lead["dJ_pred_per_K_sst"] == pytest.approx(float((gradients[8] * sst).sum()), rel=1e-6)
    assert np.array_equal(z["gradient_72"], gradients[4]) and np.array_equal(z["weights"], weights)


def test_lead144_suite_start_leads_and_tasks():
    """t255_common "lead144": the start 144 h before the ERA5 peak, 8 days; fpv_common's leads, tasks and paths."""
    import json
    import pathlib
    import subprocess
    import sys

    root = pathlib.Path(__file__).parent
    case = json.loads((root / "output/ar_cases_peak_lead144/ar_cases.json").read_text())["cases"][0]
    env = dict(os.environ, T255_AR_SUITE="output/ar_cases_peak_lead144", T255_EXPERIMENT="lead144")
    code = ("import t255_common as c, fpv_common as f; "
            "print(c.START, c.DAYS, f.LEADS_H, len([f.task(i) for i in range(132)]), f.OUTPUT, f.STATE_ROOT.name)")
    run = lambda e: subprocess.run([sys.executable, "-c", code], cwd=root, env=e, capture_output=True, text=True,  # noqa: E731
                                   check=True).stdout.split(maxsplit=2)
    start, days, rest = run(dict(env, T255_CASE=case["id"]))
    peak = np.datetime64(case["start"]) + np.timedelta64(int(case["era5_peak_hour"]), "h")
    assert np.datetime64(start) == peak - np.timedelta64(144, "h")
    assert int(days) * 24 >= 144 + 24 + 12                      # the latest accepted peak and its +12 h
    assert rest.strip() == "(24, 72, 120) 132 output/fpv_lead144 fpv_states_lead144"
    env.pop("T255_CASE", None)
    assert run(env)[2].strip() == rest.strip()                  # no case: the batch scripts' case lookup works




def test_window_field_steps_are_the_24_h_about_the_peak():
    """Hourly steps: step k ends at k + 1 h, so (peak - 12, peak + 12] is steps peak - 12 .. peak + 11."""
    steps = f.window_field_steps(150.0, 1.0)
    assert len(steps) == 24 and (steps[0] + 1, steps[-1] + 1) == (139, 162)
