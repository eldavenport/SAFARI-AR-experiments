import numpy as np
import pytest

from ar_core_cost import (WINDOW_H, base_cores, cell_area, excess_weights, following, model_weights, screen_peak,
                          window_steps)


def test_model_weights_reorders_to_model_grid(tmp_path):
    lat = np.array([-30.0, 0.0, 30.0])                  # weights.npz: latitude increasing
    lon = np.array([0.0, 120.0, 240.0, 300.0])
    rng = np.random.default_rng(0)
    w = rng.random((2, lat.size, lon.size))
    np.savez(tmp_path / "weights.npz", weights=w, hours=np.array([6, 12]), lat=lat, lon=lon, j_core=np.array([1.0, 2.0]))
    alat = lat[::-1]                                    # model order: north to south
    W, hours, j = model_weights(tmp_path / "weights.npz", lon, alat)
    assert W.shape == (2, lon.size, lat.size)
    ivt = rng.random((lon.size, alat.size))             # a model-order field
    # the same field in the weights' (lat increasing, lon) order gives the same weighted sum
    assert np.allclose((W[1] * ivt).sum(), (w[1] * ivt[:, ::-1].T).sum())
    with pytest.raises(ValueError):
        model_weights(tmp_path / "weights.npz", lon, alat + 1.0)
    core = rng.random((lat.size, lon.size)) > 0.5
    np.savez(tmp_path / "peak.npz", core=core, threshold=500.0, peak_hour=144.0, lat=lat, lon=lon)
    c, peak_hour, seed = screen_peak(tmp_path / "peak.npz", lon, alat)
    assert (c, peak_hour) == (500.0, 144.0) and np.array_equal(seed, core[::-1].T)


def test_window_steps_are_the_six_hours_about_the_peak():
    w, row = window_steps(126.0, n_steps=240, step_h=1.0)          # step k covers (k, k + 1] h
    on = np.flatnonzero(w)
    assert on.tolist() == list(range(123, 129)) and np.allclose(w[on], 1 / WINDOW_H) and np.isclose(w.sum(), 1.0)
    assert row[on].tolist() == [0, 1, 2, 3, 4, 5] and row[125] == 2                 # the step ending at the peak
    assert row.min() == 0 and row.max() == 5                                        # valid everywhere
    with pytest.raises(ValueError):
        window_steps(239.0, n_steps=240, step_h=1.0)                                # peak + 3 h past the run's end
    with pytest.raises(ValueError):
        window_steps(126.5, n_steps=240, step_h=1.0)                                # no step ends at the peak


def test_cell_area_sums_to_the_sphere():
    alon = np.arange(0.0, 360.0, 360.0 / 96)
    alat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(48)[0]))
    assert np.isclose(cell_area(alon, alat).sum(), 4 * np.pi * 6371.0 ** 2, rtol=1e-12)


def moving_ar(n_lon=96, n_lat=48, shifts=(-2, -1, 0, 1, 2, 3), amp=1000.0):
    """|IVT| (step, lon, lat): a dome moving one cell east per step across the 0/360 seam, plus a second, weaker one."""
    i, j = np.mgrid[:n_lon, :n_lat].astype(float)
    dome = lambda i0, j0, a: a * np.exp(-(((i - i0 + n_lon / 2) % n_lon - n_lon / 2) / 6.0) ** 2 - ((j - j0) / 3.0) ** 2)  # noqa: E731
    return np.stack([dome(1.0 + s, 30.0, amp) + dome(50.0, 10.0, 0.8 * amp) + 20.0 for s in shifts])


def test_base_cores_follow_the_ar_and_the_weights_give_the_excess():
    fields = moving_ar()
    area = cell_area(np.arange(96) * 3.75, np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(48)[0])))
    seed = np.zeros(fields.shape[1:], bool)
    seed[:6, 27:34] = True                       # the screen's core: covers the target, not the second dome
    c = 0.5 * fields[2][seed].max()              # the screen's threshold
    cores = base_cores(fields, 2, seed, c, area)
    assert all(core[int(round(1 + s)) % 96, 30] and not core[50, 10] for core, s in zip(cores, (-2, -1, 0, 1, 2, 3)))
    assert cores[0][95, 30] and cores[0][0, 30]                                     # one region across the seam
    W, b, a0 = excess_weights(cores, c, area, 2)
    assert np.isclose(a0, area[cores[2]].sum()) and np.isclose((W[2] > 0).sum(), cores[2].sum())
    for k in range(len(fields)):
        direct = (area * (fields[k] - c))[cores[k]].sum() / a0
        assert np.isclose((W[k] * fields[k]).sum() - b[k], direct, rtol=1e-12)
        out = following(fields[k], cores[k], c, area, a0)                           # the base run follows itself
        assert np.isclose(out["excess"], direct, rtol=1e-12) and np.isclose(out["frozen"], direct, rtol=1e-12)
        assert np.isclose(out["excess"], out["area_ratio"] * (out["core_mean"] - c), rtol=1e-12)
    with pytest.raises(ValueError):
        base_cores(fields, 2, np.zeros_like(seed), c, area)
    faded = fields.copy()
    faded[5] *= 0.3                                                                 # the AR drops below c at the last step
    with pytest.raises(ValueError):
        base_cores(faded, 2, seed, c, area)


def test_following_keeps_a_displaced_ar_and_separates_intensity_from_extent():
    fields = moving_ar()
    area = cell_area(np.arange(96) * 3.75, np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(48)[0])))
    seed = np.zeros(fields.shape[1:], bool)
    seed[:6, 27:34] = True
    c = 0.5 * fields[2][seed].max()
    cores = base_cores(fields, 2, seed, c, area)
    _, _, a0 = excess_weights(cores, c, area, 2)
    base = following(fields[2], cores[2], c, area, a0)
    # the same AR two cells further east at the peak step: the following cost is unchanged up to the Gaussian grid's
    # zonally uniform areas (exactly here), the frozen one drops
    moved = following(fields[4], cores[2], c, area, a0)
    assert np.isclose(moved["excess"], base["excess"], rtol=1e-12) and moved["frozen"] < 0.95 * base["excess"]
    # 10 % stronger: larger core and larger mean; the AR gone: zero excess, NaN mean
    strong = following(1.1 * fields[2], cores[2], c, area, a0)
    assert strong["area_ratio"] > 1.0 and strong["core_mean"] > base["core_mean"] and strong["excess"] > strong["frozen"]
    gone = following(0.3 * fields[2], cores[2], c, area, a0)
    assert gone["excess"] == 0.0 and gone["area_ratio"] == 0.0 and np.isnan(gone["core_mean"])



def test_fixed_disc_is_the_area_weighted_mean():
    """T255_AR_COST=ivt_peak: the same region at every step with c = 0 gives SAFARI-DA's ivt_peak integrand, the
    mean of f over the mask with Gaussian-area weights (run_ar_peak.py, step 3), and no offset."""
    alon, alat = np.arange(0.0, 360.0, 30.0), np.degrees(np.arcsin(np.polynomial.legendre.leggauss(8)[0]))
    area = cell_area(alon, alat)
    disc = np.zeros(area.shape, bool)
    disc[2:5, 3:6] = True
    f = np.random.default_rng(1).random((3,) + area.shape)
    w, b, a0 = excess_weights(np.broadcast_to(disc, f.shape).copy(), 0.0, area, 1)
    gauss = disc * np.polynomial.legendre.leggauss(alat.size)[1][None, :]
    assert np.allclose((w * f).sum(axis=(1, 2)), (gauss / gauss.sum() * f).sum(axis=(1, 2)), rtol=1e-12)
    assert np.all(b == 0.0) and np.isclose(a0, area[disc].sum())
