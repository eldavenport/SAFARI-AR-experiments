import numpy as np

from window_sensitivity import compare, cosine, mean_zonal_wavenumber


def test_mean_zonal_wavenumber_of_pure_waves():
    lon = np.arange(64) * 2 * np.pi / 64
    wave = lambda k: np.cos(k * lon)[:, None] * np.ones((1, 5))
    assert np.isclose(mean_zonal_wavenumber(wave(3)), 3.0)
    assert np.isclose(mean_zonal_wavenumber(wave(2) + wave(10)), 6.0)      # equal power at 2 and 10


def test_compare_gives_each_window_its_cosine_to_longer_ones():
    a = np.zeros((8, 4))
    a[1, 1] = 2.0
    b = a.copy()
    b[5, 2] = 2.0
    rows = {r["window_h"]: r for r in compare({1: a, 30: b})}
    assert np.isclose(rows[1]["cos_w30"], cosine(a, b)) and np.isclose(cosine(a, b), 1 / np.sqrt(2))
    assert "cos_w30" not in rows[30] and np.isclose(rows[30]["norm"], np.sqrt(8.0))
