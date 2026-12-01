"""era5_initial.coarsen: exact for fields linear in latitude or constant, cyclic in longitude, pole rows kept."""
import numpy as np

from era5_initial import FACTOR, coarsen


def test_linear_in_latitude_and_constant():
    lat = np.linspace(90.0, -90.0, 721)
    x = np.broadcast_to((3.0 + 0.1 * lat)[:, None], (2, 721, 1440)).copy()
    out = coarsen(x)
    assert out.shape == (2, 361, 720)
    np.testing.assert_allclose(out[:, 1:-1], x[:, ::FACTOR][:, 1:-1, ::FACTOR], rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(coarsen(np.full((721, 1440), 7.0)), 7.0, rtol=1e-13)


def test_cyclic_in_longitude():
    lon = np.arange(1440) * 0.25
    x = np.broadcast_to(np.cos(np.deg2rad(lon)), (721, 1440)).copy()
    out = coarsen(x)
    # the trapezoid mean of a harmonic is the harmonic times cos^2(half the fine spacing), at every point incl. the seam
    np.testing.assert_allclose(out, x[::FACTOR, ::FACTOR] * np.cos(np.deg2rad(0.125)) ** 2, atol=1e-12)
