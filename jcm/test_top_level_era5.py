"""interp_log_p: exact for a field linear in log p, clamped outside the levels."""
import numpy as np

from top_level_era5 import interp_log_p

LEVELS = np.array([1000.0, 2000.0, 3000.0, 5000.0])


def test_linear_in_log_p_and_clamp():
    values = (200.0 + 10.0 * np.log(LEVELS))[:, None, None] * np.ones((1, 2, 3))
    target = np.array([[1250.0, 2500.0, 2000.0], [4999.0, 800.0, 6000.0]])
    out = interp_log_p(values, LEVELS, target)
    np.testing.assert_allclose(out, 200.0 + 10.0 * np.log(np.clip(target, LEVELS[0], LEVELS[-1])), rtol=1e-13)
