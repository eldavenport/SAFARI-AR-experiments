"""harmonic_fit and best_period on a synthetic trend plus a 19-h oscillation."""
import numpy as np

from mode_initialization import FIT_HOURS, best_period, harmonic_fit


def test_recovers_period_and_initial_amplitude():
    t = np.arange(FIT_HOURS + 1.0)
    amp, phase = np.array([3.0, -1.5, 0.2]), np.array([0.4, 2.0, -1.0])
    trend = np.outer(t, [0.05, -0.02, 0.0]) + np.outer(t * t, [1e-3, 0.0, -5e-4]) + [10.0, -4.0, 1.0]
    x = trend + amp * np.cos(2 * np.pi * t[:, None] / 18.9 - phase)
    assert abs(best_period(t, x) - 18.9) < 0.051
    c, rss = harmonic_fit(t, x, 18.9)
    np.testing.assert_allclose(c, amp * np.cos(phase), atol=1e-8)
    assert rss.max() < 1e-12


def test_no_oscillation_gives_zero():
    t = np.arange(FIT_HOURS + 1.0)
    x = np.outer(t, [0.05]) + np.outer(t * t, [1e-3]) + 2.0
    c, _ = harmonic_fit(t, x, 19.0)
    np.testing.assert_allclose(c, 0.0, atol=1e-8)
