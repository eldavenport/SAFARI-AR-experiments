import numpy as np
import pytest

from ar_core_cost import model_weights, step_weights


def test_step_weights_full_track():
    # peak 126 h, records at peak - 12 .. peak + 12: steps ending 112 .. 141 (peak - 15 h, + 15 h], 6 per record
    w, idx = step_weights(np.array([114.0, 120.0, 126.0, 132.0, 138.0]), n_steps=240, step_h=1)
    end = np.arange(240) + 1.0
    on = w > 0
    assert end[on].min() == 112 and end[on].max() == 141 and on.sum() == 30
    assert np.allclose(w[on], 1 / 30) and np.isclose(w.sum(), 1.0)
    assert np.array_equal(np.bincount(idx[on]), [6] * 5)          # every record counts equally
    assert idx[end == 117][0] == 0 and idx[end == 118][0] == 1      # step (116, 117] is 114's, (117, 118] 120's


def test_step_weights_track_starting_at_peak():
    # first detected at the peak (126 h): records 126, 132, 138 -> steps ending 124 .. 141 (peak - 3 h, + 15 h]
    w, idx = step_weights(np.array([126.0, 132.0, 138.0]), n_steps=240, step_h=1)
    end = np.arange(240) + 1.0
    assert end[w > 0].min() == 124 and end[w > 0].max() == 141 and np.count_nonzero(w) == 18
    assert w[end == 120][0] == 0                                    # peak - 6 h: no record within 3 h


def test_step_weights_rejects_runs_too_short_or_gaps():
    with pytest.raises(ValueError):
        step_weights(np.array([126.0, 132.0, 138.0]), n_steps=140, step_h=1)   # 138 + 3 h past the run's end
    with pytest.raises(ValueError):
        step_weights(np.array([126.0, 138.0]), n_steps=240, step_h=1)          # not consecutive 6-h records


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


def test_window_step_weights_centres_on_the_peak():
    from ar_core_cost import window_step_weights
    hours = np.array([114.0, 120.0, 126.0, 132.0, 138.0])
    full, index = step_weights(hours, 180, 1.0)
    for window, first, last in ((1.0, 125, 125), (6.0, 123, 128), (18.0, 117, 134), (30.0, 111, 140)):
        w, i = window_step_weights(hours, 126.0, window, 180, 1.0)      # step k covers (k, k + 1] h
        assert np.flatnonzero(w).tolist() == list(range(first, last + 1))
        assert np.isclose(w.sum(), 1.0) and np.array_equal(i, index)
    assert np.array_equal(window_step_weights(hours, 126.0, 30.0, 180, 1.0)[0], full)
    assert set(index[123:129]) == {2}                                     # the 6-h window uses the peak record only
    with pytest.raises(ValueError):
        window_step_weights(hours[2:], 126.0, 18.0, 180, 1.0)             # not tracked before the peak

