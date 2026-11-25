import numpy as np

from level_set import RECORD_H, follow


def test_follow_tracks_the_moving_maximum_and_stops_when_it_fades():
    y, x = np.mgrid[:40, :90].astype(float)
    dome = lambda x0, amp: amp * np.exp(-((x - x0) / 8.0) ** 2 - ((y - 20.0) / 3.0) ** 2)   # noqa: E731
    other = dome(70.0, 900.0)
    fields = {-RECORD_H: dome(14.0, 900.0) + other, 0.0: dome(20.0, 1000.0) + other,
              RECORD_H: dome(26.0, 800.0) + other, 2 * RECORD_H: dome(32.0, 300.0) + other}
    seed = np.zeros(y.shape, bool)
    seed[17:24, 12:28] = True
    c, cores = follow(fields, seed, np.ones(y.shape))
    assert c == 500.0
    assert cores[0.0][20, 20] and cores[-RECORD_H][20, 14] and cores[RECORD_H][20, 26]
    assert not any(core[20, 70] for core in cores.values())      # never the stronger-than-threshold neighbour
    assert not cores[2 * RECORD_H].any()                         # 300 < c: the AR has left the level set
