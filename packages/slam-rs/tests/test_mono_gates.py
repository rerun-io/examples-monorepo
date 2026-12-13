import numpy as np

from slam_rs.mono_gates import excessive_speed, fit


def test_speed_spans_non_adjacent_rows():
    t = np.array([0, 25000000, 50000000])
    p = np.zeros((3, 3))
    p[2, 0] = 0.25
    assert not excessive_speed(t, p)
    p[2, 0] += 0.001
    assert excessive_speed(t, p)


def test_metric_fit():
    p = np.eye(3)
    error, scale = fit(p, p * 2 + 4)
    assert abs(scale - 1) < 1e-10
    assert max(error) > 0.8
