import numpy as np

from mono_gates import TEST, TUNING, Score, excessive_speed, fit, whole_test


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


def test_whole_captures_do_not_depend_on_cut_order():
    names = [f"{TEST[0]}_5", f"{TUNING[0]}_0", f"{TEST[1]}_0", f"{TEST[0]}_0"]
    rows = [Score(name, 2, 1.0, 0, 100.0, 0) for name in names]
    assert whole_test(rows) == rows[2:]
