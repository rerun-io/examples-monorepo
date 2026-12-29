import numpy as np

from simtwin.person_align import calibrate, training_frames


def test_holdout():
    assert training_frames([10, 11, 97, 12]) == [11, 12]


def test_exposure():
    x = np.linspace(40, 160, 300).reshape(100, 3)
    c = calibrate(["a", "b"], np.stack([x, x * 1.1 + 4]), np.ones_like(x), [11])
    assert c.after_mae < c.before_mae * 0.1


def test_calibration_rejects_mixed_holdout():
    import pytest

    with pytest.raises(ValueError, match="training split"):
        calibrate(["a", "b"], np.ones((2, 6, 3)), np.ones((6, 3)), [9, 10])


def test_order_one_radiance():
    normals = np.vstack((np.eye(3), -np.eye(3)))
    sh = np.arange(12).reshape(4, 3) + 1.0
    rgb = sh[0] + normals @ sh[1:]
    result = calibrate(["a", "b"], np.stack([rgb, rgb]), normals, [11])
    np.testing.assert_allclose(result.sh_rgb, sh)
    assert result.after_mae == 0


def test_episode_two_split():
    from simtwin.person_align import EP2_HELD_OUT_FRAMES, EP2_SHOWCASE

    assert len(set(EP2_HELD_OUT_FRAMES)) == 12
    assert len(set(EP2_SHOWCASE)) == 5
    assert set(EP2_SHOWCASE) <= set(EP2_HELD_OUT_FRAMES)
    assert training_frames([6, 10, 48, 157], EP2_HELD_OUT_FRAMES) == [10]


def test_episode_two_calibration_rejects_holdout():
    import pytest

    from simtwin.person_align import EP2_HELD_OUT_FRAMES

    with pytest.raises(ValueError, match="training split"):
        calibrate(["a", "b"], np.ones((2, 6, 3)), np.ones((6, 3)), [0, 48], EP2_HELD_OUT_FRAMES)
