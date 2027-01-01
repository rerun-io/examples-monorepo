"""Body filtering leaves the hands to their own treatment."""

import numpy as np


def test_body_filter_leaves_hand_treatment_unchanged() -> None:
    from selfcap_curate.keypoints import Keypoints3D, stable_body

    xyz = np.zeros((61, 133, 3), dtype=np.float32)
    xyz[:, 91:] = np.arange(61, dtype=np.float32)[:, None, None]
    result = Keypoints3D(np.arange(61) / 24.0, xyz, np.ones((61,133),np.uint8), np.ones((61,133),np.float32), {}, {}, 24.0)
    np.testing.assert_array_equal(stable_body(result, xyz)[:, 91:], xyz[:, 91:])
