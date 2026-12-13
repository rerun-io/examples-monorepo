"""``floor_quad``: the solid floor mamma and dataforge log under a camera rig."""

from __future__ import annotations

import numpy as np
import pytest


def test_floor_on_z0_is_mammas_square() -> None:
    """Catches the helper drifting from mamma's floor (its twin in mamma.viz.stream_logger, to merge into this): centred on the camera XY centroid
    at z = 0, half size = the largest |dx| or |dy| + 2 m, corners (-,-), (+,-), (+,+), (-,+)."""
    from simplecv.rerun_log_utils import floor_quad

    centres = np.array([[0.0, 0.0, 1.5], [4.0, 1.0, 1.4], [2.0, 5.0, 1.6]])
    cx, cy, half = 2.0, 2.0, 3.0 + 2.0
    expected = np.array([[cx - half, cy - half, 0], [cx + half, cy - half, 0], [cx + half, cy + half, 0], [cx - half, cy + half, 0]])
    assert floor_quad((0.0, 0.0, 1.0, 0.0), centres) == pytest.approx(expected.astype(np.float32))


def test_floor_lies_in_a_tilted_plane_centred_under_the_rig_and_covers_every_camera() -> None:
    """Catches a floor off its plane, centred at the world origin instead of under the rig, or too small for the cameras
    plus the margin, on an OpenCV-style world (floor normal near -y, plane not through the origin)."""
    from simplecv.rerun_log_utils import floor_quad

    normal = np.array([0.05, -0.99, 0.12])
    normal /= np.linalg.norm(normal)
    plane = (*(2.0 * normal), 2.0 * 1.3)  # unnormalised, 1.3 m from the origin
    centres = np.array([[0.0, 0.0, 0.0], [3.0, 0.1, 3.0], [0.2, -0.1, 6.0], [-3.0, 0.0, 3.0]])
    corners = floor_quad(plane, centres).astype(np.float64)
    assert np.abs(corners @ normal + 1.3).max() < 1e-3  # in the plane within 1 mm
    centroid = centres.mean(axis=0)
    under = centroid - (centroid @ normal + 1.3) * normal
    assert np.linalg.norm(corners.mean(axis=0) - under) < 1e-3  # centred under the rig
    u = (corners[1] - corners[0]) / np.linalg.norm(corners[1] - corners[0])
    v = np.cross(normal, u)
    for centre in centres:
        offset = (centre - under) @ np.stack([u, v]).T
        assert np.all(np.abs(offset) + 2.0 <= np.linalg.norm(corners[1] - corners[0]) / 2 + 1e-4)  # each camera + 2 m inside
    assert np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ normal > 0  # counter-clockwise about the normal


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_floor_faces_the_rig_whatever_the_plane_sign(sign: float) -> None:
    """Catches a floor that faces away from the cameras when the plane fit returns (-A, -B, -C, -D): a RANSAC fit's sign is
    arbitrary, so without orienting the normal the winding (and the lit or culled side) changes from episode to episode."""
    from simplecv.rerun_log_utils import floor_quad

    plane = (0.0, -1.0, 0.0, 1.5)  # y = 1.5 below the OpenCV cameras (y down), normal toward them
    centres = np.array([[0.0, 0.0, 0.0], [3.0, 0.1, 3.0], [0.2, -0.1, 6.0], [-3.0, 0.0, 3.0]])
    corners = floor_quad(tuple(sign * value for value in plane), centres).astype(np.float64)
    assert corners == pytest.approx(floor_quad(plane, centres).astype(np.float64))
    facing = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    assert facing @ (centres.mean(axis=0) - corners.mean(axis=0)) > 0  # the counter-clockwise side holds the cameras
