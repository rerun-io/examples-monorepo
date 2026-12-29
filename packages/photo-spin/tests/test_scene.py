"""The coordinate system of the cameras around the person."""

import numpy as np
import pytest
import torch
from jaxtyping import Float64
from monopriors.models.multiview.multiview_model import MultiviewPred
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters

from photo_spin import scene
from photo_spin.matte import CutOut
from photo_spin.scene import person_frame


def test_the_person_is_the_origin_and_the_first_camera_gives_the_axes() -> None:
    """Four cameras at a distance of 5 in some rotated, shifted world come back at a distance of 1 around the person."""
    turns: Float64[ndarray, "4 3 3"] = Rotation.from_euler("y", [[0], [90], [180], [270]], degrees=True).as_matrix()
    truth: Float64[ndarray, "4 4 4"] = np.tile(np.eye(4), (4, 1, 1))
    truth[:, :3, :3] = turns
    truth[:, :3, 3] = turns @ np.array([0.0, 0.0, -1.0])
    world_R_person: Float64[ndarray, "3 3"] = Rotation.from_euler("xyz", [20, 30, 40], degrees=True).as_matrix()
    shift: Float64[ndarray, "3"] = np.array([7.0, -2.0, 3.0])
    given: Float64[ndarray, "4 4 4"] = truth.copy()
    given[:, :3, :3] = world_R_person @ truth[:, :3, :3]
    given[:, :3, 3] = 5.0 * truth[:, :3, 3] @ world_R_person.T + shift
    body: Float64[ndarray, "3 3"] = np.array([[0.0, -0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]])

    scale, poses, points = person_frame(given, 5.0 * body @ world_R_person.T + shift)

    assert scale == pytest.approx(0.2)
    assert poses == pytest.approx(truth, abs=1e-9)
    assert points == pytest.approx(body, abs=1e-9)


def test_frames_without_a_person_give_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class Predictor:
        """Finds cameras and depth, whatever the frames show."""

        def __init__(self, _config: object) -> None: ...

        def __call__(self, photos: list[ndarray]) -> list[MultiviewPred]:
            intrinsics: Intrinsics = Intrinsics(camera_conventions="RDF", height=32, width=32, fl_x=32.0, fl_y=32.0, cx=16.0, cy=16.0)
            camera: PinholeParameters = PinholeParameters("camera", Extrinsics(cam_R_world=np.eye(3), cam_t_world=np.zeros(3)), intrinsics)
            return [MultiviewPred("camera", photo, np.ones((32, 32), dtype=np.float32), None, camera) for photo in photos]

        def close(self) -> None: ...

    monkeypatch.setattr(scene, "MultiviewPredictor", Predictor)
    empty: CutOut = CutOut(torch.zeros(4, 3, 32, 32, dtype=torch.uint8), torch.zeros(4, 32, 32, dtype=torch.uint8))
    with pytest.raises(ValueError, match="No 3D points"):
        scene.solve_scene(empty)
