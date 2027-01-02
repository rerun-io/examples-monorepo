"""The fit of a saved request, without the network and the fitter: what goes in, and in which terms the answer comes out."""

import numpy as np
import torch

from mamma.apis.fit_clip import fitted_person, people_in, with_run_up
from mamma.fitting.window_fitter import FitResult


def test_the_first_frames_come_backwards_before_the_clip() -> None:
    assert with_run_up(5, 2) == [2, 1, 0, 1, 2, 3, 4]
    assert with_run_up(3, 20) == [2, 1, 0, 1, 2]  # a clip shorter than the run-up


def test_people_come_from_the_id_image_with_their_boxes_and_specks_do_not() -> None:
    ids = np.zeros((60, 80), np.uint8)
    ids[10:40, 20:30] = 1  # person 0
    ids[0:5, 0:5] = 2  # 25 pixels of person 1
    seen = people_in(ids, (0, 1), torch.device("cpu"))
    assert list(seen) == [0]
    np.testing.assert_array_equal(seen[0].bbox_xyxy, [20, 10, 30, 40])
    assert int(seen[0].mask.sum()) == 300


def fit(betas: list[float], bend: float, x: float) -> FitResult:
    pose = np.zeros(165, np.float32)
    pose[3 * 18 + 2] = bend  # an elbow
    nothing = np.zeros((1, 3), np.float32)
    return FitResult(
        frame_idx=0, vertices=nothing, joints=nothing, pose=pose, betas=np.array(betas, np.float32), trans=np.array([x, 0, 0], np.float32),
        rest_joints=np.zeros((55, 3), np.float32),
    )  # fmt: skip


def test_an_answer_has_one_shape_per_person_and_its_zero_hand_is_flat() -> None:
    model = {
        "v_template": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "shapedirs": np.stack([np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])] * 3, axis=-1),  # each number makes the person longer
        "J_regressor": np.vstack([np.full((1, 2), 0.5), np.zeros((54, 2))]),
        "hands_meanl": np.full(45, 0.1),
        "hands_meanr": np.full(45, 0.2),
    }
    person = fitted_person(4, {7: fit([0.5], 1.0, 7.0), 2: fit([0.1], 0.5, 2.0), 5: fit([0.3], 0.0, 5.0)}, model)
    assert person.person == 4 and person.frames.tolist() == [2, 5, 7]
    np.testing.assert_allclose(person.rest_vertices[1], [1.3, 0, 0], atol=1e-6)  # the median of the three shapes
    np.testing.assert_allclose(person.rest_joints[0], [0.65, 0, 0], atol=1e-6)
    np.testing.assert_allclose(person.places[:, 0], [2, 5, 7])
    np.testing.assert_allclose(person.poses[:, 18, 2], [0.5, 0.0, 1.0])
    np.testing.assert_allclose(person.poses[:, 25:40], 0.1, atol=1e-6)  # the fitter's zero is the model's mean hand
    np.testing.assert_allclose(person.poses[:, 40:55], 0.2, atol=1e-6)
    assert not person.poses[:, 19:25].any()
