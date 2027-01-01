"""The body fit as a stage: what goes out to the fitter, what of its answer is taken, and the layer. The fitter itself is played by a stub."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from posekit.body_fit import BodyFits, BodyRequest, FittedPerson, read_request, write_fits
from scene_files import SEGMENT, write_scene_folder
from scipy.spatial.transform import Rotation
from simplecv.run_record import read_run_record
from synthetic_bodies import synthetic_bodies
from synthetic_scene import synthetic_scene

from studiorecon import body_fit
from studiorecon.body import Body, bone_motion, move_points
from studiorecon.body_fit import bodies_from_fits, build_bodies, denied_by, read_bodies, smooth_body
from studiorecon.clip import read_clip, serve_clip
from studiorecon.contract import BODIES_LAYER, layer_file


def fitted(person: int, frames: list[int], turns_deg: list[float]) -> FittedPerson:
    """A shoulder and an elbow, 1 m apart; the elbow turns about z."""
    poses = np.zeros((len(frames), 2, 3), np.float32)
    poses[:, 1, 2] = np.deg2rad(turns_deg)
    return FittedPerson(
        person=person,
        frames=np.array(frames),
        rest_vertices=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0.1, 0]], np.float32),
        rest_joints=np.array([[0, 0, 0], [1, 0, 0]], np.float32),
        poses=poses,
        places=np.array([[f, 0, 0] for f in frames], np.float32),
    )


def answer(request: BodyRequest, people: tuple[FittedPerson, ...]) -> BodyFits:
    return BodyFits(
        request=request,
        faces=np.array([[0, 1, 2], [1, 2, 3]]),
        weights=np.array([[1, 0], [0, 1], [0, 1], [0, 1]], np.float32),
        parents=np.array([-1, 0]),
        people=people,
    )


def request_of(frames: int, people: tuple[int, ...] = (0,)) -> BodyRequest:
    return BodyRequest(cameras=(), frame_indices=np.arange(10, 10 + frames), people=people)


def hand(body: Body, frame: int) -> np.ndarray:
    motion = bone_motion(body.rest_joints, body.parents, body.poses, body.places)
    return move_points(body.rest_vertices, body.weights, motion, frame)[0][2].numpy()


def test_a_frame_without_a_fit_takes_the_nearest_pose_and_is_marked_absent() -> None:
    (body,) = bodies_from_fits(answer(request_of(5), (fitted(0, [0, 1, 4], [0.0, 90.0, 0.0]),)))
    assert body.present.tolist() == [True, True, False, False, True]
    np.testing.assert_allclose(hand(body, 2), [2.0, 1.0, 0.0], atol=1e-6)  # as in frame 1: at x = 1, the elbow bent up
    np.testing.assert_allclose(hand(body, 3), [6.0, 0.0, 0.0], atol=1e-6)  # as in frame 4


def test_smoothing_drops_a_jump_of_one_frame_and_keeps_a_steady_turn() -> None:
    steady = [4.0 * f for f in range(15)]
    jumped = [*steady[:7], 120.0, *steady[8:]]
    (body,) = bodies_from_fits(answer(request_of(15), (fitted(0, list(range(15)), jumped),)))
    bends = np.rad2deg(smooth_body(body).poses[:, 1, 2].numpy())
    np.testing.assert_allclose(bends[3:12], steady[3:12], atol=4.0)  # beside the jump the median takes the next frame's value, 4 degrees on


def test_smoothing_goes_the_short_way_past_half_a_turn() -> None:
    degrees = np.array([170.0 + 4.0 * f for f in range(15)])  # past 180 the same turn is written with the other sign
    (body,) = bodies_from_fits(answer(request_of(15), (fitted(0, list(range(15)), np.where(degrees > 180, degrees - 360, degrees).tolist()),)))
    off = Rotation.from_rotvec(smooth_body(body).poses[3:12, 1].numpy()) * Rotation.from_rotvec([[0, 0, np.deg2rad(d)] for d in degrees[3:12]]).inv()
    assert np.rad2deg(off.magnitude()).max() < 1.5


def test_the_stage_asks_for_the_clips_people_and_writes_what_comes_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene = synthetic_scene(frames=6)
    write_scene_folder(tmp_path, scene)
    asked: list[BodyRequest] = []

    def fit(folder: Path) -> None:
        request = read_request(folder)
        asked.append(request)
        for camera in request.cameras:
            assert len(list((folder / "frames" / camera.name).glob("*.png"))) == len(list((folder / "masks" / camera.name).glob("*.png"))) == 6
        write_fits(folder, answer(request, (fitted(0, [0, 1, 2, 3, 4, 5], [10.0] * 6), fitted(1, [2, 3], [20.0, 20.0]))))

    monkeypatch.setattr(body_fit, "run_fitter", fit)
    build_bodies(tmp_path, SEGMENT)
    assert asked[0].people == scene.people.people
    np.testing.assert_allclose(asked[0].cameras[1].world_T_cam, scene.clip.world_T_cam[1], atol=1e-6)
    np.testing.assert_allclose(asked[0].cameras[1].K, scene.clip.K[1], atol=1e-4)
    with serve_clip(tmp_path, (BODIES_LAYER,)) as local:
        first, second = read_bodies(local, read_clip(local, (0, 6)))
        assert read_run_record(local.dataset, SEGMENT, BODIES_LAYER).layer == BODIES_LAYER
    assert (first.person, second.person) == (0, 1)
    assert second.present.tolist() == [False, False, True, True, False, False]
    np.testing.assert_allclose(torch.rad2deg(first.poses[:, 1, 2]), 10.0, atol=1e-3)
    np.testing.assert_array_equal(first.faces, [[0, 1, 2], [1, 2, 3]])
    np.testing.assert_array_equal(first.weights, [[1, 0], [0, 1], [0, 1], [0, 1]])
    np.testing.assert_array_equal(first.parents, [-1, 0])
    np.testing.assert_allclose(first.rest_vertices[3], [2.0, 0.1, 0.0], atol=1e-6)
    assert not (tmp_path / BODIES_LAYER / "exchange").exists()


def test_an_answer_to_another_request_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene = synthetic_scene(frames=6)
    write_scene_folder(tmp_path, scene)

    def fit(folder: Path) -> None:
        request = read_request(folder)
        write_fits(folder, answer(dataclasses.replace(request, cameras=request.cameras[:1]), (fitted(0, [0], [0.0]),)))

    monkeypatch.setattr(body_fit, "run_fitter", fit)
    with pytest.raises(ValueError, match="another request"):
        build_bodies(tmp_path, SEGMENT)
    assert not layer_file(tmp_path, BODIES_LAYER, SEGMENT).exists()


def test_nobody_fitted_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_scene_folder(tmp_path, synthetic_scene(frames=6))
    monkeypatch.setattr(body_fit, "run_fitter", lambda folder: write_fits(folder, answer(read_request(folder), ())))
    with pytest.raises(ValueError, match="nobody"):
        build_bodies(tmp_path, SEGMENT)


def before_the_camera(camera: int, sees_them: bool) -> tuple:
    """Person 1 of the synthetic scene, 1.5 m before a camera; the other cameras' masks show them, this one's on demand."""
    scene = synthetic_scene(frames=4)
    body = synthetic_bodies(scene)[1]
    pose = scene.clip.world_T_cam[camera].float()
    ids = list(scene.people.ids)
    if not sees_them:
        ids[camera] = torch.where(ids[camera] == 2, 0, ids[camera]).to(torch.uint8)
    return dataclasses.replace(body, places=(pose[:3, 3] + 1.5 * pose[:3, 2]).expand(4, 3).clone()), scene.clip, dataclasses.replace(scene.people, ids=tuple(ids))


def test_a_body_before_a_camera_that_never_sees_the_person_is_denied() -> None:
    body, clip, people = before_the_camera(2, sees_them=False)
    assert denied_by(body, clip, people) == clip.camera_names[2]


def test_a_body_that_the_near_camera_sees_is_kept() -> None:
    assert denied_by(*before_the_camera(2, sees_them=True)) is None


def test_a_far_camera_that_misses_a_person_denies_nobody() -> None:
    """Somebody else or a thing may stand in between."""
    scene = synthetic_scene(frames=4)
    body = synthetic_bodies(scene)[1]
    far = int((scene.clip.world_T_cam[:, :3, 3].float() - body.places[0]).norm(dim=-1).argmax())
    ids = tuple(torch.zeros_like(image) if camera == far else image for camera, image in enumerate(scene.people.ids))
    assert denied_by(body, scene.clip, dataclasses.replace(scene.people, ids=ids)) is None


def test_a_camera_that_looks_away_denies_nobody() -> None:
    body, clip, people = before_the_camera(2, sees_them=False)
    pose = clip.world_T_cam[2].float()
    assert denied_by(dataclasses.replace(body, places=(pose[:3, 3] - 1.5 * pose[:3, 2]).expand(4, 3).clone()), clip, people) is None


def test_a_person_whom_another_one_hides_from_the_near_camera_is_kept() -> None:
    """Two people who hold each other: the near camera may show the front one only, all the time."""
    body, clip, people = before_the_camera(2, sees_them=False)
    front = torch.ones_like(people.ids[2])  # person 0 fills the picture
    ids = tuple(front if camera == 2 else image for camera, image in enumerate(people.ids))
    assert denied_by(body, clip, dataclasses.replace(people, ids=ids)) is None
