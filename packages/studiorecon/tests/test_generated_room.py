"""The generated room against the synthetic ring of cameras: the loop, the request and its answer, the layer. No ViewNeXt runs here."""

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from scene_files import SEGMENT, write_scene_folder
from serde.json import to_json
from simplecv.run_record import start_run
from simplecv.video_encoder import encode_h264
from synthetic_scene import synthetic_scene
from viewnext_rerun.client import read_request
from viewnext_rerun.records import JobStatus, RenderSummary

from studiorecon import generated_room
from studiorecon.clip import serve_clip
from studiorecon.contract import GENERATED_ROOM_LAYER, layer_file
from studiorecon.generated_room import GeneratedRoom, build_generated_room, read_generated_room, view_request, write_generated_room
from studiorecon.view_path import CANVAS_WH, VIEWS, CameraPath, camera_loop
from studiorecon.view_poses import FittedCameras


def uneven_clip():
    """Four cameras at uneven angles, one nearer and higher than the others, one turned a little away from the middle."""
    clip = synthetic_scene(cameras=1, frames=1, size=(1280, 720), extra=(1.1, 3.0, 3.6)).clip
    world_T_cam = clip.world_T_cam.clone()
    world_T_cam[1, :3, 3] += 0.8 * world_T_cam[1, :3, 2]
    yaw, _ = cv2.Rodrigues(np.array([0.0, 0.08, 0.0]))
    world_T_cam[2, :3, :3] = world_T_cam[2, :3, :3] @ torch.from_numpy(yaw).float()
    K = clip.K.clone()
    K[3, 0, 0] *= 1.1
    return dataclasses.replace(clip, world_T_cam=world_T_cam, K=K)


def ring_of_stands(radius: float) -> np.ndarray:
    """Twelve stands around the middle of the synthetic room."""
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles), np.full(12, 1.6)], axis=1)


@pytest.mark.parametrize("others", [False, True], ids=["only-the-inputs", "with-other-stands"])
def test_the_loop_passes_every_input_camera_closes_and_keeps_away_from_the_other_stands(others: bool) -> None:
    clip = uneven_clip()
    eyes = clip.world_T_cam[:, :3, 3].double().numpy()
    stands = np.concatenate([eyes, ring_of_stands(2.6)]) if others else eyes
    path = camera_loop(clip, stands)
    assert path.world_T_cam.shape == (VIEWS, 4, 4) and path.K.shape == (VIEWS, 3, 3)
    distance = np.linalg.norm(path.world_T_cam[:, None, :3, 3] - eyes, axis=2)
    for camera, view in enumerate(distance.argmin(axis=0)):
        np.testing.assert_allclose(path.world_T_cam[view], clip.world_T_cam[camera], atol=1e-5)
        scale = CANVAS_WH[0] / clip.sizes[camera][0]
        assert path.K[view, 0, 0] == pytest.approx(clip.K[camera, 0, 0].item() * scale, abs=1e-3)
    np.testing.assert_allclose(path.world_T_cam[0], path.world_T_cam[-1], atol=1e-9)
    # The cameras stand at 0, 1.1, 3.0 and 3.6 radians: the widest gap is the one from the last to the first.
    assert distance[0].argmin() == 3 and distance[np.flatnonzero(distance.min(axis=1) < 1e-3)[1]].argmin() == 0

    assert (np.linalg.det(path.world_T_cam[:, :3, :3]) > 0.999).all()
    assert (path.world_T_cam[:, 2, 1] < -0.6).all(), "every camera must stay upright: its y axis points down"
    outward = path.world_T_cam[:, :3, 3] - (stands.max(axis=0) + stands.min(axis=0)) / 2.0
    turned = np.unwrap(np.arctan2(outward[:, 1], outward[:, 0]))
    assert (np.diff(turned) > 0).all() and turned[-1] - turned[0] == pytest.approx(2 * np.pi, abs=1e-6), "once around"
    away = distance.min(axis=1) > 1.2
    assert away.sum() > 40
    nearest = np.linalg.norm(path.world_T_cam[away][:, None, :3, 3] - stands, axis=2).min(axis=1)
    assert nearest.min() > 0.75, "between the inputs no stand is close"


def test_stands_around_too_small_a_place_have_no_loop() -> None:
    clip = uneven_clip()
    with pytest.raises(ValueError, match="too close to their middle"):
        camera_loop(clip, ring_of_stands(0.9))


def test_an_input_far_inside_the_other_stands_is_passed_too() -> None:
    """The loop comes in to it, as it goes out to the others."""
    clip = uneven_clip()
    eyes = clip.world_T_cam[:, :3, 3].double().numpy()
    path = camera_loop(clip, np.concatenate([eyes, ring_of_stands(6.0)]))
    assert np.linalg.norm(path.world_T_cam[:, None, :3, 3] - eyes, axis=2).min(axis=0).max() < 1e-3


def project(K: np.ndarray, world_T_cam: np.ndarray, point: np.ndarray) -> np.ndarray:
    u, v, z = K @ (np.linalg.inv(world_T_cam) @ np.append(point, 1.0))[:3]
    return np.array([u / z, v / z])


def test_a_request_names_the_same_pixels_as_the_clip(tmp_path: Path) -> None:
    clip = uneven_clip()
    path = camera_loop(clip, clip.world_T_cam[:, :3, 3].double().numpy())
    request = view_request(clip, path)
    assert request.aspect_ratio == "16:9" and [i.name for i in request.cameras.inputs] == list(clip.camera_names)

    # ViewNeXt counts pixels from the picture's corner: a point's place in units of the picture's width and height is the same.
    point = np.array([0.2, -0.1, 1.0])
    first = clip.camera_names.index("rig_03/cam_00")  # where the loop starts
    ours = project(clip.K[first].double().numpy(), clip.world_T_cam[first].double().numpy(), point)
    target, lens = request.cameras.targets.path, request.cameras.inputs[first]
    for K, c2w in ((target.K[0], target.c2w[0]), (lens.K, lens.c2w)):
        np.testing.assert_allclose(project(np.array(K), np.array(c2w), point) / CANVAS_WH, (ours + 0.5) / clip.sizes[first], atol=1e-6)
    photo = cv2.imdecode(np.frombuffer(request.images[1], np.uint8), cv2.IMREAD_COLOR_RGB)
    assert photo.shape == (CANVAS_WH[1], CANVAS_WH[0], 3)


def test_pictures_of_another_shape_are_refused() -> None:
    clip = synthetic_scene(frames=1, size=(160, 120)).clip
    with pytest.raises(ValueError, match="16:9"):
        view_request(clip, camera_loop(clip, clip.world_T_cam[:, :3, 3].double().numpy()))


@pytest.mark.integration
def test_the_stage_asks_once_and_keeps_an_answer_only_for_its_own_cameras_and_caption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene = synthetic_scene(size=(160, 90))
    write_scene_folder(tmp_path, scene)
    stands = scene.clip.world_T_cam[:, :3, 3].double().numpy()
    asked: list[tuple[str, int]] = []
    status: list[JobStatus] = ["FAILED", "COMPLETED"]

    def viewnext(request: Path, caption: str, seed: int) -> None:
        """Every view in its own grey; the first call fails."""
        asked.append((caption, seed))
        count = len(read_request(request).cameras.targets.path.c2w)
        grey = torch.arange(40, 40 + count, dtype=torch.uint8)[:, None, None, None]
        encode_h264(grey.expand(count, 3, CANVAS_WH[1], CANVAS_WH[0]).contiguous(), 24.0, request / "video.mp4")
        summary = RenderSummary("request_0", "photos", "video", "768p", "r", status[len(asked) - 1], 1.0, caption, None, None)
        (request / "summary.json").write_text(to_json(summary))
        if summary.status == "FAILED":
            raise RuntimeError("no memory")

    monkeypatch.setattr(generated_room, "render_views", viewnext)
    monkeypatch.setattr(generated_room, "find", lambda rgb, options: rgb[..., 0] > 128)
    with pytest.raises(RuntimeError, match="no memory"):
        build_generated_room(tmp_path, SEGMENT, stands, "a hall", 7)
    for _ in range(2):  # a failed answer is asked for again, a good one is not
        build_generated_room(tmp_path, SEGMENT, stands, "a hall", 7)
    assert asked == [("a hall", 7)] * 2
    with serve_clip(tmp_path, (GENERATED_ROOM_LAYER,)) as local:
        views = read_generated_room(local)
    np.testing.assert_allclose(views.rgb[:, 300, 700, 1], np.arange(40, 40 + VIEWS), atol=2)
    np.testing.assert_array_equal(views.people[:, 300, 700], views.rgb[:, 300, 700, 0] > 128)
    np.testing.assert_allclose(views.asked.world_T_cam, camera_loop(scene.clip, stands).world_T_cam, atol=1e-6)
    np.testing.assert_allclose(views.fitted.world_T_cam, views.asked.world_T_cam, atol=1e-6)
    assert (views.fitted.points == 0).all(), "a grey view shows nothing that could move its camera"

    with pytest.raises(ValueError, match="another caption"):
        build_generated_room(tmp_path, SEGMENT, stands, "a gym", 7)
    other = tmp_path / "other"
    write_scene_folder(other, synthetic_scene(size=(160, 90), start=0.4))
    (tmp_path / GENERATED_ROOM_LAYER).rename(other / GENERATED_ROOM_LAYER)
    with pytest.raises(ValueError, match="other input cameras"):
        build_generated_room(other, SEGMENT, stands, "a hall", 7)


@pytest.mark.integration
def test_the_layer_gives_views_cameras_and_masks_back(tmp_path: Path) -> None:
    scene = synthetic_scene(size=(160, 90))
    write_scene_folder(tmp_path, scene)
    rng = np.random.default_rng(0)
    asked = CameraPath(np.tile(scene.clip.world_T_cam.double().numpy(), (2, 1, 1)), rng.random((8, 3, 3)) + 100.0)
    moved = asked.world_T_cam.copy()
    moved[:, :3, 3] += 0.1
    views = GeneratedRoom(
        rgb=rng.integers(0, 256, (8, 90, 160, 3), dtype=np.uint8),
        asked=asked,
        fitted=FittedCameras(world_T_cam=moved, error_px=np.append(rng.random(7), np.inf), points=np.arange(8)),
        people=rng.random((8, 90, 160)) > 0.5,
    )
    write_generated_room(layer_file(tmp_path, GENERATED_ROOM_LAYER, SEGMENT), SEGMENT, views, start_run("test", source=Path(__file__)))
    with serve_clip(tmp_path, (GENERATED_ROOM_LAYER,)) as local:
        back = read_generated_room(local)
    np.testing.assert_array_equal(back.rgb, views.rgb)
    np.testing.assert_array_equal(back.people, views.people)
    np.testing.assert_allclose(back.asked.world_T_cam, asked.world_T_cam, atol=1e-6)
    np.testing.assert_allclose(back.asked.K, asked.K, atol=1e-4)
    np.testing.assert_allclose(back.fitted.world_T_cam, moved, atol=1e-6)
    np.testing.assert_array_equal(back.fitted.error_px, views.fitted.error_px)
    np.testing.assert_array_equal(back.fitted.points, views.fitted.points)
