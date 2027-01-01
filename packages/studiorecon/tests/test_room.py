"""The room against the synthetic scene: plates without people, start points on the walls, and a held-out view after training."""

import dataclasses
from pathlib import Path

import cv2
import depth_png
import numpy as np
import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from open4dgs.catalog_clip import scale_intrinsics  # noqa: E402
from open4dgs.prior import ClipPriors  # noqa: E402
from simplecv.run_record import read_run_record, start_run  # noqa: E402
from synthetic_scene import ROOM, SyntheticScene, synthetic_scene  # noqa: E402

from studiorecon import room  # noqa: E402
from studiorecon.canvas import fit_canvas  # noqa: E402
from studiorecon.clip import CameraFrames, raster_clip, serve_clip, write_clip  # noqa: E402
from studiorecon.contract import CLIP_LAYER, ROOM_LAYER, layer_file  # noqa: E402
from studiorecon.generated_room import GeneratedRoom  # noqa: E402
from studiorecon.room import (  # noqa: E402
    Plates,
    RoomConfig,
    ViewsConfig,
    add_views,
    keep_inputs,
    lift_plates,
    make_plates,
    pick_cameras,
    train_room,
    write_room,
)
from studiorecon.view_path import CameraPath  # noqa: E402
from studiorecon.view_poses import FittedCameras  # noqa: E402


def truth_plates(scene: SyntheticScene) -> Plates:
    size: tuple[int, ...] = scene.empty_rgb.shape[1:3]
    return Plates(rgb=tuple(torch.from_numpy(scene.empty_rgb)), seen=tuple(torch.ones(size, dtype=torch.bool) for _ in scene.empty_rgb))


def test_plates_show_the_empty_room_wherever_a_pixel_was_free() -> None:
    scene: SyntheticScene = synthetic_scene(frames=24)
    plates: Plates = make_plates(scene.clip, scene.people, RoomConfig(grow_px=2, min_views=3), torch.device("cpu"))
    for camera, (rgb, seen) in enumerate(zip(plates.rgb, plates.seen, strict=True)):
        mostly_covered = scene.people.mask(camera).sum(dim=0) > 12
        assert (mostly_covered & seen).any(), "the scene must hold pixels that a plain median gets wrong"
        assert 0.8 < seen.float().mean() < 1.0
        np.testing.assert_array_equal(rgb.numpy()[seen], scene.empty_rgb[camera][seen])


def test_start_points_lie_on_the_walls_in_the_walls_colours() -> None:
    scene: SyntheticScene = synthetic_scene()
    plates: Plates = truth_plates(scene)
    depth = torch.from_numpy(scene.empty_depth_m).clone()
    for camera, seen in enumerate(plates.seen):
        seen[40:80, 60:100] = False
        depth[camera, 40:80, 60:100] = 0.5  # what a person would put there
        depth[camera, :5] = 0.0  # no depth
    cloud = lift_plates(scene.clip, plates, depth, RoomConfig(points_per_camera=5000), seed=0)
    assert cloud.num_rows == 4 * 5000
    to_walls = np.minimum(np.abs(cloud.positions - ROOM[0]), np.abs(cloud.positions - ROOM[1]))
    assert to_walls.min(axis=1).max() < 1e-3
    assert (cloud.positions > ROOM[0] - 1e-3).all() and (cloud.positions < ROOM[1] + 1e-3).all()
    # The room has two shades of three colours (synthetic_scene): a point has the shade of its own checker field.
    field = np.floor(cloud.positions * 2.0 + 1e-6).sum(axis=1) % 2
    inside = (np.abs(cloud.positions * 2.0 - np.round(cloud.positions * 2.0)) > 0.02).sum(axis=1) >= 2
    assert cloud.colors[inside & (field == 1)].mean() > 1.4 * cloud.colors[inside & (field == 0)].mean()


def test_the_rasterizers_camera_sees_a_pixels_wall_point_half_a_pixel_further() -> None:
    """gsplat samples pixel ``(u, v)`` at ``(u + 0.5, v + 0.5)``; the scene is drawn with pixel centres at integers."""
    scene: SyntheticScene = synthetic_scene()
    plates: Plates = truth_plates(scene)
    for camera, seen in enumerate(plates.seen):
        seen[:] = False
        seen[70, 33] = camera == 1
    (point,) = lift_plates(scene.clip, plates, torch.from_numpy(scene.empty_depth_m), RoomConfig(), seed=0).positions
    clip = raster_clip(scene.clip)
    u, v, z = clip.K[1].numpy() @ (np.linalg.inv(clip.world_T_cam[1].numpy()) @ np.append(point, 1.0))[:3]
    np.testing.assert_allclose((u / z, v / z), (33.5, 70.5), atol=1e-2)


@pytest.mark.integration
def test_the_layer_gives_plates_depth_and_normals_back_on_the_clip(tmp_path: Path) -> None:
    scene: SyntheticScene = synthetic_scene()
    plates: Plates = truth_plates(scene)
    plates.seen[2][:30] = False
    maps = tuple(torch.tensor([30, 128, 220], dtype=torch.uint8).expand(2, *seen.shape, 3) for seen in plates.seen)
    priors = ClipPriors(scene.clip.camera_names, scene.clip.frame_indices[:2], tuple(m[..., 0].half() for m in maps), maps)
    write_clip(layer_file(tmp_path, CLIP_LAYER, "synthetic"), CameraFrames(clip=scene.clip, segment="synthetic", times_ns=np.arange(8, dtype=np.int64) * 33_333_333))
    run = start_run(RoomConfig(), source=Path(__file__))
    write_room(layer_file(tmp_path, ROOM_LAYER, "synthetic"), "synthetic", scene.clip, plates, torch.from_numpy(scene.empty_depth_m), priors, run)

    camera: str = scene.clip.camera_names[2]
    with serve_clip(tmp_path, (ROOM_LAYER,)) as local:
        row = local.dataset.filter_segments("synthetic").filter_contents(f"/world/{camera}/pinhole/pred/studiorecon/**").reader(index=None).to_arrow_table().to_pylist()[0]
        assert read_run_record(local.dataset, "synthetic", ROOM_LAYER).config == repr(RoomConfig())
    root: str = f"/world/{camera}/pinhole/pred/studiorecon/room"
    depth_mm = depth_png.decode(bytes(row[f"{root}/depth:EncodedDepthImage:blob"][0]))
    np.testing.assert_allclose(depth_mm / row[f"{root}/depth:EncodedDepthImage:meter"][0], scene.empty_depth_m[2], atol=6e-4)
    for kind, image in (("plate", scene.empty_rgb[2]), ("normals", maps[2][0].numpy())):
        bgr = cv2.imdecode(np.frombuffer(bytes(row[f"{root}/{kind}:EncodedImage:blob"][0]), dtype=np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(bgr[..., ::-1], image)
    seen = np.frombuffer(bytes(row[f"{root}/seen:SegmentationImage:buffer"][0]), dtype=np.uint8).reshape(plates.seen[2].shape)
    np.testing.assert_array_equal(seen, plates.seen[2])


def test_views_join_the_plates_as_cameras_of_the_same_room_without_what_is_not_the_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wall point that a plate and a generated view of another size both see has one colour in both, and the weights fall between the inputs."""
    scene = synthetic_scene(size=(320, 180))
    # 33 views on the ring; the input cameras stand at views 0, 8, 16 and 24, the closing view at the first again.
    around = synthetic_scene(cameras=32, size=(16, 9), frames=1).clip.world_T_cam.double().numpy()
    asked = np.concatenate([around, around[:1]])
    canvas = fit_canvas((320, 180))
    shown = synthetic_scene(size=canvas.view_wh, frames=1)
    rgb = np.repeat(shown.empty_rgb, 8, axis=0)
    rgb = np.concatenate([rgb, rgb[:1]])
    people = np.zeros(rgb.shape[:3], dtype=bool)
    people[8, 300:360, 600:700] = True
    sticks = np.zeros_like(people)
    sticks[8, 100:104, 900:1100] = True
    near = torch.full((33, 180, 320), 3.0, dtype=torch.float16)
    near[8, 120:, 280:] = 0.8
    near[8, :10, :10] = 0.0  # no depth is not near
    monkeypatch.setattr(room, "find", lambda rgb, options: sticks[:len(rgb)])
    monkeypatch.setattr(room, "view_depth", lambda clip: near[[int(name[-3:]) for name in clip.camera_names]])
    K = np.tile(scale_intrinsics(scene.clip.K[0].double().numpy(), scene.clip.sizes[0], canvas.view_wh), (33, 1, 1))
    made = asked.copy()
    made[:, :3, 3] += 0.05  # the generator did not quite follow
    points, error_px = np.full(33, 99), np.ones(33)
    points[30], error_px[31] = 29, 4.1
    views = GeneratedRoom(rgb, CameraPath(asked, K), FittedCameras(made, error_px, points), people)
    scene.clip.valid[2][:, :6] = False
    plates = Plates(rgb=tuple(torch.from_numpy(scene.empty_rgb)), seen=scene.clip.valid)
    inputs = dataclasses.replace(scene.clip, stored_sizes=((1920, 1080),) * 4, lenses=(None,) * 4)  # as the catalog gives them
    clip, pictures, trust = add_views(inputs, plates, views, ViewsConfig(grow_px=2))

    assert clip.camera_names[4:] == tuple(f"view_{view:03d}" for view in range(33) if view not in (30, 31)), "a view without a known camera is left out"
    assert len(clip.camera_names) == len(pictures.rgb) == len(pictures.seen) == 4 + 31 and len(trust) == 31
    assert clip.camera_names[:4] == scene.clip.camera_names and set(clip.sizes) == {(320, 180)}
    for station, camera in ((0, 0), (8, 1), (16, 2), (24, 3), (30, 0)):
        np.testing.assert_allclose(clip.world_T_cam[4 + station, :3, 3], scene.clip.world_T_cam[camera, :3, 3] + 0.05, atol=1e-5)
        np.testing.assert_allclose(clip.K[4 + station], scene.clip.K[camera], atol=1e-3)
        assert (pictures.rgb[4 + station].int() - plates.rgb[camera].int()).abs().float().mean() < 3.0
    seen = pictures.seen[4 + 8]
    for name, row, column, expected in (
        ("a person", 76, 150, False),
        ("a stick", 23, 230, False),
        ("a near tripod", 150, 300, False),
        ("the mark", 170, 30, False),
        ("the edge that an input lacks", 90, 3, False),
        ("a corner without depth", 5, 12, True),
        ("the wall", 60, 60, True),
    ):
        assert seen[row, column] == expected, name
    assert pictures.seen[4 + 9][76, 150], "a mask belongs to one view"
    some, _ = pick_cameras(clip, pictures, (0, 4, 34))
    assert some.camera_names == (scene.clip.camera_names[0], "view_000", "view_032")
    np.testing.assert_allclose([trust[view] for view in (0, 2, 4, 6, 8, 30)], [0.6, 0.4, 0.2, 0.4, 0.6, 0.6], atol=1e-6)

    lost = dataclasses.replace(views, fitted=dataclasses.replace(views.fitted, points=np.zeros(33, dtype=np.int64)))
    with pytest.raises(ValueError, match="no generated view"):
        add_views(scene.clip, plates, lost, ViewsConfig())


def test_no_pixel_beside_a_bar_teaches_the_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """3:2 photos lie between bars above and below on a 4:3 canvas; the lens of a view is the photo's again."""
    scene = synthetic_scene(size=(300, 200), frames=1)
    canvas = fit_canvas((300, 200))
    K = np.stack([canvas.view_from_photo(k) for k in scene.clip.K.double().numpy()])
    poses = scene.clip.world_T_cam.double().numpy()
    rgb = synthetic_scene(size=canvas.view_wh, frames=1).empty_rgb
    views = GeneratedRoom(rgb, CameraPath(poses, K), FittedCameras(poses, np.ones(4), np.full(4, 99)), np.zeros(rgb.shape[:3], dtype=bool))
    monkeypatch.setattr(room, "find", lambda rgb, options: np.zeros(rgb.shape[:3], dtype=bool))
    monkeypatch.setattr(room, "view_depth", lambda clip: torch.full((4, 200, 300), 3.0, dtype=torch.float16))
    clip, pictures, _ = add_views(scene.clip, Plates(rgb=tuple(torch.from_numpy(scene.empty_rgb)), seen=scene.clip.valid), views, ViewsConfig(grow_px=4))
    np.testing.assert_allclose(clip.K[4:], scene.clip.K, atol=1e-3)
    for seen in pictures.seen[4:]:
        assert not seen[:5].any() and not seen[-5:].any(), "the rims beside the bars"
        assert seen[10:170].all(), "the sides have no bar"


@pytest.mark.integration
def test_a_trained_room_shows_a_held_out_view_better_than_the_nearest_plate() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    from open4dgs.evaluate import psnr
    from open4dgs.trigs_adapter import camera_config

    scene: SyntheticScene = synthetic_scene(size=(320, 240))
    config = RoomConfig()
    config = dataclasses.replace(config, points_per_camera=20_000, train=dataclasses.replace(config.train, steps=500))
    cloud = lift_plates(scene.clip, truth_plates(scene), torch.from_numpy(scene.empty_depth_m), config, seed=0)
    model, _ = train_room(scene.clip, truth_plates(scene), cloud, config)

    unseen: SyntheticScene = synthetic_scene(size=(320, 240), start=np.pi / 4)
    held_out = raster_clip(unseen.clip)
    cameras = camera_config(held_out.world_T_cam, held_out.K, held_out.sizes, torch.device("cuda"))
    for camera in range(4):
        truth = torch.from_numpy(unseen.empty_rgb[camera]) / 255.0
        assert psnr(model.render(cameras, camera, 0)[0].cpu(), truth) > 3.0 + psnr(torch.from_numpy(scene.empty_rgb[camera]) / 255.0, truth)


@pytest.mark.integration
def test_views_from_between_the_cameras_teach_the_room_and_the_model_keeps_the_input_cameras() -> None:
    """The middle of the scene's second half has no plate; views from there, the last cameras of the clip, show it."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    from open4dgs.evaluate import psnr
    from open4dgs.trigs_adapter import camera_config

    # Two input cameras side by side; the others are the views, one of them left out for the test.
    scene: SyntheticScene = synthetic_scene(cameras=1, size=(320, 240), extra=(0.5, 2.6, 3.1, 3.7, 4.3, 3.4))
    config = RoomConfig(points_per_camera=20_000, train=dataclasses.replace(RoomConfig().train, steps=500))
    depth = torch.from_numpy(scene.empty_depth_m)
    truth = torch.from_numpy(scene.empty_rgb[6]) / 255.0
    scores: list[float] = []
    for views in (0, 4):
        part = list(range(2 + views))
        clip, plates = pick_cameras(scene.clip, truth_plates(scene), part)
        settings = dataclasses.replace(config, views=ViewsConfig() if views else None)
        model, _ = train_room(clip, plates, lift_plates(clip, plates, depth[part], settings, seed=0), settings, (0.5,) * views)
        assert len(model.cameras) == len(part)
        model = keep_inputs(model, 2, settings.train)
        assert model.meta.sizes == ((320, 240),) * 2 and len(model.cameras) == len(model.params["cam_gain"]) == 2
        raster = raster_clip(scene.clip)
        cameras = camera_config(raster.world_T_cam, raster.K, raster.sizes, torch.device("cuda"))
        scores.append(psnr(model.render(cameras, 6, 0)[0].cpu(), truth))
        assert psnr(model.render(model.cameras, 1, 0, appearance=True)[0].cpu(), torch.from_numpy(scene.empty_rgb[1]) / 255.0) > 20.0
    assert scores[1] > scores[0] + 5.0, scores


@pytest.mark.integration
def test_a_training_in_two_parts_goes_on_from_the_first_and_takes_more_views() -> None:
    """The second part gets a view of a place that the first part never saw; a stop in between costs nothing elsewhere."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    from open4dgs.evaluate import psnr

    scene: SyntheticScene = synthetic_scene(cameras=1, size=(320, 240), extra=(0.5, 2.6, 3.1, 3.4))
    config = RoomConfig(points_per_camera=20_000, train=dataclasses.replace(RoomConfig().train, steps=600), views=ViewsConfig())
    clip, plates = pick_cameras(scene.clip, truth_plates(scene), range(4))
    cloud = lift_plates(clip, plates, torch.from_numpy(scene.empty_depth_m[:4]), config, seed=0)
    parts = [dataclasses.replace(config.train, steps=300, schedule_steps=600, schedule_start=start) for start in (0, 300)]
    draft, _ = train_room(clip, plates, cloud, dataclasses.replace(config, train=parts[0]), (0.5, 0.5))
    model, _ = train_room(scene.clip, truth_plates(scene), cloud, dataclasses.replace(config, train=parts[1]), (0.5, 0.5, 0.5), draft)
    whole, _ = train_room(clip, plates, cloud, config, (0.5, 0.5))
    assert len(model.cameras) == 5 and len(draft.cameras) == 4

    def score(room, camera: int) -> float:  # noqa: ANN001
        return psnr(room.render(model.cameras, camera, 0)[0].cpu(), torch.from_numpy(scene.empty_rgb[camera]) / 255.0)

    found = {name: (score(room, 1), score(room, 4)) for name, room in (("draft", draft), ("whole", whole), ("model", model))}
    assert found["model"][0] > max(found["draft"][0], found["whole"][0] - 1.5), found
    # 1.3 dB when this was written: the training adds no Gaussians, so a place without start points gains little.
    assert found["model"][1] > max(found["draft"][1], found["whole"][1]) + 0.5, found
