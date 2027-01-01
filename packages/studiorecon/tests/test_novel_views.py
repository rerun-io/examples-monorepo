"""Videos from cameras without pictures: what a scene file may ask for, the cleaned room that is kept, and the frames that come out."""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from scene_files import SEGMENT, write_benchmark, write_scene_folder
from synthetic_models import write_models
from synthetic_scene import synthetic_scene

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")
SIZE: tuple[int, int] = (192, 144)


def test_a_scene_names_the_views_to_draw(tmp_path: Path) -> None:
    from studiorecon.benchmark_file import read_scene
    from studiorecon.clip import view_cameras

    file = write_benchmark(tmp_path)
    assert read_scene(file, tmp_path, "take")[0].novel_views == (), "a held-out camera is not drawn by itself"
    lens, pose = "[[90, 0, 95.5], [0, 90, 71.5], [0, 0, 1]]", "[[1, 0, 0, 2.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]"
    file.write_text(file.read_text() + f'novel_views = [{{ name = "rig_90/cam_00", K = {lens}, world_T_cam = {pose} }}]\n')
    scene, _ = read_scene(file, tmp_path, "take")
    (camera,) = view_cameras(scene)  # needs no recording
    assert camera.name == "rig_90/cam_00" and camera.lens[0, 2] == 95.5 and camera.pose[0, 3] == 2.5


@pytest.mark.parametrize(
    ("view", "message"),
    [
        ({"name": "left"}, "rig_NN/cam_MM"),
        ({"name": "rig_90/cam_00", "K": np.eye(3).tolist()}, "both K and world_T_cam"),
        ({"name": "rig_90/cam_00", "K": np.eye(4).tolist(), "world_T_cam": np.eye(4).tolist()}, "K must be 3x3"),
    ],
)
def test_a_view_that_is_no_camera_is_refused(view: dict, message: str) -> None:
    from studiorecon.clip import NovelView

    with pytest.raises(ValueError, match=message):
        NovelView(**view)


@pytest.mark.integration
def test_the_lens_and_pose_of_a_camera_come_without_its_pictures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from studiorecon import clip

    write_scene_folder(tmp_path, synthetic_scene(size=SIZE))
    rrd = tmp_path / "clip" / f"{SEGMENT}.rrd"
    names = ("rig_02/cam_00", "rig_01/cam_00")
    full = clip.read_cameras(rrd, names, (0, 1), 96).clip
    monkeypatch.setattr(clip, "CatalogVideoReader", None)  # nothing may be decoded
    for camera, name, K, pose in zip(clip.read_lenses(rrd, names, 96), names, full.K, full.world_T_cam, strict=True):
        assert camera.name == name
        np.testing.assert_allclose(camera.lens, K, atol=1e-4)
        np.testing.assert_allclose(camera.pose, pose, atol=1e-6)


@pytest.mark.integration
def test_a_cleaned_room_is_kept_for_its_room_camera_and_caption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from studiorecon import clean_up
    from studiorecon.clip import ViewCamera

    scene = synthetic_scene(size=SIZE)
    write_scene_folder(tmp_path, scene)
    write_models(tmp_path, SEGMENT, scene)
    room = tmp_path / "room" / f"{SEGMENT}.pt"
    calls: list[str] = []
    picture = torch.randint(0, 256, (SIZE[1], SIZE[0], 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))

    def clean_view(model, K, world_T_cam, references, caption):  # noqa: ANN001, ANN202
        assert references.camera_names == scene.clip.camera_names and references.sizes[0] == SIZE
        calls.append(caption)
        return picture

    monkeypatch.setattr(clean_up, "clean_view", clean_view)
    first, second = (ViewCamera(f"rig_9{i}/cam_00", scene.clip.K[i].double().numpy(), scene.clip.world_T_cam[i].double().numpy()) for i in range(2))
    for _ in range(2):
        assert torch.equal(clean_up.clean_rooms(room, [first], "a hall")[first.name], picture)
    assert len(calls) == 1 and (tmp_path / "clean_room_rig_90_cam_00" / f"{SEGMENT}.rrd").exists()
    assert set(clean_up.clean_rooms(room, [first, second], "a hall")) == {first.name, second.name}
    assert len(calls) == 2, "only the new camera"
    moved = dataclasses.replace(first, pose=first.pose + 0.01 * np.eye(4, k=3))
    clean_up.clean_rooms(room, [moved], "a hall")
    clean_up.clean_rooms(room, [moved], "a gym")
    later = room.stat().st_mtime + 100.0
    os.utime(room, (later, later))
    clean_up.clean_rooms(room, [moved], "a gym")
    assert calls == ["a hall"] * 3 + ["a gym"] * 2


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="gsplat renders on CUDA only")
def test_two_windows_share_a_cleaned_room_and_give_every_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cameras to draw are in no recording: their pictures cannot be read."""
    from studiorecon import clean_up
    from studiorecon.clip import ViewCamera, serve_clip
    from studiorecon.novel_views import build_novel_views, novel_view_entity

    scene, elsewhere = synthetic_scene(size=(320, 240)), synthetic_scene(size=(320, 240), start=0.4)
    cameras = [ViewCamera(f"rig_9{c}/cam_00", elsewhere.clip.K[c].double().numpy(), elsewhere.clip.world_T_cam[c].double().numpy()) for c in range(2)]
    empty = {camera.pose.tobytes(): torch.from_numpy(elsewhere.empty_rgb[c]) for c, camera in enumerate(cameras)}
    calls: list[int] = []

    def clean_view(model, K, world_T_cam, references, caption):  # noqa: ANN001, ANN202
        calls.append(1)
        return empty[world_T_cam.double().numpy().tobytes()]

    monkeypatch.setattr(clean_up, "clean_view", clean_view)
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        write_scene_folder(folder, scene)
        write_models(folder, SEGMENT, scene)
    (second / "room" / f"{SEGMENT}.pt").unlink()
    room = first / "room" / f"{SEGMENT}.pt"
    build_novel_views(first, SEGMENT, 0, (0, 8), cameras, "a room")
    assert len(calls) == 2
    build_novel_views(second, SEGMENT, 0, (0, 8), cameras, "a room", room)
    assert len(calls) == 2, "the second window takes the pictures that the first one left"
    assert not list(second.glob("clean_room*"))

    with serve_clip(second, ("novel_views_w000",)) as local:
        table = local.dataset.filter_segments(SEGMENT).filter_contents("/world/rig_90/**").reader(index="frame_index").to_arrow_table()
    for kind in ("cleaned", "uncleaned"):
        samples = table.column(f"{novel_view_entity('rig_90/cam_00', kind)}:VideoStream:sample").to_pylist()
        assert len([sample for sample in samples if sample]) == 8 and table.column("frame_index").to_pylist() == list(range(8))
