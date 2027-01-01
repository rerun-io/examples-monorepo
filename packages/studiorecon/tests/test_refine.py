"""The path of the cleaned views, and what ArtiFixer is given: the room alone, the input pictures as references."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scene_files import SEGMENT, write_scene_folder
from synthetic_models import room_model
from synthetic_scene import synthetic_scene

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")


def test_the_camera_goes_around_once_up_and_down_and_keeps_looking_at_the_same_places() -> None:
    from studiorecon.refine import RefineConfig, refine_path
    from studiorecon.view_path import camera_loop

    clip = synthetic_scene(size=(320, 180)).clip
    poses = clip.world_T_cam.double().numpy()
    loop = camera_loop(clip, poses[:, :3, 3])
    flat = refine_path(loop, poses, RefineConfig(height=0.0))
    path = refine_path(loop, poses, RefineConfig(height=0.15, waves=4))
    assert path.world_T_cam.shape == (240, 4, 4) and path.K.shape == (240, 3, 3)
    np.testing.assert_allclose(flat.world_T_cam[[0, 120]], loop.world_T_cam[[0, 72]], atol=1e-9)
    assert np.linalg.norm(flat.world_T_cam[-1, :3, 3] - flat.world_T_cam[0, :3, 3]) > 0.01, "the closing view is not drawn twice"

    lift = path.world_T_cam[:, :3, 3] - flat.world_T_cam[:, :3, 3]
    radius = np.linalg.norm(flat.world_T_cam[:, :3, 3] - flat.world_T_cam[:, :3, 3].mean(axis=0), axis=1).mean()
    np.testing.assert_allclose(lift[:, :2], 0.0, atol=1e-6)  # z is up in this room
    np.testing.assert_allclose([lift[:, 2].max(), lift[:, 2].min()], [0.15 * radius, -0.15 * radius], rtol=1e-6)
    assert (np.diff(np.sign(lift[lift[:, 2].nonzero()[0], 2])) != 0).sum() == 7, "four waves"

    aim = flat.world_T_cam[:, :3, 3] + radius * flat.world_T_cam[:, :3, 2]
    seen = np.einsum("nji,nj->ni", path.world_T_cam[:, :3, :3], aim - path.world_T_cam[:, :3, 3])
    np.testing.assert_allclose(seen[:, :2], 0.0, atol=1e-6)  # still in the middle of the picture
    np.testing.assert_allclose(path.world_T_cam[:, 2, 0], flat.world_T_cam[:, 2, 0], atol=1e-5)  # a pitch does not roll the camera
    np.testing.assert_allclose(np.linalg.det(path.world_T_cam[:, :3, :3]), 1.0, atol=1e-9)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="gsplat renders on CUDA only")
def test_the_room_is_drawn_along_the_path_cleaned_and_read_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from open4dgs.trigs_adapter import TrainedClip
    from simplecv.run_record import start_run

    from studiorecon import refine
    from studiorecon.clip import layer_file, serve_clip
    from studiorecon.contract import REFINED_ROOM_LAYER
    from studiorecon.view_path import CameraPath

    scene = synthetic_scene(size=(320, 240), extra=(0.4,))
    given: dict[str, torch.Tensor] = {}

    def clean_pictures(pictures, opacity, K, world_T_cam, references, caption):  # noqa: ANN001, ANN202
        given.update(pictures=pictures, opacity=opacity)
        assert references is scene.clip and caption == "a room"
        return 255 - pictures

    monkeypatch.setattr(refine, "clean_pictures", clean_pictures)
    model = room_model(scene, points_per_camera=40_000)
    room = TrainedClip.from_params(dict(model.params), model.meta, torch.device("cuda"))
    path = CameraPath(scene.clip.world_T_cam[3:].double().numpy(), scene.clip.K[3:].double().numpy())
    rgb = refine.clean_path(room, path, scene.clip, "a room")
    error = (given["pictures"].float() - torch.from_numpy(scene.empty_rgb[3:]).float()).abs().mean()
    assert error < 20.0 and given["opacity"].mean() > 0.9, "the right cameras"
    write_scene_folder(tmp_path, scene)
    refine.write_refined_room(layer_file(tmp_path, REFINED_ROOM_LAYER, SEGMENT), SEGMENT, rgb, path, start_run("test", source=Path(__file__)))
    with serve_clip(tmp_path, (REFINED_ROOM_LAYER,)) as local:
        back, cameras = refine.read_refined_room(local)
    np.testing.assert_array_equal(back, 255 - given["pictures"].numpy())
    np.testing.assert_allclose(cameras.K, path.K, atol=1e-4)
    np.testing.assert_allclose(cameras.world_T_cam, path.world_T_cam, atol=1e-6)
