"""``MultiViewClip.select_cameras``: every per-camera field follows the chosen cameras."""

import dataclasses

import pytest
import torch


def test_every_field_follows_the_chosen_cameras_in_their_order() -> None:
    pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")
    from wall_helpers import wall_clip

    frames = [torch.full((2, 8, 8, 3), camera, dtype=torch.uint8) for camera in range(3)]
    clip = wall_clip(frames)
    clip = dataclasses.replace(clip, K=clip.K * torch.arange(1.0, 4.0)[:, None, None], stored_sizes=((8, 8), (16, 16), (24, 24)))
    part = clip.select_cameras((2, 0))
    assert part.camera_names == ("rig_02/cam_00", "rig_00/cam_00") and part.stored_sizes == ((24, 24), (8, 8))
    assert [int(video[0, 0, 0, 0]) for video in part.frames] == [2, 0]
    torch.testing.assert_close(part.K, clip.K[[2, 0]])
    assert part.lenses == () and len(part.valid) == len(part.world_T_cam) == 2
