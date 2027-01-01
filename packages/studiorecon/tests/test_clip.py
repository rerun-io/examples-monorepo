"""The clip: straight lines, the source's pixels, and nothing of a held-out camera."""

from pathlib import Path

import numpy as np
import pytest
import torch
from synthetic import FPS, HEIGHT, K_MATRIX, WIDTH, picture, write_segment

from studiorecon.clip import CameraFrames, Scene, camera_positions, read_cameras, read_clip, serve_clip, write_clip
from studiorecon.contract import CLIP_LAYER, layer_file

INPUTS: tuple[str, ...] = ("rig_00/cam_00", "rig_02/cam_00")


def seen_by(camera: int, frame: int, k_matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """What an output camera must show, from its own intrinsics: right only if its pixels and its K agree."""
    x, y = np.meshgrid(np.arange(size[0], dtype=np.float64), np.arange(size[1], dtype=np.float64))
    u = (x - k_matrix[0, 2]) / k_matrix[0, 0] * K_MATRIX[0, 0] + K_MATRIX[0, 2]
    v = (y - k_matrix[1, 2]) / k_matrix[1, 1] * K_MATRIX[1, 1] + K_MATRIX[1, 2]
    return picture(camera, frame, u, v)


@pytest.mark.integration
def test_the_lens_is_gone_and_the_intrinsics_fit_the_scaled_pixels(tmp_path: Path) -> None:
    from open4dgs.evaluate import psnr

    write_segment(tmp_path / "source.rrd")
    source: CameraFrames = read_cameras(tmp_path / "source.rrd", INPUTS, (4, 20), max_side=240)
    assert source.clip.sizes == ((240, 180), (240, 180))
    assert source.clip.frame_indices.tolist() == list(range(4, 20))
    assert source.clip.fps == pytest.approx(FPS, rel=1e-3)
    for slot, camera in enumerate((0, 2)):
        expected = seen_by(camera, 11, source.clip.K[slot].numpy(), (240, 180))
        assert psnr(source.clip.frames[slot][7].float() / 255.0, torch.from_numpy(expected).float() / 255.0) > 35.0
        assert source.clip.world_T_cam[slot, 0, 3] == pytest.approx(0.5 * camera)


@pytest.mark.integration
def test_the_clip_recording_gives_the_same_cameras_back(tmp_path: Path) -> None:
    from open4dgs.evaluate import psnr

    write_segment(tmp_path / "source.rrd", lens=None)
    source: CameraFrames = read_cameras(tmp_path / "source.rrd", INPUTS, (4, 20), max_side=WIDTH)
    assert source.clip.sizes[0] == (WIDTH, HEIGHT)
    write_clip(layer_file(tmp_path, CLIP_LAYER, source.segment), source)
    with serve_clip(tmp_path) as local:
        clip = read_clip(local, (6, 16), step=3)
        assert local.segment == source.segment
    assert clip.camera_names == INPUTS and clip.frame_indices.tolist() == [6, 9, 12, 15]
    torch.testing.assert_close(clip.K, source.clip.K)
    torch.testing.assert_close(clip.world_T_cam, source.clip.world_T_cam)
    assert psnr(clip.frames[1][1].float() / 255.0, source.clip.frames[1][5].float() / 255.0) > 35.0


@pytest.mark.integration
def test_a_held_out_camera_cannot_change_the_input_frames(tmp_path: Path) -> None:
    write_segment(tmp_path / "source.rrd")
    write_segment(tmp_path / "noise.rrd", noise=(1,))
    truth, noisy = (read_cameras(tmp_path / f"{name}.rrd", INPUTS, (0, 16), max_side=WIDTH) for name in ("source", "noise"))
    for a, b in zip(truth.clip.frames, noisy.clip.frames, strict=True):
        assert torch.equal(a, b)


@pytest.mark.integration
def test_the_positions_of_all_cameras_come_from_the_calibration(tmp_path: Path) -> None:
    write_segment(tmp_path / "source.rrd")
    positions = camera_positions(tmp_path / "source.rrd")
    np.testing.assert_allclose(positions[:, 0], [0.0, 0.5, 1.0], atol=1e-6)  # the middle one is no input


@pytest.mark.integration
def test_a_missing_frame_is_refused(tmp_path: Path) -> None:
    write_segment(tmp_path / "source.rrd")
    with pytest.raises(ValueError, match="does not hold all of the frames"):
        read_cameras(tmp_path / "source.rrd", INPUTS, (10, 30), max_side=WIDTH)


def test_a_window_outside_the_frames_is_refused() -> None:
    with pytest.raises(ValueError, match="window"):
        Scene(name="a", rrd=Path("a.rrd"), cameras=INPUTS, frames=(0, 100), window=(90, 120))
