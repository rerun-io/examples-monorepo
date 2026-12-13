"""FORM-HOI depth decode: inverse-depth pixels to metric depth-video codes, the depth grid's pinhole and the MKV reader."""

from pathlib import Path

import av
import numpy as np
import pytest
from conftest import FORM_HOI_PROBE


def pixel_at(depth_m: float) -> int:
    """The shipped inverse-depth pixel nearest ``depth_m``."""
    return round(65535.0 / (depth_m + 1.0))


def test_pixel_zero_is_no_depth() -> None:
    """Bug: pixel 0 decodes to 65535 / 0 - 1 = inf (or, with a guard on the wrong side, -1 m) instead of code 0, "no depth"."""
    from dataforge.datasets.form_hoi_layers import code_lut, depth_codes

    assert code_lut()[0] == 0
    assert code_lut()[65535] == 0  # 0 m: no depth, never a negative or wrapped code
    assert depth_codes(np.array([[0, pixel_at(2.0)]], dtype=np.uint16)).tolist() == [[0, 200]]


@pytest.mark.parametrize("depth_m", [1.7, 9.6])
def test_round_trip_within_one_code(depth_m: float) -> None:
    """Bug: a wrong decode (millimetres, disparity, or a missing ``- 1``) puts a near hand or the far floor metres off."""
    from dataforge.datasets.form_hoi_layers import DEPTH_METER, MM_PER_CODE, depth_codes, source_step_mm

    code: int = int(depth_codes(np.array([[pixel_at(depth_m)]], dtype=np.uint16))[0, 0])
    assert abs(code / DEPTH_METER - depth_m) * 1000.0 <= MM_PER_CODE / 2 + source_step_mm(depth_m)


def test_far_depth_saturates() -> None:
    """Bug: depth past 10.23 m wraps or becomes a hole instead of the top code, as every dataforge depth video stores it."""
    from simplecv.depth_video import CODE_MAX

    from dataforge.datasets.form_hoi_layers import depth_codes

    assert depth_codes(np.array([[pixel_at(12.0), 1]], dtype=np.uint16)).tolist() == [[CODE_MAX, CODE_MAX]]


def test_quantisation_steps() -> None:
    """Bug: the reported steps confuse the source's inverse-depth step (grows with depth) with the 10 mm code step."""
    from dataforge.datasets.form_hoi_layers import source_step_mm

    assert source_step_mm(2.0) == pytest.approx(0.137, abs=1e-3)
    assert source_step_mm(8.0) == pytest.approx(1.236, abs=1e-3)


def test_depth_camera_is_half_resolution() -> None:
    """Bug: the depth node reuses the colour intrinsics, so the 768x576 cloud back-projects at half its true width."""
    from dataforge.datasets.form_hoi_layers import depth_camera
    from dataforge.datasets.form_hoi_source import FormHoiCamera

    K = np.array([[850.0, 0.0, 720.0], [0.0, 852.0, 530.0], [0.0, 0.0, 1.0]])
    world_T_cam = np.eye(4)
    world_T_cam[:3, 3] = (1.0, 2.0, 3.0)
    camera = FormHoiCamera("back", 1, 2, K, 1536, 1152, world_T_cam)
    intrinsics = depth_camera(camera).intrinsics
    assert (intrinsics.width, intrinsics.height) == (768, 576)
    assert intrinsics.k_matrix[0, 0] == pytest.approx(425.0)
    assert intrinsics.k_matrix[1, 1] == pytest.approx(426.0)
    assert intrinsics.k_matrix[0, 2] == pytest.approx((720.0 + 0.5) / 2 - 0.5)
    assert depth_camera(camera).extrinsics.world_t_cam.tolist() == [1.0, 2.0, 3.0]


def test_mkv_frames_and_pixels(tmp_path: Path) -> None:
    """Bug: the reader drops or repeats frames, or converts gray16le to 8 bits, so the frame count or the depth is wrong."""
    from dataforge.datasets.form_hoi_layers import iter_depth_pixels

    path: Path = tmp_path / "depth.ffv1.mkv"
    frames: list[np.ndarray] = [np.full((8, 16), 7000 + 1000 * index, dtype=np.uint16) for index in range(5)]
    frames[2][0, 0] = 0
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = 16, 8, "gray16le"
        for pixels in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="gray16le")))
        container.mux(stream.encode(None))
    decoded: list[np.ndarray] = list(iter_depth_pixels(path))
    assert len(decoded) == 5
    for got, want in zip(decoded, frames, strict=True):
        np.testing.assert_array_equal(got, want)


def test_check_sidecar_rejects_int64_min_overflow_and_fractional_timestamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P1-10: INT64_MIN wrapping on * 1_000_000 and fractional floats must be rejected by check_sidecar."""
    import pyarrow as pa
    import rerun as rr
    import rerun.chunk as rrc
    from test_form_hoi_source import make_episode

    from dataforge.datasets import form_hoi_layers
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(make_episode(tmp_path, frames=3))

    class FakeReader:
        def __init__(self, values: pa.Array) -> None:
            self._chunk = rrc.Chunk.from_columns("/pts", indexes=[], columns=rr.AnyValues.columns(frame_pts=values))

        def stream(self, **kwargs: object) -> "FakeReader":
            return self

        def drop(self, **kwargs: object) -> "FakeReader":
            return self

        def to_chunks(self) -> list[rrc.Chunk]:
            return [self._chunk]

    # INT64_MIN overflow must be rejected.
    overflow = pa.array([[-(1 << 63), 33, 67]], type=pa.list_(pa.int64()))
    monkeypatch.setattr(form_hoi_layers, "Hdf5Reader", lambda path: FakeReader(overflow))
    with pytest.raises(ValueError, match="bounds"):
        form_hoi_layers.check_sidecar(episode, episode.cameras[0])

    # Fractional float timestamps must be rejected.
    frac = pa.array([[0.5, 33.0, 67.0]], type=pa.list_(pa.float64()))
    monkeypatch.setattr(form_hoi_layers, "Hdf5Reader", lambda path: FakeReader(frac))
    with pytest.raises(ValueError, match="fractional"):
        form_hoi_layers.check_sidecar(episode, episode.cameras[0])


@pytest.mark.integration
def test_probe_sidecar_timing() -> None:
    """Bug: the depth timeline assumes i / 30 s while the sidecar stamps say otherwise (dropped or shifted frames)."""
    if not FORM_HOI_PROBE.is_dir():
        pytest.skip(f"probe episode {FORM_HOI_PROBE} is absent")
    from dataforge.datasets.form_hoi_layers import check_sidecar
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(FORM_HOI_PROBE)
    for camera in episode.cameras:
        check_sidecar(episode, camera)
