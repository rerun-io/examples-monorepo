import numpy as np
import pytest
from jaxtyping import Float32, Float64, Int64, UInt8, UInt16
from serde.json import from_json, to_json

from k1_splat.apis.adapt_tartanair import Manifest, make_manifest


def test_native_kb4_manifest_preserves_time_and_pose_and_isolates_holdouts() -> None:
    times: Int64[np.ndarray, "81"] = np.arange(1, 82, dtype=np.int64) * 100_000_000
    poses: Float64[np.ndarray, "81 4 4"] = np.tile(np.eye(4), (81, 1, 1))
    poses[:, 0, 3] = np.arange(81)
    manifest: Manifest = from_json(Manifest, to_json(make_manifest("diner", times, poses)))
    assert (manifest.num_train, manifest.num_holdout) == (41, 40)
    assert manifest.camera.camera_model == "kb4"
    assert manifest.camera.fx == 293.82452392578125
    assert manifest.camera.dist == (0.0,) * 4
    assert manifest.baseline_m == 0.25
    assert [f.frame_id for f in manifest.frames if f.split == "holdout"] == list(range(1, 81, 2))
    assert manifest.frames[7].world_T_cam[3] == 7.0
    assert manifest.frames[7].timestamp_ns == 800_000_000
    assert manifest.frames[7].depth_path == "depth_stereo/zero.png"
    assert manifest.frames[8].depth_path == "depth_stereo/000008.png"


def test_stereo_plane_exports_axial_millimeters() -> None:
    cv2 = pytest.importorskip("cv2", reason="Stereo extraction uses simplecv-dev")
    from k1_splat.apis.adapt_tartanair import StereoDepth

    # Independent planar target at 2 m with a 0.25 m baseline. Shift its texture by 40 pixels at 320 px focal length.
    texture: UInt8[np.ndarray, "1400 1400"] = np.random.default_rng(42).integers(0, 256, (1400, 1400), dtype=np.uint8)
    y, x = np.indices((1000, 1000), dtype=np.float32) - 499.5
    radius: Float32[np.ndarray, "h w"] = np.hypot(x, y)
    scale: Float32[np.ndarray, "h w"] = 320 * np.tan(radius / 293.82452) / radius
    left: UInt8[np.ndarray, "h w"] = cv2.remap(texture, 700 + x * scale, 700 + y * scale, cv2.INTER_LINEAR)
    right: UInt8[np.ndarray, "h w"] = cv2.remap(texture, 740 + x * scale, 700 + y * scale, cv2.INTER_LINEAR)
    depth: UInt16[np.ndarray, "h w"] = StereoDepth().estimate_mm(left, right)
    for row in (260, 500, 740):
        assert np.median(depth[row - 20 : row + 20, 480:520]) == pytest.approx(2000, abs=50)
    assert depth[0, 0] == 0
