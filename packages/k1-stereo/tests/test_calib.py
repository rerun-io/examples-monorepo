import struct
from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Float32

from k1_stereo.calib import ClipHeader, RectifiedStereoCalib, X5CalibPayload, parse_x5_calib_payload, read_clip_header


def test_rectified_geometry() -> None:
    calib: RectifiedStereoCalib = RectifiedStereoCalib(8, 4, 4.0, 2.0, 3.0, 1.0, 0.25)
    assert calib.hfov_deg == pytest.approx(90.0)
    assert calib.vfov_deg == pytest.approx(90.0)
    assert calib.fx_baseline_m == 1.0
    assert calib.scaled_for(4, 8) == RectifiedStereoCalib(4, 8, 2.0, 4.0, 1.5, 2.0, 0.25)
    disp: Float32[np.ndarray, "h w"] = np.array([[-1, 0, 0.5, 0.75, 2, np.nan, np.inf, 4]], np.float32)
    np.testing.assert_allclose(calib.disparity_to_depth(disp, max_depth_m=1.0), [[0, 0, 0, 1, 0.5, 0, 0, 0.25]])


def test_clip(tmp_path: Path) -> None:
    path: Path = tmp_path / "test.clip"
    header: bytes = struct.pack("<8sII7d", b"K1CLIP01", 544, 448, 207, 208, 233, 229, 0.07, 0.1, -0.2)
    path.write_bytes(header + b"F")
    assert read_clip_header(path) == ClipHeader(544, 448, 207.0, 208.0, 233.0, 229.0, 0.07, 0.1, -0.2)
    for bad in (header[:-1], b"K1CLIP02" + header[8:]):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            read_clip_header(path)


def test_x5_layout() -> None:
    payload: bytearray = bytearray(490)
    struct.pack_into("<HH24sBB", payload, 0, 1280, 1088, b"rational_polynomial", 8, 8)
    struct.pack_into("<12d", payload, 30, 657, 658, 621, 558, *range(8))
    struct.pack_into("<12d", payload, 126, 656, 657, 661, 540, *range(8, 16))
    struct.pack_into("<12d", payload, 222, *np.eye(3).flat, -0.07, 0, 0)
    struct.pack_into("<HH5d", payload, 318, 544, 448, 207, 207, 233, 229, 0.07)
    struct.pack_into("<16d", payload, 362, *range(16))
    packet: bytes = struct.pack("<II", 0xCA11B42E, 490) + payload
    calib: X5CalibPayload = parse_x5_calib_payload(packet)
    assert calib == parse_x5_calib_payload(bytes(payload))
    assert (calib.raw_width, calib.raw_height, calib.distortion_model) == (1280, 1088, "rational_polynomial")
    assert calib.left_raw.fx == 657 and calib.right_raw.dist[-1] == 15
    assert calib.extrinsics_t_m[0] == -0.07 and calib.extrinsics_R[1][1] == 1
    assert calib.rectified == RectifiedStereoCalib(544, 448, 207.0, 207.0, 233.0, 229.0, 0.07)
    assert calib.q_matrix[2][3] == 11
    for bad in (packet[9:], b"BAD!" + packet[4:], packet[:4] + bytes(4) + packet[8:], bytes(490)):
        with pytest.raises(ValueError):
            parse_x5_calib_payload(bad)


def test_calibration_validation() -> None:
    with pytest.raises(ValueError):
        RectifiedStereoCalib(544, 448, 207.0, 207.0, 233.0, 229.0, -0.07)
    calib: RectifiedStereoCalib = RectifiedStereoCalib(544, 448, 207.0, 207.0, 233.0, 229.0, 0.07)
    with pytest.raises(ValueError):
        calib.scaled_for(0, 448)
