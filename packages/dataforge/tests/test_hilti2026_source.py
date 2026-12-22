"""Unit tests for Hilti 2026 raw readers: ROS 2 .db3 CDR parsing, Kalibr YAML, TUM GT, masks, and SEQUENCES.md."""

from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation


def _cdr_header(timestamp_ns: int, frame_id: str) -> bytes:
    """Encode a ROS 2 little-endian CDR encapsulation + ``std_msgs/Header``."""
    sec: int = timestamp_ns // 1_000_000_000
    nsec: int = timestamp_ns % 1_000_000_000
    raw_id: bytes = frame_id.encode("utf-8") + b"\x00"
    return b"\x00\x01\x00\x00" + struct.pack("<iII", sec, nsec, len(raw_id)) + raw_id


def _pad4(buf: bytes) -> bytes:
    rem: int = len(buf) % 4
    return buf if rem == 0 else buf + b"\x00" * (4 - rem)


def _pad8_payload(buf: bytes) -> bytes:
    """Pad to an 8-byte boundary relative to the 4-byte CDR encapsulation header."""
    rem: int = (len(buf) - 4) % 8
    return buf if rem == 0 else buf + b"\x00" * (8 - rem)


def make_cdr_compressed_image(timestamp_ns: int, frame_id: str, fmt: str, payload: bytes) -> bytes:
    """Build a valid ROS 2 CDR ``sensor_msgs/msg/CompressedImage`` message."""
    buf: bytes = _pad4(_cdr_header(timestamp_ns, frame_id))
    raw_fmt: bytes = fmt.encode("utf-8") + b"\x00"
    buf += struct.pack("<I", len(raw_fmt)) + raw_fmt
    buf = _pad4(buf)
    buf += struct.pack("<I", len(payload)) + payload
    return buf


def make_cdr_imu(timestamp_ns: int, frame_id: str, gyro: tuple[float, float, float], accel: tuple[float, float, float]) -> bytes:
    """Build a valid ROS 2 CDR ``sensor_msgs/msg/Imu`` message."""
    buf: bytes = _pad8_payload(_cdr_header(timestamp_ns, frame_id))
    values: list[float] = [0.0] * 37
    values[3] = 1.0  # identity orientation quaternion w
    values[13:16] = list(gyro)
    values[25:28] = list(accel)
    return buf + struct.pack("<37d", *values)


def write_synthetic_bag(
    db_path: Path,
    *,
    cam0: list[tuple[int, bytes]],
    cam1: list[tuple[int, bytes]],
    imu: list[tuple[int, tuple[float, float, float], tuple[float, float, float]]],
    fmt: str = "jpeg",
) -> None:
    """Create a minimal ROS 2 sqlite3 bag with ``topics`` and ``messages`` tables."""
    con = sqlite3.connect(db_path)
    try:
        con.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT)")
        con.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
        con.executemany(
            "INSERT INTO topics VALUES (?, ?, ?, ?)",
            [
                (1, "/imu/data_raw", "sensor_msgs/msg/Imu", "cdr"),
                (2, "/cam0/image_raw/compressed", "sensor_msgs/msg/CompressedImage", "cdr"),
                (3, "/cam1/image_raw/compressed", "sensor_msgs/msg/CompressedImage", "cdr"),
            ],
        )
        rows: list[tuple[int, int, bytes]] = []
        for ts, g, a in imu:
            rows.append((1, ts, make_cdr_imu(ts, "imu_link", g, a)))
        for ts, blob in cam0:
            rows.append((2, ts, make_cdr_compressed_image(ts, "cam0", fmt, blob)))
        for ts, blob in cam1:
            rows.append((3, ts, make_cdr_compressed_image(ts, "cam1", fmt, blob)))
        con.executemany("INSERT INTO messages(topic_id, timestamp, data) VALUES (?, ?, ?)", rows)
        con.commit()
    finally:
        con.close()


def test_cdr_parsers_decode_compressed_image_and_imu_with_varying_frame_id_lengths() -> None:
    """Alignment padding after varying ``frame_id`` lengths decodes gyro, accel, and JPEG blobs exactly."""
    from dataforge.datasets.hilti2026_source import parse_cdr_compressed_image, parse_cdr_imu

    for frame_id in ("", "c", "cam0", "imu_link", "long_frame_id_123"):
        blob: bytes = b"\xff\xd8\xff\xe0" + frame_id.encode() + b"\xff\xd9"
        img_msg = parse_cdr_compressed_image(make_cdr_compressed_image(10_000_123_456_789, frame_id, "jpeg", blob))
        assert img_msg.timestamp_ns == 10_000_123_456_789
        assert img_msg.frame_id == frame_id
        assert img_msg.format == "jpeg"
        assert img_msg.data == blob

        imu_msg = parse_cdr_imu(make_cdr_imu(9_999_500_000_001, frame_id, (0.1, -0.2, 0.3), (1.0, -9.8, 0.25)))
        assert imu_msg.timestamp_ns == 9_999_500_000_001
        assert imu_msg.gyro == pytest.approx((0.1, -0.2, 0.3))
        assert imu_msg.accel == pytest.approx((1.0, -9.8, 0.25))


def test_cdr_parsers_reject_non_little_endian_or_truncated_payload() -> None:
    from dataforge.datasets.hilti2026_source import parse_cdr_compressed_image, parse_cdr_imu

    bad_encap: bytes = b"\x00\x00\x00\x00" + b"\x00" * 32
    with pytest.raises(ValueError, match="CDR"):
        parse_cdr_compressed_image(bad_encap)
    with pytest.raises(ValueError, match="CDR"):
        parse_cdr_imu(bad_encap)
    with pytest.raises(ValueError, match="truncated|length"):
        parse_cdr_imu(make_cdr_imu(1_000, "imu_link", (0.0, 0.0, 0.0), (0.0, 0.0, 9.8))[:-8])


def test_the_parsed_image_payload_is_a_view_of_the_message() -> None:
    """Pairing parses every image of a multi-GB bag for its stamp, so the parser must not copy the JPEG."""
    from dataforge.datasets.hilti2026_source import parse_cdr_compressed_image

    message: bytes = make_cdr_compressed_image(10_000_123_456_789, "cam0", "jpeg", b"\xff\xd8\xff\xd9")
    payload = parse_cdr_compressed_image(message).data
    assert np.shares_memory(np.frombuffer(payload, dtype=np.uint8), np.frombuffer(message, dtype=np.uint8))


def test_pairing_refuses_a_frame_that_is_not_jpeg_or_whose_payload_is_cut_short(tmp_path: Path) -> None:
    from dataforge.datasets.hilti2026_source import pair_bag_frames

    stamp: int = 10_000_000_000_000
    png: Path = tmp_path / "png.db3"
    write_synthetic_bag(png, cam0=[(stamp, b"c0")], cam1=[(stamp, b"c1")], imu=[], fmt="png")
    with pytest.raises(ValueError, match="unsupported format 'png'"):
        pair_bag_frames(png)

    cut: Path = tmp_path / "cut.db3"
    write_synthetic_bag(cut, cam0=[(stamp, b"c0_payload")], cam1=[(stamp, b"c1_payload")], imu=[])
    with sqlite3.connect(cut) as connection:
        connection.execute("UPDATE messages SET data = ? WHERE topic_id = 3", (make_cdr_compressed_image(stamp, "cam1", "jpeg", b"c1_payload")[:-4],))
    connection.close()
    with pytest.raises(ValueError, match="payload length mismatch"):
        pair_bag_frames(cut)


def test_bag_readers_pair_stereo_frames_count_unpaired_and_shift_imu(tmp_path: Path) -> None:
    """Only exact-stamp camera pairs survive; unpaired frames are counted; IMU stamps subtract ``offset_ns``."""
    from dataforge.datasets.hilti2026_source import iter_bag_jpegs, pair_bag_frames, read_bag_imu

    bag: Path = tmp_path / "rosbag.db3"
    write_synthetic_bag(
        bag,
        cam0=[(10_000_000_000_000, b"c0_0"), (10_000_033_333_333, b"c0_1"), (10_000_066_666_666, b"c0_extra")],
        cam1=[(10_000_000_000_000, b"c1_0"), (10_000_033_333_333, b"c1_1")],
        imu=[
            (9_999_990_000_000, (0.1, 0.2, 0.3), (0.0, 0.0, 9.81)),
            (9_999_991_000_000, (0.4, 0.5, 0.6), (0.1, 0.0, 9.80)),
        ],
    )
    frames = pair_bag_frames(bag)
    assert frames.times_ns.tolist() == [10_000_000_000_000, 10_000_033_333_333]
    assert frames.unpaired == (1, 0)
    assert list(iter_bag_jpegs(bag, frames.row_ids[0])) == [b"c0_0", b"c0_1"]
    assert list(iter_bag_jpegs(bag, frames.row_ids[1])) == [b"c1_0", b"c1_1"]

    offset_ns: int = -6_568_905
    gyro, accel = read_bag_imu(bag, offset_ns=offset_ns)
    assert gyro.times_ns.tolist() == [9_999_996_568_905, 9_999_997_568_905]
    np.testing.assert_allclose(gyro.values_xyz, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    np.testing.assert_allclose(accel.values_xyz, [[0.0, 0.0, 9.81], [0.1, 0.0, 9.80]])


def test_kalibr_yaml_readers_strip_opencv_header_compute_shift_and_rotate_kb4(tmp_path: Path) -> None:
    """OpenCV ``%YAML:1.0`` headers parse cleanly; KB4 rotates 180 deg with negated rolling-shutter readout."""
    from dataforge.datasets.hilti2026_source import read_camchain, read_imu_chain, read_rolling_shutter

    imucam_yaml: Path = tmp_path / "kalibr_imucam_chain.yaml"
    imucam_yaml.write_text(
        "%YAML:1.0 # OpenCV header\n"
        "cam0:\n"
        "  T_cam_imu:\n"
        "    - [0.0, 0.0, -1.0, 0.02]\n"
        "    - [1.0, 0.0, 0.0, 0.015]\n"
        "    - [0.0, -1.0, 0.0, -0.015]\n"
        "    - [0.0, 0.0, 0.0, 1.0]\n"
        "  camera_model: pinhole\n"
        "  distortion_model: equidistant\n"
        "  distortion_coeffs: [0.025, -0.01, -0.001, 0.0001]\n"
        "  intrinsics: [465.3, 465.32, 730.0, 720.0]\n"
        "  resolution: [1472, 1440]\n"
        "  timeshift_cam_imu: -0.0065711235601010635\n"
        "cam1:\n"
        "  T_cam_imu:\n"
        "    - [0.0, 0.0, 1.0, -0.02]\n"
        "    - [1.0, 0.0, 0.0, 0.015]\n"
        "    - [0.0, 1.0, 0.0, -0.024]\n"
        "    - [0.0, 0.0, 0.0, 1.0]\n"
        "  camera_model: pinhole\n"
        "  distortion_model: equidistant\n"
        "  distortion_coeffs: [0.024, -0.01, -0.001, 0.0001]\n"
        "  intrinsics: [465.4, 465.47, 733.0, 718.0]\n"
        "  resolution: [1472, 1440]\n"
        "  timeshift_cam_imu: -0.0065666869131007294\n"
        "# cam0:\n"
        "#   camera_model: eucm\n"
        "#   intrinsics: [0.69, 0.89, 465.3, 465.32, 730.0, 720.0]\n"
        "# cam1:\n"
        "#   camera_model: eucm\n"
        "#   intrinsics: [0.689, 0.895, 465.4, 465.47, 733.0, 718.0]\n"
    )
    chain = read_camchain(imucam_yaml)
    assert chain.mean_timeshift_ns == -6_568_905
    assert chain.timeshift_spread_ns == 4_437
    assert chain.eucm_cam0 == pytest.approx([0.69, 0.89, 465.3, 465.32, 730.0, 720.0])
    assert chain.eucm_cam1 == pytest.approx([0.689, 0.895, 465.4, 465.47, 733.0, 718.0])

    upright = chain.calibrated_cameras(rotate_cw_quarter_turns=2)
    assert upright[0].resolution == (1472, 1440)
    assert upright[0].model.cx == pytest.approx(1471.0 - 730.0)
    assert upright[0].model.cy == pytest.approx(1439.0 - 720.0)

    imu_yaml: Path = tmp_path / "kalibr_imu_chain.yaml"
    imu_yaml.write_text(
        "%YAML:1.0 # OpenCV header\n"
        "imu0:\n"
        "  accelerometer_noise_density: 0.00285891188\n"
        "  accelerometer_random_walk: 0.00130039805\n"
        "  gyroscope_noise_density: 0.00047032046\n"
        "  gyroscope_random_walk: 0.00036433633\n"
        "  update_rate: 1000\n"
    )
    imu_cal = read_imu_chain(imu_yaml)
    assert imu_cal.gyro_noise_density == pytest.approx(0.00047032046)
    assert imu_cal.accel_noise_density == pytest.approx(0.00285891188)
    assert imu_cal.rate_hz == pytest.approx(1000.0)

    rs_yaml: Path = tmp_path / "rs_config.yaml"
    rs_yaml.write_text('readout_order: "top_to_bottom"\nframe_readout_time: 31.05122184753418\n')
    rs = read_rolling_shutter(rs_yaml)
    assert rs.readout_s_for_rotation(0) == pytest.approx(0.03105122184753418)
    assert rs.readout_s_for_rotation(2) == pytest.approx(-0.03105122184753418)


def test_tum_gt_reader_parses_exact_nanoseconds_and_rebases_cam0_to_rig(tmp_path: Path) -> None:
    """``world_T_rig = world_T_cam0 @ cam0_T_imu`` with exact nanosecond stamps."""
    from dataforge.datasets.hilti2026_source import read_tum_gt

    gt_path: Path = tmp_path / "gt.txt"
    q_world_cam0 = Rotation.from_euler("z", 90.0, degrees=True).as_quat()
    gt_path.write_text(
        "# timestamp tx ty tz qx qy qz qw\n"
        f"10003.370069001 1.0 2.0 3.0 {q_world_cam0[0]} {q_world_cam0[1]} {q_world_cam0[2]} {q_world_cam0[3]}\n"
        f"10003.403406000 1.5 2.0 3.0 {q_world_cam0[0]} {q_world_cam0[1]} {q_world_cam0[2]} {q_world_cam0[3]}\n"
    )
    cam0_T_imu = np.eye(4, dtype=np.float64)
    cam0_T_imu[:3, 3] = [0.1, 0.0, 0.0]
    traj = read_tum_gt(gt_path, cam0_T_imu=cam0_T_imu)
    assert traj.times_ns.tolist() == [10_003_370_069_001, 10_003_403_406_000]
    # Rz(+90 deg) maps [0.1, 0, 0] -> [0, 0.1, 0], so world_t_rig = [1.0, 2.1, 3.0].
    np.testing.assert_allclose(traj.translations_xyz[0], [1.0, 2.1, 3.0], atol=1e-12)
    np.testing.assert_allclose(traj.quaternions_xyzw[0], q_world_cam0, atol=1e-12)


def test_sequences_md_and_static_mask_readers(tmp_path: Path) -> None:
    from dataforge.datasets.hilti2026_source import read_sequence_conditions, read_static_mask

    seq_md: Path = tmp_path / "SEQUENCES.md"
    seq_md.write_text(
        "| Sequence | Dynamic init. | Low-light | Clutter | Aggressive motion | Poor texture |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| floor\\_2\\_2025-10-28\\_run\\_2 | ✗ | ✓ | ✓ | ✓ | ✗ |\n"
        "| floor\\_6\\_2025-06-18\\_run\\_1 | ✓ | ✗ | ✗ | ✗ | ✗ |\n"
    )
    conds = read_sequence_conditions(seq_md)
    assert conds["floor_2_2025-10-28_run_2"].low_light is True
    assert conds["floor_2_2025-10-28_run_2"].dynamic_init is False
    assert conds["floor_6_2025-06-18_run_1"].dynamic_init is True

    raw = np.zeros((4, 6), dtype=np.uint8)
    raw[0, 0] = 255  # top-left masked -> moves to bottom-right after 180 deg rotation
    mask_path: Path = tmp_path / "mask_cam0.png"
    Image.fromarray(raw).save(mask_path)
    rotated = read_static_mask(mask_path, expected_wh=(6, 4), rotate_cw_quarter_turns=2)
    assert rotated.shape == (4, 6)
    assert rotated.dtype == np.uint8
    assert rotated[3, 5] == 1 and rotated[0, 0] == 0
