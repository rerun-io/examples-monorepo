"""Behavior checks for reading CA-1M frame groups without image rotation."""

import io
import json
import tarfile
from pathlib import Path

import depth_png
import numpy as np
import pytest

from arkitscenes_download.ca1m.archive import Ca1mFrame, parse_archive


def _png_bytes(depth_hw: np.ndarray) -> bytes:
    return depth_png.encode(np.ascontiguousarray(depth_hw))


def _add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


def test_archive_frames_roundtrip_in_timestamp_order(tmp_path: Path) -> None:
    """Grouped RT, K, and unchanged uint16 PNG payloads become sorted frames.

    catches: frames out of timestamp order, PNG bytes re-encoded on the way through, or width and height swapped."""
    archive_path: Path = tmp_path / "ca1m-val-00000001.tar"
    expected_depth: dict[int, np.ndarray] = {
        2_000_000_000: np.asarray([[0, 1000, 2000], [3000, 4000, 5000]], dtype=np.uint16),
        1_000_000_000: np.asarray([[7, 8], [9, 10], [11, 12]], dtype=np.uint16),
    }
    expected_png: dict[int, bytes] = {stamp_ns: _png_bytes(depth_hw) for stamp_ns, depth_hw in expected_depth.items()}
    with tarfile.open(archive_path, mode="w") as archive:
        for frame_index, stamp_ns in enumerate(expected_depth):
            faro_from_camera_44: np.ndarray = np.eye(4, dtype=np.float64)
            faro_from_camera_44[:3, 3] = [float(frame_index), 2.0, 3.0]
            intrinsics_33: np.ndarray = np.asarray([[500.0, 0.0, 1.0], [0.0, 501.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            prefix: str = f"00000001/{stamp_ns}"
            _add_bytes(archive, f"{prefix}.gt/RT.json", json.dumps(faro_from_camera_44.tolist()).encode())
            _add_bytes(archive, f"{prefix}.gt/depth.png", expected_png[stamp_ns])
            _add_bytes(archive, f"{prefix}.gt/depth/K.json", json.dumps(intrinsics_33.tolist()).encode())
            _add_bytes(archive, f"{prefix}.wide/image.png", b"ignored")

    frames: list[Ca1mFrame] = parse_archive(archive_path, expected_video_id="00000001")

    assert [frame.timestamp_ns for frame in frames] == [1_000_000_000, 2_000_000_000]
    for frame in frames:
        assert frame.depth_png == expected_png[frame.timestamp_ns]
        np.testing.assert_array_equal(depth_png.decode(frame.depth_png), expected_depth[frame.timestamp_ns])
        expected_hw: tuple[int, int] = expected_depth[frame.timestamp_ns].shape
        assert frame.resolution_wh == (expected_hw[1], expected_hw[0])


@pytest.mark.parametrize(
    "payload",
    [
        depth_png.encode(np.zeros((2, 3), dtype=np.uint8)),
        depth_png.encode(np.zeros((2, 3), dtype=np.uint16))[:-20],
        depth_png.encode(np.zeros((2, 3), dtype=np.uint16))[:-12],
        depth_png.encode(np.zeros((2, 3), dtype=np.uint16))[:-6],
    ],
    ids=["8-bit", "truncated", "no-IEND", "half-IEND"],
)
def test_a_depth_png_that_is_not_whole_uint16_is_refused(tmp_path: Path, payload: bytes) -> None:
    """catches: an 8-bit or truncated depth PNG forwarded into the gt_depth layer as laser ground truth (what PIL's
    mode check and verify() refused before the depth_png validation), including a stream cut at or inside its IEND chunk."""
    archive_path: Path = tmp_path / "ca1m-val-00000001.tar"
    with tarfile.open(archive_path, mode="w") as archive:
        _add_bytes(archive, "00000001/1000.gt/RT.json", json.dumps(np.eye(4).tolist()).encode())
        _add_bytes(archive, "00000001/1000.gt/depth.png", payload)
        _add_bytes(archive, "00000001/1000.gt/depth/K.json", json.dumps(np.eye(3).tolist()).encode())

    with pytest.raises(ValueError, match="2D uint16 PNG"):
        parse_archive(archive_path)
