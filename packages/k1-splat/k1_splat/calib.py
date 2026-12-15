"""Float64 references for projection and forward field of view."""

import struct
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float64
from serde import SerdeError, serde
from serde.json import from_json

from k1_splat.config import CameraCalibConfig


def project(camera: CameraCalibConfig, points: Float64[np.ndarray, "n 3"]) -> Float64[np.ndarray, "n 2"]:
    """Project forward camera-space points to unclipped pixel coordinates.

    Args:
        camera: Intrinsics with OpenCV coefficients.
        points: Float64[np.ndarray, "n 3"] in right, down, forward order.
    """
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise ValueError("Expected finite points in front of the camera")
    xy: Float64[np.ndarray, "n 2"] = points[:, :2] / points[:, 2:]
    x: Float64[np.ndarray, "n"] = xy[:, 0]
    y: Float64[np.ndarray, "n"] = xy[:, 1]
    r2: Float64[np.ndarray, "n"] = x * x + y * y
    if camera.camera_model == "rt8":
        k1, k2, k3, k4, k5, k6, p1, p2 = camera.brush_dist
        denominator: Float64[np.ndarray, "n"] = 1 + r2 * (k4 + r2 * (k5 + r2 * k6))
        if np.any(denominator == 0):
            raise ValueError("Singular RT8 radial denominator")
        radial: Float64[np.ndarray, "n"] = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / denominator
        xy = np.column_stack(
            (
                x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y),
            )
        )
    elif camera.camera_model == "kb4":
        k1, k2, k3, k4 = camera.dist
        r: Float64[np.ndarray, "n"] = np.sqrt(r2)
        theta: Float64[np.ndarray, "n"] = np.arctan(r)
        t2: Float64[np.ndarray, "n"] = theta**2
        distorted: Float64[np.ndarray, "n"] = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        scale: Float64[np.ndarray, "n"] = np.divide(distorted, r, where=r > 0, out=np.ones_like(r))
        xy *= scale[:, None]
    return xy * (camera.fx, camera.fy) + (camera.cx, camera.cy)


def solid_angle_sr(camera: CameraCalibConfig, samples: int = 131072) -> float:
    """Estimate visible steradians by equal-area sampling of the forward hemisphere."""
    if samples <= 0:
        raise ValueError("Expected positive sample count")
    index: Float64[np.ndarray, "n"] = np.arange(samples, dtype=np.float64)
    z: Float64[np.ndarray, "n"] = (index + 0.5) / samples
    radius: Float64[np.ndarray, "n"] = np.sqrt(1 - z * z)
    azimuth: Float64[np.ndarray, "n"] = index * (np.pi * (3 - np.sqrt(5.0)))
    rays: Float64[np.ndarray, "n 3"] = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
    uv: Float64[np.ndarray, "n 2"] = project(camera, rays) + 0.5
    visible: Bool[np.ndarray, "n"] = np.all((uv >= 0) & (uv < (camera.width, camera.height)), axis=1)
    return float(2 * np.pi * visible.mean())


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CalibPayload:
    """Decoded X5 geometry for raw and rectified stereo."""

    left_raw: CameraCalibConfig
    """Unrectified left lens."""
    right_raw: CameraCalibConfig
    """Unrectified right lens."""
    extrinsics_R: tuple[tuple[float, ...], ...]
    """Left-to-right rotation, row major."""
    extrinsics_t_m: tuple[float, float, float]
    """Left-to-right translation in metres."""
    rectified: CameraCalibConfig
    """Delivered pinhole image."""
    baseline_m: float
    """Rectified baseline in metres."""
    q_matrix: tuple[tuple[float, ...], ...]
    """Disparity reprojection matrix, row major."""

    def __post_init__(self) -> None:
        if self.left_raw.camera_model != "rt8" or self.right_raw.camera_model != "rt8" or self.rectified.camera_model != "pinhole":
            raise ValueError("Expected two raw RT8 cameras and a rectified pinhole")
        if (self.left_raw.width, self.left_raw.height) != (self.right_raw.width, self.right_raw.height):
            raise ValueError("Raw image dimensions differ")
        if not 0 < self.baseline_m < float("inf") or not all(map(isfinite, self.extrinsics_t_m)):
            raise ValueError("Invalid stereo baseline or translation")
        for matrix, size in ((self.extrinsics_R, 3), (self.q_matrix, 4)):
            if len(matrix) != size or any(len(row) != size or not all(map(isfinite, row)) for row in matrix):
                raise ValueError(f"Expected a finite {size} by {size} matrix")


def load_x5_calib(path: Path) -> CalibPayload:
    """Load strict decoded JSON or an X5 binary with optional TCP framing."""
    data: bytes = path.read_bytes()
    try:
        if path.suffix == ".json":
            return from_json(CalibPayload, data.decode())
        if len(data) == 498 and struct.unpack_from("<II", data) == (0xCA11B42E, 490):
            data = data[8:]
        if len(data) != 490:
            raise ValueError("Expected 490 bytes of X5 calibration")
        header: tuple[int, int, bytes, int, int] = struct.unpack_from("<HH24sBB", data)
        if header[2].partition(b"\0")[0] != b"rational_polynomial" or header[3:] != (8, 8):
            raise ValueError("Expected X5 rational_polynomial with eight coefficients per lens")
        raw: list[CameraCalibConfig] = []
        for offset in (30, 126):
            lens: tuple[float, ...] = struct.unpack_from("<12d", data, offset)
            raw.append(CameraCalibConfig("rt8", header[0], header[1], *lens[:4], dist=lens[4:]))
        rect: tuple[int, int, float, float, float, float, float] = struct.unpack_from("<HH5d", data, 318)
        return CalibPayload(
            raw[0],
            raw[1],
            tuple(struct.iter_unpack("<3d", data[222:294])),
            struct.unpack_from("<3d", data, 294),
            CameraCalibConfig("pinhole", *rect[:6]),
            rect[6],
            tuple(struct.iter_unpack("<4d", data[362:])),
        )
    except (SerdeError, ValueError, struct.error) as exc:
        raise ValueError(f"{path}: {exc}") from exc
