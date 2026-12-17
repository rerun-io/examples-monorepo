"""K1 RRD and X5 stereo calibration in pixels and metres."""

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun.chunk as rc
from jaxtyping import Float32
from serde import serde


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RectifiedStereoCalib:
    """Rectified left pinhole model with a horizontal stereo baseline."""

    width: int
    """Image width in pixels."""
    height: int
    """Image height in pixels."""
    fx: float
    """Horizontal focal length in pixels."""
    fy: float
    """Vertical focal length in pixels."""
    cx: float
    """Principal point column."""
    cy: float
    """Principal point row."""
    baseline_m: float
    """Distance between camera centres in metres."""

    def __post_init__(self) -> None:
        if min(self.width, self.height) <= 0 or not all(math.isfinite(x) and x > 0 for x in (self.fx, self.fy, self.baseline_m)):
            raise ValueError("Image size, focal lengths and baseline must be finite and positive")
        if not math.isfinite(self.cx) or not math.isfinite(self.cy):
            raise ValueError("Principal point must be finite")

    @property
    def hfov_deg(self) -> float:
        """Nominal horizontal field of view in degrees."""
        return math.degrees(2 * math.atan(self.width / (2 * self.fx)))

    @property
    def vfov_deg(self) -> float:
        """Nominal vertical field of view in degrees."""
        return math.degrees(2 * math.atan(self.height / (2 * self.fy)))

    @property
    def fx_baseline_m(self) -> float:
        """Depth numerator in pixel metres."""
        return self.fx * self.baseline_m

    def scaled_for(self, out_width: int, out_height: int) -> "RectifiedStereoCalib":
        """Scale both axes independently for a resize without cropping."""
        sx: float = out_width / self.width
        sy: float = out_height / self.height
        return RectifiedStereoCalib(out_width, out_height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, self.baseline_m)

    def disparity_to_depth(self, disp: Float32[np.ndarray, "h w"], min_disp: float = 0.5, max_depth_m: float = 20.0) -> Float32[np.ndarray, "h w"]:
        """Convert disparity to metric depth, using zero for invalid pixels.

        Args:
            disp: Float32[np.ndarray, "h w"] disparity in pixels.
            min_disp: Exclusive lower bound in pixels.
            max_depth_m: Saturation depth in metres.
        """
        if not (0 <= min_disp < math.inf and 0 < max_depth_m < math.inf):
            raise ValueError("Expected nonnegative minimum disparity and positive depth limit")
        depth: Float32[np.ndarray, "h w"] = np.zeros_like(disp)
        np.divide(self.fx_baseline_m, disp, out=depth, where=np.isfinite(disp) & (disp > min_disp))
        return np.minimum(depth, max_depth_m)


# exoego:v2 entity paths (shared within k1_stereo until post-merge consolidation into dataforge.schema).
CAM0_NODE_PATH: str = "/world/rig_00/cam_00"
CAM1_NODE_PATH: str = "/world/rig_00/cam_01"
CAM0_PINHOLE_PATH: str = "/world/rig_00/cam_00/pinhole"
CAM0_LUMA_PATH: str = "/world/rig_00/cam_00/pinhole/luma"
CAM1_LUMA_PATH: str = "/world/rig_00/cam_01/pinhole/luma"


def _first_float_vec(rb: pa.RecordBatch, key: str) -> list[float] | None:
    if key not in rb.schema.names or rb.num_rows == 0:
        return None
    arr: pa.Array | None = rc.Selector(".[0]?").execute(rb[key])
    if arr is None or len(arr) == 0:
        return None
    vec: object = arr[0].as_py()
    if isinstance(vec, list):
        return [float(x) for x in vec]
    return None


CALIB_ENTITY_PATHS: tuple[str, ...] = (CAM0_PINHOLE_PATH, CAM0_NODE_PATH, CAM1_NODE_PATH)
"""Static entities that carry the rectified stereo calibration."""


@dataclass(slots=True)
class RrdCalibParts:
    """Rectified stereo calibration collected from the static chunks of an ``exoego:v2`` recording."""

    k_mat: list[float] | None = None
    """Column-major ``Pinhole:image_from_camera`` of the left camera."""
    resolution: list[float] | None = None
    """Left ``Pinhole:resolution`` (width, height)."""
    cam0_t: list[float] | None = None
    """``cam_00`` translation in the rig."""
    cam1_t: list[float] | None = None
    """``cam_01`` translation in the rig."""

    def add(self, chunk: rc.Chunk) -> None:
        """Take the calibration fields a static chunk carries; other chunks are ignored."""
        if not chunk.is_static or chunk.entity_path not in CALIB_ENTITY_PATHS:
            return
        rb: pa.RecordBatch = chunk.to_record_batch()
        ep: str = chunk.entity_path
        if ep == CAM0_PINHOLE_PATH:
            self.k_mat = _first_float_vec(rb, "Pinhole:image_from_camera") or self.k_mat
            self.resolution = _first_float_vec(rb, "Pinhole:resolution") or self.resolution
        elif ep == CAM0_NODE_PATH:
            self.cam0_t = _first_float_vec(rb, "Transform3D:translation") or self.cam0_t
        else:
            self.cam1_t = _first_float_vec(rb, "Transform3D:translation") or self.cam1_t

    @property
    def complete(self) -> bool:
        """Whether every calibration field has been seen."""
        return None not in (self.k_mat, self.resolution, self.cam0_t, self.cam1_t)

    def finish(self, source: Path) -> RectifiedStereoCalib:
        """Build the calibration, naming ``source`` when a field is missing."""
        k_mat, resolution, cam0_t, cam1_t = self.k_mat, self.resolution, self.cam0_t, self.cam1_t
        if k_mat is None or resolution is None or cam0_t is None or cam1_t is None:
            raise ValueError(f"{source}: missing static Pinhole or cam_00/cam_01 Transform3D calibration")
        # Column-major Mat3x3: [fx, 0, 0, 0, fy, 0, cx, cy, 1].
        return RectifiedStereoCalib(
            width=round(resolution[0]),
            height=round(resolution[1]),
            fx=k_mat[0],
            fy=k_mat[4],
            cx=k_mat[6],
            cy=k_mat[7],
            baseline_m=math.dist(cam0_t, cam1_t),
        )


def read_rrd_calib(path: Path) -> RectifiedStereoCalib:
    """Read rectified stereo pinhole calibration and baseline from an ``exoego:v2`` ``.rrd`` recording.

    Args:
        path: Path to an ``.rrd`` recording containing static ``Pinhole`` on
            ``/world/rig_00/cam_00/pinhole`` and static ``Transform3D`` on
            ``/world/rig_00/cam_00`` and ``/world/rig_00/cam_01``.

    Raises:
        ValueError: If the file cannot be read as an ``.rrd`` or lacks required calibration.
    """
    parts: RrdCalibParts = RrdCalibParts()
    try:
        for chunk in rc.RrdReader(path).stream().filter(content=list(CALIB_ENTITY_PATHS), is_static=True):
            parts.add(chunk)
    except Exception as exc:
        raise ValueError(f"{path}: failed to read RRD calibration: {exc}") from exc
    return parts.finish(path)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RawCameraCalib:
    """One X5 sensor before geometric distortion correction."""

    fx: float
    """Horizontal focal length in pixels."""
    fy: float
    """Vertical focal length in pixels."""
    cx: float
    """Principal point column."""
    cy: float
    """Principal point row."""
    dist: tuple[float, ...]
    """Active distortion coefficients in wire order."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class X5CalibPayload:
    """X5 stereo geometry. Matrices use row-major order."""

    raw_width: int
    """Sensor width in pixels."""
    raw_height: int
    """Sensor height in pixels."""
    distortion_model: str
    """Model shared by both sensors."""
    left_raw: RawCameraCalib
    """Left camera before rectification."""
    right_raw: RawCameraCalib
    """Right camera before rectification."""
    extrinsics_R: tuple[tuple[float, ...], ...]
    """Rotation from left to right camera coordinates."""
    extrinsics_t_m: tuple[float, float, float]
    """Translation from left to right in metres."""
    rectified: RectifiedStereoCalib
    """Pinhole geometry of the delivered images."""
    q_matrix: tuple[tuple[float, ...], ...]
    """Homogeneous reprojection matrix for disparity."""


def parse_x5_calib_payload(payload: bytes) -> X5CalibPayload:
    """Decode a packed X5 payload with or without its TCP prefix.

    Args:
        payload: 490 bytes, optionally prefixed by little-endian magic and size.
            The bare format has no version field. Its size identifies the layout.

    Raises:
        ValueError: If framing, sensor metadata or rectified geometry is invalid.
    """
    size: int = 490
    if len(payload) == size + 8:
        if struct.unpack_from("<II", payload) != (0xCA11B42E, size):
            raise ValueError("Invalid X5 magic or unsupported payload length")
        payload = payload[8:]
    if len(payload) != size:
        raise ValueError(f"Expected {size} X5 calibration bytes, received {len(payload)}")

    header: tuple[int, int, bytes, int, int] = struct.unpack_from("<HH24sBB", payload)
    model: str = header[2].partition(b"\0")[0].decode("ascii")
    if min(header[:2]) == 0 or not model or max(header[3:]) > 8:
        raise ValueError("Invalid X5 sensor dimensions, model or coefficient count")

    # Each sensor reserves eight doubles for distortion even if fewer are active.
    cameras: list[RawCameraCalib] = []
    for offset, count in ((30, header[3]), (126, header[4])):
        intrinsics: tuple[float, ...] = struct.unpack_from("<12d", payload, offset)
        cameras.append(RawCameraCalib(*intrinsics[:4], dist=intrinsics[4 : 4 + count]))
    return X5CalibPayload(
        raw_width=header[0],
        raw_height=header[1],
        distortion_model=model,
        left_raw=cameras[0],
        right_raw=cameras[1],
        extrinsics_R=tuple(struct.iter_unpack("<3d", payload[222:294])),
        extrinsics_t_m=struct.unpack_from("<3d", payload, 294),
        rectified=RectifiedStereoCalib(*struct.unpack_from("<HH5d", payload, 318)),
        q_matrix=tuple(struct.iter_unpack("<4d", payload[362:])),
    )
