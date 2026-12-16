"""Export a Dataforge TartanAir V2 stereo fisheye segment with GT poses and CPU stereo depth.

Use the workspace simplecv-dev environment for the catalog, PyAV and OpenCV:
PYTHONPATH=packages/k1-splat pixi run --frozen -e simplecv-dev python packages/k1-splat/tools/adapt_tartanair.py --help
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from jaxtyping import Float32, Float64, Int64, UInt8, UInt16
from serde import field, serde
from serde.json import to_json

from k1_splat.calib import project
from k1_splat.config import CameraCalibConfig

if TYPE_CHECKING:
    import pyarrow as pa

# Dataforge logs the LinearSphere focal length (1000 px / 195 degrees in radians) as Float32.
FOCAL: float = float(np.float32(1000 / np.deg2rad(195.0)))
CAMERA: CameraCalibConfig = CameraCalibConfig("kb4", 1000, 1000, FOCAL, FOCAL, 499.5, 499.5, (0.0,) * 4)
BASELINE_M: float = 0.25
POSE_SOURCE: str = "TartanAir V2 GT (Z-up, RDF)"
HOLDOUT_COUNT: int = 40


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Frame:
    frame_id: int
    """Zero-based index in the trimmed stereo stream."""
    seq_index: int
    """Position in timestamp order."""
    timestamp_ns: int
    """Catalog video time in nanoseconds."""
    split: Literal["train", "holdout"]
    """Only training frames contribute to the map."""
    image_path: str
    """Left camera PNG relative to the dataset."""
    depth_path: str
    """Axial depth PNG in millimeters, zero for unseen frames."""
    world_T_cam: list[float]
    """Row-major left camera pose."""
    pose_source: str
    """Pose provenance."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Manifest:
    dataset: str
    """Catalog segment ID."""
    camera: CameraCalibConfig = field(flatten=True)
    """Native left KB4 calibration."""
    baseline_m: float
    """Distance between optical centers in meters."""
    pose_source: str
    """Pose provenance."""
    depth_source: str
    """Stereo estimation method."""
    num_train: int
    """Number of mapping frames."""
    num_holdout: int
    """Number of unseen views."""
    frames: list[Frame]
    """Time-ordered frame records."""


def make_manifest(segment: str, times: Int64[np.ndarray, "n"], poses: Float64[np.ndarray, "n 4 4"]) -> Manifest:
    """Reserve equally spaced interior views and retain both endpoints for timestamp replay."""
    count: int = len(times)
    if count < HOLDOUT_COUNT + 2 or len(poses) != count or not np.all(np.diff(times) == 100_000_000) or not np.isfinite(poses).all():
        raise ValueError(f"{segment}: expected at least 42 synchronized 10 Hz frames and finite poses")
    unseen: set[int] = set(np.linspace(1, count - 2, HOLDOUT_COUNT).round().astype(int).tolist())
    frames: list[Frame] = [
        Frame(
            i,
            i,
            int(timestamp),
            "holdout" if i in unseen else "train",
            f"images/{i:06d}.png",
            "depth_stereo/zero.png" if i in unseen else f"depth_stereo/{i:06d}.png",
            poses[i].ravel().tolist(),
            POSE_SOURCE,
        )
        for i, timestamp in enumerate(times)
    ]
    return Manifest(segment, CAMERA, BASELINE_M, POSE_SOURCE, "stereo_sgbm_cylindrical", count - len(unseen), len(unseen), frames)


class StereoDepth:
    """Rectify around the horizontal baseline so each epipolar plane maps to one row."""

    def __init__(self) -> None:
        import cv2

        # u = f X / hypot(Y,Z), v = f atan2(Y,Z). The baseline changes only X.
        # Cover ±89.6 degrees vertically and ±69.8 degrees on the center row.
        height: int = 920
        width: int = 1600
        cx: float = (width - 1) / 2
        cy: float = (height - 1) / 2
        v, u = np.indices((height, width), dtype=np.float64)
        angle: Float64[np.ndarray, "h w"] = (v - cy) / FOCAL
        rays: Float64[np.ndarray, "h w 3"] = np.stack(((u - cx) / FOCAL, np.sin(angle), np.cos(angle)), axis=-1)
        self.rectified: Float32[np.ndarray, "h w 2"] = project(CAMERA, rays.reshape(-1, 3)).reshape(*angle.shape, 2).astype(np.float32)
        self.factor: Float32[np.ndarray, "h w"] = (1000 * BASELINE_M * FOCAL * np.cos(angle)).astype(np.float32)

        y, x = np.indices((CAMERA.height, CAMERA.width), dtype=np.float64)
        x -= CAMERA.cx
        y -= CAMERA.cy
        radius: Float64[np.ndarray, "h w"] = np.hypot(x, y)
        theta: Float64[np.ndarray, "h w"] = radius / FOCAL
        self.mask: UInt8[np.ndarray, "h w"] = np.where(radius <= CAMERA.width / 2, 255, 0).astype(np.uint8)
        ray_y: Float64[np.ndarray, "h w"] = y * np.sin(theta) / radius
        ray_z: Float64[np.ndarray, "h w"] = np.cos(theta)
        col: Float64[np.ndarray, "h w"] = cx + FOCAL * x * np.sin(theta) / radius / np.hypot(ray_y, ray_z)
        row: Float64[np.ndarray, "h w"] = cy + FOCAL * np.arctan2(ray_y, ray_z)
        self.native: Float32[np.ndarray, "h w 2"] = np.stack((col, row), axis=-1).astype(np.float32)
        self.matcher: cv2.StereoSGBM = cv2.StereoSGBM.create(
            minDisparity=0,
            numDisparities=160,
            blockSize=5,
            P1=200,
            P2=800,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=80,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def estimate_mm(self, left: UInt8[np.ndarray, "h w"], right: UInt8[np.ndarray, "h w"]) -> UInt16[np.ndarray, "h w"]:
        """Return positive axial depth in the native KB4 grid. Zero denotes invalid matches."""
        import cv2

        a: UInt8[np.ndarray, "rows cols"] = cv2.remap(left, self.rectified[:, :, 0], self.rectified[:, :, 1], cv2.INTER_LINEAR)
        b: UInt8[np.ndarray, "rows cols"] = cv2.remap(right, self.rectified[:, :, 0], self.rectified[:, :, 1], cv2.INTER_LINEAR)
        disparity: Float32[np.ndarray, "rows cols"] = self.matcher.compute(a, b).astype(np.float32) / 16
        # Reject ranges beyond 15 m and rays close to the horizon with negligible axial depth.
        z: Float32[np.ndarray, "rows cols"] = self.factor / np.maximum(disparity, 1)
        mm: UInt16[np.ndarray, "rows cols"] = np.where((disparity >= FOCAL * BASELINE_M / 15) & (z >= 150), np.rint(z), 0).astype(np.uint16)
        return cv2.remap(mm, self.native[:, :, 0], self.native[:, :, 1], cv2.INTER_NEAREST)


@dataclass(frozen=True, slots=True)
class Config:
    out_dir: Path
    """Destination for manifest, mask, RGB and stereo depth PNGs."""
    segment: str = "tartanair-fisheye__AmericanDiner_easy_P005"
    """Full segment ID in dataforge-tartanair-fisheye-small."""
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    """Dataforge catalog URI."""


def _decode(samples: "pa.ChunkedArray") -> Iterator[UInt8[np.ndarray, "h w 3"]]:
    """Decode Dataforge AV1 in presentation order with bounded CPU memory."""
    import av
    from av.video.codeccontext import VideoCodecContext

    codec: av.CodecContext = av.CodecContext.create("libdav1d", "r")
    if not isinstance(codec, VideoCodecContext):
        raise ValueError("Expected an AV1 video decoder")
    codec.thread_count = 2
    for sample in samples:
        if not sample.is_valid or len(sample.values) != 1:
            raise ValueError("Expected one AV1 packet per stereo timestamp")
        for frame in codec.decode(av.Packet(sample.values[0].values.to_numpy().tobytes())):
            yield frame.to_ndarray(format="bgr24")
    for frame in codec.decode(None):
        yield frame.to_ndarray(format="bgr24")


def _write_png(path: Path, image: UInt8[np.ndarray, "h w 3"] | UInt8[np.ndarray, "h w"] | UInt16[np.ndarray, "h w"]) -> None:
    import cv2

    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write {path}")


def main(config: Config) -> None:
    """Read synchronized RGB pairs and GT poses, checking the fixed TartanAir V2 rig before matching."""
    import cv2
    import pyarrow as pa
    import rerun as rr
    from scipy.spatial.transform import Rotation

    cv2.setNumThreads(3)
    rig: str = "/world/rig_00"
    left: str = f"{rig}/cam_00"
    right: str = f"{rig}/cam_01"
    dataset: rr.catalog.DatasetEntry = rr.catalog.CatalogClient(config.catalog_url).get_dataset(name="dataforge-tartanair-fisheye-small")
    selection: rr.catalog.DatasetSelection = dataset.filter_segments(config.segment).filter_contents([rig, left + "/**", right + "/**"])
    table: pa.Table = selection.reader(index="video_time").to_arrow_table().sort_by("video_time")
    if len(table) == 0:
        raise ValueError(f"Missing segment {config.segment}")
    # ChildFromParent transforms map rig points into each optical frame.
    for camera, offset in ((left, 0.0), (right, -BASELINE_M)):
        if (
            table[camera + ":camera_model"][0].as_py() != ["kb4"]
            or table[camera + ":video_codec"][0].as_py() != ["av1"]
            or table[camera + ":Transform3D:relation"][0].as_py() != [2]
            or table[camera + ":Transform3D:translation"][0].as_py() != [[offset, 0.0, 0.0]]
            or table[camera + ":Transform3D:mat3x3"][0].as_py() != [np.eye(3).ravel().tolist()]
            or table[camera + "/pinhole:Pinhole:resolution"][0].as_py() != [[CAMERA.width, CAMERA.height]]
            or table[camera + "/pinhole:Pinhole:image_from_camera"][0].as_py() != [[FOCAL, 0, 0, 0, FOCAL, 0, CAMERA.cx, CAMERA.cy, 1]]
            or np.any(table[camera + "/pinhole:simplecv.components.DistortionCoefficients"][0].as_py())
        ):
            raise ValueError(f"{config.segment}: unsupported calibration or codec at {camera}")

    times: Int64[np.ndarray, "n"] = table["video_time"].cast(pa.int64()).to_numpy()
    poses: Float64[np.ndarray, "n 4 4"] = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, 3] = np.asarray(table[rig + ":Transform3D:translation"].to_pylist())[:, 0]
    poses[:, :3, :3] = Rotation.from_quat(np.asarray(table[rig + ":Transform3D:quaternion"].to_pylist())[:, 0]).as_matrix()
    print("Mean camera up in world", -poses[:, :3, 1].mean(axis=0))
    root: Path = config.out_dir
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "depth_stereo").mkdir(exist_ok=True)
    manifest: Manifest = make_manifest(config.segment, times, poses)
    stereo: StereoDepth = StereoDepth()
    _write_png(root / "mask.png", stereo.mask)
    _write_png(root / "depth_stereo/zero.png", np.zeros(stereo.mask.shape, dtype=np.uint16))
    sample: str = "/pinhole/video:VideoStream:sample"
    valid: list[float] = []
    for record, a, b in zip(manifest.frames, _decode(table[left + sample]), _decode(table[right + sample]), strict=True):
        if a.shape != b.shape or a.shape[:2] != stereo.mask.shape:
            raise ValueError(f"Unexpected stereo dimensions at {record.frame_id}")
        _write_png(root / record.image_path, a)
        if record.split == "train":
            depth: UInt16[np.ndarray, "h w"] = stereo.estimate_mm(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
            _write_png(root / record.depth_path, depth)
            valid.append(float(np.count_nonzero(depth) / np.count_nonzero(stereo.mask)))
    (root / "manifest.json").write_text(to_json(manifest) + "\n")
    print(f"{manifest.num_train} train, {manifest.num_holdout} holdout, {np.mean(valid):.1%} mean stereo coverage inside lens")
