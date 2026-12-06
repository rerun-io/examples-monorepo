"""Typed HO-Cap archive boundary; no extracted tree is read or written."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Literal
from zipfile import ZipFile

import cv2
import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64, UInt8, UInt16
from numpy import ndarray
from scipy.spatial.transform import Rotation
from serde import coerce, serde

from dataforge.archives import MemberReader
from dataforge.clocks import frame_times
from dataforge.depth_video import CODE_MAX
from dataforge.hands import Side, coco133_from_coco_hands
from dataforge.records import read_member

EGO_RIG: int = 8
EXO_RIGS: tuple[int, ...] = tuple(range(8))

FRAME_RATE: int = 30
"""Shared frame-index rate; origin recorded in CLOCK_SOURCE."""
CLOCK_SOURCE: str = (
    "no timestamps shipped; 30 Hz inferred from HO-Cap paper §5.1 (10 FPS subsample = mean frame step 3.0 in the released hpe benchmark GT)"
)
SOURCE_REPO: str = "pablovela5620/hocap-original"
"""HuggingFace dataset mirror of the original release archives."""
SOURCE_REVISION: str = "d9a562638bc4eda48451ce1211385371bbd17be0"
"""Pinned commit of SOURCE_REPO that every fetch and recording uses."""

MANO_SIDES: tuple[Side, Side] = ("right", "left")
"""Hand order of poses_m.npy and of every shipped label array; never reorder it to hands.HAND_SIDES."""


@serde
@dataclass(frozen=True, slots=True)
class RealSense:
    """Release image geometry and camera identities."""

    serials: list[str]
    """Source ordering; consumers sort by serial."""
    width: int
    """Color width."""
    height: int
    """Color height."""


@serde
@dataclass(frozen=True, slots=True)
class HoloLens:
    """Release PV image stream."""

    serial: str
    """PV camera name."""
    pv_width: int
    """PV width."""
    pv_height: int
    """PV height."""


@serde
@dataclass(frozen=True, slots=True)
class Metadata:
    """Per-sequence meta.yaml; no inferred task names."""

    realsense: RealSense
    """Eight fixed cameras."""
    hololens: HoloLens
    """One moving PV camera."""
    extrinsics: str
    """Calibration filename chosen by this sequence."""
    subject_id: str
    """Subject owning the MANO shape."""
    object_ids: list[str]
    """Object pose slot order."""
    mano_sides: list[Side]
    """Present hands."""
    num_frames: int
    """Full shared index length."""
    task_id: int
    """Uninterpreted upstream task ID."""

    def __post_init__(self) -> None:
        if self.num_frames <= 0 or len(set(self.realsense.serials)) != len(EXO_RIGS) or len(self.object_ids) != 4:
            raise ValueError("HOCap requires positive frame count, eight distinct RealSense cameras and four objects")


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class Color:
    """Color pinhole and its lens: the RealSense color stream is not rectified (the depth stream is, so its terms are zero)."""

    width: int
    """Image width."""
    height: int
    """Image height."""
    fx: float
    """Horizontal focal length."""
    fy: float
    """Vertical focal length."""
    ppx: float
    """Principal x."""
    ppy: float
    """Principal y."""
    coeffs: tuple[float, ...] = ()
    """Brown-Conrady k1, k2, p1, p2, k3 in OpenCV order (librealsense's color lens); the HoloLens ships none."""

    def __post_init__(self) -> None:
        if len(self.coeffs) not in (0, 5):
            raise ValueError(f"a color lens has five Brown-Conrady terms (k1, k2, p1, p2, k3); got {self.coeffs}")

    @property
    def matrix(self) -> Float64[ndarray, "3 3"]:
        return np.array([[self.fx, 0.0, self.ppx], [0.0, self.fy, self.ppy], [0.0, 0.0, 1.0]], dtype=np.float64)


@serde
@dataclass(frozen=True, slots=True)
class CalibrationIntrinsics:
    """Only color is ingested in this release."""

    color: Color
    """Color pinhole."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class CalibrationExtrinsics:
    """Master-frame 3x4 transforms, in metres."""

    extrinsics: dict[str, list[float]]
    """Camera and tag transforms."""

    def __post_init__(self) -> None:
        if "tag_1" not in self.extrinsics:
            raise ValueError("extrinsics requires tag_1")
        if any(len(row) != 12 for row in self.extrinsics.values()):
            raise ValueError("extrinsics rows must contain 12 floats")

    def world_T_cam(self, serial: str) -> Float64[ndarray, "4 4"]:
        tag: Float64[ndarray, "4 4"] = np.eye(4)
        camera: Float64[ndarray, "4 4"] = np.eye(4)
        tag[:3] = np.asarray(self.extrinsics["tag_1"]).reshape(3, 4)
        camera[:3] = np.asarray(self.extrinsics[serial]).reshape(3, 4)
        return np.linalg.inv(tag) @ camera


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class Shape:
    """Subject shape shared by both hands."""

    betas: list[float]
    """Ten MANO shape coefficients."""

    def __post_init__(self) -> None:
        if len(self.betas) != 10:
            raise ValueError("MANO requires ten betas")


def present_rows(rows: Float32[ndarray, "n d"]) -> Bool[ndarray, "n"]:
    """HO-Cap marks a missing joint, pose or parameter row with NaN or with -1 in every entry."""
    return np.isfinite(rows).all(axis=-1) & ~np.all(rows == -1, axis=-1)


def posed_rows(poses: Float32[ndarray, "n 7"]) -> Bool[ndarray, "n"]:
    """Select finite Float32[n,7] pose rows with a nonzero quaternion."""
    return present_rows(poses) & (np.linalg.norm(poses[:, :4], axis=-1) > 0)


def pose_matrices(poses: Float32[ndarray, "n 7"]) -> Float64[ndarray, "n 4 4"]:
    """Decode xyzw + metres, preserving invalid rows as NaN, never carry forward."""
    valid: Bool[ndarray, "n"] = posed_rows(poses)
    matrices: Float64[ndarray, "n 4 4"] = np.full((len(poses), 4, 4), np.nan, dtype=np.float64)
    matrices[valid] = np.eye(4)
    matrices[valid, :3, :3] = Rotation.from_quat(poses[valid, :4]).as_matrix()
    matrices[valid, :3, 3] = poses[valid, 4:]
    return matrices


@dataclass(frozen=True, slots=True)
class HocapCamera:
    """Source camera and its stable recording identity."""

    serial: str
    """Archive camera directory."""
    rig: int
    """Recording rig index."""
    kind: Literal["exo", "ego"]
    """Fixed RealSense or moving HoloLens."""


@dataclass(frozen=True, slots=True)
class SequenceData:
    """Validated source metadata and full pose tables."""

    meta: Metadata
    """Sequence metadata."""
    cameras: tuple[HocapCamera, ...]
    """Sorted RealSense serials, then PV."""
    intrinsics: tuple[Color, ...]
    """Color pinholes in camera order."""
    world_T_cam: Float64[ndarray, "e 4 4"]
    """Static RealSense transforms."""
    mano: Float32[ndarray, "2 n 51"]
    """Right then left MANO PCA parameters."""
    objects: Float32[ndarray, "4 n 7"]
    """World object xyzw and translation."""
    pv: Float32[ndarray, "n 7"]
    """World PV xyzw and translation."""
    betas: Float32[ndarray, "10"]
    """Shared subject shape."""
    times_ns: Int64[ndarray, "n"]
    """Inferred video_time of each selected frame."""
    frame_indices: Int64[ndarray, "n"]
    """Source index of each selected frame."""

    @property
    def exo(self) -> tuple[HocapCamera, ...]:
        """Fixed cameras in rig order."""
        return tuple(camera for camera in self.cameras if camera.kind == "exo")

    @property
    def count(self) -> int:
        """Selected prefix length."""
        return len(self.frame_indices)


def read_sequence(
    subject: ZipFile, calibration: ZipFile, poses: ZipFile, key: str, frame_limit: int | None = None, *, members: frozenset[str]
) -> SequenceData:
    """Validate full stream counts before selecting a test prefix."""
    meta: Metadata = read_member(subject, f"{key}/meta.yaml", Metadata)
    if meta.subject_id != key.split("/")[0]:
        raise ValueError(f"{key}: subject_id disagrees with archive path")
    count: int = meta.num_frames if frame_limit is None else min(frame_limit, meta.num_frames)
    cameras: tuple[HocapCamera, ...] = (
        *[HocapCamera(serial, rig, "exo") for rig, serial in zip(EXO_RIGS, sorted(meta.realsense.serials), strict=True)],
        HocapCamera(meta.hololens.serial, EGO_RIG, "ego"),
    )
    for camera in cameras:
        serial: str = camera.serial
        expected: set[str] = {f"{key}/{serial}/color_{index:06d}.jpg" for index in range(meta.num_frames)}
        actual: set[str] = {member for member in members if member.startswith(f"{key}/{serial}/color_") and member.endswith(".jpg")}
        if actual != expected:
            raise ValueError(f"{key}/{serial}: color frame indices disagree with num_frames={meta.num_frames}")
    intrinsics: tuple[Color, ...] = tuple(
        read_member(calibration, f"calibration/intrinsics/{camera.serial}.yaml", CalibrationIntrinsics).color for camera in cameras
    )
    for rig, camera in enumerate(intrinsics):
        expected_size: tuple[int, int] = (
            (meta.realsense.width, meta.realsense.height) if cameras[rig].kind == "exo" else (meta.hololens.pv_width, meta.hololens.pv_height)
        )
        if (camera.width, camera.height) != expected_size:
            raise ValueError(f"{key}/{cameras[rig].serial}: calibration resolution differs from meta.yaml")
    extrinsics: CalibrationExtrinsics = read_member(calibration, f"calibration/extrinsics/{meta.extrinsics}", CalibrationExtrinsics)
    for camera in cameras:
        serial = camera.serial
        if camera.kind == "exo" and serial not in extrinsics.extrinsics:
            raise ValueError(f"{key}: extrinsics {meta.extrinsics} lacks {serial}")
    mano: Float32[ndarray, "2 n 51"] = np.load(BytesIO(poses.read(f"{key}/poses_m.npy")), allow_pickle=False)
    objects: Float32[ndarray, "4 n 7"] = np.load(BytesIO(poses.read(f"{key}/poses_o.npy")), allow_pickle=False)
    pv: Float32[ndarray, "n 7"] = np.load(BytesIO(poses.read(f"{key}/poses_pv.npy")), allow_pickle=False)
    if mano.shape != (2, meta.num_frames, 51) or objects.shape != (4, meta.num_frames, 7) or pv.shape != (meta.num_frames, 7):
        raise ValueError(f"{key}: pose counts disagree with num_frames={meta.num_frames}")
    shape: Shape = read_member(calibration, f"calibration/mano/{meta.subject_id}.yaml", Shape)
    return SequenceData(
        meta,
        cameras,
        intrinsics,
        np.stack([extrinsics.world_T_cam(camera.serial) for camera in cameras if camera.kind == "exo"]),
        mano[:, :count],
        objects[:, :count],
        pv[:count],
        np.asarray(shape.betas, dtype=np.float32),
        frame_times(np.arange(count, dtype=np.int64), FRAME_RATE),
        np.arange(count, dtype=np.int64),
    )


@dataclass(frozen=True, slots=True)
class HandLabels:
    """Shipped labels assembled on the shared clock."""

    xyz: Float32[ndarray, "n 133 3"]
    """World joints, choosing an available camera per frame."""
    uv: Float32[ndarray, "e n 133 2"]
    """Each camera's own pixels; missing files remain NaN."""


def read_labels(archive: ZipFile, key: str, scene: SequenceData, *, members: frozenset[str]) -> HandLabels:
    """Recover 3D from any available camera, preserving the known master-camera gap."""
    xyz: Float32[ndarray, "n 133 3"] = np.full((scene.count, 133, 3), np.nan, dtype=np.float32)
    uv: Float32[ndarray, "e n 133 2"] = np.full((len(scene.exo), scene.count, 133, 2), np.nan, dtype=np.float32)
    selected: set[int] = set()
    for camera in scene.exo:
        rig: int = camera.rig
        serial: str = camera.serial
        transform: Float64[ndarray, "4 4"] = scene.world_T_cam[rig]
        for index in range(scene.count):
            member: str = f"{key}/{serial}/label_{index:06d}.npz"
            if member not in members:
                continue
            with np.load(BytesIO(archive.read(member)), allow_pickle=False) as label:
                pixels: Float32[ndarray, "2 21 2"] = label["hand_joints_2d"].astype(np.float32)
                pixels = np.where(present_rows(pixels.reshape(-1, 2)).reshape(2, 21, 1), pixels, np.float32(np.nan))
                uv[rig, index] = coco133_from_coco_hands(pixels[::-1])
                if index not in selected:
                    joints: Float32[ndarray, "2 21 3"] = label["hand_joints_3d"]
                    joints = np.where(present_rows(joints.reshape(-1, 3)).reshape(2, 21, 1), joints, np.float32(np.nan))
                    camera_joints: Float32[ndarray, "133 3"] = coco133_from_coco_hands(joints[::-1])
                    xyz[index] = (camera_joints @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
                    selected.add(index)
    return HandLabels(xyz, uv)


DEPTH_MAX_MM: int = 2000
"""HO-Cap clips depth at 2 m: the shipped uint16 PNGs never exceed 2000 (0 = no depth)."""
DEPTH_UNIT_MM: float = DEPTH_MAX_MM / CODE_MAX
"""Millimetres per depth-video code (1.955 mm): the 2 m range spread over the 10-bit codes."""

DEPTH_CODE_LUT: UInt16[ndarray, "2001"] = np.rint(np.arange(DEPTH_MAX_MM + 1) / DEPTH_UNIT_MM).astype(np.uint16)
"""Millimetres -> code, rounded to the nearest code."""

HAND_CLASSES: tuple[str, str] = ("RIGHT_HAND", "LEFT_HAND")
"""The two hand classes, after the objects, as in HO-Cap's label class lists."""
OBJECT_SLOTS: int = 4
"""Mask values 1-4 are the sequence's objects in meta.yaml order; 5 is the right hand and 6 the left hand, whatever is visible."""
MASK_BACKGROUND: int = 255
"""Class of background pixels (mask value 0): transparent in the annotation context."""


def decode_depth_png(data: bytes) -> UInt16[ndarray, "h w"]:
    """One shipped 16-bit depth PNG, in millimetres (0 = no depth).

    Raises:
        ValueError: The PNG is not single-channel 16-bit.
    """
    image: ndarray | None = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16 or image.ndim != 2:
        raise ValueError(f"depth PNG decodes to {None if image is None else (image.dtype, image.shape)}; expected uint16 (h, w)")
    return image


def depth_codes(depth_mm: UInt16[ndarray, "*frames h w"]) -> UInt16[ndarray, "*frames h w"]:
    """Shipped millimetres as 10-bit codes of ``DEPTH_UNIT_MM``; 0 (no depth) stays 0.

    Raises:
        ValueError: A pixel is beyond the 2000 mm clip, so the range would not hold it.
    """
    deepest: int = int(depth_mm.max(initial=0))
    if deepest > DEPTH_MAX_MM:
        raise ValueError(f"depth reaches {deepest} mm; HO-Cap clips at {DEPTH_MAX_MM} mm")
    # A table of the 2,001 possible values: float64 divide-and-round over every pixel cost more than decode and encode together.
    return np.take(DEPTH_CODE_LUT, depth_mm)


def object_names(model_members: frozenset[str]) -> list[str]:
    """The objects models.zip ships, one directory per textured mesh (``models/<id>/textured_mesh.obj``)."""
    return [name.split("/")[-2] for name in model_members if name.endswith("/textured_mesh.obj")]


def segmentation_classes(object_names: Sequence[str]) -> tuple[str, ...]:
    """Dataset-wide classes: every object of models.zip, sorted (HO-Cap's class index), then the two hands."""
    return (*sorted(object_names), *HAND_CLASSES)


def mask_slots(object_ids: Sequence[str]) -> dict[int, str]:
    """Mask value -> class name: 1-4 the sequence's objects in meta.yaml order, 5 the right hand, 6 the left hand."""
    if len(object_ids) > OBJECT_SLOTS:
        raise ValueError(f"{len(object_ids)} objects; HO-Cap masks have {OBJECT_SLOTS} object slots")
    return {**dict(enumerate(object_ids, start=1)), **dict(zip((OBJECT_SLOTS + 1, OBJECT_SLOTS + 2), HAND_CLASSES, strict=True))}


def mask_class_lut(slots: dict[int, str], classes: Sequence[str]) -> UInt8[ndarray, "256"]:
    """Mask value -> class id (1 + dataset-wide index); background and unused values -> ``MASK_BACKGROUND``."""
    lut: UInt8[ndarray, "256"] = np.full(256, MASK_BACKGROUND, dtype=np.uint8)
    for slot, name in slots.items():
        lut[slot] = 1 + classes.index(name)
    return lut


def mask_classes(mask: UInt8[ndarray, "h w"], listed: Sequence[str], slots: dict[int, str], lut: UInt8[ndarray, "256"]) -> UInt8[ndarray, "h w"]:
    """One shipped ``seg_mask`` as class ids, checked against the label file's own list of visible classes.

    Raises:
        ValueError: A value is no slot, or a present slot's class is missing from ``listed``.
    """
    # A 256-bin histogram finds the values present in one pass, without widening the pixels (np.unique hashed every pixel).
    histogram: Float32[ndarray, "256"] = cv2.calcHist([mask], [0], None, [256], [0, 256]).ravel()
    values: list[int] = [value for value in np.flatnonzero(histogram).tolist() if value]
    unknown: list[int] = [value for value in values if value not in slots]
    if unknown:
        raise ValueError(f"mask values {unknown} are no slot (1-{OBJECT_SLOTS} objects, {OBJECT_SLOTS + 1}-{OBJECT_SLOTS + 2} hands)")
    unlisted: list[str] = [slots[value] for value in values if slots[value] not in listed]
    if unlisted:
        raise ValueError(f"mask classes {unlisted} are not in the label's class list {list(listed)}")
    return np.take(lut, mask)


def read_masks(
    labels: MemberReader, key: str, serial: str, count: int, *, members: frozenset[str], slots: dict[int, str], lut: UInt8[ndarray, "256"]
) -> Iterator[tuple[int, UInt8[ndarray, "h w"]]]:
    """Each label file's ``seg_mask`` of one camera, in class ids (``mask_classes``), with its frame index.

    A missing label file is a missing frame, as for the hand labels (``read_labels``).

    Raises:
        ValueError: A mask that fails ``mask_classes``, naming its member.
    """
    for index in range(count):
        member: str = f"{key}/{serial}/label_{index:06d}.npz"
        if member not in members:
            continue
        with np.load(BytesIO(labels.read_member(member)), allow_pickle=False) as label:
            mask: UInt8[ndarray, "h w"] = label["seg_mask"]
            listed: list[str] = [str(name) for name in label["obj_class_names"]]
        try:
            yield index, mask_classes(mask, listed, slots, lut)
        except ValueError as error:
            raise ValueError(f"{member}: {error}") from None
