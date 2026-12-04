"""The catalog side of the training data: segment listing, our splits, and one segment's rig and hand-pose timeline.

Per segment the stream runs one static query (cameras, lenses, hand profile) and one temporal query on
``video_time`` (headset pose and both hands' confidence, joint angles and wrist); the video comes chunk by
chunk through ``simplecv.catalog_video_reader``. Large Arrow columns are read through their list offsets into
numpy, never with a per-row ``to_pylist`` loop.
"""

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry
from simplecv.umetrack_temp.generic_hand_model_torch import HandModelTorch
from torch import Tensor

from handtrack.geometry.camera import CameraRig
from handtrack.geometry.letterbox import Letterbox, letterbox_for
from handtrack.hand.pose import HandPose, generic_hand_model, hand_model_from_profile
from handtrack.labels.keypoint_input import hand_scale

CATALOG_URL: str = "rerun+http://127.0.0.1:51235"
TIMELINE: str = "video_time"

DatasetName: TypeAlias = Literal["dataforge-umetrack", "dataforge-show3d", "dataforge-hot3d-quest3"]
Domain: TypeAlias = Literal["real", "synthetic", "show3d", "hot3d"]
SplitName: TypeAlias = Literal["train", "val", "test"]
"""Our splits: ``val`` is the held-out training users (UmeTrack) or subjects (SHOW3D); HOT3D is only ``test``."""
RigRotation: TypeAlias = Literal["quaternion", "mat3x3"]

UMETRACK: DatasetName = "dataforge-umetrack"
SHOW3D: DatasetName = "dataforge-show3d"
HOT3D_QUEST3: DatasetName = "dataforge-hot3d-quest3"

UMETRACK_VALIDATION_USERS: tuple[str, ...] = ("user_10", "user_28", "user_46")
"""Held out of UmeTrack ``training`` for validation: positions 7, 22 and 37 of the 44 sorted training users (evenly spread).

Every UmeTrack user has a real and a synthetic copy of each recording, so holding out a user holds out both domains:
148 recordings, 62,442 frames (7.1% of the 874,264 training frames; 31,311 real, 31,131 synthetic).
"""
SHOW3D_HELDOUT_SUBJECTS: tuple[str, ...] = ("HLU829", "MMO925", "XYZ109")
"""Held out of SHOW3D ``train`` for a separate SHOW3D score: 3 of the 32 subjects, spread through the sorted list, each of
middling size (19, 40 and 32 scenes; 185,294 frames, 5.3% of the labelled frames). PRI519 was skipped as the largest subject."""

SHOW3D_FPS: int = 60
"""SHOW3D headset video rate; its segment table carries no fps property."""
HOT3D_FPS: int = 30
"""HOT3D Quest 3 video rate (dataforge encodes it at 30 fps); its segment table carries no fps property either."""

HAND_ROOT: str = "/world/gt/hands"
PROFILE_COLUMN: str = f"{HAND_ROOT}/profile:TextDocument:text"
SIDE_NAMES: tuple[str, str] = ("left", "right")
"""Schema side names in ``Side`` order."""


@dataclass(frozen=True, slots=True)
class DatasetLayout:
    """Where one dataset keeps its headset and how the stream samples it."""

    rig: str
    """Headset rig entity (its Transform3D is world_from_rig)."""
    cameras: tuple[str, ...]
    """Headset camera entities used for training."""
    pool_stride: int
    """Frames between kept frames of the 5 fps pool."""
    tracker_step: int
    """Frames per tracker step at 30 Hz: the gap between the poses the keypoint input extrapolates from."""
    camera_offset: int
    """First camera id of this dataset in ids unique across datasets (UmeTrack 0-3, SHOW3D 4-5, HOT3D 6-7)."""
    rig_rotation: RigRotation
    """How the headset pose stores its rotation."""
    untracked_flag: bool
    """The rig carries UmeTrack's ``untracked`` flag (True drops the headset pose)."""
    pose_gated: bool
    """A hand without a pose is unlabelled, not absent: an image is kept only when each hand is labelled or projects outside it
    (``labels.validity.show3d_hands``). False is UmeTrack's rule, where confidence 0 means the hand is absent."""
    camera_roll: bool
    """Cameras carry UmeTrack's ``source_camera_angle_deg`` for perspective crops; otherwise every camera rolls 0 degrees."""
    quality_flags: tuple[str, ...] = ()
    """Per-camera ``/world/gt/quality/<rig>/<cam>/<flag>`` scalars an image must pass (1) to carry labels."""

    @property
    def rig_index(self) -> int:
        """The ``NN`` of ``/world/rig_NN``."""
        return int(self.rig.rsplit("_", 1)[1])


UMETRACK_LAYOUT: DatasetLayout = DatasetLayout(
    "/world/rig_00", tuple(f"/world/rig_00/cam_0{i}" for i in range(4)), pool_stride=6, tracker_step=1, camera_offset=0,
    rig_rotation="quaternion", untracked_flag=True, pose_gated=False, camera_roll=True,
)
SHOW3D_LAYOUT: DatasetLayout = DatasetLayout(
    "/world/rig_01", ("/world/rig_01/cam_00", "/world/rig_01/cam_01"), pool_stride=12, tracker_step=2, camera_offset=4,
    rig_rotation="mat3x3", untracked_flag=False, pose_gated=True, camera_roll=False,
)
"""SHOW3D runs at 60 Hz, so a 30 Hz tracker step is 2 frames (our choice; the tracker rate is UmeTrack's)."""
HOT3D_QUEST3_LAYOUT: DatasetLayout = DatasetLayout(
    "/world/rig_00", ("/world/rig_00/cam_00", "/world/rig_00/cam_01"), pool_stride=6, tracker_step=1, camera_offset=6,
    rig_rotation="quaternion", untracked_flag=False, pose_gated=True, camera_roll=False, quality_flags=("qa_pass",),
)
"""HOT3D's two Quest 3 SLAM cameras (``camera-slam-left`` / ``-right``) at 30 fps, stored 90 degrees clockwise of the sensor
(1024x1280 portrait, the calibration turned with them). Its hand confidence is 1 exactly where a pose exists and 0 elsewhere, so it
says nothing beyond ``has_pose``; a missing pose is a gap in the mocap labels, not an absent hand, hence SHOW3D's gating. An image
also needs HOT3D's own ``qa_pass`` for that camera and frame."""


UPRIGHT_TURNS: dict[str, tuple[int, ...]] = {
    "dataforge-umetrack": (0, 3, 3, 2),
    "dataforge-show3d": (0, 0),
    "dataforge-hot3d-quest3": (0, 0),
    "gsi-six-view": (0, 0, 2, 2, 0, 0),
    "dataforge-gen-humanego-subset": (0, 0, 0, 0, 0, 0),
    "dataforge-hocap": (0, 0, 0, 0, 0, 0, 0, 0),
    "dataforge-gsi-robocap": (0, 0, 2, 2, 0, 0),
    "dataforge-gen-humanego": (0, 0, 0, 0, 0, 0),
}
"""Clockwise quarter turns that make each stored camera image upright (image up = world up), per streamed camera in order.
Measured 2026-11-08 from calibration alone (world up from the dataset's ViewCoordinates, confirmed as the axis most stable in the
rig frame; up_cam = R_cam_rig R_rig_world up, over 4 segments; /tmp/hand-detector-scratch/orientation_table.py). UmeTrack ships
raw sensor orientation; its release's source_camera_angle_deg (0, 90, 90, 180) agrees (cameras 0 and 3 sit ~40 degrees off any
quarter turn). SHOW3D and HOT3D are stored upright portrait (the legacy letterbox turned them sideways). GSI's cameras 2-3 look
down and are stored upside down; 4-5 lean about 33 degrees. Gen-HumanEgo is upright. GSI RoboCap-10k has the six-view rig: cameras 2-3 upside down (checked on a frame, 2026-12-01)."""


def is_show3d(dataset: str) -> bool:
    return dataset.startswith("dataforge-show3d")


def is_hot3d(dataset: str) -> bool:
    return dataset.startswith("dataforge-hot3d")


def layout_for(dataset: str) -> DatasetLayout:
    if is_show3d(dataset):
        return SHOW3D_LAYOUT
    return HOT3D_QUEST3_LAYOUT if is_hot3d(dataset) else UMETRACK_LAYOUT


@dataclass(frozen=True, slots=True)
class SegmentInfo:
    """One catalog segment, from the segment table's properties."""

    dataset: str
    segment_id: str
    domain: Domain
    interaction: str
    """UmeTrack ``hand_hand`` / ``separate_hand``; SHOW3D's episode action; empty for HOT3D."""
    split: str
    """The source split: UmeTrack ``training`` / ``testing``, SHOW3D ``train`` / ``test``, HOT3D ``train`` (its scenes with ground truth)."""
    subject: str
    """UmeTrack user, SHOW3D subject or HOT3D participant id."""
    num_frames: int
    fps: int


class CatalogDataError(ValueError):
    """Invalid catalog data detected at a reader boundary."""


def segment_infos(dataset: str, table: pa.Table) -> tuple[SegmentInfo, ...]:
    """Parse a ``segment_table()``; SHOW3D and HOT3D keep only scenes with a ``hand_pose`` layer (the others have no hand labels)."""
    show3d: bool = is_show3d(dataset)
    hot3d: bool = is_hot3d(dataset)
    columns: dict[str, list[list[str | int | None] | None]] = {name: table[name].to_pylist() for name in table.column_names if name.startswith("property:")}
    ids: list[str] = [str(segment) for segment in table["rerun_segment_id"].to_pylist()]
    layers: list[list[str] | None] = table["rerun_layer_names"].to_pylist()

    def prop(key: str, row: int, default: str | int) -> str | int:
        column: list[list[str | int | None] | None] | None = columns.get(f"property:{key}")
        values: list[str | int | None] | None = None if column is None else column[row]
        if key in ("episode:split", "episode:user", "episode:subject_id", "episode:participant_id"):
            value: str | int | None = values[0] if values else None
            if not isinstance(value, str) or not value.strip():
                raise CatalogDataError(f"{dataset} {ids[row]}: missing or empty {key}")
            if key == "episode:split" and value not in (("train", "test") if show3d else ("training", "testing")):
                raise CatalogDataError(f"{dataset} {ids[row]}: invalid {key}: {value!r}")
            return value
        return values[0] if values and values[0] is not None else default

    infos: list[SegmentInfo] = []
    for row, segment in enumerate(ids):
        if hot3d:
            if "hand_pose" not in (layers[row] or []):
                continue
            infos.append(
                SegmentInfo(
                    dataset=dataset,
                    segment_id=segment,
                    domain="hot3d",
                    interaction="",
                    split="train",
                    subject=str(prop("episode:participant_id", row, "")),
                    num_frames=int(prop("capture:num_frames", row, 0)),
                    fps=HOT3D_FPS,
                )
            )
            continue
        if show3d:
            if "hand_pose" not in (layers[row] or []):
                continue
            infos.append(
                SegmentInfo(
                    dataset=dataset,
                    segment_id=segment,
                    domain="show3d",
                    interaction=str(prop("episode:action", row, "")),
                    split=str(prop("episode:split", row, "")),
                    subject=str(prop("episode:subject_id", row, "")),
                    num_frames=int(prop("capture:num_frames", row, 0)),
                    fps=SHOW3D_FPS,
                )
            )
            continue
        domain: str = str(prop("episode:domain", row, ""))
        if domain not in ("real", "synthetic"):
            raise CatalogDataError(f"{dataset} {segment}: unexpected domain {domain!r}")
        infos.append(
            SegmentInfo(
                dataset=dataset,
                segment_id=segment,
                domain="real" if domain == "real" else "synthetic",
                interaction=str(prop("episode:interaction", row, "")),
                split=str(prop("episode:split", row, "")),
                subject=str(prop("episode:user", row, "")),
                num_frames=int(prop("capture:num_frames", row, 0)),
                fps=int(prop("capture:fps", row, 30)),
            )
        )
    return tuple(sorted(infos, key=lambda info: info.segment_id))


SEGMENT_TABLE_COLUMNS: tuple[str, ...] = ("rerun_segment_id", "rerun_layer_names", "rerun_storage_urls", "property:episode:", "property:capture:num_frames",
                                         "property:capture:fps", "property:gsi_provenance:hf_shard", "property:hand_stats:")
"""The segment table columns (or column prefixes) we read: ids, layers, storage URLs, the split and phi properties."""
_SEGMENT_TABLES: dict[str, pa.Table] = {}
_SEGMENT_TABLES_LOCK: threading.Lock = threading.Lock()


def segment_table(dataset: DatasetEntry) -> pa.Table:
    """The dataset's segment table (``SEGMENT_TABLE_COLUMNS``), read once per process: the 0.44 server rebuilds it from every
    registered segment's layers on each call (15-60 s on GSI RoboCap's 11,331 segments)."""
    key: str = str(dataset.id)
    with _SEGMENT_TABLES_LOCK:
        if key not in _SEGMENT_TABLES:
            table: pa.Table = dataset.segment_table().to_arrow_table()
            _SEGMENT_TABLES[key] = table.select([n for n in table.column_names if n.startswith(SEGMENT_TABLE_COLUMNS)])
        return _SEGMENT_TABLES[key]


def list_segments(dataset: DatasetEntry, name: str) -> tuple[SegmentInfo, ...]:
    """Every usable segment of a catalog dataset, sorted by id."""
    return segment_infos(name, segment_table(dataset))


def select_split(segments: Sequence[SegmentInfo], split: SplitName) -> tuple[SegmentInfo, ...]:
    """Our split of a dataset's segments.

    UmeTrack: train = ``training`` minus ``UMETRACK_VALIDATION_USERS``, val = those users, test = ``testing`` (real and
    synthetic; report them separately by ``domain``). SHOW3D: train = ``train`` minus ``SHOW3D_HELDOUT_SUBJECTS``,
    val = those subjects; SHOW3D ``test`` has no hand labels, so asking for it raises. HOT3D is a dataset we never train
    on: test = every labelled scene, and asking for train or val raises.
    """
    selected: list[SegmentInfo] = []
    for info in segments:
        if info.domain == "hot3d":
            if split != "test":
                raise CatalogDataError(f"HOT3D is an unseen test set (we never train or validate on it); asked for split {split!r}")
            selected.append(info)
        elif info.domain == "show3d":
            if split == "test":
                raise CatalogDataError("SHOW3D's test scenes carry no hand labels; use split 'val' (the held-out subjects) for a SHOW3D score")
            held_out: bool = info.subject in SHOW3D_HELDOUT_SUBJECTS
            if info.split == "train" and held_out == (split == "val"):
                selected.append(info)
        elif split == "test":
            if info.split == "testing":
                selected.append(info)
        elif info.split == "training" and (info.subject in UMETRACK_VALIDATION_USERS) == (split == "val"):
            selected.append(info)
    return tuple(selected)


# --- Arrow columns -> numpy ------------------------------------------------------------------------------------


def list_rows(column: pa.ChunkedArray, width: int) -> Float32[ndarray, "r w"]:
    """The first value of each row of a ``list<fixed_size_list<float>[width]>`` column (``list<float>`` when width is 1).

    Rows that are null or empty come back NaN, as do null values inside a row.
    """
    lists: pa.ListArray = column.combine_chunks()
    out: Float32[ndarray, "r w"] = np.full((len(lists), width), np.nan, dtype=np.float32)
    if len(lists) == 0:
        return out
    offsets: Int64[ndarray, "r1"] = np.asarray(lists.offsets, dtype=np.int64)
    has_row: Bool[ndarray, "r"] = np.asarray(lists.is_valid(), dtype=bool) & (offsets[1:] > offsets[:-1])
    values: pa.Array = lists.values
    if pa.types.is_fixed_size_list(values.type):
        values = values.flatten()
    flat: Float32[ndarray, "v w"] = np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, width)
    out[has_row] = flat[offsets[:-1][has_row]]
    return out


def point_rows(column: pa.ChunkedArray, count: int, width: int) -> Float32[ndarray, "r n w"]:
    """Rows of a ``list<fixed_size_list<float>[width]>`` point batch (e.g. ``Points3D:positions``) with ``count`` points each.

    Rows that are null or hold another number of points come back NaN.
    """
    lists: pa.ListArray = column.combine_chunks()
    out: Float32[ndarray, "r n w"] = np.full((len(lists), count, width), np.nan, dtype=np.float32)
    if len(lists) == 0:
        return out
    offsets: Int64[ndarray, "r1"] = np.asarray(lists.offsets, dtype=np.int64)
    full: Bool[ndarray, "r"] = np.asarray(lists.is_valid(), dtype=bool) & (offsets[1:] - offsets[:-1] == count)
    flat: Float32[ndarray, "v w"] = np.asarray(lists.values.flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, width)
    starts: Int64[ndarray, "m"] = offsets[:-1][full]
    out[full] = flat[starts[:, None] + np.arange(count)[None, :]]
    return out


def bool_rows(column: pa.ChunkedArray) -> tuple[Bool[ndarray, "r"], Bool[ndarray, "r"]]:
    """(value, present) of a ``list<bool>`` column; absent rows read False."""
    lists: pa.ListArray = column.combine_chunks()
    offsets: Int64[ndarray, "r1"] = np.asarray(lists.offsets, dtype=np.int64)
    present: Bool[ndarray, "r"] = np.asarray(lists.is_valid(), dtype=bool) & (offsets[1:] > offsets[:-1])
    value: Bool[ndarray, "r"] = np.zeros(len(lists), dtype=bool)
    if present.any():
        flat: Bool[ndarray, "v"] = np.asarray(lists.values.to_numpy(zero_copy_only=False), dtype=bool)
        value[present] = flat[offsets[:-1][present]]
    return value, present


def rotation_from_quaternion_xyzw(quaternion: Float32[ndarray, "*b 4"]) -> Float32[ndarray, "*b 3 3"]:
    """Rotation matrices from xyzw quaternions (normalised first); NaN propagates."""
    q: Float32[ndarray, "*b 4"] = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rows: list[Float32[ndarray, "*b 3"]] = [
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
    ]
    return np.stack(rows, axis=-2).astype(np.float32)


def column_major_3x3(values: Float32[ndarray, "*b 9"]) -> Float32[ndarray, "*b 3 3"]:
    """Rerun stores mat3x3 (and a Pinhole's K) column-major."""
    return np.swapaxes(values.reshape(*values.shape[:-1], 3, 3), -1, -2).copy()


# --- statics: rig, letterboxes, hand model ---------------------------------------------------------------------


def camera_angles(statics: pa.Table, info: SegmentInfo) -> tuple[float, ...]:
    return segment_camera_angles(statics, info.dataset, info.segment_id)


def segment_camera_angles(statics: pa.Table, dataset: str, segment: str) -> tuple[float, ...]:
    """Each camera's mounting roll in degrees for perspective crops: UmeTrack's ``source_camera_angle_deg``, else 0."""
    layout: DatasetLayout = layout_for(dataset)
    if not layout.camera_roll:
        return (0.0,) * len(layout.cameras)
    return tuple(static_number(statics, f"{camera}/pinhole:source_camera_angle_deg", f"{dataset} {segment}") for camera in layout.cameras)


def static_entities(layout: DatasetLayout) -> list[str]:
    return [*layout.cameras, *(f"{camera}/pinhole" for camera in layout.cameras), f"{HAND_ROOT}/profile"]


def read_statics(dataset: DatasetEntry, info: SegmentInfo) -> pa.Table:
    """The segment's static row (cameras, lenses, hand profile): one query. Static reads need ``index=None``."""
    return dataset.filter_segments(info.segment_id).filter_contents(static_entities(layout_for(info.dataset))).reader(index=None).to_arrow_table()


def _static_value(statics: pa.Table, column: str, where: str) -> object:
    if column not in statics.column_names or statics.num_rows == 0 or not statics[column][0].is_valid:
        raise CatalogDataError(f"{where}: static column {column} is missing")
    values: list[object] = statics[column][0].as_py()
    if not values:
        raise CatalogDataError(f"{where}: static column {column} is empty")
    return values[0]


def static_floats(statics: pa.Table, column: str, where: str) -> list[float]:
    """A static list-valued component (a mat3x3, a translation, a resolution, distortion coefficients)."""
    value: object = _static_value(statics, column, where)
    if not isinstance(value, list) or not all(isinstance(v, int | float) for v in value):
        raise CatalogDataError(f"{where}: static column {column} is not a list of numbers")
    return [float(v) for v in value]


def static_number(statics: pa.Table, column: str, where: str) -> float:
    value: object = _static_value(statics, column, where)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CatalogDataError(f"{where}: static column {column} is not a number")
    return float(value)


def static_text(statics: pa.Table, column: str, where: str) -> str:
    value: object = _static_value(statics, column, where)
    if not isinstance(value, str):
        raise CatalogDataError(f"{where}: static column {column} is not text")
    return value


def read_rig(statics: pa.Table, info: SegmentInfo, quarter_turns: tuple[int, ...] | None = None) -> tuple[CameraRig, tuple[Letterbox, ...]]:
    return segment_rig(statics, info.dataset, info.segment_id, quarter_turns)


def segment_rig(statics: pa.Table, dataset: str, segment: str, quarter_turns: tuple[int, ...] | None = None) -> tuple[CameraRig, tuple[Letterbox, ...]]:
    """The headset cameras (cam_from_rig, K, Fisheye62 or pinhole) and each camera's letterbox into the net frame, turned
    ``quarter_turns[c]`` times clockwise (None: the legacy letterbox)."""
    layout: DatasetLayout = layout_for(dataset)
    where: str = f"{dataset} {segment}"
    sizes: list[list[float]] = []
    cam_from_rig: list[Float32[ndarray, "4 4"]] = []
    focal: list[list[float]] = []
    principal: list[list[float]] = []
    distortion: list[list[float] | None] = []
    for camera in layout.cameras:
        if static_number(statics, f"{camera}:Transform3D:relation", where) != 2:
            raise CatalogDataError(f"{where}: {camera} extrinsic is not ChildFromParent (cam_from_rig)")
        transform: Float32[ndarray, "4 4"] = np.eye(4, dtype=np.float32)
        transform[:3, :3] = column_major_3x3(np.asarray(static_floats(statics, f"{camera}:Transform3D:mat3x3", where), dtype=np.float32))
        transform[:3, 3] = np.asarray(static_floats(statics, f"{camera}:Transform3D:translation", where), dtype=np.float32)
        cam_from_rig.append(transform)
        intrinsics: Float32[ndarray, "3 3"] = column_major_3x3(np.asarray(static_floats(statics, f"{camera}/pinhole:Pinhole:image_from_camera", where), dtype=np.float32))
        focal.append([float(intrinsics[0, 0]), float(intrinsics[1, 1])])
        principal.append([float(intrinsics[0, 2]), float(intrinsics[1, 2])])
        sizes.append(static_floats(statics, f"{camera}/pinhole:Pinhole:resolution", where))
        coefficients_column: str = f"{camera}/pinhole:simplecv.components.DistortionCoefficients"
        if coefficients_column in statics.column_names and statics[coefficients_column][0].is_valid and statics[coefficients_column][0].as_py():
            model: str = static_text(statics, f"{camera}/pinhole:simplecv.components.DistortionModel", where)
            coefficients: list[float] = static_floats(statics, coefficients_column, where)
            if model != "kannala_brandt" or len(coefficients) != 8:
                raise CatalogDataError(f"{where}: {camera} has {model} with {len(coefficients)} coefficients; expected Fisheye62 [k1..k6, p1, p2]")
            distortion.append(coefficients)
        else:
            distortion.append(None)
    if any(d is None for d in distortion) and not all(d is None for d in distortion):
        raise CatalogDataError(f"{where}: mixed pinhole and fisheye cameras")
    rig: CameraRig = CameraRig(
        names=layout.cameras,
        image_size=torch.tensor(sizes, dtype=torch.float32),
        cam_from_rig=torch.from_numpy(np.stack(cam_from_rig)),
        focal=torch.tensor(focal, dtype=torch.float32),
        principal=torch.tensor(principal, dtype=torch.float32),
        fisheye62=None if distortion[0] is None else torch.tensor(distortion, dtype=torch.float32),
    )
    if quarter_turns is not None and len(quarter_turns) != len(sizes):
        raise ValueError(f"{where}: {len(quarter_turns)} turn counts for {len(sizes)} cameras")
    letterboxes: tuple[Letterbox, ...] = tuple(letterbox_for(int(width), int(height), None if quarter_turns is None else quarter_turns[c])
                                               for c, (width, height) in enumerate(sizes))
    return rig, letterboxes


@cache
def _generic_model() -> HandModelTorch:
    return generic_hand_model()


# --- the hand timeline -----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class HandRows:
    """Rows of one segment's per-frame headset pose and ground-truth hands, on CPU: what the labels (``data.segment_labels``) read."""

    world_from_rig: Float32[Tensor, "f 4 4"]
    """NaN where the headset pose is missing or invalid."""
    headset_valid: Bool[Tensor, "f"]
    """A finite headset pose, and for UmeTrack ``/world/rig_00:untracked`` False."""
    poses: tuple[HandPose, HandPose]
    """Left and right hand poses [f], NaN where the hand has no pose."""
    confidence: Float32[Tensor, "f 2"]
    """The stored per-hand confidence; NaN where it is unavailable (never an absence label)."""
    has_pose: Bool[Tensor, "f 2"]
    """Joint angles and wrist are both present and finite."""
    hand_model: HandModelTorch
    """The subject's hand model from ``/world/gt/hands/profile``."""
    hand_scale: float
    """ϕ: the subject's size relative to UmeTrack's generic hand (``labels.keypoint_input.hand_scale``)."""
    camera_valid: Bool[Tensor, "f c"] | None = None
    """Each camera passed the dataset's ``DatasetLayout.quality_flags`` (a missing flag fails); None when the dataset has none."""


@dataclass(frozen=True, slots=True, kw_only=True)
class HandTimeline(HandRows):
    """A whole segment's ``HandRows``, one row per ``video_time`` value."""

    video_time_ns: Int64[ndarray, "f"]


def quality_flag_entity(layout: DatasetLayout, camera: str, flag: str) -> str:
    """``/world/gt/quality/rig_NN/cam_MM/<flag>`` for a layout camera ``/world/rig_NN/cam_MM``."""
    return f"/world/gt/quality/{camera.removeprefix('/world/')}/{flag}"


def timeline_entities(layout: DatasetLayout) -> list[str]:
    """The entities of the label query: the rig, both hands' confidence, joint angles and wrist, and any quality flags."""
    hands: list[str] = [f"{HAND_ROOT}/{side}/{part}" for side in SIDE_NAMES for part in ("confidence", "joint_angles", "wrist")]
    flags: list[str] = [quality_flag_entity(layout, camera, flag) for camera in layout.cameras for flag in layout.quality_flags]
    return [layout.rig, *hands, *flags]


@dataclass(frozen=True, slots=True)
class HandColumns:
    """The hand-model label columns of one dataset (UmeTrack, SHOW3D, HOT3D): the headset pose, both hands' pose and confidence."""

    rig_rotation: str
    """``Transform3D:quaternion`` (xyzw) or ``Transform3D:mat3x3`` (column-major), as ``DatasetLayout.rig_rotation``."""
    rig_translation: str
    untracked: str | None
    """UmeTrack's ``untracked`` flag (True drops the headset pose); None where the dataset has none."""
    flags: tuple[tuple[str, ...], ...]
    """Per camera the quality-flag scalars its image must pass (1); empty where the dataset has none."""
    confidence: tuple[str, str]
    """The only columns a segment may lack (its confidence is then unknown, never an absence label)."""
    joint_angles: tuple[str, str]
    wrist_rotation: tuple[str, str]
    wrist_translation: tuple[str, str]

    def all(self) -> list[str]:
        """Every column: the headset pose, the hands, the quality flags."""
        return [self.rig_rotation, self.rig_translation, *((self.untracked,) if self.untracked else ()), *self.keynet_windowed(),
                *(flag for flags in self.flags for flag in flags)]

    def keynet_windowed(self) -> tuple[str, ...]:
        """Both hands' columns: the ones KeyNet's priors read on their window (the headset pose is read at the frame)."""
        return tuple(c for side in range(2) for c in (self.confidence[side], self.joint_angles[side], self.wrist_rotation[side], self.wrist_translation[side]))


def hand_columns(layout: DatasetLayout) -> HandColumns:
    def per_side(component: str) -> tuple[str, str]:
        return (f"{HAND_ROOT}/{SIDE_NAMES[0]}/{component}", f"{HAND_ROOT}/{SIDE_NAMES[1]}/{component}")

    return HandColumns(
        rig_rotation=f"{layout.rig}:Transform3D:{layout.rig_rotation}",
        rig_translation=f"{layout.rig}:Transform3D:translation",
        untracked=f"{layout.rig}:untracked" if layout.untracked_flag else None,
        flags=tuple(tuple(f"{quality_flag_entity(layout, camera, flag)}:Scalars:scalars" for flag in layout.quality_flags) for camera in layout.cameras)
        if layout.quality_flags else (),
        confidence=per_side("confidence:Scalars:scalars"),
        joint_angles=per_side("joint_angles:joint_angles"),
        wrist_rotation=per_side("wrist:Transform3D:quaternion"),
        wrist_translation=per_side("wrist:Transform3D:translation"),
    )


def read_timeline_table(dataset: DatasetEntry, info: SegmentInfo) -> pa.Table:
    """All label columns of a segment on ``video_time``, with each row's ``frame_index``: one query."""
    layout: DatasetLayout = layout_for(info.dataset)
    columns: list[str] = hand_columns(layout).all()
    return (dataset.filter_segments(info.segment_id).filter_contents(timeline_entities(layout)).reader(index=TIMELINE)
            .select(TIMELINE, "frame_index", *columns).to_arrow_table())


def timeline_frames(table: pa.Table) -> tuple[Int64[ndarray, "k"], Int64[ndarray, "k"]]:
    """The ``frame_index`` of each timeline row that has one, and those rows: frames are labelled from the label query itself, never
    from the video column."""
    frames: pa.ChunkedArray = table["frame_index"]
    rows: Int64[ndarray, "k"] = np.flatnonzero(np.asarray(frames.is_valid()))
    return np.asarray(frames.to_numpy(zero_copy_only=False), dtype=np.float64)[rows].astype(np.int64), rows


def rig_pose(rotation: Float32[ndarray, "k r"], translation: Float32[ndarray, "k 3"], quaternion: bool) -> Float32[ndarray, "k 4 4"]:
    """world_from_rig per row from an xyzw quaternion or a column-major 3x3; NaN where any value is missing."""
    out: Float32[ndarray, "k 4 4"] = np.zeros((len(rotation), 4, 4), dtype=np.float32)
    out[:, 3, 3] = 1.0
    out[:, :3, :3] = rotation_from_quaternion_xyzw(rotation) if quaternion else column_major_3x3(rotation)
    out[:, :3, 3] = translation
    out[~np.isfinite(out).all(axis=(1, 2))] = np.nan
    return out


COMPONENT_SHAPES: dict[str, tuple[int, ...]] = {
    "Points2D:positions": (133, 2), "KeypointConfidence2D:confidences": (133,), "Points3D:positions": (133, 3), "KeypointConfidence3D:confidences": (133,),
    "Scalars:scalars": (1,), "pred_score_quality": (1,), ":untracked": (1,), "Transform3D:translation": (3,), "Transform3D:quaternion": (4,),
    "Transform3D:mat3x3": (9,), "mano:translation": (3,), "joint_angles:joint_angles": (22,),
}
"""Row shape per label component (by column suffix); mesh vertices have a per-dataset count (``label_fields``)."""


def component_shape(column: str) -> tuple[int, ...]:
    return next(shape for suffix, shape in COMPONENT_SHAPES.items() if column.endswith(suffix))


def hand_rows(values: Mapping[str, Float32[ndarray, "k w"]], columns: HandColumns, model: HandModelTorch) -> HandRows:
    """The headset pose and both hands from each column's values per row (``component_shape``; NaN where a row has none) and the
    segment's hand profile. A hand has a pose where its joint angles and wrist are finite (NaN elsewhere); the headset where its pose is
    finite and, for UmeTrack, not ``untracked``; a camera passes where each of its quality flags is 1 (a missing flag fails)."""
    pose: Float32[ndarray, "k 4 4"] = rig_pose(values[columns.rig_rotation], values[columns.rig_translation], columns.rig_rotation.endswith("quaternion"))
    headset_valid: Bool[ndarray, "k"] = np.isfinite(pose).all(axis=(1, 2))
    if columns.untracked is not None:
        headset_valid &= values[columns.untracked][:, 0] != 1.0
    pose[~headset_valid] = np.nan
    camera_valid: Bool[ndarray, "k c"] | None = None
    if columns.flags:
        camera_valid = np.stack([np.all([values[flag][:, 0] == 1.0 for flag in flags], axis=0) for flags in columns.flags], axis=1)
    poses: list[HandPose] = []
    has_pose: Bool[ndarray, "k 2"] = np.zeros((len(pose), 2), dtype=bool)
    for side in range(2):
        joint_angles: Float32[ndarray, "k 22"] = values[columns.joint_angles[side]].copy()
        rotation: Float32[ndarray, "k 3 3"] = rotation_from_quaternion_xyzw(values[columns.wrist_rotation[side]])
        translation: Float32[ndarray, "k 3"] = values[columns.wrist_translation[side]].copy()
        present: Bool[ndarray, "k"] = np.isfinite(joint_angles).all(axis=1) & np.isfinite(rotation).all(axis=(1, 2)) & np.isfinite(translation).all(axis=1)
        has_pose[:, side] = present
        rotation[~present] = np.nan
        translation[~present] = np.nan
        joint_angles[~present] = np.nan
        poses.append(HandPose(rotation=torch.from_numpy(rotation), translation=torch.from_numpy(translation), joint_angles=torch.from_numpy(joint_angles)))
    confidence: Float32[ndarray, "k 2"] = np.stack([values[columns.confidence[side]][:, 0] for side in range(2)], axis=1)
    return HandRows(
        world_from_rig=torch.from_numpy(pose), headset_valid=torch.from_numpy(headset_valid), poses=(poses[0], poses[1]), confidence=torch.from_numpy(confidence),
        has_pose=torch.from_numpy(has_pose), hand_model=model, hand_scale=hand_scale(model, _generic_model()),
        camera_valid=None if camera_valid is None else torch.from_numpy(camera_valid),
    )


def hand_timeline(table: pa.Table, statics: pa.Table, info: SegmentInfo) -> HandTimeline:
    """Parse the timeline query (rows in ``video_time`` order, a row without a ``frame_index`` included) and the profile into a
    ``HandTimeline``. Every label column must be in the table, except a hand's confidence."""
    layout: DatasetLayout = layout_for(info.dataset)
    where: str = f"{info.dataset} {info.segment_id}"
    times: Int64[ndarray, "f"] = np.asarray(table[TIMELINE].combine_chunks().to_numpy(zero_copy_only=False)).view(np.int64)
    if len(times) == 0 or not np.all(np.diff(times) > 0):
        raise CatalogDataError(f"{where}: expected label rows with strictly increasing {TIMELINE}")
    columns: HandColumns = hand_columns(layout)
    if missing := [column for column in columns.all() if column not in table.column_names and column not in columns.confidence]:
        raise CatalogDataError(f"{where}: label column {missing[0]} is missing")
    values: dict[str, Float32[ndarray, "f w"]] = {column: list_rows(table[column], component_shape(column)[0]) if column in table.column_names
                                                  else np.full((len(times), 1), np.nan, dtype=np.float32) for column in columns.all()}
    rows: HandRows = hand_rows(values, columns, hand_model_from_profile(static_text(statics, PROFILE_COLUMN, where)))
    return HandTimeline(video_time_ns=times, world_from_rig=rows.world_from_rig, headset_valid=rows.headset_valid, poses=rows.poses, confidence=rows.confidence,
                        has_pose=rows.has_pose, hand_model=rows.hand_model, hand_scale=rows.hand_scale, camera_valid=rows.camera_valid)


def read_hand_timeline(dataset: DatasetEntry, info: SegmentInfo, statics: pa.Table) -> HandTimeline:
    """One temporal query plus the already-read statics (for the hand profile)."""
    return hand_timeline(read_timeline_table(dataset, info), statics, info)
