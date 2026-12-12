"""Typed FORM-HOI episode boundary: one extracted ``<sequence_id>/`` directory of the release tar.

Calibration (``edex``), metadata, object poses, quality flags and the ground plane are read here. The body-model files
(``soma_params.npz``, ``mhr_params_mv.pt``, ``mhr_mesh_mv.pt``) are only located: ``form_hoi_body`` owns their readers.
Pixel streams (RGB MP4, depth FFV1 MKV, mask HDF5) are located too; the layer writers stream them through Rerun readers.
Facts and their evidence: ``docs/form-hoi.md``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray
from serde import coerce, serde

from dataforge.clocks import frame_times
from dataforge.records import decode, decode_values

FRAME_RATE: int = 30
"""Every stream of an episode (RGB, depth, masks, poses, SOMA, MHR) has one row per frame at 30 Hz; frame i of each is
the same instant (the release ships no per-frame wall clock, only ``record_datetime``)."""
VIEWS: tuple[str, ...] = ("front", "back", "left", "right")
"""The four released views in rig order: ``rig_00`` is the front camera, whose frame is the world frame."""
CLOCK_SOURCE: str = "no per-frame timestamps shipped; frame index at the 30 Hz of every stream (videos, depth sidecar frame_pts in ms)"
SOURCE_REPO: str = "nvidia/form-hoi"
"""HuggingFace dataset: one uncompressed tar per sequence under ``data/``, manifests under ``manifest/``."""
SOURCE_REVISION: str = "46e25c0583db24d3d95e01a126170e8032f84bf5"
"""Pinned commit of SOURCE_REPO that every fetch and recording uses."""
DEPTH_SCALE: int = 2
"""The depth streams are 768x576, half the 1536x1152 colour grid of the same rectified camera."""


def camera_name(view: str) -> str:
    """File stem of a view's streams: the left camera of the view's stereo pair (``front_stereo_camera_left``)."""
    return f"{view}_stereo_camera_left"


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class EdexIntrinsics:
    """One edex camera's rectified pinhole: the release images are already undistorted."""

    distortion_model: Literal["pinhole"]
    """Always ``pinhole``: no lens terms remain."""
    distortion_params: list[float]
    """Always empty."""
    focal: tuple[float, float]
    """fx, fy in colour pixels."""
    principal: tuple[float, float]
    """cx, cy in colour pixels."""
    resolution: tuple[int, int]
    """Width, height of the colour stream."""
    projection: list[list[float]]
    """3x4 rectified projection; a right camera's ``[0][3]`` is ``-f * baseline``."""
    rectification: list[list[float]]
    """3x3 rectifying rotation (about 0.1 degrees); the released images and ``transform`` already include it."""

    def __post_init__(self) -> None:
        if self.distortion_params:
            raise ValueError(f"a pinhole edex camera has no distortion terms; got {self.distortion_params}")


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class EdexCamera:
    """One camera of the rig."""

    intrinsics: EdexIntrinsics
    """Rectified pinhole."""
    transform: list[list[float]]
    """3x4 world_from_camera (camera to world), metres, OpenCV axes; camera 0's is the identity."""

    def __post_init__(self) -> None:
        if len(self.transform) != 3 or any(len(row) != 4 for row in self.transform):
            raise ValueError("an edex transform is 3x4")


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class EdexRig:
    """First element of the edex list: the eight cameras (four stereo pairs) over the export's frame range."""

    version: str
    """Upstream edex version (``0.9``)."""
    frame_start: int
    """First frame of the range (0)."""
    frame_end: int
    """End of the range, exclusive (the frame count)."""
    cameras: list[EdexCamera]
    """Eight cameras in the order of ``EdexSequence.sequence``."""


@serde
@dataclass(frozen=True, slots=True)
class EdexSequence:
    """Second element of the edex list: which camera each ``cameras`` entry is (one image path per camera)."""

    frame_metadata: str
    """Upstream per-frame metadata file (not released)."""
    sequence: list[str]
    """``images/<view>_stereo_camera/<left|right>/image_compressed/000000.png`` per camera."""

    @property
    def camera_names(self) -> list[str]:
        """``<view>_stereo_camera_<side>`` per camera, in ``EdexRig.cameras`` order."""
        return ["_".join(path.split("/")[1:3]) for path in self.sequence]


@serde
@dataclass(frozen=True, slots=True)
class FailureSegment:
    """One flagged frame interval of ``failure_segments.json`` (half-open ``[start_frame, end_frame)``)."""

    id: str
    """Upstream id, e.g. ``accuracy-object-chamfer-distance-001``."""
    failure_category: str
    """``Chamfer distance``, ``Silhouette bounding box containment`` or a human QC category."""
    reason: str
    """Human-readable reason; names the failing views."""
    start_frame: int
    """First flagged frame of the export."""
    end_frame: int
    """End of the interval, exclusive."""
    source_start_frame: int
    """First flagged frame before the interaction trim."""
    source_end_frame: int
    """End before the interaction trim, exclusive."""

    def __post_init__(self) -> None:
        if not 0 <= self.start_frame < self.end_frame:
            raise ValueError(f"{self.id}: failure interval [{self.start_frame}, {self.end_frame}) is empty or negative")


@serde
@dataclass(frozen=True, slots=True)
class FootPlaneStats:
    """Distance of the feet to the fitted plane, metres."""

    mean: float
    std: float
    min: float
    max: float
    median: float


@serde
@dataclass(frozen=True, slots=True)
class GroundPlane:
    """``ground_plane.json``: the floor as ``A x + B y + C z + D = 0`` in the world (camera 0, OpenCV, metres)."""

    plane: tuple[float, float, float, float]
    """A, B, C, D; the normal is near -y (OpenCV y points down)."""
    n_inliers: int
    """RANSAC inliers."""
    n_candidates: int
    """Candidate points."""
    n_total_points: int
    """All points considered."""
    foot_plane_dist_stats: FootPlaneStats
    """How far the feet stay from the plane."""


@serde
@dataclass(frozen=True, slots=True)
class HoiObject:
    """The episode's one object."""

    id: str
    """Object id, the stratification group (61 in the release)."""
    prompt: str
    """Text prompt of the object."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class HoiPerson:
    """The episode's one person."""

    id: str
    """Zero-padded person id (``008``); 22 in the release."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class HoiMetadata:
    """``hoi_metadata.yaml``, the fields dataforge reads (third-party schema: unknown fields allowed)."""

    action_desc: str
    """Task instruction given to the person."""
    calib_seq_name: str
    """Calibration session of the edex."""
    object: HoiObject
    """The manipulated object."""
    person: HoiPerson
    """The person."""
    rig: str
    """Camera hardware (``nova_hawk``)."""
    rig_name: str
    """Rig install (``sc_office_4exo_1``)."""
    session_id: str
    """Equals the sequence id."""
    frame_count: int
    """Frames of every stream."""
    record_datetime: str | None = None
    """Capture start (UTC); the older sessions (February 2026) do not record it."""


@dataclass(frozen=True, slots=True)
class FormHoiCamera:
    """One released view: rectified pinhole and its pose in the world (camera 0's OpenCV frame)."""

    view: str
    """``front``, ``back``, ``left`` or ``right``."""
    rig: int
    """Rig index of the view (``VIEWS`` order); entity paths use ``schema.*_path(rig, 0)``."""
    edex_index: int
    """Index of the camera in ``EdexRig.cameras``."""
    K: Float64[ndarray, "3 3"]
    """Colour intrinsics, pixels of the 1536x1152 grid."""
    width: int
    """Colour width."""
    height: int
    """Colour height."""
    world_T_cam: Float64[ndarray, "4 4"]
    """Camera to world, metres, OpenCV axes."""

    @property
    def name(self) -> str:
        """File stem of the view's streams."""
        return camera_name(self.view)

    @property
    def cam_T_world(self) -> Float64[ndarray, "4 4"]:
        """World to camera."""
        return np.linalg.inv(self.world_T_cam)

    @property
    def depth_K(self) -> Float64[ndarray, "3 3"]:
        """Intrinsics of the half-resolution depth grid (pixel centres at half-integers: ``(c + 0.5) / 2 - 0.5``)."""
        scaled: Float64[ndarray, "3 3"] = self.K.copy()
        scaled[:2, :2] /= DEPTH_SCALE
        scaled[:2, 2] = (scaled[:2, 2] + 0.5) / DEPTH_SCALE - 0.5
        return scaled


def read_cameras(path: Path) -> tuple[FormHoiCamera, ...]:
    """The four released views of an ``edex`` file, identified by the file's own camera list, never by position.

    Raises:
        ValueError: The file is not the two-element edex list, a view is missing, or camera 0 is not the world frame.
    """
    try:
        document: Any = yaml.safe_load(path.read_text())  # JSON is YAML; safe_load keeps one parser for both records
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(document, list) or len(document) != 2:
        raise ValueError(f"{path}: edex is a list of [rig, sequence]")
    rig: EdexRig = decode_values(EdexRig, document[0], source=path)
    order: EdexSequence = decode_values(EdexSequence, document[1], source=path)
    names: list[str] = order.camera_names
    if len(names) != len(rig.cameras):
        raise ValueError(f"{path}: {len(rig.cameras)} cameras but {len(names)} names")
    cameras: list[FormHoiCamera] = []
    for index, view in enumerate(VIEWS):
        if camera_name(view) not in names:
            raise ValueError(f"{path}: no {camera_name(view)} among {names}")
        edex_index: int = names.index(camera_name(view))
        camera: EdexCamera = rig.cameras[edex_index]
        world_T_cam: Float64[ndarray, "4 4"] = np.eye(4)
        world_T_cam[:3] = np.asarray(camera.transform, dtype=np.float64)
        fx, fy = camera.intrinsics.focal
        cx, cy = camera.intrinsics.principal
        K: Float64[ndarray, "3 3"] = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        width, height = camera.intrinsics.resolution
        cameras.append(FormHoiCamera(view, index, edex_index, K, width, height, world_T_cam))
    if not np.allclose(cameras[0].world_T_cam, np.eye(4)):
        raise ValueError(f"{path}: the front camera is not the world frame (its transform is not the identity)")
    return tuple(cameras)


@dataclass(frozen=True, slots=True)
class FormHoiEpisode:
    """One extracted episode directory: validated records, and the paths of the streams the layers read."""

    root: Path
    """``<raw>/form-hoi/<sequence_id>``."""
    metadata: HoiMetadata
    """``hoi_metadata.yaml``."""
    cameras: tuple[FormHoiCamera, ...]
    """The four views in rig order."""
    object_poses: Float64[ndarray, "n 4 4"]
    """``poses.npy``: world_T_object per frame, metres (rows of invalid frames as shipped; see ``pose_valid``)."""
    pose_valid: Bool[ndarray, "n"]
    """``pose_valid_mask.npy``."""
    failure_segments: tuple[FailureSegment, ...]
    """``failure_segments.json``; may be empty."""
    ground_plane: GroundPlane
    """``ground_plane.json``."""

    @property
    def sequence_id(self) -> str:
        """Directory name, archive stem and the one identity part (``2026-04-07_13-27-49_big_fish_hook_rotate_01``)."""
        return self.root.name

    @property
    def count(self) -> int:
        """Frames of every stream."""
        return self.metadata.frame_count

    @property
    def frame_indices(self) -> Int64[ndarray, "n"]:
        """Source frame index of each row (the ``frame_index`` timeline)."""
        return np.arange(self.count, dtype=np.int64)

    @property
    def times_ns(self) -> Int64[ndarray, "n"]:
        """``video_time`` of each frame index, nanoseconds from the first frame."""
        return frame_times(self.frame_indices, FRAME_RATE)

    def failure_mask(self) -> Bool[ndarray, "n"]:
        """True on frames inside any failure segment."""
        flagged: Bool[ndarray, "n"] = np.zeros(self.count, dtype=bool)
        for segment in self.failure_segments:
            flagged[segment.start_frame : segment.end_frame] = True
        return flagged

    def video_path(self, view: str) -> Path:
        """The view's H.264 colour MP4 (1536x1152, B-frames)."""
        return self.root / "videos" / f"{camera_name(view)}.mp4"

    def depth_video_path(self, view: str) -> Path:
        """The view's lossless FFV1 gray16le MKV (768x576); its ``.h5`` sidecar holds only timing metadata.

        Raises:
            FileNotFoundError: Not exactly one ``<camera>.ffv1.<sha256>.mkv`` exists.
        """
        found: list[Path] = sorted((self.root / "depth").glob(f"{camera_name(view)}.ffv1.*.mkv"))
        if len(found) != 1:
            raise FileNotFoundError(f"{self.root}/depth: expected one {camera_name(view)}.ffv1.*.mkv, found {len(found)}")
        return found[0]

    def depth_sidecar_path(self, view: str) -> Path:
        """The depth MKV's HDF5 sidecar: per-frame timing (``frame_pts``, milliseconds) only."""
        return self.root / "depth" / f"{camera_name(view)}.h5"

    def human_mask_path(self, view: str) -> Path:
        """HDF5 ``frames`` (n, 1152, 1536) uint8 in {0, 255}."""
        return self.root / "human_masks" / f"{camera_name(view)}.h5"

    def object_mask_path(self, view: str) -> Path:
        """HDF5 ``frames`` (n, 1152, 1536) uint8 in {0, 255}."""
        return self.root / "object_masks" / f"{camera_name(view)}.h5"

    @property
    def object_mesh_path(self) -> Path:
        """Metric textured object mesh in the object frame."""
        return self.root / "object_mesh" / "output_aligned.glb"

    @property
    def soma_params_path(self) -> Path:
        """SOMA parameters; read by ``form_hoi_body``."""
        return self.root / "soma_params.npz"

    @property
    def mhr_params_path(self) -> Path:
        """MHR parameters; read by ``form_hoi_body``."""
        return self.root / "mhr_params_mv.pt"

    @property
    def mhr_mesh_path(self) -> Path:
        """Posed MHR vertices and faces (tensors saved on ``cuda:0``); read by ``form_hoi_body``."""
        return self.root / "mhr_mesh_mv.pt"


def read_episode(root: Path) -> FormHoiEpisode:
    """Validate one extracted episode: every per-frame table has ``frame_count`` rows and every view's streams exist.

    Raises:
        ValueError: A record fails its schema, or a table's length disagrees with ``hoi_metadata.yaml``.
        FileNotFoundError: A required file is missing.
    """
    # BaseLoader keeps every scalar as written: YAML 1.1 reads an unquoted ``person.id: 003`` as octal 3 and dates as datetimes.
    metadata: HoiMetadata = decode_values(
        HoiMetadata, yaml.load((root / "hoi_metadata.yaml").read_text(), Loader=yaml.BaseLoader), source=root / "hoi_metadata.yaml"
    )
    if metadata.session_id != root.name:
        raise ValueError(f"{root}: session_id {metadata.session_id!r} is not the directory name")
    cameras: tuple[FormHoiCamera, ...] = read_cameras(root / "edex")
    poses: Float64[ndarray, "n 4 4"] = np.load(root / "poses.npy", allow_pickle=False)
    valid: Bool[ndarray, "n"] = np.load(root / "pose_valid_mask.npy", allow_pickle=False)
    if poses.shape != (metadata.frame_count, 4, 4) or valid.shape != (metadata.frame_count,):
        raise ValueError(f"{root}: poses {poses.shape} / pose_valid_mask {valid.shape} disagree with frame_count={metadata.frame_count}")
    segments: list[FailureSegment] = decode(
        list[FailureSegment], (root / "failure_segments.json").read_text(), source=str(root / "failure_segments.json")
    )
    if any(segment.end_frame > metadata.frame_count for segment in segments):
        raise ValueError(f"{root}: a failure segment ends after frame_count={metadata.frame_count}")
    plane: GroundPlane = decode(GroundPlane, (root / "ground_plane.json").read_text(), source=str(root / "ground_plane.json"))
    episode: FormHoiEpisode = FormHoiEpisode(root, metadata, cameras, poses.astype(np.float64), valid.astype(bool), tuple(segments), plane)
    required: list[Path] = [episode.object_mesh_path, episode.soma_params_path, episode.mhr_params_path, episode.mhr_mesh_path]
    for view in VIEWS:
        required += [
            episode.video_path(view),
            episode.human_mask_path(view),
            episode.object_mask_path(view),
            episode.depth_video_path(view),
            episode.depth_sidecar_path(view),
        ]
    missing: list[str] = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{root}: missing {missing}")
    return episode
