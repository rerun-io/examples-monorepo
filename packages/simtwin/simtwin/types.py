"""Shared typed boundary records (pyserde + jaxtyping) across simtwin stages.

Every JSON artifact exchanged between Room Evidence (A), Room Objects (B),
Clothed Person (C), Physics & MJCF (D), and Rerun Layer & Page (E) is defined
here so workers integrate cleanly without ad-hoc dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
import orjson
from jaxtyping import Float64
from numpy import ndarray
from serde import SerdeError, serde
from serde.json import from_json, to_json

T = TypeVar("T")

SurfaceOrigin = Literal["observed", "inferred", "mixed"]
JointKind = Literal["hinge", "slide", "free", "fixed"]


def load_json_record(cls: type[T], path: Path) -> T:
    """Load and validate a typed pyserde JSON record from disk."""
    try:
        return from_json(cls, path.read_text(encoding="utf-8"))
    except (SerdeError, ValueError, OSError) as exc:
        raise ValueError(f"Failed to load {cls.__name__} from {path}: {exc}") from exc


def save_json_record(record: object, path: Path) -> None:
    """Serialize a typed pyserde JSON record atomically to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path = path.with_suffix(path.suffix + ".tmp")
    text: str = to_json(record, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY)
    tmp_path.write_text(text + "\n", encoding="utf-8")
    tmp_path.replace(path)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CameraSpec:
    """Calibrated pinhole camera in the dataset world frame."""

    name: str
    """Short camera name (e.g. 'front', 'back', 'left', 'right')."""
    rig_index: int
    """Dataforge rig index (0..N-1)."""
    width: int
    """Full RGB image width in pixels."""
    height: int
    """Full RGB image height in pixels."""
    K: Float64[ndarray, "3 3"]
    """3x3 pinhole intrinsic matrix for RGB."""
    world_T_cam: Float64[ndarray, "4 4"]
    """4x4 homogeneous transform mapping camera coordinates to world coordinates."""
    depth_scale: int = 2
    """Downscale factor of depth maps relative to RGB."""

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or self.depth_scale <= 0:
            raise ValueError(f"Invalid camera dimensions for {self.name}: {self.width}x{self.height}, scale={self.depth_scale}")
        if not np.isfinite(self.K).all() or not np.isfinite(self.world_T_cam).all():
            raise ValueError(f"Non-finite intrinsics or extrinsics for camera {self.name}")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RoomFrameRecord:
    """Canonical Z-up room coordinate frame transform relative to dataset world frame."""

    world_T_room: Float64[ndarray, "4 4"]
    """4x4 rigid transform mapping room Z-up coordinates (floor z=0) to dataset world frame."""
    room_T_world: Float64[ndarray, "4 4"]
    """4x4 rigid inverse mapping dataset world coordinates to room Z-up coordinates."""
    floor_plane_world: tuple[float, float, float, float]
    """Original floor plane (a, b, c, d) in dataset world frame with a*x+b*y+c*z+d = 0."""
    origin_world: tuple[float, float, float]
    """Room frame origin expressed in dataset world coordinates."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PlaneFit:
    """Fitted room architectural plane in room Z-up coordinates (n . p + d = 0)."""

    name: str
    """Semantic plane name (e.g. 'floor', 'ceiling', 'wall_front', 'wall_back', 'wall_left', 'wall_right')."""
    normal: tuple[float, float, float]
    """Unit inward-pointing normal in room frame."""
    offset: float
    """Plane offset d such that n . p + d = 0."""
    inlier_count: int
    """Number of fused depth points supporting this plane."""
    rmse_m: float | None
    """Inlier point-to-plane RMSE in metres, or None if inferred without reliable depth."""
    origin: SurfaceOrigin
    """Whether the plane was directly measured from stereo depth or inferred (e.g. white walls/curtain)."""
    bounds_min: tuple[float, float, float]
    """Minimum corner of the plane extent in room frame (m)."""
    bounds_max: tuple[float, float, float]
    """Maximum corner of the plane extent in room frame (m)."""
    note: str = ""
    """Human-readable note explaining measurement quality or inference basis."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RoomPlanes:
    """Fitted architectural shell of the room in room Z-up coordinates."""

    episode_id: str
    """Source episode identifier."""
    room_frame: RoomFrameRecord
    """Canonical room-to-world frame transform."""
    wall_yaw_rad: float
    """Dominant room wall orientation yaw angle around +Z in room frame (radians)."""
    ceiling_height_m: float
    """Estimated floor-to-ceiling height in metres."""
    floor_bounds_xy_m: tuple[float, float, float, float]
    """Room floor extents (x_min, y_min, x_max, y_max) in room frame (m)."""
    planes: tuple[PlaneFit, ...]
    """Fitted floor, ceiling, and wall planes."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ObjectInventoryItem:
    """One static or movable room object identified from multi-view evidence."""

    object_id: str
    """Unique instance identifier (e.g. 'office_chair_01', 'whiteboard_01')."""
    design_id: str
    """Reusable Blender object program name (shared by identical instances, e.g. 'office_chair')."""
    category: str
    """Semantic category (e.g. 'chair', 'desk', 'whiteboard', 'tripod', 'box', 'monitor')."""
    priority: Literal["large", "medium", "small"]
    """Reconstruction priority (large objects first, small clutter dropped first if time is short)."""
    bbox_min_m: tuple[float, float, float]
    """Axis-aligned bounding box min corner in room Z-up frame (m)."""
    bbox_max_m: tuple[float, float, float]
    """Axis-aligned bounding box max corner in room Z-up frame (m)."""
    center_m: tuple[float, float, float]
    """Estimated 3D center in room frame (m)."""
    yaw_rad: float
    """Estimated heading angle about room +Z axis (radians)."""
    visible_views: tuple[str, ...]
    """Camera views in which the object is visible."""
    crop_paths: dict[str, str]
    """Mapping from view name to relative path of cropped evidence image."""
    surface_origin: SurfaceOrigin
    """Whether geometry is mostly observed, mostly inferred, or mixed."""
    movable: bool
    """True for free/movable furniture/clutter, False for room shell / architectural fixtures."""
    articulated_hint: str = ""
    """Visible articulation cues (e.g. 'swivel + 5 casters', 'sliding drawers', 'hinged door')."""
    notes: str = ""
    """Visual/geometric notes for object program authors."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RoomInventory:
    """Complete room evidence manifest produced by Stage A."""

    episode_id: str
    """Source episode identifier."""
    room_frame: RoomFrameRecord
    """Canonical room-to-world frame transform."""
    plate_paths: dict[str, str]
    """Mapping from view name to empty-room colour plate PNG path."""
    cloud_ply_path: str
    """Path to fused room point cloud PLY in room Z-up frame."""
    evidence_rrd_path: str
    """Path to room evidence Rerun recording."""
    depth_valid_fraction: dict[str, float]
    """Fraction of non-masked pixels with valid fused depth per view."""
    depth_temporal_std_median_m: dict[str, float]
    """Median per-pixel temporal depth standard deviation (m) before fusion per view."""
    objects: tuple[ObjectInventoryItem, ...]
    """Ordered inventory of room objects (large -> medium -> small)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RoomSharingReport:
    """Empirical measurement of how many local FORM-HOI episodes share this room and rig."""

    total_local_episodes: int
    """Total number of raw FORM-HOI episodes scanned locally."""
    same_rig_name_count: int
    """Episodes with the exact same `rig_name` metadata."""
    same_calib_seq_count: int
    """Episodes with the exact same `calib_seq_name`."""
    extrinsics_within_2cm_count: int
    """Episodes whose 4-camera extrinsics match the main episode within 2 cm and 1 deg."""
    background_visually_similar_count: int
    """Sampled episodes whose masked static room background matches (SSIM/L1 threshold)."""
    background_sampled_count: int
    """Number of episodes visually compared for background similarity."""
    rig_name_counts: dict[str, int]
    """Histogram of `rig_name` across all scanned episodes."""
    calib_seq_counts: dict[str, int]
    """Histogram of `calib_seq_name` across all scanned episodes."""
    camera_position_diff_median_m: float
    """Median max camera-center difference (m) vs main episode across all episodes."""
    summary: str
    """Concise conclusion on room reuse across the dataset."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PhysicalMaterial:
    """Physical properties declared on a rigid body or part."""

    substance: str
    """Material name (e.g. 'hdpe_plastic', 'painted_steel', 'laminate_wood', 'carpet')."""
    density_kg_m3: float
    """Bulk density in kg/m^3 (must be positive)."""
    friction_sliding: float
    """Coulomb sliding friction coefficient."""
    friction_torsional: float = 0.005
    """MuJoCo torsional friction coefficient."""
    friction_rolling: float = 0.001
    """MuJoCo rolling friction coefficient."""
    reason: str = ""
    """Stated physical justification for the chosen density and friction."""

    def __post_init__(self) -> None:
        if self.density_kg_m3 <= 0.0 or self.friction_sliding <= 0.0:
            raise ValueError(f"Invalid physical material {self.substance}: density={self.density_kg_m3}, friction={self.friction_sliding}")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class JointSpec:
    """Articulation joint declared on an object part."""

    name: str
    """Joint identifier unique within the object."""
    kind: JointKind
    """Joint type: hinge, slide, free, or fixed."""
    parent_part: str
    """Parent part name (or 'root')."""
    child_part: str
    """Child part name moved by this joint."""
    axis: tuple[float, float, float]
    """Unit joint axis in object local frame."""
    anchor_m: tuple[float, float, float]
    """Joint anchor point in object local frame (m)."""
    range_min: float
    """Lower joint limit (rad for hinge, m for slide)."""
    range_max: float
    """Upper joint limit (rad for hinge, m for slide)."""
    initial_value: float = 0.0
    """Observed initial joint value."""
    damping: float = 0.5
    """Joint viscous damping."""
    frictionloss: float = 0.2
    """Dry joint friction (must exceed gravity load in verification)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CompiledObjectInstance:
    """One compiled room object ready for MuJoCo compilation and Rerun logging."""

    object_id: str
    """Unique instance identifier."""
    design_id: str
    """Source Blender program name (or 'standin_box' for thin chain)."""
    category: str
    """Semantic category."""
    visual_mesh_path: str
    """Path to visual GLB/OBJ mesh in room Z-up frame (or body-local if pose is non-identity)."""
    collider_mesh_paths: tuple[str, ...]
    """Paths to convex STL/OBJ collision parts (body-local or room frame as indicated by `pose_in_room`)."""
    pose_pos_m: tuple[float, float, float]
    """Instance root position in room frame (m)."""
    pose_quat_wxyz: tuple[float, float, float, float]
    """Instance root quaternion (w, x, y, z) in room frame."""
    material: PhysicalMaterial
    """Physical properties for MuJoCo compilation."""
    mass_kg: float
    """Explicit mass in kg (computed from closed solid volume * density or overridden with reason)."""
    movable: bool
    """If True, receives a free joint in MuJoCo (subject to settling test); if False, fixed to worldbody."""
    surface_origin: SurfaceOrigin
    """Observed vs inferred surface status."""
    joints: tuple[JointSpec, ...] = ()
    """Internal articulated joints (swivel, drawer slide, door hinge, etc.)."""
    is_standin: bool = False
    """True when geometry is a temporary stand-in box before Blender authoring."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CompiledSceneManifest:
    """Manifest of all compiled room objects and room shell for one episode."""

    episode_id: str
    """Source episode identifier."""
    room_frame: RoomFrameRecord
    """Canonical room-to-world transform."""
    instances: tuple[CompiledObjectInstance, ...]
    """All room shell and furniture/clutter instances."""
    render_paths: dict[str, str]
    """Mapping from view name to rendered image PNG path (empty if not yet rendered)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RoomEvalReport:
    """Quantitative comparison of the reconstructed room against the capture."""

    episode_id: str
    """Source episode identifier."""
    object_count: int
    """Number of reconstructed room object instances (excluding room shell)."""
    joint_count: int
    """Number of movable articulated joints in the room."""
    depth_median_abs_err_m: float | None
    """Median absolute depth error (m) between rendered room and fused capture depth."""
    depth_mean_abs_err_m: float | None
    """Mean absolute depth error (m) between rendered room and fused capture depth."""
    depth_within_5cm_pct: float | None
    """Percentage of valid fused depth pixels within 5 cm of reconstructed room."""
    per_view_depth_median_err_m: dict[str, float | None]
    """Per-view median absolute room depth error (m)."""
    per_view_psnr_db: dict[str, float | None]
    """Per-view PSNR (dB) of Blender CPU render vs empty-room colour plate."""
    per_view_ssim: dict[str, float | None]
    """Per-view SSIM of Blender CPU render vs empty-room colour plate."""
    observed_surface_fraction: float | None
    """Estimated fraction of reconstructed room surface observed by at least one camera."""
    notes: str = ""
    """Notes on what was measured vs inferred or unmeasured."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PersonEvalReport:
    """Quantitative comparison of clothed person reconstruction vs bare SOMA body."""

    episode_id: str
    """Source episode identifier."""
    body_driver: str
    """Body model driver (e.g. 'soma-x-low' or 'soma-x-xlo')."""
    num_frames: int
    """Number of frames exported."""
    num_vertices: int
    """Template mesh vertex count."""
    num_faces: int
    """Template mesh triangle count."""
    template_mesh_path: str
    """Path to clothed template mesh GLB/OBJ."""
    texture_path: str | None
    """Path to baked UV texture PNG, or None for untextured stand-in."""
    person_track_rrd_path: str
    """Path to Rerun `.rrd` containing per-frame vertices and joint positions in room frame."""
    is_clothed: bool
    """True once clothing offset + texture are fitted; False for bare stand-in."""
    eval_frames_sampled: int
    """Number of frames evaluated against masks and depth."""
    bare_mask_iou_mean: float | None
    """Mean 4-view silhouette mask IoU of the bare body."""
    clothed_mask_iou_mean: float | None
    """Mean 4-view silhouette mask IoU of the clothed body."""
    bare_mask_iou_per_view: dict[str, float | None]
    """Per-view mask IoU for bare body."""
    clothed_mask_iou_per_view: dict[str, float | None]
    """Per-view mask IoU for clothed body."""
    bare_depth_median_err_mm: float | None
    """Median absolute masked depth error (mm) of bare body."""
    clothed_depth_median_err_mm: float | None
    """Median absolute masked depth error (mm) of clothed body."""
    bare_depth_within_5cm_pct: float | None
    """Percent of valid human-mask depth pixels within 5 cm for bare body."""
    clothed_depth_within_5cm_pct: float | None
    """Percent of valid human-mask depth pixels within 5 cm for clothed body."""
    mean_offset_mm: float | None
    """Mean positive normal offset from bare SOMA surface (mm)."""
    max_offset_mm: float | None
    """Maximum offset from bare SOMA surface (mm)."""
    loose_cloth_notes: str = ""
    """Explanation of what full loose cloth simulation would additionally require."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class JointSweepResult:
    """Result of sweeping one articulated joint across 25/50/75/100% of its range."""

    object_id: str
    """Owning object instance."""
    joint_name: str
    """Joint name."""
    held_under_gravity: bool
    """True if joint drifted <= 0.01 rad (or 5 mm) during settling."""
    sweep_collision_free: bool
    """True if sweeping 25/50/75/100% created no new penetration > 1 mm."""
    max_new_penetration_mm: float
    """Worst new penetration encountered during the sweep (mm)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class BinReplayReport:
    """Honest evaluation of blue bin replay in MuJoCo: (a) tracked vs (b) free contact-only."""

    num_frames: int
    """Total episode frames replayed."""
    valid_pose_frames: int
    """Frames where FORM-HOI `pose_valid_mask` is True."""
    bin_mass_kg: float
    """Assigned bin mass (kg)."""
    bin_friction: float
    """Assigned bin-to-carpet sliding friction."""
    bin_collider_parts: int
    """Number of convex hulls in the hollow CoACD decomposition."""
    bin_is_hollow_verified: bool
    """True if interior point ray/containment check confirmed the collider is hollow, not a solid block."""
    kinematic_contact_frames: int
    """Replay (a): number of frames with active person-bin contact."""
    kinematic_mean_penetration_mm: float
    """Replay (a): mean person-bin penetration depth during contact (mm)."""
    free_pos_err_median_m: float
    """Replay (b): median 3D position error of free bin vs tracked pose over valid frames (m)."""
    free_pos_err_mean_m: float
    """Replay (b): mean 3D position error (m)."""
    free_pos_err_final_m: float
    """Replay (b): 3D position error at last valid frame (m)."""
    free_pos_err_first_2s_median_m: float
    """Replay (b): median 3D position error over the first 2 seconds of motion (m)."""
    free_rot_err_median_deg: float
    """Replay (b): median orientation error (degrees)."""
    free_rot_err_final_deg: float
    """Replay (b): orientation error at last valid frame (degrees)."""
    free_fell_over: bool
    """Replay (b): True if the free bin tipped past 45 degrees."""
    notes: str = ""
    """Plain-spoken summary of why the free bin drifted or diverged."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PhysicsReport:
    """Complete MuJoCo compilation and SimNet++-style physical verification report (Stage D)."""

    episode_id: str
    """Source episode identifier."""
    scene_xml_path: str
    """Path to compiled MuJoCo `scene.xml`."""
    replay_rrd_path: str
    """Path to Rerun `.rrd` containing replay trajectories and contact events."""
    mujoco_loaded: bool
    """True if `scene.xml` compiled and loaded in double-precision MuJoCo without error."""
    object_count: int
    """Total number of scene objects (excluding room floor/walls)."""
    free_object_count: int
    """Number of movable free bodies tested under 10 s gravity settling."""
    closed_solids_passed: bool
    """True if all volume-density collision meshes are closed solids with valid positive inertia."""
    initial_penetrating_pairs_before_qp: int
    """Number of geom pairs penetrating > 1 mm before Clarabel QP repair."""
    initial_penetrating_pairs_after_qp: int
    """Number of geom pairs penetrating > 1 mm after Clarabel QP repair."""
    max_initial_penetration_mm: float
    """Maximum penetration depth (mm) after repair."""
    settling_duration_s: float
    """Gravity settling simulation duration (target 10.0 s)."""
    stable_free_objects: int
    """Number of free objects shifting < 5 mm and rotating <= 0.01 rad after settling."""
    unstable_object_ids: tuple[str, ...]
    """IDs of free objects that exceeded the stability threshold."""
    joint_sweeps: tuple[JointSweepResult, ...]
    """Per-joint stability and sweep collision results."""
    bin_replay: BinReplayReport
    """Kinematic (a) and free contact-only (b) replay metrics for the handled bin."""
    notes: str = ""
    """Additional physical verification diagnostics."""
