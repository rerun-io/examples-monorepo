"""dataforge:v1 logging schema — the exoego:v2 conventions, as code. Stdlib-only.

The authoritative prose spec is ``packages/simplecv/docs/exoego_schema.md``:
the ``video_time`` timeline and optional ``FRAME_INDEX`` sequence timeline, world-anchored rigs at
``/world/rig_NN``, cameras at ``.../cam_MM/pinhole/video``, and IMUs at the
(previously reserved) ``.../imu_MM/{gyro,accel}``. dataforge is the first
emitter of the IMU section (§8) and of the magnetometer section (§9), whose
``.../mag_MM/{field,heading}`` is the same peer-sensor shape, and of §5's
surveyed control points (``/world/gt/control_points`` with per-camera
``.../pinhole/cp_uv`` detections), and of §17's 3D boxes (``/world/gt/boxes``).
"""

from __future__ import annotations

from typing import Final

TIMELINE: Final = "video_time"
"""The aligned duration timeline every dataforge stream logs on."""

ROBOT_TIMELINE: Final = "robot_time"
"""Hardware / robot wall-clock nanosecond timeline (K1 and live captures)."""

PREVIEW_TIMELINE: Final = "preview_time"
"""The preview layer's clock (``dataforge.preview``): the same values as ``video_time``, only inside the card's window.
``blueprints.cursor_window`` sets every trail window on both clocks, so one card works on a segment and on its preview."""

CAPTURE_TIMELINE: Final = "capture_time"
"""As-cut duration clock preserved when video_time is aligned by curation."""


FRAME_INDEX: str = "frame_index"
"""Sequence timeline holding the upstream frame index; datasets whose source has one stamp it beside video_time."""

EXOEGO_SCHEMA_VERSION: str = "exoego:v2"
"""Value of the ``schema_version`` AnyValue on every rig node."""

DATAFORGE_SCHEMA_VERSION: str = "dataforge:v1"
"""Value of the ``property:capture:schema`` recording property."""

SLAM_RS_SOURCE: str = "slam_rs"
"""Run source of slam-rs's catalog result layer (its final, loop-closed poses) under ``/world/runs/``."""
SLAM_RS_VIO_SOURCE: str = "slam_rs_vio"
"""Run source of slam-rs's raw causal VIO replay, in the same layer."""
COLSFM_SOURCE: str = "colsfm"
"""Run source of the colsfm layer (``colsfm.rerun_layer.DEFAULT_SOURCE``): rig, frusta, ``points`` (static) and
``points_growing`` (the points by first view, in blocks and recent rows: ``simplecv.rerun_growing_points``). colsfm does not depend on
dataforge; a test pins the names."""
GT_RUN_SOURCE: str = "gt"
"""Run source of the ground-truth trajectory and trail under ``/world/runs/``.

Deliberately equal to ``paths.GT_LAYER``: the layer a converter writes and the
run source it logs under name the same thing to a reader, even though one is a
directory and the other an entity path component.
"""


CAM0_REFERENCE: str = "cam_00"
"""Rig-node ``reference`` of a rig whose frame is its first camera's frame (``log_rig_node``).

An inertially-referenced rig names its ``imu_MM`` instead; a static rig with no sensor at its origin omits it.
"""


def _index(value: int, kind: str) -> str:
    if value < 0:
        raise ValueError(f"{kind} index must be non-negative, got {value}")
    return f"{value:02d}"


WORLD: str = "/world"
"""The world root: rigs, ground truth and world-wide statics such as ``simplecv.Gravity`` live under or on it."""


def rig_path(rig: int) -> str:
    """``/world/rig_NN`` — a static exo rig or the moving ego rig."""
    return f"/world/rig_{_index(rig, 'rig')}"


def cam_path(rig: int, cam: int) -> str:
    """``/world/rig_NN/cam_MM`` — carries the static ``rig_T_cam`` transform."""
    return f"{rig_path(rig)}/cam_{_index(cam, 'cam')}"


def pinhole_path(rig: int, cam: int) -> str:
    """``.../cam_MM/pinhole`` — the (distorted) pinhole projection node."""
    return f"{cam_path(rig, cam)}/pinhole"


def boxes_path(rig: int, cam: int, label: str) -> str:
    """§13: ``.../pinhole/boxes/<label>`` — 2D boxes the source shipped, named for what they enclose."""
    return f"{pinhole_path(rig, cam)}/boxes/{label}"


def video_path(rig: int, cam: int) -> str:
    """``.../pinhole/video`` — the VideoStream entity on ``video_time``."""
    return f"{pinhole_path(rig, cam)}/video"


def luma_path(rig: int, cam: int) -> str:
    """``.../pinhole/luma`` — lossless 8-bit grayscale Image entity for exact SLAM replay."""
    return f"{pinhole_path(rig, cam)}/luma"


def people_mask_path(rig: int, cam: int) -> str:
    """``.../pinhole/people_mask`` — the ``SegmentationImage`` that keeps keypoints off people (posekit's lens masks,
    dataforge's Insta360 face masks)."""
    return f"{pinhole_path(rig, cam)}/people_mask"


def video_view_path(rig: int, cam: int) -> str:
    """``.../pinhole/video_view`` — a second VideoStream of the same camera for playback (every frame, lower quality)
    where ``video`` is the sparser analysis stream (dataforge's Insta360 ``cube_view`` layer)."""
    return f"{pinhole_path(rig, cam)}/video_view"


def audio_path(rig: int, audio: int) -> str:
    """``/world/rig_NN/audio_MM`` — a microphone's track (AssetAudio) at its first sample on ``video_time``."""
    return f"{rig_path(rig)}/audio_{_index(audio, 'audio')}"


def loudness_path(rig: int, audio: int) -> str:
    """``.../audio_MM/loudness`` — band level in dB over the track's own floor, Scalars on ``video_time``."""
    return f"{audio_path(rig, audio)}/loudness"


def depth_path(rig: int, cam: int) -> str:
    """``.../pinhole/depth`` — a depth image registered to that camera, on ``video_time``."""
    return f"{pinhole_path(rig, cam)}/depth"


def segmentation_path(rig: int, cam: int) -> str:
    """``.../pinhole/segmentation`` — a shipped class mask over that camera's image (SegmentationImage), on ``video_time``."""
    return f"{pinhole_path(rig, cam)}/segmentation"


def imu_path(rig: int, imu: int) -> str:
    """``/world/rig_NN/imu_MM`` — carries the static ``rig_T_imu`` transform."""
    return f"{rig_path(rig)}/imu_{_index(imu, 'imu')}"


def gyro_path(rig: int, imu: int) -> str:
    """``.../imu_MM/gyro`` — rad/s Scalars on ``video_time``."""
    return f"{imu_path(rig, imu)}/gyro"


def accel_path(rig: int, imu: int) -> str:
    """``.../imu_MM/accel`` — m/s^2 Scalars on ``video_time``."""
    return f"{imu_path(rig, imu)}/accel"


def mag_path(rig: int, mag: int) -> str:
    """``/world/rig_NN/mag_MM`` — carries the static ``rig_T_mag`` transform."""
    return f"{rig_path(rig)}/mag_{_index(mag, 'mag')}"


def field_path(rig: int, mag: int) -> str:
    """``.../mag_MM/field`` — 3-component Scalars in the sensor's native units."""
    return f"{mag_path(rig, mag)}/field"


def heading_path(rig: int, mag: int) -> str:
    """``.../mag_MM/heading`` — the field direction as a fixed-length Arrows3D."""
    return f"{mag_path(rig, mag)}/heading"


def control_points_path() -> str:
    """``/world/gt/control_points`` — a sequence's surveyed points, in the world frame."""
    return "/world/gt/control_points"


def env_mesh_path() -> str:
    """§5: ``/world/gt/env_mesh`` — the source's static environment mesh, in the world frame."""
    return "/world/gt/env_mesh"


def boxes3d_path() -> str:
    """§17: ``/world/gt/boxes`` — every shipped 3D box of the scene in one Boxes3D."""
    return "/world/gt/boxes"


def cp_uv_path(rig: int, cam: int) -> str:
    """``.../cam_MM/pinhole/cp_uv`` — control-point detections in that camera's image."""
    return f"{pinhole_path(rig, cam)}/cp_uv"


def run_path(source: str) -> str:
    """``/world/runs/<source>`` — derived outputs from one processing source."""
    return f"/world/runs/{source}"


def rig_source(rig: int) -> str:
    """``rig_NN`` — the run source of a rig's derived head trail (``dataforge.trail``), which the layouts style by it."""
    return f"rig_{_index(rig, 'rig')}"


def trajectory_path(source: str) -> str:
    """``.../runs/<source>/trajectory`` — the source's full rig trajectory."""
    return f"{run_path(source)}/trajectory"


def trail_path(source: str) -> str:
    """``.../runs/<source>/trail`` — the source's cursor-relative trajectory trail."""
    return f"{run_path(source)}/trail"


def follow_path(source: str) -> str:
    """``.../runs/<source>/follow`` — the source's level follow frame: its rig position, turned about the world's up axis only.

    A viewer's follow view is rooted here, not at a rig, so its horizon stays level while the rig rolls and pitches.
    Per source: a view of one run centres on that run's path (the causal VIO and the final path part by metres).
    slam-rs writes one for each of its runs (``slam_rs.follow_frame``).
    """
    return f"{run_path(source)}/follow"


def capture_property(name: str) -> str:
    """``property:capture:<name>`` — recording-level capture metadata key."""
    return f"property:capture:{name}"


def hands_path(side: str) -> str:
    """§10: measured hand root in the world frame."""
    return f"/world/gt/hands/{side}"


def hand_profile_path() -> str:
    """§10: self-contained subject hand profile JSON."""
    return "/world/gt/hands/profile"


def coco133_xyz_path(*, pred: str | None = None) -> str:
    """§10: COCO-133 keypoints in world metres; a model's under ``/world/pred/<pred>`` (§3, like ``person_path``)."""
    return f"{'/world/gt' if pred is None else f'/world/pred/{pred}'}/coco133_xyz"


def coco133_uv_path(rig: int, cam: int, *, pred: str | None = None) -> str:
    """§10: shipped COCO-133 keypoints in camera pixels; a model's under ``pinhole/pred/<pred>``."""
    return f"{pinhole_path(rig, cam)}{'' if pred is None else f'/pred/{pred}'}/coco133_uv"


SHOWN_MIN_CONFIDENCE: float = 0.7
"""Score a model's keypoint needs to be drawn: the layout shows only ``coco133_uv_shown_path``, the full set stays hidden."""


def shown_path(path: str) -> str:
    """The display copy beside a full 2D keypoint entity: only the points at or above ``SHOWN_MIN_CONFIDENCE``."""
    return f"{path}_min{round(SHOWN_MIN_CONFIDENCE * 100)}"


def coco133_uv_shown_path(rig: int, cam: int, *, pred: str) -> str:
    """A model's COCO-133 keypoints at or above ``SHOWN_MIN_CONFIDENCE``, next to the full set at ``coco133_uv_path``."""
    return shown_path(coco133_uv_path(rig, cam, pred=pred))


def coco133_uv_projected_path(rig: int, cam: int) -> str:
    """Derived COCO-133 keypoints projected through the full camera lens model."""
    return f"{pinhole_path(rig, cam)}/coco133_uv_projected"


def instruction_path() -> str:
    """§12: static task instruction document."""
    return "/task/instruction"


def actions_path(level: str) -> str:
    """§12: action labels active at each boundary, one text track per annotation granularity."""
    return f"/task/actions/{level}"


def objects_path(alias: str) -> str:
    """§11: tracked rigid object root in the world frame."""
    return f"/world/gt/objects/{alias}"


def object_mesh_path(alias: str) -> str:
    """§11: static geometry in the tracked object's frame."""
    return f"{objects_path(alias)}/mesh"


def object_confidence_path(alias: str) -> str:
    """§11: every-frame tracking confidence."""
    return f"{objects_path(alias)}/confidence"


def hand_mesh_path(side: str) -> str:
    """§10: skinned vertices in the world frame."""
    return f"{hands_path(side)}/mesh"


def hand_confidence_path(side: str) -> str:
    """Measured hand confidence."""
    return f"{hands_path(side)}/confidence"


def hand_mano_path(side: str) -> str:
    """Shipped MANO parameters, logged as data."""
    return f"{hands_path(side)}/mano"


def hand_joint_angles_path(side: str) -> str:
    """UmeTrack joint angles."""
    return f"{hands_path(side)}/joint_angles"


def hand_wrist_path(side: str) -> str:
    """World-from-wrist pose."""
    return f"{hands_path(side)}/wrist"


def body_path(model: str) -> str:
    """A fitted body model (``smpl``) or its skinned ``mesh`` in the world frame."""
    return f"/world/gt/body/{model}"


def rig_quality_path(rig: int) -> str:
    """``/world/rig_NN/quality`` — the source's per-pose tracking quality of the rig trajectory."""
    return f"{rig_path(rig)}/quality"


def quality_flag_path(rig: int, cam: int, name: str) -> str:
    """A shipped per-camera quality flag under the shared GT namespace."""
    return f"/world/gt/quality/rig_{_index(rig, 'rig')}/cam_{_index(cam, 'cam')}/{name}"


def person_path(person: int, *, pred: str | None = None) -> str:
    """``/world/gt/people/person_NN`` — one person of a multi-person sequence; carries who it is and where its labels come from.

    A person a model predicted (``pred`` names the method) lives under ``/world/pred/<pred>/people/person_NN`` instead, the same
    layout below (§3, Layers versus paths).
    """
    root: str = "/world/gt" if pred is None else f"/world/pred/{pred}"
    return f"{root}/people/person_{_index(person, 'person')}"


def person_body_path(person: int, model: str, *, pred: str | None = None) -> str:
    """A person's fitted body model (``smplx``) or its skinned ``mesh``, world frame."""
    return f"{person_path(person, pred=pred)}/body/{model}"


def person_coco133_xyz_path(person: int, *, pred: str | None = None) -> str:
    """A person's COCO-133 keypoints in world metres."""
    return f"{person_path(person, pred=pred)}/coco133_xyz"


def person_projection_path(rig: int, cam: int, person: int, *, pred: str | None = None) -> str:
    """A person's COCO-133 keypoints projected through a camera's full lens model; a predicted person's under ``pinhole/pred/<pred>``."""
    projected: str = coco133_uv_projected_path(rig, cam) if pred is None else f"{pinhole_path(rig, cam)}/pred/{pred}/coco133_uv_projected"
    return f"{projected}/person_{_index(person, 'person')}"


def person_mask_path(rig: int, cam: int, person: int) -> str:
    """A person's shipped segmentation mask in a camera's image."""
    return f"{pinhole_path(rig, cam)}/masks/person_{_index(person, 'person')}"


def person_floor_contact_path(person: int) -> str:
    """A person's per-vertex floor contact (§15): which body-model vertices touch the floor."""
    return f"{person_path(person)}/contact/floor"


def person_contact_path(person: int, other: int) -> str:
    """A person's per-vertex contact with person ``other`` (§15): the signed distance to the other's surface."""
    return f"{person_path(person)}/contact/person_{_index(other, 'person')}"


def person_visibility_path(rig: int, cam: int, person: int) -> str:
    """Which of a person's body-model vertices a camera sees (§15), beside that camera's mask of the person."""
    return f"{pinhole_path(rig, cam)}/visibility/person_{_index(person, 'person')}"


def markers_path(kind: str) -> str:
    """``/world/gt/markers/<kind>`` — motion-capture marker positions (``vicon`` measured, ``mosh_baseline`` fitted), world metres."""
    return f"/world/gt/markers/{kind}"
