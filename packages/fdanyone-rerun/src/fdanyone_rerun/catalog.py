"""The catalog layout of a 4DAnyone run: the live recording logs it as is, so the run is a catalog segment from the start.

The shared ``exoego:v2`` rig layout (``simplecv.catalog_rig_layout``, ``simplecv.catalog_calibration``, MAMMA's datasets):

- ``/world/rig_<NN>/cam_00``: static ``Transform3D`` ``cam_T_world`` (``ChildFromParent``) plus camera metadata;
- ``/world/rig_<NN>/cam_00/pinhole``: static ``Pinhole`` (RDF, portrait 704x1280);
- ``/world/rig_<NN>/cam_00/pinhole/video``: the view's H.264 ``VideoStream`` samples as generated;
- ``/world/source`` (temporal ``Transform3D``, ``world_T_source``), ``/world/source/pinhole`` and
  ``/world/source/pinhole/video``: the source camera fitted to the body and the canonical clip;
- ``/world/pred/fdanyone/people/person_00/body/mesh`` (SMPL-X mesh per frame), ``.../mhr70_xyz`` and
  ``.../mhr70_skeleton``: the conditioning body.

Clip data sits on ``frame_index`` (sequence) and ``video_time`` (duration), as MAMMA's do. One run is one segment
``<clip>__vNN-seed<S>-<run id>``, the recording id from the first log call.
"""

import math
import re
from dataclasses import dataclass

import numpy as np
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Float64
from numpy import ndarray

DATASET: str = "fdanyone-views"
"""Catalog dataset of 4DAnyone runs; one segment per run."""
LIVE_DATASET: str = "fdanyone-live-dev"
"""The scratch dataset of ``fdanyone-run``'s per-stage layers, until the production dataset is chosen."""
SCHEMA: str = "exoego:v2"
"""The rig layout version the segment follows (``simplecv.catalog_rig_layout``)."""
FRAME_INDEX: str = "frame_index"
"""Canonical frame index (0..120)."""
VIDEO_TIME: str = "video_time"
"""Seconds since the first canonical frame."""
SOURCE: str = "/world/source"
"""The source camera node: its pose per frame."""
SOURCE_PINHOLE: str = f"{SOURCE}/pinhole"
PERSON: str = "/world/pred/fdanyone/people/person_00"
"""The one generated person (4DAnyone renders a single subject)."""
BODY_MESH: str = f"{PERSON}/body/mesh"
BODY_KEYPOINTS: str = f"{PERSON}/mhr70_xyz"
BODY_SKELETON: str = f"{PERSON}/mhr70_skeleton"
VIDEO_CODEC: str = "h264"
"""4DAnyone writes every view as H.264; the camera metadata names it as MAMMA's ``video_codec`` does."""
RUN_ID_PATTERN: str = r"[0-9a-f]{6}"


def clip_name(stem: str) -> str:
    """A clip name for the segment id from a video file name: lower-case letters, digits and dashes."""
    name: str = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    if not name:
        raise ValueError(f"no clip name in {stem!r}: pass one")
    return name


def segment_id(clip: str, num_views: int, seed: int, run_id: str) -> str:
    """Segment id of one run, e.g. ``pexels-2785536__v06-seed42-3fa2c1``.

    Raises:
        ValueError: If the clip name is not lower-case letters, digits and dashes, or the run id not 6 hex digits.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", clip):
        raise ValueError(f"clip name {clip!r}: use lower-case letters, digits and dashes")
    if not re.fullmatch(RUN_ID_PATTERN, run_id):
        raise ValueError(f"run id {run_id!r}: use 6 lower-case hex digits")
    return f"{clip}__v{num_views:02d}-seed{seed}-{run_id}"


def camera_entity(view: int) -> str:
    """Camera node of one generated view: one rig per view, like MAMMA's one-camera rigs."""
    return f"/world/rig_{view:02d}/cam_00"


def pinhole_entity(view: int) -> str:
    """The pinhole of one generated view (its image space: the video and every per-view picture sit below it)."""
    return f"{camera_entity(view)}/pinhole"


@dataclass(frozen=True, slots=True)
class ViewPose:
    """Where a generated view looks from, read off its pose."""

    yaw_deg: float
    """Around the world Y axis, degrees in [0, 360); 0 looks along -Z (the view facing the person), increasing as
    upstream's ``cameras.json`` ``yaw`` does."""
    pitch_deg: float
    """Degrees above the horizon the camera looks down from; positive is above the subject."""


def view_pose(world_T_cam: Float64[ndarray, "4 4"]) -> ViewPose:
    """Yaw and pitch of a camera from its optical axis (OpenCV RDF: +Z forward)."""
    forward: Float64[ndarray, "3"] = world_T_cam[:3, 2]
    yaw: float = math.degrees(math.atan2(float(forward[0]), -float(forward[2]))) % 360.0
    pitch: float = math.degrees(math.asin(max(-1.0, min(1.0, -float(forward[1])))))
    return ViewPose(yaw_deg=round(yaw, 3) % 360.0, pitch_deg=round(pitch, 3))


def cam_T_world(world_T_cam: Float64[ndarray, "4 4"]) -> Float64[ndarray, "4 4"]:
    """Invert a rigid camera pose."""
    rotation: Float64[ndarray, "3 3"] = world_T_cam[:3, :3].T
    inverse: Float64[ndarray, "4 4"] = np.eye(4)
    inverse[:3, :3] = rotation
    inverse[:3, 3] = -rotation @ world_T_cam[:3, 3]
    return inverse


def camera_chunks(view: int, world_T_cam: Float64[ndarray, "4 4"]) -> list[rrc.Chunk]:
    """The rig and camera node chunks a rig reader needs: ``cam_T_world`` and the writer metadata MAMMA carries."""
    node: str = camera_entity(view)
    rig: str = node.rsplit("/", 1)[0]
    inverse: Float64[ndarray, "4 4"] = cam_T_world(world_T_cam)
    pose: ViewPose = view_pose(world_T_cam)
    name: str = f"view_{view:02d}"
    return [
        rrc.Chunk.from_columns(
            node,
            indexes=[],
            columns=rr.Transform3D.columns(translation=[inverse[:3, 3]], mat3x3=[inverse[:3, :3]], relation=rr.TransformRelation.ChildFromParent),
        ),
        rrc.Chunk.from_columns(
            node,
            indexes=[],
            columns=rr.AnyValues.columns(
                name=[name], kind=["rgb"], camera_model=["pinhole"], video_codec=[VIDEO_CODEC], yaw_deg=[pose.yaw_deg], pitch_deg=[pose.pitch_deg]
            ),
        ),
        rrc.Chunk.from_columns(rig, indexes=[], columns=rr.AnyValues.columns(kind=["exo"], name=[name], num_cameras=[1], schema_version=[SCHEMA])),
    ]


def person_chunk() -> rrc.Chunk:
    """The person node's metadata."""
    return rrc.Chunk.from_columns(PERSON, indexes=[], columns=rr.AnyValues.columns(model=["smplx"], source=["fdanyone"], subject=["person_00"]))
