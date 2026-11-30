"""A ``hand_mesh`` layer of SOMA-X hands fitted to a source's MANO hands, drawn like posekit's EgoHand.

Under each hand root (``schema.hands_path(side)``) the layer holds:

- ``mesh`` (``schema.hand_mesh_path``, where every dataset's hand mesh lives): the XLO surface (134 vertices), semi-transparent
  in EgoHand's side colour. The triangle list and albedo are static; each row holds the vertices, or a ``Clear`` where the
  fit missed the trust bar (``meshes.log_mesh_frames``). The ``hand_mesh`` layer property names the model and its level.
- ``soma_x/joints``: the SOMA-X hand joints in ``JOINT_COLOR``; the ``AnnotationContext`` on ``soma_x`` links each joint to its
  parent in ``LINK_COLOR``.
- ``soma_x/params``: what generates the mesh: the identity (static, the source's MANO betas), the per-row joint rotations and
  root translation, the assets revision and LOD, and per row the two fit errors: ``fit_error_mm`` (median distance
  per vertex to the source MANO mesh, the trust gate) and ``joint_error_mm`` (mean distance of the 21 MANO joints read
  off the SOMA-X surface to the source's own 21 joints, a flag only).
- ``soma_x/source``: the source's MANO parameters the fit started from, as the source ships them, encoding spelled out.

Pure Rerun and numpy: the fit needs CUDA and lives in ``dataforge.soma_x_fit``, run by the ``dataforge-soma-x`` step.
The level of detail is a layer property, not an entity-path part: a layer logs one level (XLO); the fit level (mid) only
produces parameters.
"""

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Bool, Float32, Int64, UInt32
from numpy import ndarray

from dataforge import meshes, schema
from dataforge.logging_toolkit import frame_index_column, time_column

SOMA_X_REPO_ID: str = "nvidia/SOMA-X"
"""Hugging Face repository of the SOMA-X model files."""
SOMA_X_REVISION: str = "f81a01796f652260ff930d5318d6c6b845a505ed"
"""Pinned SOMA-X v0.3.0 asset revision (the one selfcap-soma fits with)."""
LOD: str = "xlo"
"""Level of detail of the logged mesh: small enough to keep every frame."""
FIT_LOD: str = "mid"
"""Level of detail the pose is fitted at (upstream ``mano2soma``)."""
MAX_MEDIAN_ERROR_MM: float = 3.0
"""Trust bar: a row gets a mesh when its median per-vertex error is at most this. The barycentric wrap from MANO to SOMA's
topology alone leaves ~1.8 mm, so a 2 mm bar would reject good frames (Pablo, 2026-11-30)."""
JOINT_FLAG_MM: float = 5.0
"""A row whose mean joint error exceeds this is counted as flagged in the layer properties; it does not gate the mesh."""
MESH_ALPHA: int = 60
"""Mesh opacity (0-255), EgoHand's: the video and the joints show through."""
HAND_ALBEDO: dict[str, tuple[int, int, int, int]] = {"left": (66, 135, 245, MESH_ALPHA), "right": (245, 135, 66, MESH_ALPHA)}
"""EgoHand's side colours."""
LINK_COLOR: tuple[int, int, int] = (255, 255, 255)
"""Skeleton links: white, as in EgoHand."""
JOINT_COLOR: tuple[int, int, int] = (0, 255, 0)
"""Joints: green, as in EgoHand."""
JOINT_RADIUS_M: float = 0.004
"""Joint radius."""
JOINT_CLASS: int = 0
"""Annotation class of the joints inside ``soma_x``'s own context."""
MESH_ROWS: int = 256
"""Mesh rows per chunk: ~0.4 MB of XLO vertices, so the viewer streams a segment in small pieces."""
ROTATION_ENCODING: str = "axis-angle, absolute local joint rotations (SOMA-X pose input), one row per joint"


def soma_x_path(side: str) -> str:
    """``<hand root>/soma_x``: one hand's SOMA-X joints, parameters and source; carries the annotation context of its joints."""
    return f"{schema.hands_path(side)}/soma_x"


def joints_path(side: str) -> str:
    """The SOMA-X joints."""
    return f"{soma_x_path(side)}/joints"


def params_path(side: str) -> str:
    """The SOMA-X parameters that generate the mesh, and the fit errors."""
    return f"{soma_x_path(side)}/params"


def source_path(side: str) -> str:
    """The source MANO parameters the fit started from."""
    return f"{soma_x_path(side)}/source"


@dataclass(frozen=True, slots=True)
class HandSkeleton:
    """The XLO triangles and the joint tree of one SOMA-X hand; fixed per side."""

    faces: UInt32[ndarray, "f 3"]
    """XLO triangles."""
    parents: Int64[ndarray, "j"]
    """Parent of each joint; the root is its own parent."""
    joint_names: tuple[str, ...]
    """Name of each joint."""

    def __post_init__(self) -> None:
        if len(self.joint_names) != len(self.parents):
            raise ValueError(f"{len(self.joint_names)} joint names for {len(self.parents)} joints")

    @property
    def links(self) -> list[tuple[int, int]]:
        """(parent, child) of every non-root joint."""
        return [(int(parent), child) for child, parent in enumerate(self.parents) if parent != child]


@dataclass(frozen=True, slots=True)
class HandFit:
    """One hand's SOMA-X fit over every row of a segment; ``vertices`` and ``joints`` hold the trusted rows only."""

    times_ns: Int64[ndarray, "t"]
    """``video_time`` of each row."""
    frame_indices: Int64[ndarray, "t"]
    """``frame_index`` of each row."""
    trusted: Bool[ndarray, "t"]
    """Rows whose ``fit_error_mm`` meets ``MAX_MEDIAN_ERROR_MM``; the others get a ``Clear`` and no joints."""
    vertices: Float32[ndarray, "k v 3"]
    """XLO vertices of the trusted rows, world metres."""
    joints: Float32[ndarray, "k j 3"]
    """SOMA-X joints of the trusted rows, world metres."""
    rotations: Float32[ndarray, "t j 3"]
    """Fitted rotations (``ROTATION_ENCODING``); NaN where the source has no hand."""
    root_translation: Float32[ndarray, "t 3"]
    """Fitted root translation, world metres; NaN where the source has no hand."""
    identity: Float32[ndarray, "c"]
    """SOMA-X identity: the MANO betas in SOMA-X's MANO identity backend, one per hand and segment."""
    fit_error_mm: Float32[ndarray, "t"]
    """Median distance per vertex to the source mesh; NaN where the source has no hand."""
    joint_error_mm: Float32[ndarray, "t"]
    """Mean distance of the 21 MANO joints read off the fitted surface to the source's joints; NaN where the source has no hand."""

    def __post_init__(self) -> None:
        trusted: int = int(self.trusted.sum())
        if len(self.vertices) != trusted or len(self.joints) != trusted:
            raise ValueError(f"{len(self.vertices)} vertex rows and {len(self.joints)} joint rows for {trusted} trusted rows")
        rows: set[int] = {
            len(a)
            for a in (self.times_ns, self.frame_indices, self.trusted, self.rotations, self.root_translation, self.fit_error_mm, self.joint_error_mm)
        }
        if len(rows) != 1:
            raise ValueError(f"per-row arrays disagree on the row count: {sorted(rows)}")


@dataclass(frozen=True, slots=True)
class HandSource:
    """The source's MANO parameters of one hand, as the source ships them."""

    model: str
    """How the source's MANO is posed (convention, frame)."""
    encoding: dict[str, str]
    """How each field of ``temporal`` is encoded, by field name."""
    temporal: dict[str, Float32[ndarray, "t c"]]
    """Per-row fields, e.g. ``betas``, ``global_orient``, ``hand_pose``, ``transl``; NaN rows where the source has none."""


@dataclass(frozen=True, slots=True)
class SourceHand:
    """One hand of a segment as the ``soma_x`` step fits it: the source's MANO posed in the world frame, and its own joints."""

    side: str
    """``left`` or ``right``."""
    times_ns: Int64[ndarray, "t"]
    """``video_time`` of every pose-layer row."""
    frame_indices: Int64[ndarray, "t"]
    """``frame_index`` of every row."""
    present: Bool[ndarray, "t"]
    """Rows with a usable hand, its MANO parameters and a world pose."""
    betas: Float32[ndarray, "10"]
    """The segment's MANO shape (one SOMA-X identity per hand and segment)."""
    vertices: Float32[ndarray, "k 778 3"]
    """MANO vertices of the present rows, world metres."""
    joints: Float32[ndarray, "k 21 3"]
    """MANO joints of the present rows, world metres, in OpenPose order (joint 0 the wrist)."""
    keypoints: Float32[ndarray, "k 21 3"]
    """The source's own 21 joints of the present rows, world metres, in the same order: what ``joint_error_mm`` compares with."""
    source: HandSource
    """The source's MANO record of every row, as shipped."""
    fix_left_shapedirs: bool
    """Whether the source posed its left hand with simplecv's ``fix_left_shapedirs``; the SOMA-X identity then uses it too."""


def joint_errors(
    joints: Float32[ndarray, "n j 3"],
    joint_rotations: Float32[ndarray, "n j 3 3"],
    parents: Int64[ndarray, "j"],
    mano_joints: list[int],
    keypoints: Float32[ndarray, "n k 3"],
) -> tuple[Float32[ndarray, "n k"], Float32[ndarray, "n k"], Float32[ndarray, "k 3"]]:
    """Distance of the SOMA-X joints at MANO's 21 joints to the source's 21 joints: raw, and with the rigs' offset removed.

    The two rigs put some joints in different places (SOMA-X's wrist and knuckles sit 10-25 mm from MANO's on every frame of
    a good fit), so the raw distance mostly measures the rigs. Each MANO joint is held rigidly by the bone that carries the
    SOMA-X joint, so its offset is constant in that bone's frame (the parent joint's; the wrist's own): the segment's median
    offset there is removed, and what is left moves from frame to frame, which is what a bad fit does.

    Args:
        joints: Float32[ndarray, "n j 3"] SOMA-X joints, world metres.
        joint_rotations: Float32[ndarray, "n j 3 3"] world rotation of each SOMA-X joint's frame.
        parents: Int64[ndarray, "j"] parent of each joint (the root its own).
        mano_joints: SOMA-X joint index at each MANO joint, in the source's joint order.
        keypoints: Float32[ndarray, "n k 3"] the source's joints (MANO's 21), world metres, at ``mano_joints``.

    Returns:
        Raw and offset-removed distances in mm, and the removed offsets (metres, in each bone's frame).
    """
    carried: Int64[ndarray, "k"] = np.asarray(mano_joints, dtype=np.int64)
    frames: Float32[ndarray, "n k 3 3"] = joint_rotations[:, parents[carried]]
    at: Float32[ndarray, "n k 3"] = joints[:, carried]
    local: Float32[ndarray, "n k 3"] = np.einsum("nkji,nkj->nki", frames, keypoints - at)
    offsets: Float32[ndarray, "k 3"] = np.median(local, axis=0).astype(np.float32)
    corrected: Float32[ndarray, "n k 3"] = at + np.einsum("nkij,kj->nki", frames, offsets)
    raw: Float32[ndarray, "n k"] = (np.linalg.norm(at - keypoints, axis=-1) * 1000.0).astype(np.float32)
    return raw, (np.linalg.norm(corrected - keypoints, axis=-1) * 1000.0).astype(np.float32), offsets


def fixed_rows(values: Float32[ndarray, "t c"]) -> pa.FixedSizeListArray:
    """One fixed-size float32 list per row."""
    return pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1), type=pa.float32()), values.shape[1])


def log_hand_fit(recording: rr.RecordingStream, side: str, *, fit: HandFit, skeleton: HandSkeleton, source: HandSource) -> None:
    """One hand's mesh and ``soma_x`` subtree for a segment: the static parts, then mesh, joints, parameters and source rows."""
    meshes.log_mesh_topology(recording, schema.hand_mesh_path(side), topology=skeleton.faces, albedo_factor=HAND_ALBEDO[side])
    rr.log(
        soma_x_path(side),
        rr.AnnotationContext(
            [
                rr.ClassDescription(
                    info=rr.AnnotationInfo(id=JOINT_CLASS, label="SOMA-X hand joints", color=LINK_COLOR),
                    keypoint_annotations=[rr.AnnotationInfo(id=index, label=name) for index, name in enumerate(skeleton.joint_names)],
                    keypoint_connections=skeleton.links,
                )
            ]
        ),
        static=True,
        recording=recording,
    )
    rr.log(
        joints_path(side),
        rr.Points3D.from_fields(
            class_ids=JOINT_CLASS,
            keypoint_ids=np.arange(len(skeleton.parents), dtype=np.uint16),
            colors=[JOINT_COLOR],
            radii=JOINT_RADIUS_M,
            show_labels=False,  # EgoHand draws no joint names; they would cover the hand
        ),
        static=True,
        recording=recording,
    )
    rr.log(
        params_path(side),
        rr.AnyValues(
            identity_model_type="mano",
            identity=fixed_rows(fit.identity[None]),
            lod=LOD,
            fit_lod=FIT_LOD,
            assets_repo=SOMA_X_REPO_ID,
            assets_revision=SOMA_X_REVISION,
            rotation_encoding=ROTATION_ENCODING,
            joint_names=pa.array(skeleton.joint_names),
            max_median_error_mm=MAX_MEDIAN_ERROR_MM,
            joint_flag_mm=JOINT_FLAG_MM,
        ),
        static=True,
        recording=recording,
    )
    rr.log(
        source_path(side),
        rr.AnyValues(model=source.model, **{f"{name}_encoding": text for name, text in source.encoding.items()}),  # pyrefly: ignore[bad-argument-type]  # an unpacked str dict could, to pyrefly, fill drop_untyped_nones
        static=True,
        recording=recording,
    )
    trusted: list[bool] = fit.trusted.tolist()
    before: int = 0
    for start in range(0, len(trusted), MESH_ROWS):
        rows: list[bool] = trusted[start : start + MESH_ROWS]
        meshes.log_mesh_frames(
            recording,
            schema.hand_mesh_path(side),
            times_ns=fit.times_ns[start : start + MESH_ROWS],
            frame_indices=fit.frame_indices[start : start + MESH_ROWS],
            vertices=fit.vertices[before : before + sum(rows)],
            trusted=rows,
        )
        before += sum(rows)
    indexes: list[rr.TimeColumn] = [time_column(fit.times_ns), frame_index_column(fit.frame_indices)]
    joints: rr.ComponentColumnList = rr.Points3D.columns(positions=fit.joints.reshape(-1, 3)).partition(
        [len(skeleton.parents) if ok else 0 for ok in trusted]
    )
    rr.send_columns(joints_path(side), indexes=indexes, columns=joints, recording=recording)
    rr.send_columns(
        params_path(side),
        indexes=indexes,
        columns=rr.AnyValues.columns(
            rotations=fixed_rows(fit.rotations.reshape(len(fit.rotations), -1)),
            root_translation=fixed_rows(fit.root_translation),
            fit_error_mm=pa.array(fit.fit_error_mm, type=pa.float32()),
            joint_error_mm=pa.array(fit.joint_error_mm, type=pa.float32()),
        ),
        recording=recording,
    )
    rr.send_columns(
        source_path(side),
        indexes=indexes,
        columns=rr.AnyValues.columns(**{name: fixed_rows(values) for name, values in source.temporal.items()}),
        recording=recording,
    )
