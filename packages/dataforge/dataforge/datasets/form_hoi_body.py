"""FORM-HOI's two human-pose releases as the ``soma`` and ``mhr`` layers.

FORM-HOI ships every frame's body twice: SOMA parameters (``soma_params.npz``, SOMA on MHR's identity) and MHR parameters
(``mhr_params_mv.pt``, SAM 3D Body's field names). Each becomes its own layer under ``schema.body_path(<model>)``
(Pablo's decision of 2026-12-12, for easy viewing and download):

- ``soma`` (``write_soma_layer``, the GPU step that poses SOMA in ``dataforge.datasets.form_hoi_forward``): the geometry
  (``log_body_geometry``) and the parameters (``log_body_params``).

  - ``mesh``: the posed SOMA xlo surface in the world frame of the calibration. The triangle list and albedo are static;
    every frame holds its vertices. ``pose_valid_mask.npy`` is the object pose's mask and does not hide the body: the
    release ships a body row on every frame, and on the object's invalid frames those rows are as finite, continuous and
    mask-aligned as on the others.
  - ``joints``: SOMA's 77 joints, with an ``AnnotationContext`` on the body root that links them.
- ``mhr`` (``write_mhr_layer``, on the CPU in ``dataforge-convert``): the parameters only. The release's posed MHR mesh
  stays in ``mhr_mesh_mv.pt``, where ``dataforge-form-hoi-check`` reads it (``mhr_track``).

Both layers hold ``params``: what generates the mesh, as the source ships it: the identity statically, the per-frame pose
parameters on the timeline, the model, source and frame convention as static values (SOMA adds its level of detail,
joint names and assets revision). Both models pose in a Y-up model frame; the world of the calibration is the OpenCV
frame of edex camera 0 (identity transform), so ``world = diag(1, -1, -1) @ model`` (``WORLD_R_MODEL``), and MHR's
TorchScript works in centimetres: with that change its forward reproduces ``mhr_mesh_mv.pt`` to 0.002 mm (the
integration test that keeps the shipped mesh honest against the shipped parameters).

SOMA's colours come from posekit and soma_x: posekit's orange fallback-body albedo with soma_x's green joints and white
links.

Rerun, numpy and a CPU ``torch.load`` of the shipped tensors; the SOMA forward needs SOMA-X and lives in
``dataforge.datasets.form_hoi_forward``.
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from jaxtyping import Float32, Int64, UInt32
from numpy import ndarray
from serde import serde
from simplecv.data.skeleton.mhr70 import MHR70_LINKS, MHR70_NAMES

from dataforge import meshes, schema
from dataforge.datasets.form_hoi_source import SOURCE_REPO, SOURCE_REVISION
from dataforge.logging_toolkit import frame_index_column, time_column
from dataforge.records import decode_values
from dataforge.soma_x import SOMA_X_REPO_ID, SOMA_X_REVISION, fixed_rows

BodyModel: TypeAlias = Literal["soma", "mhr"]
SomaLod: TypeAlias = Literal["mid", "low", "xlo"]
MhrLod: TypeAlias = Literal["lod1"]

SOMA_LAYER: str = "soma"
"""Layer of the SOMA body."""
MHR_LAYER: str = "mhr"
"""Layer of the MHR body."""
SOMA_LOD: SomaLod = "xlo"
"""SOMA's default level of detail: xlo (612 vertices, 9.3 KB per frame), Pablo's decision of 2026-12-12, for easy viewing
and download (``low``, 4,505 vertices, was 6x the bytes)."""
MHR_LOD: MhrLod = "lod1"
"""The level of detail of the release's MHR mesh (18,439 vertices, 221 KB per frame), which only the check tool reads."""
WORLD_R_MODEL: Float32[ndarray, "3 3"] = np.diag(np.array([1.0, -1.0, -1.0], dtype=np.float32))
"""Rotation from both models' Y-up output frame to the calibration's world (OpenCV, y down, z forward)."""
FRAME_CONVENTION: dict[BodyModel, str] = {
    "soma": "mesh and joints: world = diag(1,-1,-1) @ SOMA output (Y-up model frame, metres), the OpenCV frame of edex camera 0; "
    "parameters as shipped in soma_params.npz",
    "mhr": "parameters as shipped in mhr_params_mv.pt (MHR TorchScript model parameters, Y-up model frame); "
    "their posed mesh in the world = diag(1,-1,-1) @ MHR output / 100 (centimetres to metres), the OpenCV frame of edex camera 0",
}
"""How each body layer's values relate to the world; a static params value."""
MESH_ALPHA: float = 0.6
"""Mesh opacity: the video and the joints show through."""
MESH_ALBEDO: tuple[float, float, float, float] = (0.8, 0.4, 0.2, MESH_ALPHA)
"""posekit's fallback-body orange (``posekit.body_mv_rerun``)."""
JOINT_COLOR: tuple[int, int, int] = (0, 255, 0)
"""soma_x's green joints."""
LINK_COLOR: tuple[int, int, int] = (255, 255, 255)
"""Skeleton links: white, as in soma_x."""
JOINT_RADIUS_M: float = 0.01
"""Joint radius."""
JOINT_CLASS: int = 0
"""Annotation class of the joints inside each body's own context."""
MESH_ROWS: int = 32
"""Mesh rows per chunk: 32 xlo rows are ~0.3 MB, so the viewer streams a segment in small pieces."""
SOMA_POSE_ENCODING: str = "axis-angle (rotvec), joint-local rotations of SOMA's 77 public joints without Root (absolute_pose=False), one row per joint"
"""How the SOMA pose rows are encoded."""
MHR_PARAM_ENCODING: str = (
    "MHR TorchScript model_parameters: 136 pose (root translation in decimetres in the first 3) + 68 scale, Y-up model frame; "
    "global_rot / body_pose / hand_pose / scale / cam_t are SAM 3D Body's fields as shipped"
)
"""How the MHR parameter rows are encoded."""


@serde
@dataclass(frozen=True, slots=True)
class SomaParams:
    """``soma_params.npz``: SOMA on MHR's identity, one row per frame."""

    poses: Float32[ndarray, "t 77 3"]
    """Joint-local axis-angle rotations of SOMA's public joints without ``Root`` (``SOMA_POSE_ENCODING``)."""
    transl: Float32[ndarray, "t 3"]
    """Hips translation, metres, model frame."""
    identity_coeffs: Float32[ndarray, "45"]
    """MHR identity coefficients; the release repeats them on every row."""
    scale_params: Float32[ndarray, "68"]
    """MHR body-part scales; the release repeats them on every row."""
    joint_names: tuple[str, ...]
    """Names of the 77 joints of ``poses``."""

    def __post_init__(self) -> None:
        if len(self.poses) != len(self.transl):
            raise ValueError(f"{len(self.poses)} pose rows for {len(self.transl)} translations")
        if len(self.joint_names) != self.poses.shape[1]:
            raise ValueError(f"{len(self.joint_names)} joint names for {self.poses.shape[1]} joints")


@serde
@dataclass(frozen=True, slots=True)
class MhrParams:
    """``mhr_params_mv.pt``: MHR (SAM 3D Body's output fields), one row per frame, the multi-view fit."""

    shape_params: Float32[ndarray, "45"]
    """MHR identity coefficients; the release repeats them on every row."""
    model_params: Float32[ndarray, "t 204"]
    """``mhr_model_params``: the full TorchScript input (``MHR_PARAM_ENCODING``)."""
    keypoints: Float32[ndarray, "t 70 3"]
    """``pred_keypoints_3d``: SAM 3D Body's 70 MHR keypoints (``posekit.skeletons.MHR_70``), world metres."""
    global_rot: Float32[ndarray, "t 3"]
    """Root rotation, XYZ Euler, radians."""
    body_pose: Float32[ndarray, "t 133"]
    """MHR body pose parameters."""
    hand_pose: Float32[ndarray, "t 108"]
    """MHR hand pose PCA coefficients, left 54 then right 54."""
    scale: Float32[ndarray, "t 28"]
    """MHR scale PCA coefficients."""
    cam_t: Float32[ndarray, "t 3"]
    """``pred_cam_t``, metres."""

    def __post_init__(self) -> None:
        rows: set[int] = {len(getattr(self, field.name)) for field in fields(self) if field.name != "shape_params"}
        if len(rows) != 1:
            raise ValueError(f"per-frame arrays disagree on the frame count: {sorted(rows)}")


@serde
@dataclass(frozen=True, slots=True)
class MhrMesh:
    """``mhr_mesh_mv.pt``: the release's posed MHR lod1 mesh of every frame, world metres (saved as ``cuda:0`` tensors)."""

    vertices: Float32[ndarray, "t 18439 3"]
    """``pred_vertices``."""
    faces: Int64[ndarray, "36874 3"]
    """``faces``: MHR lod1's triangles."""


def constant_row(values: Float32[ndarray, "t c"], name: str, source: Path) -> Float32[ndarray, "c"]:
    """The one row of a per-frame array the release repeats on every frame; a varying one is refused, not averaged."""
    if not np.array_equal(values, np.broadcast_to(values[0], values.shape)):
        raise ValueError(f"{source}: {name} varies over frames; the layers expect one identity per episode")
    return values[0]


def read_soma_params(path: Path) -> SomaParams:
    """Decode ``soma_params.npz``; refuse a layout other than the one the forward expects (MHR identity, rotvec, metres)."""
    with np.load(path, allow_pickle=False) as npz:
        layout: dict[str, str] = {
            name: str(npz[name]) for name in ("identity_model_type", "rotation_repr", "unit", "absolute_pose", "keep_root")
        }
        expected: dict[str, str] = {"identity_model_type": "mhr", "rotation_repr": "rotvec", "unit": "meters", "absolute_pose": "False", "keep_root": "False"}
        if layout != expected:
            raise ValueError(f"{path}: layout {layout}, expected {expected}")
        values: dict[str, object] = {
            "poses": npz["poses"],
            "transl": npz["transl"],
            "identity_coeffs": constant_row(npz["identity_coeffs"], "identity_coeffs", path),
            "scale_params": constant_row(npz["scale_params"], "scale_params", path),
            "joint_names": tuple(str(name) for name in npz["joint_names"]),
        }
    return decode_values(SomaParams, values, source=path)


def read_mhr_params(path: Path) -> MhrParams:
    """Decode ``mhr_params_mv.pt`` (a dict of CPU tensors; ``weights_only`` loads no code)."""
    shipped: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    arrays: dict[str, ndarray] = {name: tensor.numpy() for name, tensor in shipped.items()}
    values: dict[str, object] = {
        "shape_params": constant_row(arrays["shape_params"], "shape_params", path),
        "model_params": arrays["mhr_model_params"],
        "keypoints": arrays["pred_keypoints_3d"],
        "global_rot": arrays["global_rot"],
        "body_pose": arrays["body_pose_params"],
        "hand_pose": arrays["hand_pose_params"],
        "scale": arrays["scale_params"],
        "cam_t": arrays["pred_cam_t"],
    }
    return decode_values(MhrParams, values, source=path)


def read_mhr_mesh(path: Path) -> MhrMesh:
    """Decode ``mhr_mesh_mv.pt`` on the CPU (``weights_only`` loads no code)."""
    shipped: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    return decode_values(MhrMesh, {"vertices": shipped["pred_vertices"].numpy(), "faces": shipped["faces"].numpy()}, source=path)


def world_from_model(points: Float32[ndarray, "*batch 3"]) -> Float32[ndarray, "*batch 3"]:
    """Model-frame points (Y-up, metres) in the calibration's world."""
    return (points @ WORLD_R_MODEL.T).astype(np.float32)


@dataclass(frozen=True, slots=True)
class BodyTrack:
    """One model's posed body over every frame of a segment, in the world, plus the parameters that generated it."""

    model: BodyModel
    """Which release."""
    lod: SomaLod | MhrLod
    """Level of detail of ``vertices``."""
    faces: UInt32[ndarray, "f 3"]
    """Triangles of the logged mesh."""
    vertices: Float32[ndarray, "t v 3"]
    """Posed vertices of every frame, world metres."""
    joints: Float32[ndarray, "t j 3"]
    """Joints of every frame, world metres."""
    joint_names: tuple[str, ...]
    """Name of each joint."""
    links: tuple[tuple[int, int], ...]
    """(parent, child) joint pairs drawn as the skeleton."""
    static_params: dict[str, Float32[ndarray, "c"]]
    """The identity, once per segment, by source field name."""
    temporal_params: dict[str, Float32[ndarray, "t c"]]
    """Per-frame parameters, by source field name, flattened per row."""
    encoding: str
    """How ``temporal_params`` are encoded."""

    def __post_init__(self) -> None:
        if len(self.joint_names) != self.joints.shape[1]:
            raise ValueError(f"{len(self.joint_names)} joint names for {self.joints.shape[1]} joints")
        rows: set[int] = {len(self.vertices), len(self.joints), *(len(values) for values in self.temporal_params.values())}
        if len(rows) != 1:
            raise ValueError(f"per-frame arrays disagree on the frame count: {sorted(rows)}")
        if int(self.faces.max()) >= self.vertices.shape[1]:
            raise ValueError(f"faces index vertex {int(self.faces.max())} of {self.vertices.shape[1]}")


def mhr_track(params: MhrParams, mesh: MhrMesh) -> BodyTrack:
    """The release's MHR body as shipped, for ``dataforge-form-hoi-check``: its posed mesh, its 70 keypoints (SAM 3D Body's
    MHR-70) and its parameters."""
    if len(mesh.vertices) != len(params.model_params):
        raise ValueError(f"mhr_mesh_mv.pt has {len(mesh.vertices)} frames, mhr_params_mv.pt {len(params.model_params)}")
    return BodyTrack(
        model="mhr",
        lod=MHR_LOD,
        faces=mesh.faces.astype(np.uint32),
        vertices=mesh.vertices,
        joints=params.keypoints,
        joint_names=MHR70_NAMES,
        links=MHR70_LINKS,
        static_params=mhr_static_params(params),
        temporal_params=mhr_temporal_params(params),
        encoding=MHR_PARAM_ENCODING,
    )


def mhr_static_params(params: MhrParams) -> dict[str, Float32[ndarray, "c"]]:
    """MHR's identity, by the layer's field name."""
    return {"shape_params": params.shape_params}


def mhr_temporal_params(params: MhrParams) -> dict[str, Float32[ndarray, "t c"]]:
    """MHR's per-frame parameters, by the layer's field name, flattened per row."""
    return {
        "model_params": params.model_params,
        "global_rot": params.global_rot,
        "body_pose": params.body_pose,
        "hand_pose": params.hand_pose,
        "scale": params.scale,
        "cam_t": params.cam_t,
    }


def write_soma_layer(recording: rr.RecordingStream, track: BodyTrack, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"]) -> None:
    """The ``soma`` layer: the posed mesh and joints, the parameters, and the properties (group ``soma``) that say what it
    holds. ``alignment_measured`` is False: alignment is a separate check of the release, not part of the conversion."""
    if track.model != "soma":
        raise ValueError(f"the soma layer takes a soma track, not {track.model}")
    log_body_geometry(recording, track, times_ns=times_ns, frame_indices=frame_indices)
    log_body_params(
        recording,
        "soma",
        static_values={
            "lod": track.lod,
            "joint_names": pa.array(track.joint_names),
            "assets_repo": SOMA_X_REPO_ID,
            "assets_revision": SOMA_X_REVISION,
        },
        static_params=track.static_params,
        temporal_params=track.temporal_params,
        encoding=track.encoding,
        times_ns=times_ns,
        frame_indices=frame_indices,
    )
    recording.send_property(
        "soma",
        rr.AnyValues(model="soma", lod=track.lod, num_vertices=track.vertices.shape[1], num_faces=len(track.faces), alignment_measured=False),
    )


def write_mhr_layer(recording: rr.RecordingStream, params: MhrParams, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"]) -> None:
    """The ``mhr`` layer: the parameters as shipped, and the properties (group ``mhr``): ``geometry`` False says the layer
    holds no mesh and no joints; ``alignment_measured`` is False as for ``soma``."""
    log_body_params(
        recording,
        "mhr",
        static_values={},
        static_params=mhr_static_params(params),
        temporal_params=mhr_temporal_params(params),
        encoding=MHR_PARAM_ENCODING,
        times_ns=times_ns,
        frame_indices=frame_indices,
    )
    recording.send_property("mhr", rr.AnyValues(model="mhr", geometry=False, alignment_measured=False))


def log_body_geometry(recording: rr.RecordingStream, track: BodyTrack, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"]) -> None:
    """A body's ``mesh`` and ``joints``: the static triangle list, annotation context and joint style, then the vertex and
    joint columns (no per-frame ``rr.log``)."""
    if not len(times_ns) == len(frame_indices) == len(track.vertices):
        raise ValueError(f"{len(times_ns)} times and {len(frame_indices)} frame indices for {len(track.vertices)} rows")
    mesh_path: str = f"{schema.body_path(track.model)}/mesh"
    joints_path: str = f"{schema.body_path(track.model)}/joints"  # the annotation context sits on the body root
    meshes.log_mesh_topology(recording, mesh_path, topology=track.faces, albedo_factor=MESH_ALBEDO)
    rr.log(
        schema.body_path(track.model),
        rr.AnnotationContext(
            [
                rr.ClassDescription(
                    info=rr.AnnotationInfo(id=JOINT_CLASS, label=f"{track.model.upper()} joints", color=LINK_COLOR),
                    keypoint_annotations=[rr.AnnotationInfo(id=index, label=name) for index, name in enumerate(track.joint_names)],
                    keypoint_connections=list(track.links),
                )
            ]
        ),
        static=True,
        recording=recording,
    )
    rr.log(
        joints_path,
        rr.Points3D.from_fields(
            class_ids=JOINT_CLASS,
            keypoint_ids=np.arange(len(track.joint_names), dtype=np.uint16),
            colors=[JOINT_COLOR],
            radii=JOINT_RADIUS_M,
            show_labels=False,  # 70+ labels would cover the body
        ),
        static=True,
        recording=recording,
    )
    for start in range(0, len(times_ns), MESH_ROWS):
        rows: slice = slice(start, start + MESH_ROWS)
        meshes.log_mesh_frames(
            recording,
            mesh_path,
            times_ns=times_ns[rows],
            frame_indices=frame_indices[rows],
            vertices=track.vertices[rows],
            trusted=[True] * len(times_ns[rows]),
        )
    rr.send_columns(
        joints_path,
        indexes=[time_column(times_ns), frame_index_column(frame_indices)],
        columns=rr.Points3D.columns(positions=track.joints.reshape(-1, 3)).partition([len(track.joint_names)] * len(times_ns)),
        recording=recording,
    )


def log_body_params(
    recording: rr.RecordingStream,
    model: BodyModel,
    *,
    static_values: dict[str, str | pa.Array],
    static_params: dict[str, Float32[ndarray, "c"]],
    temporal_params: dict[str, Float32[ndarray, "t c"]],
    encoding: str,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"],
) -> None:
    """A body's ``params``: what generates its mesh, as shipped. Statically the model, source, frame convention, encoding,
    the model's own ``static_values`` and the identity (``static_params``); per frame the ``temporal_params`` columns."""
    rows: set[int] = {len(times_ns), len(frame_indices), *(len(values) for values in temporal_params.values())}
    if len(rows) != 1:
        raise ValueError(f"times, frame indices and parameter rows disagree on the frame count: {sorted(rows)}")
    params_path: str = f"{schema.body_path(model)}/params"
    static: rr.AnyValues = rr.AnyValues(
        model=model, source_repo=SOURCE_REPO, source_revision=SOURCE_REVISION, frame_convention=FRAME_CONVENTION[model], encoding=encoding
    )
    for name, value in static_values.items():
        static.with_component_from_data(name, value)
    for name, row in static_params.items():
        static.with_component_from_data(name, fixed_rows(row[None]))
    rr.log(params_path, static, static=True, recording=recording)
    rr.send_columns(
        params_path,
        indexes=[time_column(times_ns), frame_index_column(frame_indices)],
        columns=rr.AnyValues.columns(**{name: fixed_rows(values) for name, values in temporal_params.items()}),
        recording=recording,
    )
