"""FORM-HOI ``soma`` and ``mhr`` body layers: typed parameter readers and Rerun columnar writers."""

from dataclasses import dataclass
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
from dataforge.soma_x import SOMA_X_REPO_ID, SOMA_X_REVISION, fixed_rows, log_skeleton_static

BodyModel: TypeAlias = Literal["soma", "mhr"]
SomaLod: TypeAlias = Literal["mid", "low", "xlo"]
SOMA_LAYER, MHR_LAYER, SOMA_LOD = "soma", "mhr", "xlo"
FRAME_CONVENTION: dict[BodyModel, str] = {
    "soma": "mesh and joints: world = diag(1,-1,-1) @ SOMA output (Y-up model frame, metres), the OpenCV frame of edex camera 0; parameters as shipped in soma_params.npz",
    "mhr": "parameters as shipped in mhr_params_mv.pt (MHR TorchScript model parameters, Y-up model frame); their posed mesh in the world = diag(1,-1,-1) @ MHR output / 100 (centimetres to metres), the OpenCV frame of edex camera 0",
}
SOMA_POSE_ENCODING: str = "axis-angle (rotvec), joint-local rotations of SOMA's 77 public joints without Root (absolute_pose=False), one row per joint"
MHR_PARAM_ENCODING: str = "MHR TorchScript model_parameters: 136 pose (root translation in decimetres in the first 3) + 68 scale, Y-up model frame; global_rot / body_pose / hand_pose / scale / cam_t are SAM 3D Body's fields as shipped"


def _check_arrays(temporal: tuple[ndarray, ...], static: tuple[ndarray, ...], what: str) -> None:
    if len(rows := {len(a) for a in temporal}) != 1 or not next(iter(rows)) or any(not np.isfinite(a).all() for a in (*temporal, *static)):
        raise ValueError(f"{what}: invalid frame counts {sorted(rows)} or non-finite values")


@serde
@dataclass(frozen=True, slots=True)
class SomaParams:
    poses: Float32[ndarray, "t 77 3"]
    transl: Float32[ndarray, "t 3"]
    identity_coeffs: Float32[ndarray, "45"]
    scale_params: Float32[ndarray, "68"]
    joint_names: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_arrays((self.poses, self.transl), (self.identity_coeffs, self.scale_params), "SomaParams")
        if len(self.joint_names) != self.poses.shape[1]:
            raise ValueError(f"{len(self.joint_names)} joint names for {self.poses.shape[1]} joints")


@serde
@dataclass(frozen=True, slots=True)
class MhrParams:
    shape_params: Float32[ndarray, "45"]
    model_params: Float32[ndarray, "t 204"]
    keypoints: Float32[ndarray, "t 70 3"]
    global_rot: Float32[ndarray, "t 3"]
    body_pose: Float32[ndarray, "t 133"]
    hand_pose: Float32[ndarray, "t 108"]
    scale: Float32[ndarray, "t 28"]
    cam_t: Float32[ndarray, "t 3"]

    def __post_init__(self) -> None:
        _check_arrays((self.model_params, self.keypoints, self.global_rot, self.body_pose, self.hand_pose, self.scale, self.cam_t), (self.shape_params,), "MhrParams")


@serde
@dataclass(frozen=True, slots=True)
class MhrMesh:
    vertices: Float32[ndarray, "t 18439 3"]
    faces: Int64[ndarray, "36874 3"]

    def __post_init__(self) -> None:
        _check_arrays((self.vertices,), (), "MhrMesh")
        if not len(self.faces) or int(self.faces.min()) < 0 or int(self.faces.max()) >= self.vertices.shape[1]:
            raise ValueError(f"MhrMesh face index out of range [0, {self.vertices.shape[1]})")


def _constant_row(values: ndarray, name: str, source: Path, *, expected_rows: int) -> ndarray:
    if values.ndim != 2 or len(values) != expected_rows or expected_rows <= 0 or not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all():
        raise ValueError(f"{source}: {name} ({values.shape}, {values.dtype}) disagrees with {expected_rows} frame(s)")
    if not np.array_equal(values, np.broadcast_to(values[0], values.shape)):
        raise ValueError(f"{source}: {name} varies over frames")
    return values[0]


def read_soma_params(path: Path) -> SomaParams:
    expected = {"identity_model_type": "mhr", "rotation_repr": "rotvec", "unit": "meters", "absolute_pose": "False", "keep_root": "False"}
    with np.load(path, allow_pickle=False) as npz:
        if (layout := {k: str(npz[k]) for k in expected}) != expected:
            raise ValueError(f"{path}: layout {layout}, expected {expected}")
        n = len(npz["poses"])
        values = {"poses": npz["poses"], "transl": npz["transl"], "joint_names": tuple(str(x) for x in npz["joint_names"]), "identity_coeffs": _constant_row(npz["identity_coeffs"], "identity_coeffs", path, expected_rows=n), "scale_params": _constant_row(npz["scale_params"], "scale_params", path, expected_rows=n)}
    return decode_values(SomaParams, values, source=path)


def read_mhr_params(path: Path) -> MhrParams:
    a = {k: t.numpy() for k, t in torch.load(path, map_location="cpu", weights_only=True).items()}
    return decode_values(MhrParams, {"shape_params": _constant_row(a["shape_params"], "shape_params", path, expected_rows=len(a["mhr_model_params"])), "model_params": a["mhr_model_params"], "keypoints": a["pred_keypoints_3d"], "global_rot": a["global_rot"], "body_pose": a["body_pose_params"], "hand_pose": a["hand_pose_params"], "scale": a["scale_params"], "cam_t": a["pred_cam_t"]}, source=path)


def read_mhr_mesh(path: Path) -> MhrMesh:
    s = torch.load(path, map_location="cpu", weights_only=True)
    verts, faces = s["pred_vertices"].numpy(), s["faces"].numpy()
    if not np.issubdtype(faces.dtype, np.integer) or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or int(faces.min()) < 0 or (verts.ndim >= 2 and int(faces.max()) >= verts.shape[1]):
        raise ValueError(f"{path}: faces must be integer (f, 3) in bounds, got {faces.dtype} {faces.shape} for {verts.shape}")
    return decode_values(MhrMesh, {"vertices": verts, "faces": faces}, source=path)


def world_from_model(points: Float32[ndarray, "*batch 3"]) -> Float32[ndarray, "*batch 3"]: return (points * np.array([1.0, -1.0, -1.0], dtype=np.float32)).astype(np.float32)


@dataclass(frozen=True, slots=True)
class BodyTrack:
    model: BodyModel
    lod: SomaLod | Literal["lod1"]
    faces: UInt32[ndarray, "f 3"]
    vertices: Float32[ndarray, "t v 3"]
    joints: Float32[ndarray, "t j 3"]
    joint_names: tuple[str, ...]
    links: tuple[tuple[int, int], ...]
    static_params: dict[str, Float32[ndarray, "c"]]
    temporal_params: dict[str, Float32[ndarray, "t c"]]
    encoding: str

    def __post_init__(self) -> None:
        if len(self.joint_names) != self.joints.shape[1] or not len(self.faces) or int(self.faces.max()) >= self.vertices.shape[1]:
            raise ValueError(f"BodyTrack({self.model}): mismatched joints/names or invalid faces")
        _check_arrays((self.vertices, self.joints, *self.temporal_params.values()), tuple(self.static_params.values()), f"BodyTrack({self.model})")


def _mhr_temporal(p: MhrParams) -> dict[str, Float32[ndarray, "t c"]]: return {"model_params": p.model_params, "global_rot": p.global_rot, "body_pose": p.body_pose, "hand_pose": p.hand_pose, "scale": p.scale, "cam_t": p.cam_t}


def mhr_track(params: MhrParams, mesh: MhrMesh) -> BodyTrack:
    if len(mesh.vertices) != len(params.model_params):
        raise ValueError(f"mhr_mesh_mv.pt has {len(mesh.vertices)} frames, mhr_params_mv.pt {len(params.model_params)}")
    return BodyTrack("mhr", "lod1", mesh.faces.astype(np.uint32), mesh.vertices, params.keypoints, MHR70_NAMES, MHR70_LINKS, {"shape_params": params.shape_params}, _mhr_temporal(params), MHR_PARAM_ENCODING)


def _log_params(recording: rr.RecordingStream, model: BodyModel, static_values: dict[str, str | pa.Array], static_params: dict[str, Float32[ndarray, "c"]], temporal_params: dict[str, Float32[ndarray, "t c"]], encoding: str, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"]) -> None:
    if len({len(times_ns), len(frame_indices), *(len(v) for v in temporal_params.values())}) != 1:
        raise ValueError("times, frame indices and parameter rows disagree on frame count")
    params_path = f"{schema.body_path(model)}/params"
    static = rr.AnyValues(model=model, source_repo=SOURCE_REPO, source_revision=SOURCE_REVISION, frame_convention=FRAME_CONVENTION[model], encoding=encoding)
    for k, v in (*static_values.items(), *((k, fixed_rows(r[None])) for k, r in static_params.items())):
        static.with_component_from_data(k, v)
    rr.log(params_path, static, static=True, recording=recording)
    rr.send_columns(params_path, indexes=[time_column(times_ns), frame_index_column(frame_indices)], columns=rr.AnyValues.columns(**{k: fixed_rows(v) for k, v in temporal_params.items()}), recording=recording)


def write_soma_layer(recording: rr.RecordingStream, track: BodyTrack, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"]) -> None:
    if track.model != "soma":
        raise ValueError(f"the soma layer takes a soma track, not {track.model}")
    log_body_geometry(recording, track, times_ns=times_ns, frame_indices=frame_indices)
    _log_params(recording, "soma", {"lod": track.lod, "joint_names": pa.array(track.joint_names), "assets_repo": SOMA_X_REPO_ID, "assets_revision": SOMA_X_REVISION}, track.static_params, track.temporal_params, track.encoding, times_ns, frame_indices)
    recording.send_property("soma", rr.AnyValues(model="soma", lod=track.lod, num_vertices=track.vertices.shape[1], num_faces=len(track.faces), alignment_measured=False))


def write_mhr_layer(recording: rr.RecordingStream, params: MhrParams, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"]) -> None:
    _log_params(recording, "mhr", {}, {"shape_params": params.shape_params}, _mhr_temporal(params), MHR_PARAM_ENCODING, times_ns, frame_indices)
    recording.send_property("mhr", rr.AnyValues(model="mhr", geometry=False, alignment_measured=False))


def log_body_geometry(recording: rr.RecordingStream, track: BodyTrack, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"]) -> None:
    if not len(times_ns) == len(frame_indices) == len(track.vertices):
        raise ValueError(f"{len(times_ns)} times and {len(frame_indices)} frame indices for {len(track.vertices)} rows")
    body = schema.body_path(track.model)
    mesh_path, joints_path = f"{body}/mesh", f"{body}/joints"
    meshes.log_mesh_topology(recording, mesh_path, topology=track.faces, albedo_factor=(0.8, 0.4, 0.2, 0.6))
    log_skeleton_static(recording, body, joints_path, label=f"{track.model.upper()} joints", joint_names=track.joint_names, links=track.links, radius_m=0.01)
    for s in range(0, len(times_ns), 32):
        r = slice(s, s + 32)
        meshes.log_mesh_frames(recording, mesh_path, times_ns=times_ns[r], frame_indices=frame_indices[r], vertices=track.vertices[r], trusted=[True] * len(times_ns[r]))
    rr.send_columns(joints_path, indexes=[time_column(times_ns), frame_index_column(frame_indices)], columns=rr.Points3D.columns(positions=track.joints.reshape(-1, 3)).partition([len(track.joint_names)] * len(times_ns)), recording=recording)
