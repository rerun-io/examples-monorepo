"""The SOMA and MHR forwards of FORM-HOI's body releases: parameters in, a ``BodyTrack`` in the world out.

Runs in the ``dataforge-soma-x`` environment (py-soma-x, CUDA torch). Both models come from the pinned SOMA-X snapshot:
SOMA's body files and MHR's TorchScript (``MHR/mhr_model_<lod>.pt``), which SOMA also uses as its identity backend.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from jaxtyping import Float32, UInt32
from numpy import ndarray
from soma.body import SOMALayer, SOMAPoseOutput

from dataforge.datasets.form_hoi_body import (
    MHR_PARAM_ENCODING,
    MHR_UNITS_PER_M,
    SOMA_POSE_ENCODING,
    BodyTrack,
    MhrLod,
    MhrParams,
    SomaLod,
    SomaParams,
    world_from_model,
)
from dataforge.soma_x import SOMA_X_REPO_ID, SOMA_X_REVISION

MHR_EXPRESSION_DIMS: int = 72
"""MHR's face expression coefficients; the release ships none, so they stay zero."""
SOMA_X_FILES: tuple[str, ...] = (
    "SOMA_neutral.npz",
    "SOMA_procedural_transforms.json",
    "SOMA_template_rig.usda",
    "correctives_model.pt",
    "LICENSE",
    "MHR/*",
)
"""What the two forwards read from the SOMA-X snapshot."""
FORWARD_FRAMES: int = 256
"""Frames per forward batch: GPU memory stays ~1.6 GB (MHR lod1) whatever the episode length; the whole 1,071-frame
probe in one batch peaked at 6.3 GB."""


def soma_x_assets(assets: Path | None) -> Path:
    """``assets``, or the pinned SOMA-X snapshot in the Hugging Face cache."""
    if assets is not None:
        return assets
    return Path(snapshot_download(repo_id=SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES)))


def mhr_faces(assets: Path, lod: MhrLod) -> UInt32[ndarray, "f 3"]:
    """MHR's triangles at ``lod``, read from its base-body OBJ (``f a b c`` lines, 1-based)."""
    faces: list[list[int]] = [
        [int(corner.split("/")[0]) - 1 for corner in line.split()[1:4]]
        for line in (assets / "MHR" / f"base_body_{lod}.obj").read_text().splitlines()
        if line.startswith("f ")
    ]
    return np.asarray(faces, dtype=np.uint32)


@dataclass(frozen=True, slots=True)
class SomaSkeleton:
    """SOMA's public joints without ``Root``, as ``soma_params.npz`` orders them, and their tree."""

    joint_names: tuple[str, ...]
    """Joint names."""
    links: tuple[tuple[int, int], ...]
    """(parent, child) of every joint but ``Hips``."""


def soma_skeleton(model: SOMALayer) -> SomaSkeleton:
    """The 77 output joints (public joints minus ``Root``) and their parent links, re-indexed without ``Root``."""
    names: tuple[str, ...] = tuple(model.public_joint_names)
    parents: list[int] = model.output_joint_parent_ids.tolist()
    if names[0] != "Root" or len(parents) != len(names):
        raise ValueError(f"unexpected SOMA public skeleton: first joint {names[0]!r}, {len(parents)} parents for {len(names)} names")
    links: tuple[tuple[int, int], ...] = tuple((parents[joint] - 1, joint - 1) for joint in range(2, len(names)) if parents[joint] >= 1)
    return SomaSkeleton(names[1:], links)


def soma_track(params: SomaParams, *, assets: Path, lod: SomaLod, device: str) -> BodyTrack:
    """Pose SOMA (MHR identity) on every frame and carry it into the world."""
    model: SOMALayer = SOMALayer(data_root=assets, device=device, identity_model_type="mhr", lod=lod)
    model.requires_grad_(False)
    skeleton: SomaSkeleton = soma_skeleton(model)
    if skeleton.joint_names != params.joint_names:
        raise ValueError("soma_params.npz orders its joints differently from SOMA's public skeleton")
    model.prepare_identity(
        torch.from_numpy(params.identity_coeffs[None]).to(device), torch.from_numpy(params.scale_params[None]).to(device), repose_to_bind_pose=True
    )
    vertex_rows: list[Float32[ndarray, "b v 3"]] = []
    joint_rows: list[Float32[ndarray, "b 77 3"]] = []
    with torch.no_grad():
        for start in range(0, len(params.poses), FORWARD_FRAMES):
            rows: slice = slice(start, start + FORWARD_FRAMES)
            posed: SOMAPoseOutput = model.pose(torch.from_numpy(params.poses[rows]).to(device), transl=torch.from_numpy(params.transl[rows]).to(device))
            vertex_rows.append(posed.vertices.float().cpu().numpy())
            joint_rows.append(posed.joints.float().cpu().numpy())
    frames: int = len(params.poses)
    vertices: Float32[ndarray, "t v 3"] = np.concatenate(vertex_rows)
    joints: Float32[ndarray, "t 77 3"] = np.concatenate(joint_rows)
    return BodyTrack(
        model="soma",
        lod=lod,
        faces=model.faces.cpu().numpy().astype(np.uint32),
        vertices=world_from_model(vertices, 1.0),
        joints=world_from_model(joints, 1.0),
        joint_names=skeleton.joint_names,
        links=skeleton.links,
        static_params={"identity_coeffs": params.identity_coeffs, "scale_params": params.scale_params},
        temporal_params={"poses": params.poses.reshape(frames, -1), "transl": params.transl},
        encoding=SOMA_POSE_ENCODING,
    )


def mhr_vertices(params: MhrParams, *, assets: Path, lod: MhrLod, device: str) -> Float32[ndarray, "t v 3"]:
    """MHR's TorchScript forward on every frame, in the world, metres."""
    model: torch.jit.ScriptModule = torch.jit.load(str(assets / "MHR" / f"mhr_model_{lod}.pt"), map_location=device)
    identity: torch.Tensor = torch.from_numpy(params.shape_params[None]).to(device)
    vertex_rows: list[Float32[ndarray, "b v 3"]] = []
    with torch.no_grad():
        for start in range(0, len(params.model_params), FORWARD_FRAMES):
            pose: torch.Tensor = torch.from_numpy(params.model_params[start : start + FORWARD_FRAMES]).to(device)
            output: tuple[torch.Tensor, torch.Tensor] = model(
                identity.expand(len(pose), -1), pose, torch.zeros(len(pose), MHR_EXPRESSION_DIMS, device=device)
            )
            vertex_rows.append(output[0].float().cpu().numpy())
    return world_from_model(np.concatenate(vertex_rows), MHR_UNITS_PER_M)


def mhr_track(params: MhrParams, *, assets: Path, lod: MhrLod, device: str, joint_names: tuple[str, ...], links: tuple[tuple[int, int], ...]) -> BodyTrack:
    """MHR's posed mesh and the release's own 70 keypoints (already world metres) for every frame."""
    return BodyTrack(
        model="mhr",
        lod=lod,
        faces=mhr_faces(assets, lod),
        vertices=mhr_vertices(params, assets=assets, lod=lod, device=device),
        joints=params.keypoints,
        joint_names=joint_names,
        links=links,
        static_params={"shape_params": params.shape_params},
        temporal_params={
            "model_params": params.model_params,
            "global_rot": params.global_rot,
            "body_pose": params.body_pose,
            "hand_pose": params.hand_pose,
            "scale": params.scale,
            "cam_t": params.cam_t,
        },
        encoding=MHR_PARAM_ENCODING,
    )

