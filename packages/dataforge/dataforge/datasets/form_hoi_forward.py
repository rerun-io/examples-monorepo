"""SOMA forward of FORM-HOI's ``soma_params.npz`` (runs in ``dataforge-soma-x`` with py-soma-x)."""

from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float32
from numpy import ndarray
from soma.body import SOMALayer, SOMAPoseOutput

from dataforge.datasets.form_hoi_body import SOMA_POSE_ENCODING, BodyTrack, SomaLod, SomaParams, world_from_model
from dataforge.soma_x import soma_x_snapshot

SOMA_X_FILES: tuple[str, ...] = ("SOMA_neutral.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "correctives_model.pt", "LICENSE", "MHR/*")


def soma_x_assets(assets: Path | None) -> Path:
    return assets if assets is not None else soma_x_snapshot(list(SOMA_X_FILES))


def soma_track(params: SomaParams, *, assets: Path, lod: SomaLod, device: str) -> BodyTrack:
    model: SOMALayer = SOMALayer(data_root=assets, device=device, identity_model_type="mhr", lod=lod)
    model.requires_grad_(False)
    names, parents = tuple(model.public_joint_names), model.output_joint_parent_ids.tolist()
    if names[0] != "Root" or len(parents) != len(names):
        raise ValueError(f"unexpected SOMA public skeleton: first joint {names[0]!r}, {len(parents)} parents for {len(names)} names")
    if names[1:] != params.joint_names:
        raise ValueError("soma_params.npz orders its joints differently from SOMA's public skeleton")
    links: tuple[tuple[int, int], ...] = tuple((parents[j] - 1, j - 1) for j in range(2, len(names)) if parents[j] >= 1)
    model.prepare_identity(torch.from_numpy(params.identity_coeffs[None]).to(device), torch.from_numpy(params.scale_params[None]).to(device), repose_to_bind_pose=True)
    verts: list[Float32[ndarray, "b v 3"]] = []
    joints: list[Float32[ndarray, "b 77 3"]] = []
    with torch.no_grad():
        for s in range(0, len(params.poses), 256):
            out: SOMAPoseOutput = model.pose(torch.from_numpy(params.poses[s : s + 256]).to(device), transl=torch.from_numpy(params.transl[s : s + 256]).to(device))
            verts.append(out.vertices.float().cpu().numpy())
            joints.append(out.joints.float().cpu().numpy())
    return BodyTrack(
        "soma", lod, model.faces.cpu().numpy().astype(np.uint32), world_from_model(np.concatenate(verts)), world_from_model(np.concatenate(joints)),
        names[1:], links, {"identity_coeffs": params.identity_coeffs, "scale_params": params.scale_params},
        {"poses": params.poses.reshape(len(params.poses), -1), "transl": params.transl}, SOMA_POSE_ENCODING,
    )
