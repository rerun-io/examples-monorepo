"""SOMA forward of FORM-HOI's ``soma_params.npz`` (runs in ``dataforge-soma-x`` with py-soma-x)."""

from pathlib import Path

import numpy as np
import torch
from soma.body import SOMALayer, SOMAPoseOutput

from dataforge.datasets.form_hoi_body import SOMA_POSE_ENCODING, BodyTrack, SomaLod, SomaParams, world_from_model
from dataforge.soma_x import soma_x_snapshot

SOMA_X_FILES: tuple[str, ...] = ("SOMA_neutral.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "correctives_model.pt", "LICENSE", "MHR/*")


def soma_x_assets(assets: Path | None) -> Path: return assets if assets is not None else soma_x_snapshot(list(SOMA_X_FILES))


def soma_track(params: SomaParams, *, assets: Path, lod: SomaLod, device: str) -> BodyTrack:
    model: SOMALayer = SOMALayer(data_root=assets, device=device, identity_model_type="mhr", lod=lod)
    model.requires_grad_(False)
    names, parents = tuple(model.public_joint_names), model.output_joint_parent_ids.tolist()
    if names[0] != "Root" or len(parents) != len(names) or names[1:] != params.joint_names:
        raise ValueError(f"unexpected SOMA public skeleton: {names[0]!r}, {len(parents)} parents")
    links: tuple[tuple[int, int], ...] = tuple((parents[j] - 1, j - 1) for j in range(2, len(names)) if parents[j] >= 1)
    model.prepare_identity(torch.from_numpy(params.identity_coeffs[None]).to(device), torch.from_numpy(params.scale_params[None]).to(device), repose_to_bind_pose=True)
    verts_chunks: list[np.ndarray] = []
    joints_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(params.poses), 256):
            out: SOMAPoseOutput = model.pose(
                torch.from_numpy(params.poses[start : start + 256]).to(device),
                transl=torch.from_numpy(params.transl[start : start + 256]).to(device),
            )
            verts_chunks.append(out.vertices.float().cpu().numpy())
            joints_chunks.append(out.joints.float().cpu().numpy())
            del out
    verts, joints = np.concatenate(verts_chunks), np.concatenate(joints_chunks)
    return BodyTrack("soma", lod, model.faces.cpu().numpy().astype(np.uint32), world_from_model(verts), world_from_model(joints), names[1:], links, {"identity_coeffs": params.identity_coeffs, "scale_params": params.scale_params}, {"poses": params.poses.reshape(len(params.poses), -1), "transl": params.transl}, SOMA_POSE_ENCODING)
