"""The SMPL-X forward every dataset with SMPL-X fits shares: pinned model files, one smplx layer, and posing in batches.

A dataset keeps what is its own: which model a fit uses, which rows a person is present at and what it keeps of the posed
body (``datasets/mamma_body.py``, ``datasets/assemblyhands_x_body.py``).
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float32, Float64, UInt32
from numpy import ndarray

from dataforge import transports
from dataforge.transports import HfRepoType


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One SMPL-X model file pinned on the Hub."""

    repo: str
    """Hub repo holding it."""
    repo_type: HfRepoType
    revision: str
    """Pinned commit."""
    path: str
    """Repo-relative path."""
    local_dir: str
    """Directory under the model root that ``path`` lands in."""

    def local(self, model_root: Path) -> Path:
        return model_root / self.local_dir / self.path


V1_1_MIRROR: str = "camenduru/SMPLer-X"
"""Public model repo with SMPL-X v1.1 for all three genders at its root."""
V1_1_REVISION: str = "9e5548b70b48efe6992faa3b2a418df108542bf7"
V1_1_NEUTRAL: ModelFile = ModelFile(V1_1_MIRROR, "model", V1_1_REVISION, "SMPLX_NEUTRAL.npz", "smplx_v1_1")
"""SMPL-X v1.1 neutral (sha256 ``376021446ddc...``)."""
EXPRESSION_COEFFS: int = 10
"""Expression coefficients of the model; no dataset here fits any, so they stay zero."""
FORWARD_BATCH: int = 256
"""Frames per SMPL-X forward."""


def fetch_model_files(model_root: Path, files: Sequence[ModelFile]) -> int:
    """Fetch ``files`` under ``model_root`` unless already there with their pinned sha256; return how many were fetched."""
    fetched: int = 0
    for model in files:
        (file,) = transports.hf_lfs_files(model.repo, [model.path], revision=model.revision, repo_type=model.repo_type)
        fetched += transports.hf_fetch_verified(
            model.repo, file, local_dir=model_root / model.local_dir, revision=model.revision, repo_type=model.repo_type
        )
    return fetched


def smplx_faces(model_file: Path) -> UInt32[ndarray, "20908 3"]:
    """The mesh triangles; every SMPL-X file shares this topology."""
    with np.load(model_file, allow_pickle=False) as model:
        return model["f"].astype(np.uint32)


def smplx_layer(
    model_file: Path, *, num_betas: int, flat_hand_mean: bool, v_template: Float64[ndarray, "10475 3"] | None = None
) -> torch.nn.Module:
    """The smplx layer of one model file: full hand poses (no PCA), face contour joints, ``v_template`` in place of the model's."""
    import smplx

    return smplx.create(
        str(model_file),
        model_type="smplx",
        ext="npz",
        use_pca=False,
        flat_hand_mean=flat_hand_mean,
        num_betas=num_betas,
        num_expression_coeffs=EXPRESSION_COEFFS,
        use_face_contour=True,
        v_template=None if v_template is None else torch.from_numpy(v_template.astype(np.float32)),
    )


@dataclass(frozen=True, slots=True)
class PosedBatch:
    """The forward of consecutive rows."""

    rows: slice
    """The rows of the pose array this batch holds."""
    joints: Float32[ndarray, "b 144 3"]
    """The model's joints (127, then the 17 face-contour points), world metres."""
    vertices: Float32[ndarray, "b 10475 3"]
    """The posed vertices, world metres."""


def pose_batches(
    layer: torch.nn.Module,
    *,
    betas: Float32[ndarray, "s"],
    pose: Float32[ndarray, "p 165"],
    transl: Float32[ndarray, "p 3"],
    batch_rows: int = FORWARD_BATCH,
) -> Iterator[PosedBatch]:
    """Pose every row on ``layer``'s device, ``batch_rows`` at a time, so the caller keeps only the vertices it needs.

    Args:
        layer: ``smplx_layer`` with as many betas as ``betas``.
        betas: Float32[ndarray, "s"] shape of the one person.
        pose: Float32[ndarray, "p 165"] axis-angle: root, 21 body joints, jaw, left eye, right eye, 15 left-hand and 15
            right-hand joints.
        transl: Float32[ndarray, "p 3"] smplx ``transl``, metres.
        batch_rows: Rows per forward.
    """
    shape: torch.Tensor = torch.from_numpy(betas)[None].to(next(layer.buffers()).device)
    for start in range(0, len(pose), batch_rows):
        rows: slice = slice(start, min(start + batch_rows, len(pose)))
        batch: torch.Tensor = torch.from_numpy(pose[rows]).to(shape.device)
        with torch.no_grad():
            output = layer(
                betas=shape.expand(len(batch), -1),
                global_orient=batch[:, 0:3],
                body_pose=batch[:, 3:66],
                jaw_pose=batch[:, 66:69],
                leye_pose=batch[:, 69:72],
                reye_pose=batch[:, 72:75],
                left_hand_pose=batch[:, 75:120],
                right_hand_pose=batch[:, 120:165],
                transl=torch.from_numpy(transl[rows]).to(shape.device),
                expression=torch.zeros(len(batch), EXPRESSION_COEFFS, device=shape.device),
            )
        yield PosedBatch(rows=rows, joints=output.joints.cpu().numpy(), vertices=output.vertices.cpu().numpy())
