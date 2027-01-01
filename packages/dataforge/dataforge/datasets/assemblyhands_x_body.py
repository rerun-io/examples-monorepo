"""AssemblyHands-X bodies: the shipped parameters through SMPL-X v1.1 neutral, as the release's own code poses them."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float32, Int64, UInt32
from numpy import ndarray
from simplecv.ops.smplx.smplx_coco133 import smplx_joints_to_coco133_xyzc

from dataforge import meshes
from dataforge.datasets.assemblyhands_x_source import SmplxLabels
from dataforge.smplx_body import FORWARD_BATCH, V1_1_NEUTRAL, PosedBatch, pose_batches, smplx_layer


@dataclass(frozen=True, slots=True)
class PosedBody:
    """The person posed over a sequence's label rows: keypoints at every row, meshes at the display rows."""

    coco133: Float32[ndarray, "t 133 3"]
    """COCO-133 keypoints regressed from the posed model, world metres."""
    mesh_rows: Int64[ndarray, "k"]
    """Label rows that keep their mesh: every ``meshes.BODY_MESH_STRIDE``-th one (10 Hz)."""
    vertices: Float32[ndarray, "k 10475 3"]
    """Posed vertices at ``mesh_rows``, world metres."""
    faces: UInt32[ndarray, "20908 3"]
    """The mesh triangles."""


def full_pose(labels: SmplxLabels) -> Float32[ndarray, "t 165"]:
    """The model's whole axis-angle pose at every row (``smplx_body.pose_batches``' layout): the jaw and the eyes, which the
    release does not fit, are zero."""
    t: int = len(labels.frames)
    unfitted: Float32[ndarray, "t 9"] = np.zeros((t, 9), dtype=np.float32)
    return np.concatenate(
        [labels.global_orient, labels.body_pose.reshape(t, 63), unfitted, labels.left_hand_pose.reshape(t, 45), labels.right_hand_pose.reshape(t, 45)],
        axis=1,
    )


@lru_cache(maxsize=1)
def neutral_layer(model_root: Path, num_betas: int, device: str) -> torch.nn.Module:
    """SMPL-X v1.1 neutral as the release poses it, loaded once for all sequences.

    Raises:
        FileNotFoundError: It is not under ``model_root``.
    """
    model_file: Path = V1_1_NEUTRAL.local(model_root)
    if not model_file.is_file():
        raise FileNotFoundError(f"no SMPL-X v1.1 neutral at {model_file}; run dataforge-download assemblyhands-x or set --model-root")
    return smplx_layer(model_file, num_betas=num_betas, flat_hand_mean=False).to(device)


def posed_batches(labels: SmplxLabels, model_root: Path, *, batch_rows: int = FORWARD_BATCH, device: str = "cpu") -> Iterator[PosedBatch]:
    """Pose every label row, a batch at a time: every vertex of a long sequence at once is 3 GB."""
    layer: torch.nn.Module = neutral_layer(model_root, len(labels.betas), device)
    yield from pose_batches(layer, betas=labels.betas, pose=full_pose(labels), transl=labels.transl, batch_rows=batch_rows)


def pose_body(labels: SmplxLabels, model_root: Path) -> PosedBody:
    """Pose every label row, keeping the vertices of the display rows."""
    joint_batches: list[Float32[ndarray, "b 144 3"]] = []
    vertices: list[Float32[ndarray, "m 10475 3"]] = []
    for batch in posed_batches(labels, model_root):
        vertices.append(batch.vertices[np.arange(batch.rows.start, batch.rows.stop) % meshes.BODY_MESH_STRIDE == 0])
        joint_batches.append(batch.joints)
    joints: Float32[ndarray, "t 144 3"] = np.concatenate(joint_batches)
    return PosedBody(
        coco133=smplx_joints_to_coco133_xyzc(joints)[..., :3],
        mesh_rows=np.arange(0, len(labels.frames), meshes.BODY_MESH_STRIDE, dtype=np.int64),
        vertices=np.concatenate(vertices),
        faces=neutral_layer(model_root, len(labels.betas), "cpu").get_buffer("faces_tensor").numpy().astype(np.uint32),
    )
