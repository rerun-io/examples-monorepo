"""MANO as somafit poses it: the model tables, read once from the MANO pickle, and the reader convention.

A source hands somafit, per frame, MANO's 16 joint rotations as rotation matrices and the world position of MANO's wrist
joint; per hand the betas, the side and ``fix_left_shapedirs``. ``somafit.HandFitter.fit`` poses MANO on the device from
them, as simplecv's ``MANOLayerNP`` does (shape blend shapes, pose blend shapes, linear blend skinning), and fits SOMA-X to
that mesh.

- ``rotations``: ``(n, 16, 3, 3)`` float32, row-major, in MANO's joint order (``MANO_PARENTS``). Joint 0 is the world
  rotation of the wrist (MANO's ``global_orient`` composed with whatever frame the source's hands live in); joints 1-15
  are the finger rotations, each relative to its parent, in the frame of the MANO model of that side.
- ``wrist``: ``(n, 3)`` float32, metres: where MANO's wrist joint lands in the world. MANO's ``transl`` is not that
  point: a source that ships ``transl`` passes ``transl + ManoModel.rest_joints(betas)[0]``.

Matrices, not axis-angle: a source that ships matrices (GSI) hands them over as they are, and one that ships axis-angle or
PCA coefficients (HO-Cap) converts them in numpy once per hand as simplecv does (``MANOLayerNP``'s PCA expansion, then its
``batch_rodrigues``); posing needs the matrices either way.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray

Side = Literal["left", "right"]
"""A hand side: the MANO pickle, the SOMA-X hand layer and the fit all come per side."""

MANO_PARENTS: tuple[int, ...] = (0, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14)
"""Parent of each of MANO's 16 joints: the wrist, then index, middle, pinky, ring and thumb, three joints each from the
knuckle out. The device kernels hold this tree; the loader refuses a pickle with another."""
SIMPLECV_TIPS: tuple[int, ...] = (745, 319, 444, 556, 673)
"""The MANO vertices simplecv uses as the thumb, index, middle, ring and pinky tips."""
OPENPOSE_ORDER: tuple[int, ...] = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
"""MANO's 16 joints followed by the 5 tips, put in OpenPose order (wrist, then thumb, index, middle, ring, pinky from the
knuckle out to the tip), as simplecv orders its 21 joints."""
MANO_VERTICES: int = 778
MANO_JOINTS: int = len(MANO_PARENTS)
MANO_OUT_JOINTS: int = len(OPENPOSE_ORDER)
"""The joints of ``Fitted.mano_joints``: MANO's 16 and the 5 tips."""
NUM_BETAS: int = 10
"""MANO's shape coefficients: the SOMA-X identity."""
SOMA_JOINTS_AT_MANO: tuple[str, ...] = (
    "Hand",
    "HandThumb1", "HandThumb2", "HandThumb3", "HandThumbEnd",
    "HandIndex2", "HandIndex3", "HandIndex4", "HandIndexEnd",
    "HandMiddle2", "HandMiddle3", "HandMiddle4", "HandMiddleEnd",
    "HandRing2", "HandRing3", "HandRing4", "HandRingEnd",
    "HandPinky2", "HandPinky3", "HandPinky4", "HandPinkyEnd",
)  # fmt: skip
"""The SOMA-X hand joint (without its ``Left``/``Right`` prefix) at each of MANO's 21 joints in OpenPose order: wrist, then
per finger the three joints from the knuckle out and the tip. SOMA's ``Index1``..``Pinky1`` are metacarpal joints MANO lacks."""


def _dense_f32(value: Any) -> ndarray:
    """Convert a MANO pickle array (dense or scipy sparse) into a C-contiguous float32 ndarray."""
    raw: Any = value.toarray() if sp.issparse(value) else value
    return np.ascontiguousarray(raw, dtype=np.float32)


def _parents_from_kintree(kintree_table: Int64[ndarray, "2 16"]) -> tuple[int, ...]:
    """Convert MANO's 2x16 ``kintree_table`` into a tuple of parent indices (root mapped to 0)."""
    joint_ids: list[int] = [int(v) for v in kintree_table[1]]
    col_of: dict[int, int] = {jid: idx for idx, jid in enumerate(joint_ids)}
    return tuple(0 if idx == 0 else col_of[int(kintree_table[0, idx])] for idx in range(len(joint_ids)))


@dataclass(frozen=True, slots=True)
class ManoModel:
    """The MANO model of one side, float32, as simplecv's ``MANOLayerNP`` holds it."""

    v_template: Float32[ndarray, "778 3"]
    shapedirs: Float32[ndarray, "778 3 10"]
    """Shape blend shapes; x of the left model's mirrored when the source posed with ``fix_left_shapedirs``."""
    posedirs: Float32[ndarray, "778 3 135"]
    """Pose blend shapes over the 15 finger rotations, ``R - I`` row-major."""
    J_regressor: Float32[ndarray, "16 778"]
    weights: Float32[ndarray, "778 16"]
    """Skinning weights."""

    @classmethod
    def load(cls, path: Path, side: Side, *, fix_left_shapedirs: bool) -> "ManoModel":
        """Load one side's MANO pickle directly (no ``torch`` or ``py-soma-x``); ``fix_left_shapedirs`` mirrors x of
        the left model's shape directions.

        Raises:
            FileNotFoundError: ``path`` does not exist.
            ValueError: The pickle's joint tree is not MANO's (``MANO_PARENTS``) or ``side`` is invalid.
        """
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if not path.is_file():
            raise FileNotFoundError(f"MANO model not found at '{path}'")
        with path.open("rb") as handle:
            data: dict[str, Any] = pickle.load(handle, encoding="latin1")
        kintree: Int64[ndarray, "2 16"] = np.asarray(data["kintree_table"], dtype=np.int64)
        parents: tuple[int, ...] = _parents_from_kintree(kintree)
        if parents != MANO_PARENTS:
            raise ValueError(f"{path}: joint tree {parents} is not MANO's {MANO_PARENTS}")
        shapedirs: Float32[ndarray, "778 3 10"] = _dense_f32(data["shapedirs"])
        if fix_left_shapedirs and side == "left":
            shapedirs = shapedirs.copy()
            shapedirs[:, 0, :] *= -1.0
        return cls(
            v_template=_dense_f32(data["v_template"]),
            shapedirs=shapedirs,
            posedirs=_dense_f32(data["posedirs"]),
            J_regressor=_dense_f32(data["J_regressor"]),
            weights=_dense_f32(data["weights"]),
        )

    def rest_joints(self, betas: Float32[ndarray, "10"]) -> Float32[ndarray, "16 3"]:
        """MANO's 16 joints of one shape at rest, in the model frame: joint 0 is the wrist that ``transl`` moves."""
        shaped: Float32[ndarray, "778 3"] = self.v_template + np.tensordot(self.shapedirs, betas.astype(np.float32), axes=([2], [0]))
        return (self.J_regressor @ shaped).astype(np.float32)


def joint_errors(
    joints: Float32[ndarray, "n j 3"],
    joint_rotations: Float32[ndarray, "n j 3 3"],
    parents: Int64[ndarray, "j"],
    mano_joints: list[int],
    keypoints: Float32[ndarray, "n k 3"],
) -> tuple[Float32[ndarray, "n k"], Float32[ndarray, "k 3"]]:
    """Distance of the SOMA-X joints at MANO's 21 joints to the source's 21 joints, with the rigs' offset removed.

    The two rigs put some joints in different places (SOMA-X's wrist and knuckles sit 10-25 mm from MANO's on every frame of
    a good fit), so the raw distance mostly measures the rigs. Each MANO joint is held rigidly by the bone that carries the
    SOMA-X joint, so its offset is constant in that bone's frame (the parent joint's; the wrist's own): the segment's median
    offset there is removed, and what is left moves from frame to frame, which is what a bad fit does.

    Each joint's offset is the median over the frames where both its source joint and the fit are finite; a frame missing
    one stays NaN for that joint only, and a joint with no such frame stays NaN on every frame (offset NaN).

    Args:
        joints: Float32[ndarray, "n j 3"] SOMA-X joints, world metres.
        joint_rotations: Float32[ndarray, "n j 3 3"] world rotation of each SOMA-X joint's frame.
        parents: Int64[ndarray, "j"] parent of each joint (the root its own).
        mano_joints: SOMA-X joint index at each MANO joint, in the source's joint order.
        keypoints: Float32[ndarray, "n k 3"] the source's joints (MANO's 21), world metres, at ``mano_joints``.

    Returns:
        The offset-removed distances in mm, and the removed offsets (metres, in each bone's frame).
    """
    carried: Int64[ndarray, "k"] = np.asarray(mano_joints, dtype=np.int64)
    frames: Float32[ndarray, "n k 3 3"] = joint_rotations[:, parents[carried]]
    to_source: Float32[ndarray, "n k 3"] = keypoints - joints[:, carried]
    local: Float32[ndarray, "n k 3"] = np.einsum("nkji,nkj->nki", frames, to_source)
    seen: Bool[ndarray, "n k"] = np.isfinite(local).all(axis=-1)
    offsets: Float32[ndarray, "k 3"] = np.full((len(carried), 3), np.nan, dtype=np.float32)
    for k in np.flatnonzero(seen.any(axis=0)):
        offsets[k] = np.median(local[seen[:, k], k], axis=0)
    missed: Float32[ndarray, "n k 3"] = np.einsum("nkij,kj->nki", frames, offsets) - to_source
    return (np.sqrt(np.einsum("nki,nki->nk", missed, missed)) * 1000.0).astype(np.float32), offsets
