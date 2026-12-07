"""dataforge's somafit tests (test_soma_x_fit.py): dataforge's fitter on simplecv-posed MANO hands and on real GSI rows,
against upstream. somafit's own tests (packages/somafit/tests) use py-soma-x's MANO as the reference instead of simplecv.

Workspace packages are imported inside the functions, as in conftest (pytest-beartype hooks in after conftest loads).
"""

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import strategies as st
from jaxtyping import Float32, Float64, Int64
from numpy import ndarray

if TYPE_CHECKING:
    from somafit import Device, Fitted, ManoModel, Side

    from dataforge.apis.soma_x_bench import BandReport, UpstreamFitter
    from dataforge.soma_x import SourceHand
    from dataforge.soma_x_fit import HandFitter

POSE_DIR: Path | None = Path(os.environ["SOMAFIT_POSE_DIR"]) if "SOMAFIT_POSE_DIR" in os.environ else None
"""GSI pose layers (dataforge's ``pose/`` directory) the real-row strategy samples; unset skips those tests."""
REAL_EPISODES: int = 6
"""Episodes the real-row strategy reads (12 hands): enough variety, quick to read."""
BATCH_SIZES: tuple[int, ...] = (1, 7, 64, 1025)
"""One frame, an odd batch, a typical batch, and more than a GPU chunk list and upstream's 1024-frame batch."""
DEVICES: tuple["Device", ...] = ("gpu", "cpu")
PCA_LIMITS: Float32[ndarray, "45"] = np.r_[np.full(12, 2.5), np.full(33, 1.0)].astype(np.float32)
"""Largest PCA finger coefficient per component the synthetic hands draw: 2.5 sigma on the first 12, 1 sigma on the rest."""


def needs(device: str) -> None:
    """Skip a GPU case on a machine without a GPU somafit can drive (the CPU cases need only the assets)."""
    from somafit import gpu_available

    if device == "gpu" and not gpu_available():
        pytest.skip("needs the GPU somafit was built for")


@cache
def fitter(device: "Device", side: "Side", fix_left_shapedirs: bool) -> "HandFitter":
    """dataforge's fitter (somafit on the pinned assets), one per device, side and shape fix per process."""
    from dataforge.soma_x_fit import HandFitter, mano_model

    return HandFitter(side, mano_model=mano_model(side), fix_left_shapedirs=fix_left_shapedirs, device=device)


@cache
def upstream_fitter(side: "Side", fix_left_shapedirs: bool) -> "UpstreamFitter":
    """The reference, one per side and shape fix per process."""
    from dataforge.apis.soma_x_bench import UpstreamFitter
    from dataforge.soma_x_fit import mano_model, soma_assets

    return UpstreamFitter(side, mano_model=mano_model(side), soma_assets=soma_assets(), fix_left_shapedirs=fix_left_shapedirs)


@cache
def mano(side: "Side", fix_left_shapedirs: bool) -> "ManoModel":
    """somafit's MANO model of one side and shape fix (simplecv's pickle), one per process."""
    from somafit import ManoModel

    from dataforge.soma_x_fit import mano_model

    return ManoModel.load(mano_model(side), side, fix_left_shapedirs=fix_left_shapedirs)


@dataclass(frozen=True, slots=True)
class Case:
    """One fit input: MANO hands of one shape as somafit takes them (rotations, world wrist), the same hands posed by
    simplecv (what upstream is handed), and the source's MANO joints (for the joint error)."""

    side: "Side"
    fix_left_shapedirs: bool
    betas: Float32[ndarray, "10"]
    rotations: Float32[ndarray, "n 16 3 3"]
    wrist: Float32[ndarray, "n 3"]
    vertices: Float32[ndarray, "n 778 3"]
    keypoints: Float32[ndarray, "n 21 3"]

    def __repr__(self) -> str:  # hypothesis prints failing examples; arrays of 1025 hands are noise
        return f"Case(side={self.side}, fix={self.fix_left_shapedirs}, frames={len(self.wrist)}, betas={np.round(self.betas, 3).tolist()})"


def band(device: "Device", case: Case) -> "BandReport":
    """dataforge's fitter on ``device`` against upstream on the same case."""
    from dataforge.apis.soma_x_bench import check

    fast: HandFitter = fitter(device, case.side, case.fix_left_shapedirs)
    new: Fitted = fast.fit(case.betas, case.rotations, case.wrist)
    ref: Fitted = upstream_fitter(case.side, case.fix_left_shapedirs).fit(case.betas, case.vertices, case.wrist)
    return check(fast, new, ref, case.keypoints)


def simplecv_pose(
    side: str, fix_left_shapedirs: bool, betas: Float32[ndarray, "10"], poses: Float32[ndarray, "n 48"], translations: Float32[ndarray, "n 3"], *, pca: bool
) -> tuple[Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
    """simplecv's MANO, metres (``pca``: 45 PCA coefficients and the mean pose; else axis-angle): the reference posing."""
    from simplecv.ops.mano.mano_np import MANOLayerNP

    layer = MANOLayerNP(side=side, betas=betas, use_pca=pca, fix_left_shapedirs=fix_left_shapedirs)  # type: ignore[arg-type]
    vertices, joints = layer(poses, translations)
    return vertices.astype(np.float32), joints.astype(np.float32)


def simplecv_rotations(side: str, fix_left_shapedirs: bool, betas: Float32[ndarray, "10"], poses: Float32[ndarray, "n 48"], *, pca: bool) -> Float32[ndarray, "n 16 3 3"]:
    """somafit's ``rotations`` from simplecv's pose vectors (``pca``: 45 PCA coefficients, expanded with the mean pose as
    ``MANOLayerNP`` does; else axis-angle), through simplecv's ``batch_rodrigues``."""
    from simplecv.ops.mano.mano_np import MANOLayerNP, batch_rodrigues

    if pca:
        layer = MANOLayerNP(side=side, betas=betas, use_pca=True, fix_left_shapedirs=fix_left_shapedirs)  # type: ignore[arg-type]
        fingers: Float32[ndarray, "n 45"] = layer.th_hands_mean + poses[:, 3:] @ layer.th_selected_comps
        poses = np.concatenate([poses[:, :3], fingers], axis=1).astype(np.float32)
    return batch_rodrigues(poses.reshape(-1, 3)).reshape(len(poses), 16, 3, 3).astype(np.float32)


def simplecv_pose_rotations(
    side: str, fix_left_shapedirs: bool, betas: Float32[ndarray, "10"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]
) -> tuple[Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
    """simplecv's MANO from somafit's convention (rotation matrices, world wrist): axis-angle through scipy, ``transl`` the
    wrist minus the rest wrist."""
    from scipy.spatial.transform import Rotation

    poses: Float32[ndarray, "n 48"] = Rotation.from_matrix(rotations.reshape(-1, 3, 3).astype(np.float64)).as_rotvec().reshape(-1, 48).astype(np.float32)
    rest_wrist: Float32[ndarray, "3"] = mano(side, fix_left_shapedirs).rest_joints(betas)[0]
    return simplecv_pose(side, fix_left_shapedirs, betas, poses, (wrist - rest_wrist).astype(np.float32), pca=False)


@cache
def real_hands() -> tuple["SourceHand", ...]:
    """The hands of the first ``REAL_EPISODES`` GSI pose layers (shape fix as recorded, True for GSI)."""
    from dataforge.datasets.gsi_robocap_hands import read_hands

    assert POSE_DIR is not None
    paths: list[Path] = sorted(POSE_DIR.glob("*.rrd"))[:REAL_EPISODES]
    return tuple(hand for path in paths for hand in read_hands(path) if len(hand.wrist))


@st.composite
def real_cases(draw: st.DrawFn) -> Case:
    """Real GSI rows: a hand, a random subset of its frames (batch sizes as above, with repeats past its length), and every
    joint rotation turned by Gaussian noise of up to 0.03 rad (1.7 deg) per axis (the wrist and keypoints stay as recorded)."""
    from scipy.spatial.transform import Rotation

    hands = real_hands()
    hand = hands[draw(st.integers(0, len(hands) - 1))]
    frames: int = draw(st.sampled_from(BATCH_SIZES))
    noise_rad: float = draw(st.floats(0.0, 0.03))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    rows: Int64[ndarray, "n"] = rng.choice(len(hand.wrist), size=frames, replace=frames > len(hand.wrist))
    turn: Float64[ndarray, "n 16 3 3"] = Rotation.from_rotvec(rng.normal(scale=noise_rad, size=(frames * 16, 3))).as_matrix().reshape(frames, 16, 3, 3)
    rotations: Float32[ndarray, "n 16 3 3"] = (hand.rotations[rows] @ turn).astype(np.float32)
    wrist: Float32[ndarray, "n 3"] = hand.wrist[rows]
    vertices, _ = simplecv_pose_rotations(hand.side, hand.fix_left_shapedirs, hand.betas, rotations, wrist)
    return Case(
        side=hand.side, fix_left_shapedirs=hand.fix_left_shapedirs, betas=hand.betas, rotations=rotations, wrist=wrist, vertices=vertices, keypoints=hand.keypoints[rows]
    )
