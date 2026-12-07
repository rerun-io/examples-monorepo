"""somafit's test helpers: fitters on the test assets, MANO hands posed by upstream py-soma-x (the reference), the band
check and the hypothesis strategies of the band.

somafit is imported inside the functions, as in conftest (pytest-beartype hooks in after conftest loads).
"""

import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from assets import mano_model, soma_assets
from hypothesis import strategies as st
from jaxtyping import Float32
from numpy import ndarray
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from soma.hand.mano import MANOLayer

    from somafit import Device, Fitted, HandFitter, ManoModel, Side
    from somafit._static_tables import TorchDevice
    from somafit.band import BandReport
    from somafit.upstream import UpstreamFitter

BATCH_SIZES: tuple[int, ...] = (1, 7, 64, 1025)
"""One frame, an odd batch, a typical batch, and more than a GPU chunk list and upstream's 1024-frame batch."""
DEVICES: tuple["Device", ...] = ("gpu", "cpu")
"""Every somafit device; ``needs`` skips the GPU on a machine without the one the extension was built for."""
UPSTREAM_DEVICE: "TorchDevice" = "cuda" if torch.cuda.is_available() else "cpu"
"""Where the reference fit runs: CUDA when there is one, else py-soma-x on the CPU torch."""
PCA_LIMITS: Float32[ndarray, "45"] = np.r_[np.full(12, 2.5), np.full(33, 1.0)].astype(np.float32)
"""Largest PCA finger coefficient per component the synthetic hands draw: 2.5 sigma on the first 12, 1 sigma on the rest."""


def needs(device: str) -> None:
    """Skip a GPU case on a machine without a GPU somafit can drive (the CPU cases need only the assets)."""
    from somafit import gpu_available

    if device == "gpu" and not gpu_available():
        pytest.skip("needs the GPU somafit was built for (NVIDIA on Linux, the Apple GPU on a Mac)")


@cache
def fitter(device: "Device", side: "Side", fix_left_shapedirs: bool) -> "HandFitter":
    """somafit's fitter on the test assets, one per device, side and shape fix per process."""
    from somafit import HandFitter

    return HandFitter(side, mano_model=mano_model(side), soma_assets=soma_assets(), fix_left_shapedirs=fix_left_shapedirs, device=device)


@cache
def upstream_fitter(side: "Side", fix_left_shapedirs: bool) -> "UpstreamFitter":
    """The reference fit, one per side and shape fix per process."""
    from somafit.upstream import UpstreamFitter

    return UpstreamFitter(side, mano_model=mano_model(side), soma_assets=soma_assets(), fix_left_shapedirs=fix_left_shapedirs, device=UPSTREAM_DEVICE)


@cache
def mano(side: "Side", fix_left_shapedirs: bool) -> "ManoModel":
    """somafit's MANO model of one side and shape fix, one per process."""
    from somafit import ManoModel

    return ManoModel.load(mano_model(side), side, fix_left_shapedirs=fix_left_shapedirs)


@cache
def _mano_root() -> tempfile.TemporaryDirectory[str]:
    """A py-soma-x data root holding the test MANO pickles (``<root>/MANO/MANO_<SIDE>.pkl``), removed at exit."""
    root = tempfile.TemporaryDirectory(prefix="somafit-mano-")
    (Path(root.name) / "MANO").mkdir()
    for side in ("left", "right"):
        (Path(root.name) / "MANO" / mano_model(side).name).symlink_to(mano_model(side))
    return root


@cache
def reference_layer(side: "Side", fix_left_shapedirs: bool) -> "MANOLayer":
    """Upstream py-soma-x's MANO rig (dense LBS on the CPU) of one side; x of the left model's shape directions mirrored
    under ``fix_left_shapedirs``, as ``somafit._static_tables.soma_layers`` does for SOMA-X's MANO identity."""
    from soma.hand.mano import MANOLayer

    layer = MANOLayer(_mano_root().name, side, mode="dense")
    if fix_left_shapedirs and side == "left":
        shapedirs = layer._shapedirs
        assert isinstance(shapedirs, torch.Tensor)
        shapedirs[:, 0, :] *= -1.0
    return layer


def reference_pose(
    side: "Side", fix_left_shapedirs: bool, betas: Float32[ndarray, "10"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]
) -> tuple[Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
    """MANO posed by py-soma-x from somafit's convention (rotation matrices, world wrist): the vertices, and MANO's 16 joints
    with simplecv's 5 tips in OpenPose order (``somafit.mano.SIMPLECV_TIPS``, ``OPENPOSE_ORDER``)."""
    from somafit.mano import OPENPOSE_ORDER, SIMPLECV_TIPS

    layer = reference_layer(side, fix_left_shapedirs)
    with torch.no_grad():
        layer.prepare_identity(torch.as_tensor(betas[None]))
        posed: dict[str, torch.Tensor] = layer.pose(torch.as_tensor(rotations), pose2rot=False, global_translation=torch.as_tensor(wrist))
    vertices: Float32[ndarray, "n 778 3"] = posed["vertices"].numpy().astype(np.float32)
    joints: Float32[ndarray, "n 21 3"] = np.concatenate([posed["joints"].numpy(), vertices[:, list(SIMPLECV_TIPS)]], axis=1)[:, list(OPENPOSE_ORDER)]
    return vertices, joints.astype(np.float32)


def rotations_of(side: "Side", poses: Float32[ndarray, "n 48"], *, pca: bool) -> Float32[ndarray, "n 16 3 3"]:
    """somafit's ``rotations`` from MANO pose vectors (``pca``: 45 PCA coefficients, expanded with the pickle's mean pose and
    components as simplecv's ``MANOLayerNP`` does; else axis-angle)."""
    if pca:
        layer = reference_layer(side, False)
        mean, components = layer.hands_mean, layer.hands_components
        assert isinstance(mean, torch.Tensor) and isinstance(components, torch.Tensor)
        fingers: Float32[ndarray, "n 45"] = mean.numpy() + poses[:, 3:] @ components.numpy()
        poses = np.concatenate([poses[:, :3], fingers], axis=1).astype(np.float32)
    return Rotation.from_rotvec(poses.reshape(-1, 3).astype(np.float64)).as_matrix().reshape(len(poses), 16, 3, 3).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Case:
    """One fit input: MANO hands of one shape as somafit takes them (rotations, world wrist), the same hands posed by
    py-soma-x (what upstream is handed), and their 21 MANO joints (for the joint error)."""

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
    """somafit on ``device`` against upstream on the same case."""
    from somafit.band import check

    fast: HandFitter = fitter(device, case.side, case.fix_left_shapedirs)
    new: Fitted = fast.fit(case.betas, case.rotations, case.wrist)
    ref: Fitted = upstream_fitter(case.side, case.fix_left_shapedirs).fit(case.betas, case.vertices, case.wrist)
    return check(fast, new, ref, case.keypoints)


def synthetic_case(side: "Side", fix_left_shapedirs: bool, frames: int, seed: int, amplitude: float = 1.0) -> Case:
    """MANO hands of one random shape in [-3, 3]: a random global orientation per frame, PCA finger poses up to 2.5 sigma on
    the first 12 components and 1 sigma on the rest (scaled by ``amplitude``), wrists within 1 m of the origin."""
    rng = np.random.default_rng(seed)
    betas: Float32[ndarray, "10"] = rng.uniform(-3.0, 3.0, size=10).astype(np.float32)
    orient: Float32[ndarray, "n 3"] = Rotation.random(frames, random_state=rng).as_rotvec().astype(np.float32)
    fingers: Float32[ndarray, "n 45"] = (rng.uniform(-1.0, 1.0, size=(frames, 45)) * PCA_LIMITS * amplitude).astype(np.float32)
    wrist: Float32[ndarray, "n 3"] = rng.uniform(-1.0, 1.0, size=(frames, 3)).astype(np.float32)
    rotations: Float32[ndarray, "n 16 3 3"] = rotations_of(side, np.concatenate([orient, fingers], axis=1), pca=True)
    vertices, joints = reference_pose(side, fix_left_shapedirs, betas, rotations, wrist)
    return Case(side=side, fix_left_shapedirs=fix_left_shapedirs, betas=betas, rotations=rotations, wrist=wrist, vertices=vertices, keypoints=joints)


@st.composite
def synthetic_cases(draw: st.DrawFn) -> Case:
    """``synthetic_case`` over both sides, both shape fixes, every batch size and a drawn finger amplitude in [0, 1]."""
    return synthetic_case(
        draw(st.sampled_from(["left", "right"])),
        draw(st.booleans()),
        draw(st.sampled_from(BATCH_SIZES)),
        draw(st.integers(0, 2**32 - 1)),
        draw(st.floats(0.0, 1.0)),
    )
