"""somafit's test helpers: fitters on the precomputed safetensors tables, MANO hands posed by upstream py-soma-x (the
reference), the band check and the hypothesis strategies of the band.

somafit is imported inside the functions, as in conftest (pytest-beartype hooks in after conftest loads).
"""

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from assets import mano_model, soma_assets, soma_tables
from hypothesis import strategies as st
from jaxtyping import Float32
from numpy import ndarray
from scipy.spatial.transform import Rotation
from upstream import reference_layer, reference_pose

if TYPE_CHECKING:
    from band import BandReport
    from upstream import TorchDevice, UpstreamFitter

    from somafit import Device, Fitted, HandFitter, HandTables, ManoModel, Side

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
def tables(side: "Side") -> "HandTables":
    """Precomputed SOMA-X tables of one side, loaded once per process."""
    from somafit import load_tables

    return load_tables(soma_tables(), side)


@cache
def fitter(device: "Device", side: "Side", fix_left_shapedirs: bool) -> "HandFitter":
    """somafit's fitter on the test assets, one per device, side and shape fix per process."""
    from somafit import HandFitter

    return HandFitter(tables(side), mano_model=mano_model(side), fix_left_shapedirs=fix_left_shapedirs, device=device)


@cache
def upstream_fitter(side: "Side", fix_left_shapedirs: bool) -> "UpstreamFitter":
    """The reference fit, one per side and shape fix per process."""
    from upstream import UpstreamFitter

    return UpstreamFitter(side, mano_model=mano_model(side), soma_assets=soma_assets(), fix_left_shapedirs=fix_left_shapedirs, device=UPSTREAM_DEVICE)


@cache
def mano(side: "Side", fix_left_shapedirs: bool) -> "ManoModel":
    """somafit's MANO model of one side and shape fix, one per process."""
    from somafit import ManoModel

    return ManoModel.load(mano_model(side), side, fix_left_shapedirs=fix_left_shapedirs)


def rotations_of(side: "Side", poses: Float32[ndarray, "n 48"], *, pca: bool) -> Float32[ndarray, "n 16 3 3"]:
    """somafit's ``rotations`` from MANO pose vectors."""
    if pca:
        layer = reference_layer(side, False)
        mean, components = layer.hands_mean, layer.hands_components
        assert isinstance(mean, torch.Tensor) and isinstance(components, torch.Tensor)
        fingers: Float32[ndarray, "n 45"] = mean.numpy() + poses[:, 3:] @ components.numpy()
        poses = np.concatenate([poses[:, :3], fingers], axis=1).astype(np.float32)
    return Rotation.from_rotvec(poses.reshape(-1, 3).astype(np.float64)).as_matrix().reshape(len(poses), 16, 3, 3).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Case:
    """One fit input: MANO hands of one shape as somafit takes them, posed vertices for upstream, and 21 MANO joints."""

    side: "Side"
    fix_left_shapedirs: bool
    betas: Float32[ndarray, "10"]
    rotations: Float32[ndarray, "n 16 3 3"]
    wrist: Float32[ndarray, "n 3"]
    vertices: Float32[ndarray, "n 778 3"]
    keypoints: Float32[ndarray, "n 21 3"]

    def __repr__(self) -> str:
        return f"Case(side={self.side}, fix={self.fix_left_shapedirs}, frames={len(self.wrist)}, betas={np.round(self.betas, 3).tolist()})"


def band(device: "Device", case: Case) -> "BandReport":
    """somafit on ``device`` against upstream on the same case."""
    from band import check

    fast: HandFitter = fitter(device, case.side, case.fix_left_shapedirs)
    new: Fitted = fast.fit(case.betas, case.rotations, case.wrist)
    ref: Fitted = upstream_fitter(case.side, case.fix_left_shapedirs).fit(case.betas, case.vertices, case.wrist)
    return check(fast, new, ref, case.keypoints)


def synthetic_case(side: "Side", fix_left_shapedirs: bool, frames: int, seed: int, amplitude: float = 1.0) -> Case:
    """MANO hands of one random shape in [-3, 3]."""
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
