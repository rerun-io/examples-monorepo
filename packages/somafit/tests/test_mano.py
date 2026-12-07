"""somafit poses MANO on the device as upstream py-soma-x's MANO rig does: both sides, both shape fixes, full-pose (GSI)
and PCA (HO-Cap) inputs, random shapes, on every device, through ``pose_mano`` and through the fit itself."""

import numpy as np
import pytest
from helpers import DEVICES, PCA_LIMITS, fitter, needs, reference_pose, rotations_of
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from somafit import Device, Side

FLOAT32_NOISE_M: float = 1e-6
"""Largest coordinate difference to the reference, metres: float32 rounding of hands up to 1 m from the origin (a float32
ulp at 1 m is 1.2e-7 m; we measured up to 2.4e-7 m against simplecv's MANOLayerNP and 3.6e-7 m between it and py-soma-x)."""


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
@pytest.mark.parametrize("device", DEVICES)
@settings(deadline=None, max_examples=24, suppress_health_check=[HealthCheck.too_slow])
@given(
    side=st.sampled_from(["left", "right"]),
    fix=st.booleans(),
    pca=st.booleans(),
    frames=st.sampled_from([1, 7, 64, 300]),
    seed=st.integers(0, 2**32 - 1),
)
def test_the_device_poses_mano_as_upstream_does(device: Device, side: Side, fix: bool, pca: bool, frames: int, seed: int) -> None:
    """Full pose: the 16 rotations as matrices (GSI hands them over so). PCA: 45 coefficients expanded with the mean pose as
    simplecv does (HO-Cap's convention)."""
    from scipy.spatial.transform import Rotation

    needs(device)
    rng = np.random.default_rng(seed)
    betas = rng.uniform(-3.0, 3.0, size=10).astype(np.float32)
    orient = Rotation.random(frames, random_state=rng).as_rotvec().astype(np.float32)
    wrist = rng.uniform(-1.0, 1.0, size=(frames, 3)).astype(np.float32)
    fingers = (rng.uniform(-1.0, 1.0, size=(frames, 45)) * PCA_LIMITS if pca else rng.normal(scale=0.6, size=(frames, 45))).astype(np.float32)
    rotations = rotations_of(side, np.concatenate([orient, fingers], axis=1), pca=pca)
    want_vertices, want_joints = reference_pose(side, fix, betas, rotations, wrist)

    fast = fitter(device, side, fix)
    vertices, joints = fast.pose_mano(betas, rotations, wrist)
    assert np.abs(vertices - want_vertices).max() < FLOAT32_NOISE_M
    assert np.abs(joints - want_joints).max() < FLOAT32_NOISE_M
    assert np.abs(fast.fit(betas, rotations, wrist).mano_joints - want_joints).max() < FLOAT32_NOISE_M, "the fit poses with the same phase"


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_the_mano_model_refuses_another_joint_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    from assets import mano_model

    from somafit import ManoModel
    from somafit import mano as mano_module

    monkeypatch.setattr(mano_module, "MANO_PARENTS", (0,) * 16)
    with pytest.raises(ValueError, match="joint tree"):
        ManoModel.load(mano_model("right"), "right", fix_left_shapedirs=False)
