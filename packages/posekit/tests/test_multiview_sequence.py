"""Unit tests for FORM-HOI-style multiview sequence MHR fitting."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from jaxtyping import Bool, Float32
from numpy import ndarray
from scipy.spatial.transform import Rotation
from torch import Tensor

from posekit.ops.multiview_body.losses import (
    MHR70_ANATOMICAL_GROUPS,
    GemanMcClureReprojectionLoss,
    SequenceTemporalLoss,
    geman_mcclure,
    mhr70_anatomical_weights,
)
from posekit.ops.multiview_body.occlusion import (
    compute_observation_weights,
    crop_edge_falloff,
    mask_visibility_weights,
    mesh_self_occlusion_weights,
)
from posekit.ops.multiview_body.sequence_optimizer import (
    BODY_LOWER_BODY_INDICES,
    MultiviewSequenceOptimizer,
    SequenceObservations,
    SequenceOptimizerConfig,
    body_pose_continuous_to_params,
    body_pose_params_to_continuous,
    evaluate_sequence_meshes,
    initialize_sequence_world,
    rot6d_to_rotmat,
    rotmat_to_rot6d,
)


class _SyntheticMhrHead:
    """Lightweight differentiable MhrBodyModel stub for unit tests (pure Torch, fast on CPU)."""

    def __init__(self, device: torch.device) -> None:
        rng = torch.Generator(device="cpu").manual_seed(17)
        # Base 70 keypoints arranged around pelvis pivot (0, 0.923987, 0) in metres.
        base: Float32[Tensor, "70 3"] = torch.randn(70, 3, generator=rng) * 0.35
        base[:, 1] += 0.923987
        self.base_kpts: Float32[Tensor, "70 3"] = base.to(device)
        # Linear bases coupling shape (45), scale (28), body_pose (133), and hand_pose (108) to 70 keypoints.
        self.w_shape: Float32[Tensor, "45 70 3"] = (torch.randn(45, 70, 3, generator=rng) * 0.015).to(device)
        self.w_scale: Float32[Tensor, "28 70 3"] = (torch.randn(28, 70, 3, generator=rng) * 0.015).to(device)
        self.w_body: Float32[Tensor, "133 70 3"] = torch.zeros(133, 70, 3, device=device)
        # Active body DOFs drive body/arm keypoints (0..20, 63..69).
        self.w_body[:30, :21, :] = (torch.randn(30, 21, 3, generator=rng) * 0.04).to(device)
        self.w_body[:30, 63:, :] = (torch.randn(30, 7, 3, generator=rng) * 0.04).to(device)
        # Hand PCA (108) drives hand keypoints (21..62).
        self.w_hand: Float32[Tensor, "108 70 3"] = torch.zeros(108, 70, 3, device=device)
        self.w_hand[:, 21:63, :] = (torch.randn(108, 42, 3, generator=rng) * 0.015).to(device)

    def mhr_forward(
        self,
        global_trans: Tensor,
        global_rot: Tensor,
        body_pose_params: Tensor,
        hand_pose_params: Tensor | None,
        scale_params: Tensor,
        shape_params: Tensor,
        expr_params: Tensor | None = None,
        return_keypoints: bool = False,
        do_pcblend: bool = True,
        return_joint_coords: bool = False,
        return_model_params: bool = False,
        return_joint_rotations: bool = False,
        scale_offsets: Tensor | None = None,
        vertex_offsets: Tensor | None = None,
        *,
        keypoints_only: bool = False,
    ) -> Tensor | tuple[Tensor, ...]:
        del global_trans, global_rot, expr_params, do_pcblend, return_joint_coords, return_model_params
        del return_joint_rotations, scale_offsets, vertex_offsets, keypoints_only
        batch: int = int(body_pose_params.shape[0])
        kpts: Tensor = (
            self.base_kpts[None].expand(batch, -1, -1)
            + torch.einsum("bi,ijk->bjk", shape_params, self.w_shape)
            + torch.einsum("bi,ijk->bjk", scale_params, self.w_scale)
            + torch.einsum("bi,ijk->bjk", body_pose_params, self.w_body)
        )
        if hand_pose_params is not None:
            kpts = kpts + torch.einsum("bi,ijk->bjk", hand_pose_params, self.w_hand)
        verts: Tensor = kpts
        if return_keypoints:
            return (verts, kpts)
        return verts


def _synthetic_cameras() -> tuple[Float32[ndarray, "3 3 3"], Float32[ndarray, "3 4 4"], Float32[ndarray, "3 3 4"]]:
    """Three static cameras around a tabletop target at (0, 0, 1.0)."""
    K: Float32[ndarray, "3 3"] = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    intrinsics: Float32[ndarray, "3 3 3"] = np.stack([K, K, K], axis=0)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cam_positions = [
        np.array([0.0, -2.5, 1.3], dtype=np.float64),
        np.array([-2.2, -1.2, 1.3], dtype=np.float64),
        np.array([2.2, -1.2, 1.3], dtype=np.float64),
    ]
    world_T_cams: list[Float32[ndarray, "4 4"]] = []
    proj_mats: list[Float32[ndarray, "3 4"]] = []
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for pos in cam_positions:
        z_cam = target - pos
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, world_up)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        world_R_cam = np.column_stack([x_cam, y_cam, z_cam])
        world_T_cam = np.eye(4, dtype=np.float64)
        world_T_cam[:3, :3] = world_R_cam
        world_T_cam[:3, 3] = pos
        cam_T_world = np.linalg.inv(world_T_cam)
        world_T_cams.append(world_T_cam.astype(np.float32))
        proj_mats.append((K @ cam_T_world[:3, :]).astype(np.float32))
    return intrinsics, np.stack(world_T_cams, axis=0), np.stack(proj_mats, axis=0)


def test_geman_mcclure_is_bounded_and_redescending() -> None:
    sigma = 10.0
    zero = torch.zeros(1, 2)
    at_sigma = torch.tensor([[sigma, 0.0]], requires_grad=True)
    outlier = torch.tensor([[10.0 * sigma, 0.0]], requires_grad=True)

    assert float(geman_mcclure(zero, sigma).item()) == pytest.approx(0.0, abs=1e-7)
    loss_sigma = geman_mcclure(at_sigma, sigma)
    loss_outlier = geman_mcclure(outlier, sigma)
    assert float(loss_sigma.item()) == pytest.approx(0.5, abs=1e-6)
    assert 0.98 < float(loss_outlier.item()) < 1.0

    grad_sigma = torch.autograd.grad(loss_sigma.sum(), at_sigma)[0].norm().item()
    grad_outlier = torch.autograd.grad(loss_outlier.sum(), outlier)[0].norm().item()
    assert grad_outlier < 0.05 * grad_sigma


def test_mhr70_anatomical_weights_balance_five_groups() -> None:
    weights: Float32[Tensor, "70"] = mhr70_anatomical_weights()
    assert weights.shape == (70,)
    covered: list[int] = [idx for indices in MHR70_ANATOMICAL_GROUPS.values() for idx in indices]
    assert sorted(covered) == list(range(70))
    group_totals: list[float] = [float(weights[list(indices)].sum().item()) for indices in MHR70_ANATOMICAL_GROUPS.values()]
    for total in group_totals:
        assert total == pytest.approx(group_totals[0], rel=1e-5)


def test_geman_mcclure_reprojection_respects_weights_and_temporal_loss() -> None:
    loss_fn = GemanMcClureReprojectionLoss(sigma_px=15.0)
    proj = torch.zeros(2, 3, 70, 2, requires_grad=True)
    target = torch.zeros(2, 3, 70, 2)
    target[0, 0, :, 0] = 500.0  # huge outlier on view 0, frame 0
    weights = torch.ones(2, 3, 70)
    weights[0, 0, :] = 0.0  # masked out
    val = loss_fn(proj, target, weights)
    assert float(val.item()) == pytest.approx(0.0, abs=1e-7)

    temp_fn = SequenceTemporalLoss()
    const_z = torch.ones(5, 16)
    assert float(temp_fn(const_z).item()) == pytest.approx(0.0, abs=1e-7)
    step_z = torch.arange(5, dtype=torch.float32)[:, None].expand(5, 16)
    assert float(temp_fn(step_z).item()) == pytest.approx(1.0, abs=1e-6)


def test_occlusion_weights_mask_edge_and_self_occlusion() -> None:
    uv = np.array([[5.0, 240.0], [320.0, 240.0], [700.0, 240.0]], dtype=np.float32)
    edge = crop_edge_falloff(uv, (640, 480), margin_px=20.0)
    assert float(edge[0]) == pytest.approx(0.25, abs=1e-5)
    assert float(edge[1]) == pytest.approx(1.0, abs=1e-5)
    assert float(edge[2]) == pytest.approx(0.0, abs=1e-5)

    mask: Bool[ndarray, "480 640"] = np.zeros((480, 640), dtype=bool)
    mask[200:280, 280:360] = True
    m_w = mask_visibility_weights(uv, mask, outside_weight=0.05)
    assert float(m_w[0]) == pytest.approx(0.05, abs=1e-6)
    assert float(m_w[1]) == pytest.approx(1.0, abs=1e-6)
    assert float(m_w[2]) == pytest.approx(0.0, abs=1e-6)

    K = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    # Dense patch of front mesh vertices at z=2.0m centered at optical axis.
    xs, ys = np.meshgrid(np.linspace(-0.2, 0.2, 25), np.linspace(-0.2, 0.2, 25))
    verts = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 2.0)], axis=-1).astype(np.float32)
    # Keypoint 0 in front (1.98m), keypoint 1 occluded behind surface (2.30m).
    kpts_cam = np.array([[0.0, 0.0, 1.98], [0.0, 0.0, 2.30]], dtype=np.float32)
    occ = mesh_self_occlusion_weights(kpts_cam, verts, K, (640, 480), depth_margin_m=0.08, occluded_weight=0.15)
    assert float(occ[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(occ[1]) == pytest.approx(0.15, abs=1e-6)

    combined = compute_observation_weights(
        uv_per_view=np.stack([uv, uv], axis=0)[:, None],
        keypoints_3d_cam=np.zeros((2, 1, 3, 3), dtype=np.float32) + np.array([0.0, 0.0, 2.0], dtype=np.float32),
        valid=np.array([[True], [False]], dtype=bool),
        image_wh=(640, 480),
        intrinsics=np.stack([K, K], axis=0),
        masks=np.stack([mask, mask], axis=0)[:, None],
        vertices_cam=None,
    )
    assert combined.shape == (2, 1, 3)
    assert float(combined[1].max()) == 0.0
    assert float(combined[0, 0, 1]) == pytest.approx(1.0, abs=1e-5)


def test_continuous_body_pose_roundtrip_and_compact_pose_parity() -> None:
    torch.manual_seed(3)
    params = torch.randn(6, 133) * 0.4
    cont = body_pose_params_to_continuous(params)
    assert cont.shape == (6, 260)
    recovered = body_pose_continuous_to_params(cont)
    torch.testing.assert_close(recovered, params, atol=1e-5, rtol=1e-5)

    # Rotation 6D round-trip.
    mats = torch.from_numpy(Rotation.random(8, random_state=4).as_matrix().astype(np.float32))
    torch.testing.assert_close(rot6d_to_rotmat(rotmat_to_rot6d(mats)), mats, atol=1e-5, rtol=1e-5)

    sam_3d_body = pytest.importorskip("sam_3d_body", reason="requires posekit-body environment")
    del sam_3d_body
    from posekit.models.sam3d_body_geometry import CompactPose

    compact = CompactPose("body", torch.device("cpu"))
    torch.testing.assert_close(body_pose_continuous_to_params(cont), compact(cont), atol=1e-5, rtol=1e-5)


def test_world_init_averages_rotations_and_applies_hysteresis_on_disagreement() -> None:
    _, world_T_cams, _ = _synthetic_cameras()
    n_views, n_frames = 3, 25
    pivot = np.array([0.0, 0.923987, 0.0], dtype=np.float32)
    flip = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

    true_R = Rotation.from_euler("xyz", [0.2, -0.3, 0.8]).as_matrix().astype(np.float32)
    true_p = np.array([0.1, 0.05, 1.0], dtype=np.float32)

    global_rot = np.zeros((n_views, n_frames, 3), dtype=np.float32)
    trans_cam = np.zeros((n_views, n_frames, 3), dtype=np.float32)
    body_pose = np.zeros((n_views, n_frames, 133), dtype=np.float32)
    hand_pose = np.zeros((n_views, n_frames, 108), dtype=np.float32)
    kpts_3d_cam = np.zeros((n_views, n_frames, 70, 3), dtype=np.float32)
    world_kpts = np.tile(true_p, (70, 1)).astype(np.float32)

    for v in range(n_views):
        w_R_c = world_T_cams[v, :3, :3]
        w_t_c = world_T_cams[v, :3, 3]
        c_R_w = w_R_c.T
        R_mhr = flip @ c_R_w @ true_R
        euler_xyz = Rotation.from_matrix(R_mhr).as_euler("xyz").astype(np.float32)
        t_c = c_R_w @ (true_p - w_t_c) - flip @ pivot
        global_rot[v, :] = euler_xyz
        trans_cam[v, :] = t_c
        # 1-DoF angle near +/- pi to test circular averaging (index 1 is 1-DoF).
        body_pose[v, :, 1] = np.pi - 0.05 if v < 2 else -np.pi + 0.05
        kpts_3d_cam[v, :] = (world_kpts - w_t_c) @ w_R_c

    # Create disagreement on frames 5..24: view 2 shifts by +0.8m on frames 5..14 (views 0 & 1 agree);
    # then on frames 15..24 view 0 shifts by +0.8m (views 1 & 2 agree) — hysteresis should switch after 10 frames.
    kpts_3d_cam[2, 5:15] += np.array([0.8, 0.0, 0.0], dtype=np.float32)
    kpts_3d_cam[0, 15:25] += np.array([0.8, 0.0, 0.0], dtype=np.float32)

    obs = SequenceObservations(
        keypoints_2d=np.zeros((n_views, n_frames, 70, 2), dtype=np.float32),
        keypoints_3d_cam=kpts_3d_cam,
        global_rot=global_rot,
        body_pose=body_pose,
        hand_pose=hand_pose,
        scale=np.zeros((n_views, n_frames, 28), dtype=np.float32),
        shape=np.zeros((n_views, n_frames, 45), dtype=np.float32),
        translation_cam=trans_cam,
        valid=np.ones((n_views, n_frames), dtype=bool),
        weights=np.ones((n_views, n_frames, 70), dtype=np.float32),
    )
    init = initialize_sequence_world(obs, world_T_cams, SequenceOptimizerConfig(hysteresis_frames=10))

    # Frames 0..4 agree -> world average recovers true_R, true_p, and circular 1-DoF angle near pi.
    assert np.all(init.selected_view[:5] == -1)
    R_init_0 = rot6d_to_rotmat(torch.from_numpy(init.world_rot_6d[:1])).numpy()[0]
    np.testing.assert_allclose(R_init_0, true_R, atol=1e-4)
    np.testing.assert_allclose(init.world_trans[0], true_p, atol=1e-4)
    body_0 = body_pose_continuous_to_params(torch.from_numpy(init.body_pose_cont[:1])).numpy()[0]
    assert abs(abs(float(body_0[1])) - np.pi) < 0.06
    # Disagreement frames pick an agreeing view (not the shifted outlier).
    assert np.all(init.selected_view[5:15] != 2)
    assert init.selected_view[24] in (1, 2)


def test_sequence_optimizer_recovers_shared_shape_hands_and_rejects_outliers() -> None:
    torch.manual_seed(9)
    rng = np.random.default_rng(9)
    device = torch.device("cpu")
    head = _SyntheticMhrHead(device)
    _, world_T_cams, proj_mats = _synthetic_cameras()
    n_views, n_frames = 3, 72  # > 64-frame chunk size
    pivot = torch.tensor([0.0, 0.923987, 0.0], dtype=torch.float32)

    # Ground-truth smooth trajectory with shared shape/scale and moving hands.
    t_grid = torch.linspace(0.0, 1.0, n_frames)
    true_shape = torch.randn(45) * 0.4
    true_scale = torch.randn(28) * 0.3
    true_trans = torch.stack([0.15 * torch.sin(2.0 * np.pi * t_grid), 0.1 * torch.cos(2.0 * np.pi * t_grid), torch.full_like(t_grid, 1.0)], dim=-1)
    true_euler = torch.stack([0.15 * torch.sin(t_grid), 0.2 * torch.cos(t_grid), 0.3 * t_grid], dim=-1)
    true_R = torch.from_numpy(Rotation.from_euler("xyz", true_euler.numpy()).as_matrix().astype(np.float32))
    true_body = torch.zeros(n_frames, 133)
    true_body[:, :12] = 0.25 * torch.sin(2.0 * np.pi * t_grid[:, None] + torch.linspace(0.0, 1.5, 12)[None, :])
    true_hand = torch.zeros(n_frames, 108)
    true_hand[:, :16] = 0.35 * torch.cos(2.0 * np.pi * t_grid[:, None] + torch.linspace(0.0, 2.0, 16)[None, :])

    with torch.no_grad():
        local_kpts = head.mhr_forward(
            torch.zeros(n_frames, 3),
            torch.zeros(n_frames, 3),
            true_body,
            true_hand,
            true_scale[None].expand(n_frames, -1),
            true_shape[None].expand(n_frames, -1),
            return_keypoints=True,
        )[1]
        world_kpts = torch.einsum("tij,tkj->tki", true_R, local_kpts - pivot[None, None]) + true_trans[:, None]

    # Project into 3 cameras and add per-view initialization noise + wild outlier on view 2 for 15 frames.
    ones = torch.ones(n_frames, 70, 1)
    world_hom = torch.cat([world_kpts, ones], dim=-1).numpy()
    uv = np.zeros((n_views, n_frames, 70, 2), dtype=np.float32)
    kpts_cam = np.zeros((n_views, n_frames, 70, 3), dtype=np.float32)
    global_rot = np.zeros((n_views, n_frames, 3), dtype=np.float32)
    trans_cam = np.zeros((n_views, n_frames, 3), dtype=np.float32)
    flip = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    for v in range(n_views):
        P = proj_mats[v]
        uv_h = np.einsum("ij,tkj->tki", P, world_hom)
        uv[v] = uv_h[..., :2] / uv_h[..., 2:3]
        w_R_c = world_T_cams[v, :3, :3]
        w_t_c = world_T_cams[v, :3, 3]
        kpts_cam[v] = (world_kpts.numpy() - w_t_c) @ w_R_c
        for t in range(n_frames):
            R_mhr = flip @ w_R_c.T @ true_R[t].numpy()
            global_rot[v, t] = Rotation.from_matrix(R_mhr).as_euler("xyz") + rng.normal(0, 0.05, size=3)
            trans_cam[v, t] = w_R_c.T @ (true_trans[t].numpy() - w_t_c) - flip @ pivot.numpy() + rng.normal(0, 0.04, size=3)

    clean_uv = uv.copy()
    uv[2, 10:25, 21:63] += 250.0  # gross outlier on view 2 hands

    obs = SequenceObservations(
        keypoints_2d=uv,
        keypoints_3d_cam=kpts_cam,
        global_rot=global_rot,
        body_pose=np.broadcast_to(true_body.numpy()[None], (n_views, n_frames, 133)).copy() + rng.normal(0, 0.08, (n_views, n_frames, 133)).astype(np.float32),
        hand_pose=np.zeros((n_views, n_frames, 108), dtype=np.float32),  # start hands at zero to prove hands optimize!
        scale=np.zeros((n_views, n_frames, 28), dtype=np.float32),
        shape=np.zeros((n_views, n_frames, 45), dtype=np.float32),
        translation_cam=trans_cam,
        valid=np.ones((n_views, n_frames), dtype=bool),
        weights=np.ones((n_views, n_frames, 70), dtype=np.float32),
    )
    cfg = SequenceOptimizerConfig(
        num_iterations=80,
        learning_rate=0.04,
        final_learning_rate=0.005,
        chunk_size=32,
        geman_mcclure_sigma_px=15.0,
        lambda_temp=2.0,
        lambda_accel=0.0,
        lambda_shape_prior=1e-4,
        lambda_hand_prior=1e-4,
    )
    optimizer = MultiviewSequenceOptimizer(
        projection_matrices=proj_mats,
        world_T_cams=world_T_cams,
        mhr_head=head,
        config=cfg,
        device="cpu",
    )
    result = optimizer.optimize(obs)

    assert result.loss_history[-1] < result.loss_history[0] * 0.1
    assert result.shape.shape == (45,)
    assert result.scale.shape == (28,)
    # Hands started at zero and must optimize to track the moving 3D hand keypoints, even on outlier frames 10..24.
    assert float(np.std(result.hand_pose, axis=0).max()) > 0.05
    hand_err_m = np.linalg.norm(result.keypoints_3d_world[:, 21:63] - world_kpts.numpy()[:, 21:63], axis=-1)
    assert float(np.median(hand_err_m)) < 0.015
    assert float(np.median(hand_err_m[10:25])) < 0.02

    # Check clean reprojection error (excluding injected outlier cells) drops below 2 px.
    fitted_hom = np.concatenate([result.keypoints_3d_world, np.ones((n_frames, 70, 1), dtype=np.float32)], axis=-1)
    errs: list[ndarray] = []
    for v in range(n_views):
        proj_h = np.einsum("ij,tkj->tki", proj_mats[v], fitted_hom)
        proj_uv = proj_h[..., :2] / proj_h[..., 2:3]
        errs.append(np.linalg.norm(proj_uv - clean_uv[v], axis=-1))
    median_err_px = float(np.median(np.stack(errs, axis=0)))
    assert median_err_px < 2.0

    # Verify mesh evaluation matches fitted world keypoints on the synthetic head.
    meshes = evaluate_sequence_meshes(result, head, device="cpu", chunk_size=32)
    assert meshes.shape == (n_frames, 70, 3)
    np.testing.assert_allclose(meshes, result.keypoints_3d_world, atol=1e-5)

    # Verify freeze_lower_body keeps lower-body DOFs unchanged from initialization.
    cfg_frozen = SequenceOptimizerConfig(
        num_iterations=10,
        learning_rate=0.04,
        chunk_size=32,
        freeze_lower_body=True,
    )
    init = initialize_sequence_world(obs, world_T_cams, cfg_frozen)
    init_body = body_pose_continuous_to_params(torch.from_numpy(init.body_pose_cont)).numpy()
    res_frozen = MultiviewSequenceOptimizer(proj_mats, world_T_cams, head, config=cfg_frozen, device="cpu").optimize(obs, init=init)
    np.testing.assert_allclose(
        res_frozen.body_pose[:, list(BODY_LOWER_BODY_INDICES)],
        init_body[:, list(BODY_LOWER_BODY_INDICES)],
        atol=1e-5,
    )
