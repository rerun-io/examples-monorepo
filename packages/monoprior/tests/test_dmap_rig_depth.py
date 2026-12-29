"""Synthetic-scene and contract tests for DMapRigDepthPredictor (CPU-runnable via dsolve)."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from jaxtyping import Float32, Float64, UInt8
from numpy import ndarray
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters

pytest.importorskip("dmap", reason="DMap is installed only in the monoprior environments")

from dmap.ba import DenseSolver, FrontEndOutput, frozen_preset  # noqa: E402
from dmap.depth.bank import FrozenBank  # noqa: E402
from dmap.depth.blend import BlendResult  # noqa: E402
from dmap.depth.frozen import FrozenSolve  # noqa: E402
from dmap.depth.fusion import FusionResult  # noqa: E402
from dmap.depth.stage import DensePrepResult  # noqa: E402
from dsolve.geometry import se3_rows_from_matrix  # noqa: E402

from monopriors.models.rig_depth import (  # noqa: E402
    BaseRigDepthPredictorConfig,
    DMapRigConfig,
    rig_depth_predictor_defaults,
    unit_rays,
)
from monopriors.models.rig_depth.dmap_rig import (  # noqa: E402
    DMapRigDepthPredictor,
    build_solved_cameras,
    pinhole_intrinsics_from_rays,
    scale_from_camera_centers,
    sigma_to_confidence,
    solve_frozen_rig_depth,
)


def _synthetic_pinhole_rig(
    *,
    width: int = 80,
    height: int = 64,
    fx: float = 60.0,
    fy: float = 62.0,
    xs_m: tuple[float, ...] = (0.0, 0.4, 0.8),
) -> tuple[Float32[ndarray, "s h w 3"], Float64[ndarray, "s 3 3"], Float64[ndarray, "s 4 4"]]:
    """Build a synthetic calibrated pinhole rig along +X looking down +Z."""
    rays_list: list[Float32[ndarray, "h w 3"]] = []
    ks_list: list[Float64[ndarray, "3 3"]] = []
    poses_list: list[Float64[ndarray, "4 4"]] = []
    for index, x_m in enumerate(xs_m):
        world_T_cam: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
        world_T_cam[0, 3] = x_m
        intri = Intrinsics(
            camera_conventions="RDF",
            fl_x=fx + index,
            fl_y=fy + index,
            cx=width * 0.5 + index * 0.5,
            cy=height * 0.5 - index * 0.5,
            width=width,
            height=height,
        )
        extri = Extrinsics(world_R_cam=world_T_cam[:3, :3], world_t_cam=world_T_cam[:3, 3])
        cam = PinholeParameters(name=f"cam_{index}", intrinsics=intri, extrinsics=extri)
        rays_list.append(unit_rays(cam))
        ks_list.append(np.asarray(intri.k_matrix, dtype=np.float64))
        poses_list.append(world_T_cam)
    return np.stack(rays_list), np.stack(ks_list), np.stack(poses_list)


def test_dmap_rig_registered_in_predictor_defaults() -> None:
    assert "dmap" in rig_depth_predictor_defaults
    cfg: BaseRigDepthPredictorConfig = rig_depth_predictor_defaults["dmap"]
    assert isinstance(cfg, DMapRigConfig)


def test_pinhole_intrinsics_recovered_exactly_from_unit_rays() -> None:
    rays, expected_k, _ = _synthetic_pinhole_rig(width=80, height=64, fx=58.0, fy=61.0)

    recovered: Float64[ndarray, "s 3 3"] = pinhole_intrinsics_from_rays(rays)

    np.testing.assert_allclose(recovered, expected_k, atol=1e-3, rtol=1e-4)


def test_pinhole_intrinsics_rejects_distorted_ray_field() -> None:
    rays, _, _ = _synthetic_pinhole_rig(width=80, height=64)
    # Apply strong radial distortion to normalized ray coordinates.
    x: Float32[ndarray, "s h w"] = rays[..., 0] / rays[..., 2]
    y: Float32[ndarray, "s h w"] = rays[..., 1] / rays[..., 2]
    r2: Float32[ndarray, "s h w"] = x * x + y * y
    distorted: Float32[ndarray, "s h w 3"] = np.stack([x * (1.0 + 0.5 * r2), y * (1.0 + 0.5 * r2), np.ones_like(x)], axis=-1)
    distorted /= np.linalg.norm(distorted, axis=-1, keepdims=True)

    with pytest.raises(ValueError, match="pinhole|distortion"):
        pinhole_intrinsics_from_rays(distorted.astype(np.float32))


def test_scale_from_camera_centers_recovers_scale_and_rejects_outlier_camera() -> None:
    """Pairwise median baseline ratio recovers true metric scale even with one misplaced predicted camera."""
    fixed: Float64[ndarray, "5 4 4"] = np.tile(np.eye(4, dtype=np.float64), (5, 1, 1))
    fixed[:, 0, 3] = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    true_scale: float = 2.5
    pred: Float64[ndarray, "5 4 4"] = fixed.copy()
    pred[:, :3, 3] = fixed[:, :3, 3] / true_scale
    # Corrupt camera 4 completely (outlier).
    pred[4, :3, 3] = np.array([10.0, -7.0, 3.0])

    scale: float = scale_from_camera_centers(fixed, pred)

    assert scale == pytest.approx(true_scale, rel=1e-6)


def test_scale_from_camera_centers_refuses_coincident_cameras() -> None:
    coincident: Float64[ndarray, "2 4 4"] = np.tile(np.eye(4, dtype=np.float64), (2, 1, 1))
    with pytest.raises(ValueError, match="baseline|distinct"):
        scale_from_camera_centers(coincident, coincident)


def test_sigma_to_confidence_is_monotonic_positive_and_zero_on_invalid() -> None:
    depth: Float32[torch.Tensor, "1 1 4"] = torch.tensor([[[2.0, 2.0, 0.0, float("nan")]]], dtype=torch.float32)
    sigma: Float32[torch.Tensor, "1 1 4"] = torch.tensor([[[0.01, 0.10, 0.01, float("inf")]]], dtype=torch.float32)

    conf: Float32[torch.Tensor, "1 1 4"] = sigma_to_confidence(sigma, depth)

    assert float(conf[0, 0, 0]) > float(conf[0, 0, 1]) > 0.0
    assert float(conf[0, 0, 2]) == 0.0
    assert float(conf[0, 0, 3]) == 0.0


class _PassthroughCpuFuser:
    """CPU-only stand-in for DepthFuser (whose Triton kernels require CUDA) used to test the full frozen-solve + blend chain."""

    def __call__(self, blend: BlendResult) -> FusionResult:
        depths = blend.depths
        sigma = blend.sigma_pct / 100.0
        n_views = depths.shape[0]
        zeros_b = torch.zeros_like(depths, dtype=torch.bool)
        support = (torch.isfinite(depths) & (depths > 0)).to(torch.int32)
        return FusionResult(
            depths=depths,
            sigma=sigma,
            sigma_pct=blend.sigma_pct,
            n_support=support,
            rescue_need=zeros_b,
            rescue_found=zeros_b,
            rescue_took=zeros_b,
            capped=zeros_b,
            overlap=torch.zeros((n_views, n_views), dtype=torch.float32),
            timings={},
            n_violation=None,
        )


def test_solve_frozen_rig_depth_recovers_known_depth_on_synthetic_cpu_scene(tmp_path) -> None:
    """End-to-end upstream solve_frozen -> SigmaCalibrator -> PerViewPriorScaler -> DepthBlender on synthetic cameras."""
    img_w, img_h = 80, 64
    grid_h, grid_w = 16, 20
    rays, ks, fixed_poses = _synthetic_pinhole_rig(width=img_w, height=img_h, fx=60.0, fy=60.0, xs_m=(0.0, 0.4, 0.8))
    num_views: int = len(fixed_poses)

    # Non-trivial sloped 3D plane Z(x_w) = 2.0 + 0.3 * x_w (in metres) so calibration + depth are well conditioned.
    ys, xs = np.meshgrid(np.arange(grid_h) + 0.5, np.arange(grid_w) + 0.5, indexing="ij")
    u_src = xs * img_w / grid_w
    v_src = ys * img_h / grid_h
    true_depths: Float32[ndarray, "3 16 20"] = np.empty((num_views, grid_h, grid_w), dtype=np.float32)
    for v in range(num_views):
        fx, cx = ks[v, 0, 0], ks[v, 0, 2]
        rx = (u_src - cx) / fx
        # Z = 2.0 + 0.3 * (fixed_x + rx * Z) => Z * (1 - 0.3 * rx) = 2.0 + 0.3 * fixed_x
        true_depths[v] = ((2.0 + 0.3 * fixed_poses[v, 0, 3]) / (1.0 - 0.3 * rx)).astype(np.float32)

    edges = np.array([[i, j] for i in range(num_views) for j in range(num_views) if i != j], dtype=np.int64)
    warp = np.zeros((len(edges), grid_h, grid_w, 2), dtype=np.float32)
    cert = np.zeros((len(edges), grid_h, grid_w), dtype=np.float32)
    for e_idx, (src, tgt) in enumerate(edges):
        fx_s, fy_s, cx_s, cy_s = ks[src, 0, 0], ks[src, 1, 1], ks[src, 0, 2], ks[src, 1, 2]
        fx_t, fy_t, cx_t, cy_t = ks[tgt, 0, 0], ks[tgt, 1, 1], ks[tgt, 0, 2], ks[tgt, 1, 2]
        z_s = true_depths[src].astype(np.float64)
        x_w = (u_src - cx_s) / fx_s * z_s + fixed_poses[src, 0, 3]
        y_w = (v_src - cy_s) / fy_s * z_s + fixed_poses[src, 1, 3]
        x_t = x_w - fixed_poses[tgt, 0, 3]
        y_t = y_w - fixed_poses[tgt, 1, 3]
        u_t = fx_t * x_t / z_s + cx_t
        v_t = fy_t * y_t / z_s + cy_t
        warp[e_idx, ..., 0] = 2.0 * u_t / img_w - 1.0
        warp[e_idx, ..., 1] = 2.0 * v_t / img_h - 1.0
        inside = (u_t >= 0) & (u_t < img_w) & (v_t >= 0) & (v_t < img_h)
        cert[e_idx] = np.where(inside, 0.95, 0.0)

    # LoopMap gives wrong arbitrary scale (0.5x) + slight spatial distortion on depth prior.
    pred_scale: float = 2.0
    init_poses: Float64[ndarray, "3 4 4"] = fixed_poses.copy()
    init_poses[:, :3, 3] /= pred_scale
    loopmap_depth: Float32[ndarray, "3 16 20"] = (true_depths / pred_scale * 0.85).astype(np.float32)

    names = tuple(f"{i:06d}.bmp" for i in range(num_views))
    size_wh = np.tile(np.array([[img_w, img_h]], dtype=np.float64), (num_views, 1))
    output = FrontEndOutput(
        names=names,
        store_hw=(grid_h, grid_w),
        edges=edges,
        warp=warp,
        certainty=cert,
        depth=loopmap_depth,
        depth_conf=np.ones_like(loopmap_depth),
        map_names=names,
        image_size_wh=size_wh.astype(np.int64),
        crop_ltwh=np.concatenate([np.zeros((num_views, 2), dtype=np.int64), size_wh.astype(np.int64)], axis=1),
        sparse_dir=tmp_path,
        gate=(edges[:, 0], edges[:, 1]),
        rs_omega=None,
        codec_floor=None,
        store_contract=None,
    )

    recovered_k = pinhole_intrinsics_from_rays(rays)
    scale = scale_from_camera_centers(fixed_poses, init_poses)
    assert scale == pytest.approx(pred_scale, rel=1e-6)
    solved = build_solved_cameras(
        names=names,
        fixed_world_T_cam=fixed_poses,
        init_world_T_cam=init_poses,
        intrinsics=recovered_k,
        image_size_wh=size_wh,
    )
    assert solved.world_from_cam.shape == (num_views, 12)
    np.testing.assert_allclose(solved.world_from_cam, se3_rows_from_matrix(fixed_poses))

    cpu_preset = replace(frozen_preset("PINHOLE"), solver=replace(frozen_preset("PINHOLE").solver, scope="global"))
    cpu_solver = DenseSolver(cpu_preset, device="cpu")
    fs: FrozenSolve
    prep: DensePrepResult
    fs, prep = solve_frozen_rig_depth(
        output,
        solved=solved,
        scale=scale,
        device="cpu",
        solver=cpu_solver,
        preset=cpu_preset,
        fuser=_PassthroughCpuFuser(),
    )
    assert isinstance(fs.bank, FrozenBank)
    pred_depth: Float32[ndarray, "3 16 20"] = prep.fusion.depths.detach().cpu().numpy()
    # Evaluate on interior pixels with >= 2 target observations.
    observed = fs.bank.n >= 1
    assert observed.sum() > 200
    median_err_m: float = float(np.median(np.abs(pred_depth[observed] - true_depths[observed])))
    assert median_err_m < 0.02, f"expected <2 cm median error on synthetic scene, got {median_err_m * 100:.2f} cm"


def test_dmap_rig_predictor_rejects_missing_poses_and_fisheye_cam_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """Predictor validates fixed poses and pinhole-only camera types before touching the GPU."""
    predictor = object.__new__(DMapRigDepthPredictor)
    predictor.device = torch.device("cpu")
    images: UInt8[ndarray, "2 28 42 3"] = np.zeros((2, 28, 42, 3), dtype=np.uint8)
    rays, _, poses = _synthetic_pinhole_rig(width=42, height=28, xs_m=(0.0, 0.5))

    with pytest.raises(ValueError, match="cam_T_ref"):
        predictor(images, rays, np.array([1, 1], dtype=np.int64), None)

    with pytest.raises(ValueError, match="pinhole|fisheye"):
        predictor(images, rays, np.array([0, 1], dtype=np.int64), poses)

    with pytest.raises(ValueError, match="at least two"):
        predictor(images[:1], rays[:1], np.array([1], dtype=np.int64), poses[:1])


def test_wide_angle_inward_rig_detector_triggers_for_90_deg_studio_cameras() -> None:
    """90-degree inward studio rigs (like FORM-HOI) trigger the wide-angle sigma calibrator."""
    from scipy.spatial.transform import Rotation

    from monopriors.models.rig_depth.dmap_rig import _needs_wide_angle_calibrator

    # Four cameras at corners pointing inward at 90 degrees to each adjacent neighbour.
    poses_inward: Float64[ndarray, "4 4 4"] = np.tile(np.eye(4, dtype=np.float64), (4, 1, 1))
    for i, yaw_deg in enumerate((0.0, 90.0, 180.0, 270.0)):
        poses_inward[i, :3, :3] = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix()
        poses_inward[i, :3, 3] = -2.0 * poses_inward[i, :3, 2]
    ks: Float64[ndarray, "4 3 3"] = np.tile(np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]]), (4, 1, 1))
    size_wh: Float64[ndarray, "4 2"] = np.tile(np.array([[80.0, 60.0]]), (4, 1))
    solved_inward = build_solved_cameras(
        names=("0", "1", "2", "3"),
        fixed_world_T_cam=poses_inward,
        init_world_T_cam=poses_inward,
        intrinsics=ks,
        image_size_wh=size_wh,
    )
    assert _needs_wide_angle_calibrator(solved_inward)

    # Parallel forward-facing cameras do NOT trigger the wide-angle override.
    _, ks_par, poses_par = _synthetic_pinhole_rig(width=80, height=60, xs_m=(0.0, 0.4, 0.8))
    solved_par = build_solved_cameras(
        names=("0", "1", "2"),
        fixed_world_T_cam=poses_par,
        init_world_T_cam=poses_par,
        intrinsics=ks_par,
        image_size_wh=np.tile(np.array([[80.0, 60.0]]), (3, 1)),
    )
    assert not _needs_wide_angle_calibrator(solved_par)

    from monopriors.models.rig_depth.dmap_rig import _build_wide_angle_calibrator

    cal = _build_wide_angle_calibrator()
    assert callable(cal.prepare_pairs)
