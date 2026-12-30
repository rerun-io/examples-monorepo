"""Synthetic-scene and contract tests for DMapRigDepthPredictor (CPU-runnable via dsolve)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from scipy.spatial.transform import Rotation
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


def _solve_plane(
    *,
    ks: Float64[ndarray, "s 3 3"],
    world_T_cam: Float64[ndarray, "s 4 4"],
    normal: tuple[float, float, float],
    offset: float,
    noise_px: float,
    folder: Path,
) -> tuple[FrozenSolve, DensePrepResult, Float32[ndarray, "s gh gw"]]:
    """Solve cameras that see the plane ``normal . x = offset``, with a depth prior 15 % too small, on the CPU."""
    img_w, img_h, grid_h, grid_w, pred_scale = 80, 64, 16, 20, 2.0
    num_views: int = len(ks)
    ys, xs = np.meshgrid(np.arange(grid_h) + 0.5, np.arange(grid_w) + 0.5, indexing="ij")
    pixels: Float64[ndarray, "gh gw 3"] = np.stack([xs * img_w / grid_w, ys * img_h / grid_h, np.ones_like(xs)], axis=-1)
    rays: Float64[ndarray, "s gh gw 3"] = np.einsum("sij,sjk,hwk->shwi", world_T_cam[:, :3, :3], np.linalg.inv(ks), pixels)
    centres: Float64[ndarray, "s 3"] = world_T_cam[:, :3, 3]
    depths: Float64[ndarray, "s gh gw"] = (offset - centres @ np.array(normal))[:, None, None] / (rays @ np.array(normal))
    points: Float64[ndarray, "s gh gw 3"] = centres[:, None, None] + depths[..., None] * rays

    edges: Int64[ndarray, "e 2"] = np.array([[i, j] for i in range(num_views) for j in range(num_views) if i != j], dtype=np.int64)
    rng = np.random.default_rng(0)
    warp: Float32[ndarray, "e gh gw 2"] = np.zeros((len(edges), grid_h, grid_w, 2), dtype=np.float32)
    certainty: Float32[ndarray, "e gh gw"] = np.zeros((len(edges), grid_h, grid_w), dtype=np.float32)
    for index, (src, tgt) in enumerate(edges):
        seen: Float64[ndarray, "gh gw 3"] = (points[src] - centres[tgt]) @ world_T_cam[tgt, :3, :3] @ ks[tgt].T
        uv: Float64[ndarray, "gh gw 2"] = seen[..., :2] / seen[..., 2:] + rng.normal(0.0, noise_px, (grid_h, grid_w, 2))
        warp[index] = 2.0 * uv / (img_w, img_h) - 1.0
        certainty[index] = 0.95 * ((seen[..., 2] > 0) & (uv >= 0).all(-1) & (uv < (img_w, img_h)).all(-1))

    init_poses: Float64[ndarray, "s 4 4"] = world_T_cam.copy()
    init_poses[:, :3, 3] /= pred_scale
    names: tuple[str, ...] = tuple(f"{i:06d}.bmp" for i in range(num_views))
    size_wh: Int64[ndarray, "s 2"] = np.tile(np.array([[img_w, img_h]], dtype=np.int64), (num_views, 1))
    output = FrontEndOutput(
        names=names,
        store_hw=(grid_h, grid_w),
        edges=edges,
        warp=warp,
        certainty=certainty,
        depth=(depths / pred_scale * 0.85).astype(np.float32),
        depth_conf=np.ones_like(depths, dtype=np.float32),
        map_names=names,
        image_size_wh=size_wh,
        crop_ltwh=np.concatenate([np.zeros_like(size_wh), size_wh], axis=1),
        sparse_dir=folder,
        gate=(edges[:, 0], edges[:, 1]),
        rs_omega=None,
        codec_floor=None,
        store_contract=None,
    )
    scale: float = scale_from_camera_centers(world_T_cam, init_poses)
    assert scale == pytest.approx(pred_scale, rel=1e-6)
    solved = build_solved_cameras(
        names=names, fixed_world_T_cam=world_T_cam, init_world_T_cam=init_poses, intrinsics=ks, image_size_wh=size_wh.astype(np.float64)
    )
    np.testing.assert_allclose(solved.world_from_cam, se3_rows_from_matrix(world_T_cam))
    preset = replace(frozen_preset("PINHOLE"), solver=replace(frozen_preset("PINHOLE").solver, scope="global"))
    fs, prep = solve_frozen_rig_depth(
        output, solved=solved, scale=scale, device="cpu", solver=DenseSolver(preset, device="cpu"), preset=preset, fuser=_PassthroughCpuFuser()
    )
    return fs, prep, depths.astype(np.float32)


def test_solve_frozen_rig_depth_recovers_known_depth_on_synthetic_cpu_scene(tmp_path: Path) -> None:
    """End-to-end upstream solve_frozen -> SigmaCalibrator -> PerViewPriorScaler -> DepthBlender on synthetic cameras."""
    rays, _, poses = _synthetic_pinhole_rig(width=80, height=64, fx=60.0, fy=60.0, xs_m=(0.0, 0.4, 0.8))

    fs, prep, truth = _solve_plane(
        ks=pinhole_intrinsics_from_rays(rays), world_T_cam=poses, normal=(-0.3, 0.0, 1.0), offset=2.0, noise_px=0.0, folder=tmp_path
    )

    assert isinstance(fs.bank, FrozenBank)
    observed: Bool[ndarray, "s gh gw"] = fs.bank.n >= 1
    assert observed.sum() > 200
    assert float(np.median(np.abs(prep.fusion.depths.numpy(force=True)[observed] - truth[observed]))) < 0.02


def test_cameras_90_degrees_apart_are_solved(tmp_path: Path) -> None:
    """A studio rig that looks inward has no two cameras within the 60 degrees that DMap asks for by default."""
    poses: Float64[ndarray, "2 4 4"] = np.tile(np.eye(4), (2, 1, 1))
    for view, yaw_deg in enumerate((-45.0, 45.0)):
        poses[view, :3, :3] = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix()
        poses[view, :3, 3] = -2.0 * poses[view, :3, 2]
    ks: Float64[ndarray, "2 3 3"] = np.tile(np.array([[240.0, 0.0, 40.0], [0.0, 240.0, 32.0], [0.0, 0.0, 1.0]]), (2, 1, 1))

    fs, prep, truth = _solve_plane(ks=ks, world_T_cam=poses, normal=(0.0, 0.0, 1.0), offset=0.0, noise_px=0.1, folder=tmp_path)

    observed: Bool[ndarray, "s gh gw"] = fs.bank.n >= 1
    assert observed.sum() > 100
    assert float(np.median(np.abs(prep.fusion.depths.numpy(force=True)[observed] - truth[observed]))) < 0.02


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
