"""Joint refinement of COLMAP rig poses, landmarks and inertial states."""

from __future__ import annotations

import math
import os
import time
from typing import Final

import numpy as np
import pyceres
import pycolmap
import pycolmap.inertial as inertial
from jaxtyping import Float64
from numpy import ndarray

from colsfm.ba_backend import BUNDLE_ADJUSTMENT_BACKEND, CERES_ONLY_PLAN, BaExecutionPlan, apply_caspar_options
from colsfm.ceres_pose import COLMAP_LINEAR_SOLVER
from colsfm.imu import ImuEdge, ImuTrack, preintegrate_rig_frames
from colsfm.mapping import SolverFailure, ba_config, fixed_sensor_poses_preserved, rig_camera_models
from colsfm.point_filters import filter_after_bundle_adjustment, filter_past_rational_pole
from colsfm.reconstruction import RigReference, rig_from_world
from colsfm.run_report import ViBaReport

BIAS_PRIOR_SIGMA_GYRO: Final[float] = 0.05
"""Weak Gaussian prior standard deviation on initial chain gyroscope bias, rad/s."""

BIAS_PRIOR_SIGMA_ACCEL: Final[float] = 0.5
"""Weak Gaussian prior standard deviation on initial chain accelerometer bias, m/s^2."""

DEFAULT_MAX_ITERATIONS: Final[int] = 60
"""Default Ceres iteration budget for the joint visual-inertial solve."""

MAX_VI_BA_OBSERVATIONS: Final[int] = 1_500_000
"""Visual observation budget kept in the joint VI-BA solve before striding landmarks with scaled IMU weights."""

MIN_OBS_PER_FRAME: Final[int] = 30
"""Minimum visual observations retained per registered rig frame when subsampling landmarks for VI-BA."""

INITIAL_TRUST_REGION_RADIUS: Final[float] = 1e6
"""Initial LM trust-region radius after inertial warm-start so low-frequency visual-inertial modes are not over-damped."""


def initial_inertial_states(
    rec: pycolmap.Reconstruction,
    reference: RigReference,
    track: ImuTrack,
    frames: list[int],
    registered: dict[int, int],
) -> tuple[pycolmap.Rigid3d, dict[int, pycolmap.Rigid3d], dict[int, pycolmap.ImuState], Float64[ndarray, "3"]]:
    """Initialise per-frame velocities, zero biases, `imu_from_ref`, and unit world gravity from the visual trajectory."""
    imu_from_ref: pycolmap.Rigid3d = track.rig_T_imu.inverse() * reference.vehicle_T_reference
    poses: dict[int, pycolmap.Rigid3d] = {k: rig_from_world(rec, k) for k in frames}
    world_from_imu: list[pycolmap.Rigid3d] = [(imu_from_ref * poses[k]).inverse() for k in frames]
    times: Float64[ndarray, " n"] = np.array([registered[k] - registered[frames[0]] for k in frames]) * 1e-9
    velocities: Float64[ndarray, "n 3"] = np.gradient(np.array([p.translation for p in world_from_imu]), times, axis=0)
    states: dict[int, pycolmap.ImuState] = {k: pycolmap.ImuState(v, np.zeros(3), np.zeros(3)) for k, v in zip(frames, velocities, strict=True)}
    indices = track.t_ns.searchsorted([registered[k] for k in frames])
    gravity: Float64[ndarray, "3"] = -np.mean([p.rotation.matrix() @ track.accel[j] for p, j in zip(world_from_imu, indices, strict=True)], axis=0)
    magnitude: float = float(np.linalg.norm(gravity))
    gravity = gravity / magnitude if magnitude > 1e-6 else np.array([0.0, 0.0, -1.0])
    return imu_from_ref, poses, states, gravity


def add_imu_factors(
    problem: pyceres.Problem,
    edges: list[ImuEdge],
    frames: list[int],
    imu_from_ref: pycolmap.Rigid3d,
    poses: dict[int, pycolmap.Rigid3d],
    states: dict[int, pycolmap.ImuState],
    gravity: Float64[ndarray, "3"],
    log_scale: Float64[ndarray, "1"],
    *,
    prior_variance_scale: float = 1.0,
) -> None:
    """Attach preintegrated IMU factors, pose/sphere manifolds, fixed constants, and chain-root bias priors."""
    for edge in edges:
        i: int = edge.start
        j: int = edge.end
        cost = inertial.AnalyticalVisualCentricImuPreintegrationCost(edge.data, True)
        problem.add_residual_block(
            cost, None, [log_scale, gravity, imu_from_ref.params, poses[i].params, states[i].params, poses[j].params, states[j].params]
        )
    pose_manifold = pyceres.ProductManifold(pyceres.EigenQuaternionManifold(), pyceres.EuclideanManifold(3))
    problem.set_manifold(gravity, pyceres.SphereManifold(3))
    problem.set_manifold(imu_from_ref.params, pose_manifold)
    problem.set_parameter_block_constant(imu_from_ref.params)
    problem.set_parameter_block_constant(log_scale)
    for k in states:
        # A registered frame with no surviving visual observations has no COLMAP manifold.
        if not problem.has_manifold(poses[k].params) and not problem.is_parameter_block_constant(poses[k].params):
            problem.set_manifold(poses[k].params, pose_manifold)
    problem.set_parameter_block_constant(poses[frames[0]].params)
    # One prior per connected chain. Random-walk residuals propagate it along that chain.
    sigma: list[float] = [1e6] * 3 + [BIAS_PRIOR_SIGMA_GYRO] * 3 + [BIAS_PRIOR_SIGMA_ACCEL] * 3
    cov: Float64[ndarray, "9 9"] = np.diag(np.square(sigma)) * prior_variance_scale
    for k in set(frames) - {e.end for e in edges}:
        problem.add_residual_block(pyceres.factors.NormalPrior(np.zeros(9), cov), None, [states[k].params])


def _solve_inertial_only(
    edges: list[ImuEdge],
    frames: list[int],
    imu_from_ref: pycolmap.Rigid3d,
    poses: dict[int, pycolmap.Rigid3d],
    states: dict[int, pycolmap.ImuState],
    gravity: Float64[ndarray, "3"],
    num_threads: int,
) -> None:
    """Solve velocities, biases, and gravity with rig poses held constant to warm-start the joint solve."""
    prob = pyceres.Problem()
    log_scale: Float64[ndarray, "1"] = np.zeros(1)
    add_imu_factors(prob, edges, frames, imu_from_ref, poses, states, gravity, log_scale)
    for k in frames:
        prob.set_parameter_block_constant(poses[k].params)
    opts = pyceres.SolverOptions()
    opts.linear_solver_type = pyceres.LinearSolverType.SPARSE_NORMAL_CHOLESKY
    opts.sparse_linear_algebra_library_type = pyceres.SparseLinearAlgebraLibraryType.SUITE_SPARSE
    opts.max_num_iterations = 30
    opts.num_threads = num_threads
    summary = pyceres.SolverSummary()
    pyceres.solve(opts, prob, summary)


def _warm_start_and_reintegrate(
    edges: list[ImuEdge],
    frames: list[int],
    imu_from_ref: pycolmap.Rigid3d,
    poses: dict[int, pycolmap.Rigid3d],
    states: dict[int, pycolmap.ImuState],
    gravity: Float64[ndarray, "3"],
    num_threads: int,
) -> None:
    """Warm-start inertial states on the visual trajectory and reintegrate once at the resulting biases.

    Linearising each IMU factor at the converged inertial-only bias keeps first-order analytical bias
    Jacobians accurate through the joint solve without reintegrating inside every Ceres iteration.
    """
    _solve_inertial_only(edges, frames, imu_from_ref, poses, states, gravity, num_threads)
    thresholds = inertial.ImuReintegrationOptions()
    reintegrated: int = 0
    for edge in edges:
        bias: Float64[ndarray, "6"] = states[edge.start].params[3:]
        delta: Float64[ndarray, "6"] = (bias - edge.data.biases) * edge.data.delta_t
        if (
            float(np.linalg.norm(delta[:3])) > thresholds.reintegrate_angle_norm_thres
            or float(np.linalg.norm(delta[3:])) > thresholds.reintegrate_vel_norm_thres
        ):
            edge.integrator.reintegrate(bias)
            edge.integrator.update(edge.data)
            reintegrated += 1
    if reintegrated > 0:
        _solve_inertial_only(edges, frames, imu_from_ref, poses, states, gravity, num_threads)


def _subsample_landmarks(rec: pycolmap.Reconstruction, max_observations: int) -> tuple[pycolmap.Reconstruction, float]:
    """Return a landmark-subsampled copy when visual observations exceed `max_observations`, plus `total/kept` ratio.

    Keeping a uniform stride of landmarks while protecting a minimum observation count per rig frame bounds the
    joint Schur-complement problem size on long captures; scaling IMU information by `1 / obs_ratio` preserves the
    exact visual-to-inertial weighting.
    """
    total_obs: int = rec.compute_num_observations()
    if total_obs <= max_observations or max_observations <= 0:
        return rec, 1.0
    stride: int = math.ceil(total_obs / max_observations)
    if stride <= 1:
        return rec, 1.0
    sub: pycolmap.Reconstruction = pycolmap.Reconstruction(rec)
    # Protect points observed by any sparse rig frame so striding never un-anchors a weakly observed frame.
    sparse_image_ids: list[int] = []
    for fid in sub.reg_frame_ids():
        cam_ids: list[int] = [did.id for did in sub.frame(fid).data_ids if did.sensor_id.type == pycolmap.SensorType.CAMERA]
        if sum(sub.image(img_id).num_points3D for img_id in cam_ids) < MIN_OBS_PER_FRAME * stride:
            sparse_image_ids.extend(cam_ids)
    protected_pids: set[int] = {
        pt2d.point3D_id for img_id in sparse_image_ids for pt2d in sub.image(img_id).points2D if pt2d.has_point3D()
    }
    for idx, pid in enumerate(sorted(sub.points3D.keys())):
        if idx % stride != 0 and pid not in protected_pids:
            sub.delete_point3D(pid)
    kept_obs: int = sub.compute_num_observations()
    obs_ratio: float = total_obs / max(kept_obs, 1)
    return sub, obs_ratio


def _transport_and_refine_points(
    rec: pycolmap.Reconstruction,
    sub: pycolmap.Reconstruction,
    gauge_frame_id: int,
    *,
    refine_camera_model: bool,
    num_threads: int,
    ba_plan: BaExecutionPlan,
) -> None:
    """Copy joint-solved poses (and camera model if refined) back to `rec`, transport held-out points, and refine points."""
    img_delta: dict[int, tuple[Float64[ndarray, "3 3"], Float64[ndarray, "3"]]] = {}
    for fid in rec.reg_frame_ids():
        old_pose: pycolmap.Rigid3d = rig_from_world(rec, fid)
        new_pose: pycolmap.Rigid3d = rig_from_world(sub, fid)
        delta: pycolmap.Rigid3d = new_pose.inverse() * old_pose
        rot: Float64[ndarray, "3 3"] = delta.rotation.matrix()
        trans: Float64[ndarray, "3"] = delta.translation
        for did in rec.frame(fid).data_ids:
            if did.sensor_id.type == pycolmap.SensorType.CAMERA:
                img_delta[did.id] = (rot, trans)
        rec.frame(fid).rig_from_world = new_pose

    if refine_camera_model:
        for cid, cam in sub.cameras.items():
            rec.camera(cid).params = cam.params
        for rig_id, sub_rig in sub.rigs.items():
            rec_rig = rec.rig(rig_id)
            for sensor, pose in sub_rig.non_ref_sensors.items():
                if pose is not None:
                    rec_rig.set_sensor_from_rig(sensor, pose)

    sub_pts = sub.points3D
    for pid, pt in rec.points3D.items():
        if pid in sub_pts:
            pt.xyz = sub_pts[pid].xyz
        else:
            for elem in pt.track.elements:
                transform = img_delta.get(elem.image_id)
                if transform is not None:
                    rot, trans = transform
                    pt.xyz = rot @ pt.xyz + trans
                    break

    ba_pt = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=False,
        refine_extra_params=False,
        refine_sensor_from_rig=False,
        refine_rig_from_world=False,
        refine_points3D=True,
    )
    ba_pt.print_summary = False
    camera_models: frozenset[str] = frozenset().union(*rig_camera_models(rec))
    narrowed_plan: BaExecutionPlan = ba_plan.for_camera_models(camera_models)
    ba_pt.backend = BUNDLE_ADJUSTMENT_BACKEND[narrowed_plan.backend]
    if narrowed_plan.backend == "caspar":
        ba_pt.caspar.reduced_camera_system = False
        ba_pt.caspar.solver_iter_max = 20
        apply_caspar_options(ba_pt.caspar, narrowed_plan.caspar_options)
    else:
        ba_pt.ceres.auto_select_solver_type = False
        ba_pt.ceres.solver_options.linear_solver_type = COLMAP_LINEAR_SOLVER["SPARSE_NORMAL_CHOLESKY"]
        ba_pt.ceres.solver_options.num_threads = num_threads
        ba_pt.ceres.solver_options.max_num_iterations = 10
        ba_pt.ceres.solver_options.function_tolerance = 1e-4
    cfg_pt: pycolmap.BundleAdjustmentConfig = ba_config(rec, gauge_frame_id)
    with fixed_sensor_poses_preserved(rec, ba_pt):
        pt_summary: pycolmap.BundleAdjustmentSummary = pycolmap.create_default_bundle_adjuster(ba_pt, cfg_pt, rec).solve()
    if not pt_summary.is_solution_usable():
        raise SolverFailure(f"VI-BA point refinement ended {pt_summary.termination_type.name} without a usable solution")


def refine_visual_inertial(
    rec: pycolmap.Reconstruction,
    reference: RigReference,
    track: ImuTrack,
    frame_ns: dict[int, int],
    *,
    depth_threshold: float,
    threads: int = -1,
    refine_camera_model: bool = False,
    max_num_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_observations: int = MAX_VI_BA_OBSERVATIONS,
    ba_plan: BaExecutionPlan = CERES_ONLY_PLAN,
) -> ViBaReport | None:
    """Modify the live visual model only for intervals covered by the IMU, sharing BA setup and guards."""
    registered: dict[int, int] = {k: frame_ns[k] for k in rec.reg_frame_ids() if k in frame_ns}
    edges: list[ImuEdge] = preintegrate_rig_frames(track, registered)
    if not edges:
        return None
    num_threads: int = threads if threads > 0 else min(32, os.cpu_count() or 4)
    frames: list[int] = sorted({k for edge in edges for k in (edge.start, edge.end)}, key=registered.__getitem__)
    manager = pycolmap.ObservationManager(rec)
    filter_past_rational_pole(manager, rec)

    sub, obs_ratio = _subsample_landmarks(rec, max_observations)
    imu_from_ref, poses, states, gravity = initial_inertial_states(sub, reference, track, frames, registered)
    _warm_start_and_reintegrate(edges, frames, imu_from_ref, poses, states, gravity, num_threads)
    if obs_ratio > 1.0:
        inv_sqrt_ratio: float = 1.0 / math.sqrt(obs_ratio)
        for edge in edges:
            edge.data.sqrt_info = edge.data.sqrt_info * inv_sqrt_ratio

    log_scale: Float64[ndarray, "1"] = np.zeros(1)
    cfg: pycolmap.BundleAdjustmentConfig = ba_config(sub, frames[0])
    ba = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=refine_camera_model, refine_extra_params=False, refine_sensor_from_rig=refine_camera_model
    )
    ba.ceres.solver_options.num_threads = num_threads
    summary = pyceres.SolverSummary()
    with fixed_sensor_poses_preserved(sub, ba):
        problem: pyceres.Problem = pycolmap.create_default_ceres_bundle_adjuster(ba, cfg, sub).problem
        add_imu_factors(problem, edges, frames, imu_from_ref, poses, states, gravity, log_scale, prior_variance_scale=obs_ratio)
        solver = pyceres.SolverOptions(ba.ceres.create_solver_options(cfg, problem))
        # Direct sparse Schur handles the banded 1-D IMU chain + sparse loops cleanly at any capture length;
        # iterative Schur with block-diagonal Jacobi fails to precondition chain-coupled inertial states.
        solver.linear_solver_type = pyceres.LinearSolverType.SPARSE_SCHUR
        solver.sparse_linear_algebra_library_type = pyceres.SparseLinearAlgebraLibraryType.SUITE_SPARSE
        solver.num_threads = num_threads
        solver.max_num_iterations = max_num_iterations
        solver.function_tolerance = 1e-6
        solver.initial_trust_region_radius = INITIAL_TRUST_REGION_RADIUS
        solver.use_nonmonotonic_steps = True
        solver.update_state_every_iteration = False
        start: float = time.perf_counter()
        pyceres.solve(solver, problem, summary)
        seconds: float = time.perf_counter() - start
    if not summary.IsSolutionUsable():
        raise SolverFailure(summary.BriefReport())
    if sub is not rec:
        _transport_and_refine_points(
            rec,
            sub,
            frames[0],
            refine_camera_model=refine_camera_model,
            num_threads=num_threads,
            ba_plan=ba_plan,
        )
    filter_after_bundle_adjustment(manager, rec, depth_threshold)
    bias: Float64[ndarray, "6"] = np.mean([s.params[3:] for s in states.values()], axis=0)
    iterations: int = max(0, int(summary.num_successful_steps + summary.num_unsuccessful_steps) - 1)
    return ViBaReport(
        num_edges=len(edges),
        solve_seconds=seconds,
        termination=summary.termination_type.name,
        iterations=iterations,
        gravity=gravity.tolist(),
        gyro_bias=bias[:3].tolist(),
        accel_bias=bias[3:].tolist(),
        gyro_bias_norm=float(np.linalg.norm(bias[:3])),
        accel_bias_norm=float(np.linalg.norm(bias[3:])),
    )
