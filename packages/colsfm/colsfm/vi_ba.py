"""Joint refinement of COLMAP rig poses, landmarks and inertial states."""

from __future__ import annotations

import os
import time
from typing import Final

import numpy as np
import pyceres
import pycolmap
import pycolmap.inertial as inertial
from jaxtyping import Float64
from numpy import ndarray

from colsfm.imu import ImuEdge, ImuTrack, preintegrate_rig_frames
from colsfm.mapping import SolverFailure, ba_config, fixed_sensor_poses_preserved
from colsfm.point_filters import filter_after_bundle_adjustment, filter_past_rational_pole
from colsfm.reconstruction import RigReference, rig_from_world
from colsfm.run_report import ViBaReport

BIAS_PRIOR_SIGMA_GYRO: Final[float] = 0.05
"""Weak Gaussian prior standard deviation on initial chain gyroscope bias, rad/s."""

BIAS_PRIOR_SIGMA_ACCEL: Final[float] = 0.5
"""Weak Gaussian prior standard deviation on initial chain accelerometer bias, m/s^2."""

DEFAULT_MAX_ITERATIONS: Final[int] = 30
"""Default Ceres iteration budget for the joint visual-inertial solve."""


class ImuReintegrationCallback(pyceres.IterationCallback):
    """Keep each factor's linearization near the current bias without replacing its data pointer."""

    def __init__(self, edges: list[ImuEdge], states: dict[int, pycolmap.ImuState]) -> None:
        super().__init__()
        self.edges = edges
        self.states = states
        self.thresholds = inertial.ImuReintegrationOptions()
        self.iterations: int = 0

    def __call__(self, summary: pyceres.IterationSummary) -> pyceres.CallbackReturnType:
        # Ceres calls back at iteration zero before taking a solver step.
        self.iterations = summary.iteration
        for edge in self.edges:
            bias = self.states[edge.start].params[3:]
            delta = (bias - edge.data.biases) * edge.data.delta_t
            if (
                np.linalg.norm(delta[:3]) > self.thresholds.reintegrate_angle_norm_thres
                or np.linalg.norm(delta[3:]) > self.thresholds.reintegrate_vel_norm_thres
            ):
                edge.integrator.reintegrate(bias)
                edge.integrator.update(edge.data)
        return pyceres.CallbackReturnType.SOLVER_CONTINUE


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
    velocities = np.gradient(np.array([p.translation for p in world_from_imu]), times, axis=0)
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
) -> None:
    """Attach preintegrated IMU factors, pose/sphere manifolds, fixed constants, and chain-root bias priors."""
    for edge in edges:
        i, j = edge.start, edge.end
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
    for k in set(frames) - {e.end for e in edges}:
        problem.add_residual_block(pyceres.factors.NormalPrior(np.zeros(9), np.diag(np.square(sigma))), None, [states[k].params])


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
) -> ViBaReport | None:
    """Modify the live visual model only for intervals covered by the IMU, sharing BA setup and guards."""
    registered: dict[int, int] = {k: frame_ns[k] for k in rec.reg_frame_ids() if k in frame_ns}
    edges: list[ImuEdge] = preintegrate_rig_frames(track, registered)
    if not edges:
        return None
    frames: list[int] = sorted({k for edge in edges for k in (edge.start, edge.end)}, key=registered.__getitem__)
    imu_from_ref, poses, states, gravity = initial_inertial_states(rec, reference, track, frames, registered)
    log_scale: Float64[ndarray, "1"] = np.zeros(1)
    manager = pycolmap.ObservationManager(rec)
    filter_past_rational_pole(manager, rec)
    cfg: pycolmap.BundleAdjustmentConfig = ba_config(rec, frames[0])
    ba = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=refine_camera_model, refine_extra_params=False, refine_sensor_from_rig=refine_camera_model
    )
    ba.ceres.solver_options.num_threads = threads if threads > 0 else min(16, os.cpu_count() or 4)
    # All sensors on a rig share one pose block. Counting images switches a six-camera rig to iterative Schur far too early.
    if rec.num_reg_frames() <= ba.ceres.max_num_images_direct_sparse_cpu_solver:
        ba.ceres.max_num_images_direct_sparse_cpu_solver = max(ba.ceres.max_num_images_direct_sparse_cpu_solver, rec.num_reg_images())
    summary = pyceres.SolverSummary()
    callback = ImuReintegrationCallback(edges, states)
    with fixed_sensor_poses_preserved(rec, ba):
        problem: pyceres.Problem = pycolmap.create_default_ceres_bundle_adjuster(ba, cfg, rec).problem
        add_imu_factors(problem, edges, frames, imu_from_ref, poses, states, gravity, log_scale)
        solver = pyceres.SolverOptions(ba.ceres.create_solver_options(cfg, problem))
        solver.max_num_iterations = max_num_iterations
        solver.function_tolerance = 1e-6
        solver.callbacks = [callback]
        solver.update_state_every_iteration = True
        start: float = time.perf_counter()
        pyceres.solve(solver, problem, summary)
        seconds: float = time.perf_counter() - start
    if not summary.IsSolutionUsable():
        raise SolverFailure(summary.BriefReport())
    filter_after_bundle_adjustment(manager, rec, depth_threshold)
    bias = np.mean([s.params[3:] for s in states.values()], axis=0)
    return ViBaReport(
        num_edges=len(edges),
        solve_seconds=seconds,
        termination=summary.termination_type.name,
        iterations=callback.iterations,
        gravity=gravity.tolist(),
        gyro_bias=bias[:3].tolist(),
        accel_bias=bias[3:].tolist(),
        gyro_bias_norm=float(np.linalg.norm(bias[:3])),
        accel_bias_norm=float(np.linalg.norm(bias[3:])),
    )
