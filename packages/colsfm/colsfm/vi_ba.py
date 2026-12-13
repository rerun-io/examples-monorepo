"""Joint refinement of COLMAP rig poses, landmarks and inertial states."""

from __future__ import annotations

import os
import time

import numpy as np
import pyceres
import pycolmap
import pycolmap.inertial as inertial
from jaxtyping import Float64
from numpy import ndarray

from colsfm.imu import ImuEdge, ImuTrack, preintegrate_rig_frames
from colsfm.point_filters import filter_degenerate_points, filter_past_rational_pole, filter_projection_failures
from colsfm.reconstruction import RigReference, rig_from_world
from colsfm.run_config import ViBaOptions
from colsfm.run_report import ViBaReport


class ImuReintegrationCallback(pyceres.IterationCallback):
    """Keep each factor's linearization near the current bias without replacing its data pointer."""

    def __init__(self, edges: list[ImuEdge], states: dict[int, pycolmap.ImuState]) -> None:
        super().__init__()
        self.edges = edges
        self.states = states
        self.thresholds = inertial.ImuReintegrationOptions()
        self.iterations = 0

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


def refine_visual_inertial(
    rec: pycolmap.Reconstruction,
    reference: RigReference,
    track: ImuTrack,
    frame_ns: dict[int, int],
    options: ViBaOptions,
    *,
    threads: int = -1,
    depth_threshold: float = 300.0,
    refine_camera_model: bool = False,
) -> ViBaReport | None:
    """Modify the live visual model only for intervals covered by the IMU."""
    registered = {k: frame_ns[k] for k in rec.reg_frame_ids() if k in frame_ns}
    edges = preintegrate_rig_frames(track, registered, options)
    if not edges:
        return None
    frames = sorted({k for edge in edges for k in (edge.start, edge.end)}, key=registered.__getitem__)
    imu_from_ref = pycolmap.Rigid3d(track.rig_T_imu[:3]).inverse() * reference.vehicle_T_reference
    poses: dict[int, pycolmap.Rigid3d] = {k: rig_from_world(rec, k) for k in frames}
    world_from_imu = [(imu_from_ref * poses[k]).inverse() for k in frames]
    times: Float64[ndarray, " n"] = np.array([registered[k] - registered[frames[0]] for k in frames]) * 1e-9
    velocities = np.gradient(np.array([p.translation for p in world_from_imu]), times, axis=0)
    states: dict[int, pycolmap.ImuState] = {k: pycolmap.ImuState(v, np.zeros(3), np.zeros(3)) for k, v in zip(frames, velocities, strict=True)}
    samples = track.samples
    indices = samples.t_ns.searchsorted([registered[k] for k in frames])
    gravity: Float64[ndarray, "3"] = -np.mean([p.rotation.matrix() @ samples.accel[j] for p, j in zip(world_from_imu, indices, strict=True)], axis=0)
    magnitude = np.linalg.norm(gravity)
    gravity = gravity / magnitude if magnitude > 1e-6 else np.array([0.0, 0.0, -1.0])
    log_scale: Float64[ndarray, "1"] = np.zeros(1)
    manager = pycolmap.ObservationManager(rec)
    filter_past_rational_pole(manager, rec)
    cfg = pycolmap.BundleAdjustmentConfig()
    for image in rec.reg_image_ids():
        cfg.add_image(image)
    cfg.set_constant_rig_from_world_pose(frames[0])
    ba = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=refine_camera_model, refine_extra_params=False, refine_sensor_from_rig=refine_camera_model
    )
    ba.ceres.solver_options.num_threads = threads if threads > 0 else min(16, os.cpu_count() or 4)
    # All sensors on a rig share one pose block. Counting images switches a six-camera rig to iterative Schur far too early.
    if rec.num_reg_frames() <= ba.ceres.max_num_images_direct_sparse_cpu_solver:
        ba.ceres.max_num_images_direct_sparse_cpu_solver = max(ba.ceres.max_num_images_direct_sparse_cpu_solver, rec.num_reg_images())
    adjuster = pycolmap.create_default_ceres_bundle_adjuster(ba, cfg, rec)
    problem: pyceres.Problem = adjuster.problem
    for edge in edges:
        i, j = edge.start, edge.end
        cost = inertial.AnalyticalVisualCentricImuPreintegrationCost(edge.data, True)
        problem.add_residual_block(
            cost, None, [log_scale, gravity, imu_from_ref.params, poses[i].params, states[i].params, poses[j].params, states[j].params]
        )
    problem.set_manifold(gravity, pyceres.SphereManifold(3))
    problem.set_manifold(imu_from_ref.params, pyceres.ProductManifold(pyceres.EigenQuaternionManifold(), pyceres.EuclideanManifold(3)))
    if not options.optimize_imu_from_cam or reference.camera_params_id is None:
        problem.set_parameter_block_constant(imu_from_ref.params)
    if not options.optimize_scale:
        problem.set_parameter_block_constant(log_scale)
    if not options.optimize_gravity:
        problem.set_parameter_block_constant(gravity)
    for k, state in states.items():
        # A registered frame with no surviving visual observations has no COLMAP manifold.
        if not problem.has_manifold(poses[k].params) and not problem.is_parameter_block_constant(poses[k].params):
            problem.set_manifold(poses[k].params, pyceres.ProductManifold(pyceres.EigenQuaternionManifold(), pyceres.EuclideanManifold(3)))
        if not options.optimize_bias:
            problem.set_manifold(state.params, pyceres.SubsetManifold(9, list(range(3, 9))))
    problem.set_parameter_block_constant(poses[frames[0]].params)
    if options.optimize_bias:
        # One prior per connected chain. Random-walk residuals propagate it along that chain.
        sigma = [1e6] * 3 + [options.bias_prior_sigma_gyro] * 3 + [options.bias_prior_sigma_accel] * 3
        for k in set(frames) - {e.end for e in edges}:
            prior = pyceres.factors.NormalPrior(np.zeros(9), np.diag(np.square(sigma)))
            problem.add_residual_block(prior, None, [states[k].params])
    solver = pyceres.SolverOptions(ba.ceres.create_solver_options(cfg, problem))
    solver.max_num_iterations = options.max_num_iterations
    solver.function_tolerance = 1e-6
    callback = ImuReintegrationCallback(edges, states)
    solver.callbacks = [callback]
    solver.update_state_every_iteration = True
    summary = pyceres.SolverSummary()
    start = time.perf_counter()
    pyceres.solve(solver, problem, summary)
    seconds = time.perf_counter() - start
    if not summary.IsSolutionUsable():
        raise RuntimeError(summary.BriefReport())
    scale = float(np.exp(log_scale[0]))
    if options.optimize_scale:
        # The visual-centric cost estimates metres per visual unit. COLMAP scales
        # points, frame translations and non-reference sensors together.
        rec.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(), np.zeros(3)))
    filter_degenerate_points(manager, rec, depth_threshold)
    filter_projection_failures(manager, rec)
    filter_past_rational_pole(manager, rec)
    rec.update_point_3d_errors()
    bias = np.mean([s.params[3:] for s in states.values()], axis=0)
    return ViBaReport(
        len(edges),
        seconds,
        summary.termination_type.name,
        callback.iterations,
        gravity.tolist(),
        bias[:3].tolist(),
        bias[3:].tolist(),
        float(np.linalg.norm(bias[:3])),
        float(np.linalg.norm(bias[3:])),
        scale,
    )
