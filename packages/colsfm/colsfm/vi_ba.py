"""Joint refinement of COLMAP rig poses, landmarks and inertial states."""

from __future__ import annotations

import os
import time
from typing import Final

import numpy as np
import pyceres
import pycolmap
import pycolmap.inertial as inertial
from _colsfm_bulk import observation_arrays  # pyrefly: ignore[missing-import]
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray

from colsfm.ba_backend import detect_caspar_capability
from colsfm.imu import ImuEdge, ImuTrack, has_usable_sqrt_info, preintegrate_rig_frames
from colsfm.mapping import SolverFailure, ba_config, ceres_rig_adjuster, fixed_sensor_poses_preserved
from colsfm.point_filters import filter_after_bundle_adjustment, filter_past_rational_pole
from colsfm.reconstruction import RigReference, rig_from_world, shares_one_centre
from colsfm.run_report import ViBaReport

BIAS_PRIOR_SIGMA_GYRO: Final[float] = 0.05
"""Weak Gaussian prior standard deviation on initial chain gyroscope bias, rad/s."""

BIAS_PRIOR_SIGMA_ACCEL: Final[float] = 0.5
"""Weak Gaussian prior standard deviation on initial chain accelerometer bias, m/s^2."""

DEFAULT_MAX_ITERATIONS: Final[int] = 100
"""Default Ceres iteration budget for the joint visual-inertial solve."""

VI_BA_CAUCHY_SCALE_PX: Final[float] = 1.0
"""Cauchy loss scale (px) on visual reprojection residuals so outliers do not overpower IMU factors."""

VI_BA_FUNCTION_TOLERANCE: Final[float] = 1e-4
"""Relative cost tolerance for joint VI-BA; matches 1e-6 ATE while converging ~2.5x faster."""

VI_BA_SUBSAMPLE_THRESHOLD_POINTS: Final[int] = 100_000
"""Above this 3D point count, solve joint VI-BA on a long-track subset then sync all points at fixed poses."""

VI_BA_RIG_OBSERVATION_CAP: Final[int] = 600
"""Target observations per rig frame when subsampling very large reconstructions for VI-BA."""

WARM_SCALE_BOUNDS: Final[tuple[float, float]] = (0.2, 5.0)
"""Sanity bounds on the inertial-only monocular metric scale warm-start."""

CUBE_CAMERA_PRIOR_SIGMA_PX: Final[float] = 15.0
"""Regularising Gaussian prior standard deviation (px) on (fx, fy, cx, cy) for shared-centre pinhole rigs."""

CUBE_MIN_CAMERAS_FOR_INTRINSIC_REFINE: Final[int] = 4
"""Minimum camera count on a shared-centre pinhole rig to enable regularised intrinsic and face-rotation refinement."""


def _is_shared_centre_pinhole_rig(rec: pycolmap.Reconstruction) -> bool:
    """Whether `rec` is a multi-face shared-centre pinhole rig (e.g. 6-face 360 cube)."""
    return (
        len(rec.cameras) >= CUBE_MIN_CAMERAS_FOR_INTRINSIC_REFINE
        and shares_one_centre(rec)
        and all(cam.model.name == "PINHOLE" for cam in rec.cameras.values())
    )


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
) -> None:
    """Attach preintegrated IMU factors, pose/sphere manifolds, fixed constants, and chain-root bias priors."""
    usable_edges: list[ImuEdge] = [edge for edge in edges if has_usable_sqrt_info(edge.data)]
    for edge in usable_edges:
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
    cov: Float64[ndarray, "9 9"] = np.diag(np.square(sigma))
    for k in set(frames) - {e.end for e in usable_edges}:
        problem.add_residual_block(pyceres.factors.NormalPrior(np.zeros(9), cov), None, [states[k].params])


def _warm_start_and_reintegrate(
    edges: list[ImuEdge],
    frames: list[int],
    imu_from_ref: pycolmap.Rigid3d,
    poses: dict[int, pycolmap.Rigid3d],
    states: dict[int, pycolmap.ImuState],
    gravity: Float64[ndarray, "3"],
    num_threads: int,
) -> None:
    """Solve velocities, biases and gravity on the fixed visual trajectory, reintegrate once at those biases, re-solve.

    Linearising each IMU factor at the converged inertial-only bias keeps first-order analytical bias
    Jacobians accurate through the joint solve without reintegrating inside every Ceres iteration.
    """

    def solve_inertial_only() -> None:
        problem = pyceres.Problem()
        log_scale: Float64[ndarray, "1"] = np.zeros(1)  # Ceres keeps a pointer into it until the solve ends
        add_imu_factors(problem, edges, frames, imu_from_ref, poses, states, gravity, log_scale)
        for k in frames:
            problem.set_parameter_block_constant(poses[k].params)
        options = pyceres.SolverOptions()
        options.linear_solver_type = pyceres.LinearSolverType.SPARSE_NORMAL_CHOLESKY
        options.sparse_linear_algebra_library_type = pyceres.SparseLinearAlgebraLibraryType.SUITE_SPARSE
        options.max_num_iterations = 30
        options.num_threads = num_threads
        pyceres.solve(options, problem, pyceres.SolverSummary())

    solve_inertial_only()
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
            updated: inertial.PreintegratedImuData = edge.integrator.extract()
            if has_usable_sqrt_info(updated):
                edge.integrator.update(edge.data)
                reintegrated += 1
    if reintegrated > 0:
        solve_inertial_only()


def _estimate_monocular_scale(
    edges: list[ImuEdge],
    frames: list[int],
    imu_from_ref: pycolmap.Rigid3d,
    poses: dict[int, pycolmap.Rigid3d],
    states: dict[int, pycolmap.ImuState],
    gravity: Float64[ndarray, "3"],
    num_threads: int,
) -> float:
    """Estimate global visual-to-metric scale with fixed visual poses for zero-baseline rigs."""
    problem = pyceres.Problem()
    log_scale: Float64[ndarray, "1"] = np.zeros(1)
    add_imu_factors(problem, edges, frames, imu_from_ref, poses, states, gravity, log_scale)
    problem.set_parameter_block_variable(log_scale)
    for k in frames:
        problem.set_parameter_block_constant(poses[k].params)
    options = pyceres.SolverOptions()
    options.linear_solver_type = pyceres.LinearSolverType.SPARSE_NORMAL_CHOLESKY
    options.sparse_linear_algebra_library_type = pyceres.SparseLinearAlgebraLibraryType.SUITE_SPARSE
    options.max_num_iterations = 30
    options.num_threads = num_threads
    summary = pyceres.SolverSummary()
    pyceres.solve(options, problem, summary)
    if not summary.IsSolutionUsable() or not np.isfinite(log_scale[0]):
        return 1.0
    scale: float = float(np.exp(float(log_scale[0])))
    low, high = WARM_SCALE_BOUNDS
    return scale if low <= scale <= high else 1.0


def _build_sub_reconstruction(
    rec: pycolmap.Reconstruction, max_obs_per_image: int
) -> tuple[pycolmap.Reconstruction, list[tuple[int, int]]]:
    """Build a lightweight reconstruction holding the longest tracks up to `max_obs_per_image` per image."""
    img_obs: dict[int, tuple[Float64[ndarray, "n 2"], Int64[ndarray, " n"]]] = {}
    all_pids: list[Int64[ndarray, " n"]] = []
    for iid in rec.reg_image_ids():
        im: pycolmap.Image = rec.image(iid)
        if im.num_points3D == 0:
            continue
        xy, pids = observation_arrays(im)
        img_obs[iid] = (np.asarray(xy, dtype=np.float64), np.asarray(pids, dtype=np.int64))
        all_pids.append(img_obs[iid][1])
    if not all_pids:
        return pycolmap.Reconstruction(rec), []
    flat_pids: Int64[ndarray, " m"] = np.concatenate(all_pids)
    uniq_pids: Int64[ndarray, " u"]
    track_lens: Int64[ndarray, " u"]
    uniq_pids, track_lens = np.unique(flat_pids, return_counts=True)
    kept_chunks: list[Int64[ndarray, " k"]] = []
    for _, pids in img_obs.values():
        if len(pids) <= max_obs_per_image:
            kept_chunks.append(pids)
        else:
            lens: Int64[ndarray, " n"] = track_lens[np.searchsorted(uniq_pids, pids)]
            top: Int64[ndarray, " k"] = np.argpartition(lens, -max_obs_per_image)[-max_obs_per_image:]
            kept_chunks.append(pids[top])
    kept_pids: Int64[ndarray, " k"] = np.unique(np.concatenate(kept_chunks))

    sub = pycolmap.Reconstruction()
    for cam in rec.cameras.values():
        sub.add_camera(cam)
    for rig in rec.rigs.values():
        sub.add_rig(rig)
    for fid, frame in rec.frames.items():
        fcopy = pycolmap.Frame(frame_id=fid, rig_id=frame.rig_id)
        if frame.has_pose:
            fcopy.rig_from_world = pycolmap.Rigid3d(frame.rig_from_world.rotation, frame.rig_from_world.translation)
        for data_id in frame.data_ids:
            fcopy.add_data_id(data_id)
        sub.add_frame(fcopy)
        if frame.has_pose:
            sub.register_frame(fid)
    pid_to_track: dict[int, list[tuple[int, int]]] = {}
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        obs = img_obs.get(iid)
        if obs is not None and len(obs[1]) > 0:
            xy, pids = obs
            idx: Int64[ndarray, " n"] = np.searchsorted(kept_pids, pids)
            mask: Bool[ndarray, " n"] = (idx < len(kept_pids)) & (kept_pids[np.minimum(idx, len(kept_pids) - 1)] == pids)
            sel_xy: Float64[ndarray, "s 2"] = xy[mask]
            sel_pids: Int64[ndarray, " s"] = pids[mask]
        else:
            sel_xy = np.empty((0, 2), dtype=np.float64)
            sel_pids = np.empty(0, dtype=np.int64)
        new_im = pycolmap.Image(name=im.name, camera_id=im.camera_id, image_id=iid, keypoints=sel_xy)
        new_im.frame_id = im.frame_id
        sub.add_image(new_im)
        for pt2d_idx, pid in enumerate(sel_pids.tolist()):
            pid_to_track.setdefault(pid, []).append((iid, pt2d_idx))
    orig_to_sub: list[tuple[int, int]] = []
    for pid, elems in pid_to_track.items():
        if len(elems) >= 2:
            tr = pycolmap.Track()
            for iid, idx_2d in elems:
                tr.add_element(iid, idx_2d)
            new_pid: int = int(sub.add_point3D(rec.points3D[pid].xyz, tr))
            orig_to_sub.append((pid, new_pid))
    return sub, orig_to_sub


def _sync_full_reconstruction_after_sub_solve(
    rec: pycolmap.Reconstruction,
    sub: pycolmap.Reconstruction,
    orig_to_sub: list[tuple[int, int]],
    *,
    refine_camera_model: bool,
) -> None:
    """Copy solved poses (and cameras/rigs when refined) onto `rec`, then refine all 3D points at fixed poses."""
    old_poses: dict[int, pycolmap.Rigid3d] = {
        fid: pycolmap.Rigid3d(frame.rig_from_world.rotation, frame.rig_from_world.translation)
        for fid, frame in rec.frames.items()
        if frame.has_pose
    }
    deltas: dict[int, tuple[Float64[ndarray, "3 3"], Float64[ndarray, "3"]]] = {}
    for fid in sub.reg_frame_ids():
        new_rfw: pycolmap.Rigid3d | None = sub.frame(fid).rig_from_world
        assert new_rfw is not None
        rec.frame(fid).rig_from_world = pycolmap.Rigid3d(new_rfw.rotation, new_rfw.translation)
        delta: pycolmap.Rigid3d = new_rfw.inverse() * old_poses[fid]
        deltas[fid] = (delta.rotation.matrix(), delta.translation)
    if refine_camera_model:
        for cam_id, cam in sub.cameras.items():
            rec.camera(cam_id).params = cam.params.copy()
        for rig_id, rig in sub.rigs.items():
            target_rig: pycolmap.Rig = rec.rig(rig_id)
            for sensor, pose in rig.non_ref_sensors.items():
                if pose is not None:
                    target_rig.set_sensor_from_rig(sensor, pycolmap.Rigid3d(pose.rotation, pose.translation))
    solved_pids: set[int] = set()
    for orig_pid, sub_pid in orig_to_sub:
        if sub_pid in sub.points3D and orig_pid in rec.points3D:
            rec.points3D[orig_pid].xyz = sub.points3D[sub_pid].xyz
            solved_pids.add(orig_pid)

    # Always rigidly transport unselected points into the updated frame poses first so fixed-pose
    # refinement starts near the optimum even when VI-BA corrects multi-metre prior drift.
    img_to_fid: dict[int, int] = {iid: rec.image(iid).frame_id for iid in rec.reg_image_ids()}
    for pid, pt in rec.points3D.items():
        if pid not in solved_pids and pt.track.length() > 0:
            fid = img_to_fid.get(pt.track.elements[0].image_id)
            if fid is not None and fid in deltas:
                rot, trans = deltas[fid]
                pt.xyz = rot @ pt.xyz + trans

    # Refine all 3D points at fixed poses on GPU via CASPAR when every camera model is supported.
    models: frozenset[str] = frozenset(cam.model.name for cam in rec.cameras.values())
    capability = detect_caspar_capability()
    if capability.availability == "available" and models <= capability.supported_camera_models:
        cfg = pycolmap.BundleAdjustmentConfig()
        for iid in rec.reg_image_ids():
            cfg.add_image(iid)
        for fid in rec.reg_frame_ids():
            cfg.set_constant_rig_from_world_pose(fid)
        ba = pycolmap.BundleAdjustmentOptions(
            refine_focal_length=False,
            refine_principal_point=False,
            refine_extra_params=False,
            refine_sensor_from_rig=False,
        )
        ba.backend = pycolmap.BundleAdjustmentBackend.CASPAR
        ba.caspar.solver_iter_max = 20
        pycolmap.create_default_bundle_adjuster(ba, cfg, rec).solve()


def vi_ba_solver_options(
    ba: pycolmap.BundleAdjustmentOptions,
    cfg: pycolmap.BundleAdjustmentConfig,
    problem: pyceres.Problem,
    *,
    num_threads: int,
    max_num_iterations: int,
) -> pyceres.SolverOptions:
    """Build explicit Ceres solver options for joint visual-inertial BA at any capture length.

    Direct sparse Schur handles the banded 1-D IMU chain plus sparse loops cleanly at any rig-frame count,
    whereas COLMAP's default >1,000-image fallback to iterative Schur with block-diagonal Jacobi cannot
    precondition chain-coupled inertial states. Traditional Dogleg takes full Gauss-Newton steps along the
    low-frequency visual-inertial valley without over-damping.
    """
    solver = pyceres.SolverOptions(ba.ceres.create_solver_options(cfg, problem))
    solver.linear_solver_type = pyceres.LinearSolverType.SPARSE_SCHUR
    solver.sparse_linear_algebra_library_type = pyceres.SparseLinearAlgebraLibraryType.SUITE_SPARSE
    solver.trust_region_strategy_type = pyceres.TrustRegionStrategyType.DOGLEG
    solver.dogleg_type = pyceres.DoglegType.TRADITIONAL_DOGLEG
    solver.num_threads = num_threads
    solver.max_num_iterations = max_num_iterations
    solver.function_tolerance = VI_BA_FUNCTION_TOLERANCE
    solver.update_state_every_iteration = False
    return solver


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
    subsample_threshold_points: int = VI_BA_SUBSAMPLE_THRESHOLD_POINTS,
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

    # Zero-baseline rigs (monocular / shared-centre cube) have no stereo baseline to anchor visual scale.
    # Solve global metric scale once with fixed poses (~20 ms) before bias reintegration and joint VI-BA,
    # pivoting around the gauge frame so its world position stays fixed.
    if shares_one_centre(rec):
        imu_from_ref, poses, states, gravity = initial_inertial_states(rec, reference, track, frames, registered)
        scale: float = _estimate_monocular_scale(edges, frames, imu_from_ref, poses, states, gravity, num_threads)
        if abs(scale - 1.0) > 1e-3:
            anchor_rfw: pycolmap.Rigid3d | None = rec.frame(frames[0]).rig_from_world
            assert anchor_rfw is not None
            anchor_world: Float64[ndarray, "3"] = np.asarray(anchor_rfw.inverse().translation, dtype=np.float64)
            rec.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(), (1.0 - scale) * anchor_world))

    use_sub: bool = subsample_threshold_points > 0 and rec.num_points3D() > subsample_threshold_points
    orig_to_sub: list[tuple[int, int]] = []
    if use_sub:
        max_obs_per_img: int = max(100, VI_BA_RIG_OBSERVATION_CAP // max(1, len(rec.cameras)))
        target_rec, orig_to_sub = _build_sub_reconstruction(rec, max_obs_per_img)
    else:
        target_rec = rec

    imu_from_ref, poses, states, gravity = initial_inertial_states(target_rec, reference, track, frames, registered)
    _warm_start_and_reintegrate(edges, frames, imu_from_ref, poses, states, gravity, num_threads)
    log_scale: Float64[ndarray, "1"] = np.zeros(1)
    cfg: pycolmap.BundleAdjustmentConfig = ba_config(target_rec, frames[0])
    auto_refine_cube: bool = not refine_camera_model and _is_shared_centre_pinhole_rig(target_rec)
    refine_any_camera: bool = refine_camera_model or auto_refine_cube
    ba = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=refine_any_camera,
        refine_principal_point=auto_refine_cube,
        refine_extra_params=False,
        refine_sensor_from_rig=refine_any_camera,
    )
    ba.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    ba.ceres.loss_function_scale = VI_BA_CAUCHY_SCALE_PX
    ba.ceres.solver_options.num_threads = num_threads
    init_cam_params: dict[int, Float64[ndarray, " p"]] = (
        {cid: np.asarray(cam.params, dtype=np.float64).copy() for cid, cam in target_rec.cameras.items()} if auto_refine_cube else {}
    )
    summary = pyceres.SolverSummary()
    with fixed_sensor_poses_preserved(target_rec, ba), ceres_rig_adjuster(ba, cfg, target_rec) as adjuster:
        problem: pyceres.Problem = adjuster.problem
        add_imu_factors(problem, edges, frames, imu_from_ref, poses, states, gravity, log_scale)
        if auto_refine_cube:
            for cid, cam in target_rec.cameras.items():
                if problem.has_parameter_block(cam.params):
                    prior_mean: Float64[ndarray, " p"] = init_cam_params[cid]
                    prior_cov: Float64[ndarray, "p p"] = np.diag(np.full(len(prior_mean), CUBE_CAMERA_PRIOR_SIGMA_PX**2, dtype=np.float64))
                    problem.add_residual_block(pyceres.factors.NormalPrior(prior_mean, prior_cov), None, [cam.params])
        solver: pyceres.SolverOptions = vi_ba_solver_options(
            ba, cfg, problem, num_threads=num_threads, max_num_iterations=max_num_iterations
        )
        if refine_camera_model:
            solver.function_tolerance = 1e-6
        elif auto_refine_cube:
            solver.function_tolerance = 1e-5
        start: float = time.perf_counter()
        pyceres.solve(solver, problem, summary)
        seconds: float = time.perf_counter() - start
    if not summary.IsSolutionUsable():
        raise SolverFailure(summary.BriefReport())
    if use_sub:
        _sync_full_reconstruction_after_sub_solve(rec, target_rec, orig_to_sub, refine_camera_model=refine_any_camera)
        manager.filter_all_points3D(10.0, 0.5)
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
    )
