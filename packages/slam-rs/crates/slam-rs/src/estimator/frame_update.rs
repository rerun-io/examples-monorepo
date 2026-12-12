//! The non-keyframe update: solve only the newest state against fixed landmarks
//! and its IMU factor (D76). It runs when `port.frame_update_max_iterations > 0`
//! and no keyframe was taken. Zero keeps the full-window schedule.
//!
//! The residuals, Jacobians, robust weights, IMU factor, damped solve, damping
//! policy and convergence predicate are shared with the window solve. The prior
//! covers frozen blocks, while the newest state is unfrozen, so its cost is
//! constant in this update. If the prior does order the newest state, this path
//! declines the frame and the joint solve handles it.
//!
//! Lambda resets each frame; diagonal damping, the shared backtracking budget,
//! negated increment and Nielsen update follow the window loop. With no landmark
//! elimination, predicted decrease is `−(inc·b + ½ incᵀ H inc)` directly.

use kornia_staging_algebra::Scalar;
#[cfg(test)]
use kornia_staging_sensors::imu::CombinedImuSample;
use kornia_staging_sensors::imu::IntegratedImuMeasurement;
use nalgebra::{DMatrix, DVector, Matrix2x6, Matrix4, Matrix6, Vector2, Vector6};

use super::optimize::{LmIteration, LmTermination, STEP_TOLERANCE, SolveOutcome, damped_solve};
use super::{EstimatorError, SqrtKeypointVio, StageTimings, lm_converged};
use crate::ba_base::BundleAdjustmentBase;
#[cfg(test)]
use crate::ba_base::linearize_point;
use crate::duration_ns;
use crate::imu::{ImuBlock, ImuLinData};
use crate::lie::{Se3, eigen_maxi};
use crate::linearize::{LandmarkBlockOptions, compute_error_weight, linearize_relative_pose};
use crate::types::{
    FrameId, LandmarkId, POSE_SIZE, POSE_VEL_BIAS_SIZE, PoseVelBiasStateWithLin, TimeCamId,
    Vector15,
};
use kornia_staging_slam::factors::LinearizePointOut;

/// Which precondition sent a frameset back to the joint solve.
///
/// `SqrtKeypointVio::frame_update` serves only a frameset whose newest state
/// is genuinely joined to its predecessor by the preintegration the joint solve
/// itself would use, and only while the prior leaves that state free. Naming
/// each refusal is what makes "the update never engaged on this clip" a
/// measurement rather than a guess: the variant travels out through
/// [`FrameUpdateOutcome`] on every [`super::FrameStats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameUpdateDecline {
    /// The newest state in the window is not this frameset's.
    NotNewest,
    /// The newest state has no predecessor in the window.
    NoPredecessor,
    /// No preintegration in `imu_meas` starts at the predecessor.
    NoImuFactor,
    /// The preintegration that starts at the predecessor does not end at this
    /// frameset, so it is not the factor that joins the two.
    ImuIntervalGap,
    /// The marginalization prior orders the newest state, so its gradient here
    /// is not zero and a solve that omits it would be wrong.
    PriorOrdersState,
}

/// What the frame update did with one frameset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameUpdateOutcome {
    /// The knob is off, the frameset took a keyframe, or the warmup still owns
    /// the window: `SqrtKeypointVio::frame_update` was never called.
    NotAttempted,
    /// The frame update solved this frameset.
    Taken,
    /// A precondition refused it and the joint solve ran instead.
    Declined(FrameUpdateDecline),
}

/// Either the solve, or the precondition that refused the frameset.
pub(super) type FrameUpdateResult<S> = Result<SolveOutcome<S>, FrameUpdateDecline>;

impl FrameUpdateOutcome {
    /// A stable name per outcome, for the Python snapshot and for logs.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotAttempted => "not_attempted",
            Self::Taken => "taken",
            Self::Declined(FrameUpdateDecline::NotNewest) => "declined_not_newest",
            Self::Declined(FrameUpdateDecline::NoPredecessor) => "declined_no_predecessor",
            Self::Declined(FrameUpdateDecline::NoImuFactor) => "declined_no_imu_factor",
            Self::Declined(FrameUpdateDecline::ImuIntervalGap) => "declined_imu_interval_gap",
            Self::Declined(FrameUpdateDecline::PriorOrdersState) => "declined_prior_orders_state",
        }
    }
}

/// One (host camera, target camera) pair's relative pose and its Jacobian with
/// respect to the target, evaluated once per linearization.
///
/// The host is a landmark's `host_kf_id`; the target frame is the newest state,
/// so the camera id is all that distinguishes one target from another.
#[derive(Debug, Clone, Copy)]
struct RelPose<S: Scalar> {
    t_t_h: Matrix4<S>,
    d_rel_d_t: Matrix6<S>,
}

/// Pre-resolved fixed-landmark observation for the current frame update.
/// Avoids repeating two `BTreeMap` lookups and linear relative-pose scans on every LM trial.
#[derive(Debug, Clone, Copy)]
struct FrameObs<S: Scalar> {
    lm_id: LandmarkId,
    tcid_t: TimeCamId,
    host_kf_id: TimeCamId,
    /// Index into `FrameUpdateScratch::pair_keys` (`usize::MAX` when `host_kf_id == tcid_t`).
    rel_idx: usize,
    direction: Vector2<S>,
    inv_dist: S,
    kpt_obs: Vector2<S>,
}

/// Everything one [`SqrtKeypointVio::frame_update`] works in that outlives the
/// call.
///
/// Same reasoning as [`super::optimize::OptimizeScratch`] (D73): the buffers are
/// reset or fully overwritten before each read, so holding them changes the
/// allocation and not the arithmetic, and the loop runs two or three times a
/// frame on six framesets in seven.
#[derive(Debug, Clone)]
pub(super) struct FrameUpdateScratch<S: Scalar> {
    /// The normal equations at the point the loop is standing on.
    h: DMatrix<S>,
    /// See [`Self::h`].
    b: DVector<S>,
    /// The normal equations at the trial point, which become [`Self::h`] and
    /// [`Self::b`] when the step is accepted.
    h_trial: DMatrix<S>,
    /// See [`Self::h_trial`].
    b_trial: DVector<S>,
    /// Reused double-precision storage for the scaled, damped normal matrix.
    /// The increment [`damped_solve`] writes and the loop then negates.
    increment: DVector<S>,
    /// Unique `(host, target_cam)` pair keys for the current frameset, indexed by `FrameObs::rel_idx`.
    pair_keys: Vec<(TimeCamId, usize)>,
    /// The evaluated relative poses & target Jacobians aligned 1:1 with `pair_keys`.
    rel_poses: Vec<RelPose<S>>,
    /// Evaluated `t_t_h` matrices aligned 1:1 with `pair_keys` for error-only trials.
    rel_mats: Vec<Matrix4<S>>,
    /// Current-frame observations in landmark then camera order, with fixed landmark
    /// geometry resolved once before the LM loop.
    observations: Vec<FrameObs<S>>,
}

impl<S: Scalar> Default for FrameUpdateScratch<S> {
    /// Buffers at their final size: unlike the window's, this system's shape is
    /// a compile-time constant.
    fn default() -> Self {
        Self {
            h: DMatrix::zeros(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE),
            b: DVector::zeros(POSE_VEL_BIAS_SIZE),
            h_trial: DMatrix::zeros(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE),
            b_trial: DVector::zeros(POSE_VEL_BIAS_SIZE),
            increment: DVector::zeros(POSE_VEL_BIAS_SIZE),
            pair_keys: Vec::new(),
            rel_poses: Vec::new(),
            rel_mats: Vec::new(),
            observations: Vec::new(),
        }
    }
}

impl<S: Scalar> SqrtKeypointVio<S> {
    /// Solve the newest state against fixed landmarks and its IMU factor.
    ///
    /// `Err(FrameUpdateDecline)` means the frameset is not one this can serve —
    /// no previous state, no IMU factor joining it to this one, or a prior that
    /// orders the newest state — and the caller must run the joint solve
    /// instead. Every one of those tests reads the window alone, so a replay
    /// repeats the choice, and the variant is reported per frameset so a clip
    /// where the update never engages says which precondition refused it.
    ///
    /// # Errors
    ///
    /// [`EstimatorError::BundleAdjustment`] where a pose the residual needs is
    /// not in the window, and [`EstimatorError::Linearize`] where the camera id
    /// of an observation is not in the rig.
    pub(super) fn frame_update(
        &mut self,
        t_ns: i64,
    ) -> Result<FrameUpdateResult<S>, EstimatorError> {
        // The newest state has to be this frameset's, and it has to have a
        // predecessor and the preintegration that joins them.
        if self.ba.frame_states.keys().next_back() != Some(&t_ns) {
            return Ok(Err(FrameUpdateDecline::NotNewest));
        }
        let Some(prev_t_ns) = self.ba.frame_states.keys().rev().nth(1).copied() else {
            return Ok(Err(FrameUpdateDecline::NoPredecessor));
        };
        let Some(meas) = self.imu_meas.get(&prev_t_ns) else {
            return Ok(Err(FrameUpdateDecline::NoImuFactor));
        };
        if prev_t_ns.checked_add(meas.dt_ns()) != Some(t_ns) {
            return Ok(Err(FrameUpdateDecline::ImuIntervalGap));
        }
        // The prior is a quadratic in blocks frozen at a linearization point and
        // the newest state is not one, so it cannot order it; if it ever does,
        // its gradient is not zero here and this solve would be wrong.
        if self.marg_data.order.get(t_ns).is_some() {
            return Ok(Err(FrameUpdateDecline::PriorOrdersState));
        }

        let mut lm: Vec<LmIteration<S>> = Vec::new();
        let mut timings: StageTimings = StageTimings::default();
        let imu_lin: ImuLinData<S> = self.imu_lin_data();
        let options: LandmarkBlockOptions<S> = LandmarkBlockOptions {
            huber_parameter: self.ba.huber_thresh,
            obs_std_dev: self.ba.obs_std_dev,
            ..LandmarkBlockOptions::default()
        };

        let Self {
            ref mut ba,
            ref mut damping,
            ref mut frame_scratch,
            ref imu_meas,
            ref config,
            ..
        } = *self;
        let FrameUpdateScratch {
            ref mut h,
            ref mut b,
            ref mut h_trial,
            ref mut b_trial,
            ref mut increment,
            ref mut pair_keys,
            ref mut rel_poses,
            ref mut rel_mats,
            ref mut observations,
        } = *frame_scratch;
        let Some(meas) = imu_meas.get(&prev_t_ns) else {
            // Unreachable: the same lookup succeeded above and nothing since has
            // touched `imu_meas`.
            return Ok(Err(FrameUpdateDecline::NoImuFactor));
        };

        // D11: the trust region has no memory across framesets.
        damping.lambda = S::from_literal(config.vio_lm_lambda_initial);
        frame_observations(ba, t_ns, observations, pair_keys)?;

        let mark: std::time::Instant = std::time::Instant::now();
        let (mut error_total, _): (S, S) = linearize_state(
            ba,
            meas,
            &imu_lin,
            prev_t_ns,
            t_ns,
            &options,
            observations,
            pair_keys,
            h,
            b,
            rel_poses,
        )?;
        timings.linearize_ns += duration_ns(mark);

        let mut it: i32 = 0;
        let mut termination: Option<LmTermination> = None;
        let mut backtrack: i32 = 0;
        while it <= config.port_frame_update_max_iterations && termination.is_none() {
            let mark: std::time::Instant = std::time::Instant::now();
            let (inc_valid, solve_attempts): (bool, u32) = damped_solve(h, b, damping, increment);
            if !inc_valid {
                return Err(EstimatorError::NumericallyInvalid { t_ns });
            }
            timings.solver_ns += duration_ns(mark);

            // D13: negate, then apply.
            increment.neg_mut();
            let inc: Vector15<S> = Vector15::from_iterator(increment.iter().copied());

            // `−(inc·b + ½ incᵀ H inc)`, the model's predicted decrease. With no
            // eliminated block this is `backSubstitute`'s sum in closed form.
            let mut linear: S = S::zero();
            let mut quadratic: S = S::zero();
            for i in 0..POSE_VEL_BIAS_SIZE {
                linear += inc[i] * b[i];
                for j in 0..POSE_VEL_BIAS_SIZE {
                    quadratic += inc[i] * h[(i, j)] * inc[j];
                }
            }
            let l_diff: S = -(linear + S::from_literal(0.5) * quadratic);

            let Some(state) = ba.frame_states.get_mut(&t_ns) else {
                // Unreachable: the key came from this map and nothing removes
                // one inside the loop.
                return Err(EstimatorError::PreviousStateMissing { t_ns });
            };
            state.backup();
            state.apply_inc(&inc);

            // folded left to right like the window's.
            let mut step_norminf: S = S::zero();
            for value in inc.iter() {
                step_norminf = eigen_maxi(step_norminf, value.abs());
            }

            let mark: std::time::Instant = std::time::Instant::now();
            // When this is the final allowed iteration or `step_norminf` already guarantees
            // convergence on acceptance, neither an accepted nor a rejected trial will ever
            // solve with `(h_trial, b_trial)` again — evaluate only the scalar objective.
            let skip_hessian: bool = it == config.port_frame_update_max_iterations
                || step_norminf < S::from_literal(STEP_TOLERANCE);
            let (error_after, imu_after): (S, S) = if skip_hessian {
                evaluate_state_error(
                    ba,
                    meas,
                    &imu_lin,
                    prev_t_ns,
                    t_ns,
                    &options,
                    observations,
                    pair_keys,
                    rel_mats,
                )?
            } else {
                linearize_state(
                    ba,
                    meas,
                    &imu_lin,
                    prev_t_ns,
                    t_ns,
                    &options,
                    observations,
                    pair_keys,
                    h_trial,
                    b_trial,
                    rel_poses,
                )?
            };
            timings.error_ns += duration_ns(mark);

            let f_diff: S = error_total - error_after;
            let relative_decrease: S = f_diff / l_diff;
            let step_is_valid: bool = l_diff > S::zero();
            let accepted: bool = step_is_valid && relative_decrease > S::zero();

            lm.push(LmIteration {
                iteration: it,
                backtrack,
                error_before: error_total,
                error_after,
                // The frame update's objective is two terms, not five: it has
                // no prior, and `ImuBlock` returns the preintegration and the
                // two bias random walks already summed.
                vision_error: error_after - imu_after,
                imu_error: imu_after,
                bias_gyro_error: S::zero(),
                bias_accel_error: S::zero(),
                marg_prior_error: S::zero(),
                l_diff,
                f_diff,
                relative_decrease,
                lambda: damping.lambda,
                step_norminf,
                solve_attempts,
                step_is_valid,
                accepted,
            });

            if accepted {
                damping.accept(relative_decrease);
                it += 1;
                backtrack = 0;

                // The trial point is where the loop now stands, and its
                // linearization is already built.
                std::mem::swap(h, h_trial);
                std::mem::swap(b, b_trial);
                error_total = error_after;

                if lm_converged(f_diff, step_norminf) {
                    termination = Some(LmTermination::Converged);
                }
                continue;
            }

            damping.escalate();
            let Some(state) = ba.frame_states.get_mut(&t_ns) else {
                // Unreachable, as above.
                return Err(EstimatorError::PreviousStateMissing { t_ns });
            };
            state.restore();
            it += 1;
            backtrack += 1;
            if damping.exhausted() {
                termination = Some(LmTermination::MaxDamping);
            }
        }

        Ok(Ok((
            lm,
            termination.unwrap_or(LmTermination::MaxIterations),
            timings,
        )))
    }
}

/// Use the host-to-target adjacency to visit only observations in this frame,
/// resolving fixed landmark geometry and unique `(host, target_cam)` pair indices once before LM.
/// Sorting restores the former landmark-by-camera accumulation order.
fn frame_observations<S: Scalar>(
    ba: &BundleAdjustmentBase<S>,
    t_ns: FrameId,
    observations: &mut Vec<FrameObs<S>>,
    pair_keys: &mut Vec<(TimeCamId, usize)>,
) -> Result<(), EstimatorError> {
    observations.clear();
    pair_keys.clear();
    let start = TimeCamId::new(t_ns, 0);
    let end = TimeCamId::new(t_ns, ba.cameras().len());
    for targets in ba.lmdb.observations().values() {
        for (&target, landmarks) in targets.range(start..end) {
            for &lm_id in landmarks {
                let lm = ba
                    .lmdb
                    .get_landmark(lm_id)
                    .ok_or(crate::ba_base::BaError::InconsistentLandmark(lm_id))?;
                let kpt_obs = lm
                    .obs
                    .get(&target)
                    .ok_or(crate::ba_base::BaError::InconsistentLandmark(lm_id))?;
                observations.push(FrameObs {
                    lm_id,
                    tcid_t: target,
                    host_kf_id: lm.host_kf_id,
                    rel_idx: usize::MAX,
                    direction: lm.direction,
                    inv_dist: lm.inv_dist,
                    kpt_obs: *kpt_obs,
                });
            }
        }
    }
    observations.sort_unstable_by_key(|o| (o.lm_id, o.tcid_t));
    for obs in observations.iter_mut() {
        if obs.host_kf_id == obs.tcid_t {
            obs.rel_idx = usize::MAX;
        } else if let Some(idx) = pair_keys
            .iter()
            .position(|&(h, c)| h == obs.host_kf_id && c == obs.tcid_t.cam_id)
        {
            obs.rel_idx = idx;
        } else {
            let idx = pair_keys.len();
            pair_keys.push((obs.host_kf_id, obs.tcid_t.cam_id));
            obs.rel_idx = idx;
        }
    }
    Ok(())
}

/// Evaluate only the scalar objective `(total_error, imu_error)` at the trial state without
/// computing pose Jacobians or `H`/`b`. Bit-exact with [`linearize_state`].
#[expect(clippy::too_many_arguments, reason = "every buffer is the caller's")]
fn evaluate_state_error<S: Scalar>(
    ba: &BundleAdjustmentBase<S>,
    meas: &IntegratedImuMeasurement<S>,
    imu_lin: &ImuLinData<S>,
    prev_t_ns: FrameId,
    t_ns: FrameId,
    options: &LandmarkBlockOptions<S>,
    observations: &[FrameObs<S>],
    pair_keys: &[(TimeCamId, usize)],
    rel_mats: &mut Vec<Matrix4<S>>,
) -> Result<(S, S), EstimatorError> {
    rel_mats.clear();
    let state_t = ba.get_pose_state_with_lin(t_ns)?;
    let cameras = ba.cameras();
    let t_i_c = &ba.calib.t_i_c;
    for &(tcid_h, cam_id) in pair_keys {
        let state_h = ba.get_pose_state_with_lin(tcid_h.frame_id)?;
        let t_i_c_h: &Se3<S> =
            t_i_c
                .get(tcid_h.cam_id)
                .ok_or(crate::linearize::LinearizeError::UnknownCamera {
                    cam_id: tcid_h.cam_id,
                    camera_count: t_i_c.len(),
                })?;
        let t_i_c_t: &Se3<S> =
            t_i_c
                .get(cam_id)
                .ok_or(crate::linearize::LinearizeError::UnknownCamera {
                    cam_id,
                    camera_count: t_i_c.len(),
                })?;
        let rel: Se3<S> = kornia_staging_slam::factors::compute_rel_pose(
            state_h.pose(),
            t_i_c_h,
            state_t.pose(),
            t_i_c_t,
            None,
            None,
        );
        rel_mats.push(rel.matrix());
    }

    let identity = Matrix4::identity();
    let std2 = options.obs_std_dev * options.obs_std_dev;
    let mut error: S = S::zero();
    for obs in observations {
        let cam_id = obs.tcid_t.cam_id;
        let camera =
            cameras
                .get(cam_id)
                .ok_or(crate::linearize::LinearizeError::UnknownCamera {
                    cam_id,
                    camera_count: cameras.len(),
                })?;
        let t_t_h: &Matrix4<S> = if obs.rel_idx == usize::MAX {
            &identity
        } else {
            &rel_mats[obs.rel_idx]
        };
        let mut res: Vector2<S> = Vector2::zeros();
        let valid: bool = kornia_staging_slam::factors::linearize_point(
            &obs.kpt_obs,
            &obs.direction,
            obs.inv_dist,
            t_t_h,
            &camera.inner,
            &mut res,
            &mut LinearizePointOut::default(),
        )
        .is_ok();
        if options.use_valid_projections_only && !valid {
            continue;
        }
        let res_squared: S = res[0] * res[0] + res[1] * res[1];
        let (weighted_error, _) = compute_error_weight(res_squared, options);
        error += weighted_error / std2;
    }

    let start_state: &PoseVelBiasStateWithLin<S> =
        ba.frame_states
            .get(&prev_t_ns)
            .ok_or(EstimatorError::ImuFactorStateMissing {
                start_t_ns: prev_t_ns,
                end_t_ns: t_ns,
                missing_t_ns: prev_t_ns,
            })?;
    let end_state: &PoseVelBiasStateWithLin<S> =
        ba.frame_states
            .get(&t_ns)
            .ok_or(EstimatorError::ImuFactorStateMissing {
                start_t_ns: prev_t_ns,
                end_t_ns: t_ns,
                missing_t_ns: t_ns,
            })?;
    let imu_error: S = ImuBlock::error_only(meas, imu_lin, start_state, end_state);
    error += imu_error;
    Ok((error, imu_error))
}

/// Fill `h` and `b` with the newest state's normal equations at its current
/// value, and return `(the cost there, the IMU factor's share of it)`.
#[expect(clippy::too_many_arguments, reason = "every buffer is the caller's")]
fn linearize_state<S: Scalar>(
    ba: &BundleAdjustmentBase<S>,
    meas: &IntegratedImuMeasurement<S>,
    imu_lin: &ImuLinData<S>,
    prev_t_ns: FrameId,
    t_ns: FrameId,
    options: &LandmarkBlockOptions<S>,
    observations: &[FrameObs<S>],
    pair_keys: &[(TimeCamId, usize)],
    h: &mut DMatrix<S>,
    b: &mut DVector<S>,
    rel_poses: &mut Vec<RelPose<S>>,
) -> Result<(S, S), EstimatorError> {
    h.fill(S::zero());
    b.fill(S::zero());
    rel_poses.clear();
    let mut error: S = S::zero();

    let state_t = ba.get_pose_state_with_lin(t_ns)?;
    let cameras = ba.cameras();
    let t_i_c = &ba.calib.t_i_c;
    for &(tcid_h, cam_id) in pair_keys {
        let state_h = ba.get_pose_state_with_lin(tcid_h.frame_id)?;
        let t_i_c_h: &Se3<S> =
            t_i_c
                .get(tcid_h.cam_id)
                .ok_or(crate::linearize::LinearizeError::UnknownCamera {
                    cam_id: tcid_h.cam_id,
                    camera_count: t_i_c.len(),
                })?;
        let t_i_c_t: &Se3<S> =
            t_i_c
                .get(cam_id)
                .ok_or(crate::linearize::LinearizeError::UnknownCamera {
                    cam_id,
                    camera_count: t_i_c.len(),
                })?;
        let mut d_rel_d_t: Matrix6<S> = Matrix6::zeros();
        let rel: Se3<S> = linearize_relative_pose(
            &state_h,
            &state_t,
            t_i_c_h,
            t_i_c_t,
            None,
            Some(&mut d_rel_d_t),
        );
        rel_poses.push(RelPose {
            t_t_h: rel.matrix(),
            d_rel_d_t,
        });
    }

    let identity = Matrix4::identity();
    let std2 = options.obs_std_dev * options.obs_std_dev;
    let mut h6: Matrix6<S> = Matrix6::zeros();
    let mut b6: Vector6<S> = Vector6::zeros();

    for obs in observations {
        let cam_id = obs.tcid_t.cam_id;
        let camera =
            cameras
                .get(cam_id)
                .ok_or(crate::linearize::LinearizeError::UnknownCamera {
                    cam_id,
                    camera_count: cameras.len(),
                })?;

        if obs.rel_idx == usize::MAX {
            // Identical image pair (`tcid_h == tcid_t`): `d_rel_d_t == 0`, so only scalar error contributes.
            let mut res: Vector2<S> = Vector2::zeros();
            let valid: bool = kornia_staging_slam::factors::linearize_point(
                &obs.kpt_obs,
                &obs.direction,
                obs.inv_dist,
                &identity,
                &camera.inner,
                &mut res,
                &mut LinearizePointOut::default(),
            )
            .is_ok();
            if options.use_valid_projections_only && !valid {
                continue;
            }
            let res_squared: S = res[0] * res[0] + res[1] * res[1];
            let (weighted_error, _) = compute_error_weight(res_squared, options);
            error += weighted_error / std2;
            continue;
        }

        let rel = &rel_poses[obs.rel_idx];
        let mut res: Vector2<S> = Vector2::zeros();
        let mut d_res_d_xi: Matrix2x6<S> = Matrix2x6::zeros();
        let valid: bool = kornia_staging_slam::factors::linearize_point(
            &obs.kpt_obs,
            &obs.direction,
            obs.inv_dist,
            &rel.t_t_h,
            &camera.inner,
            &mut res,
            &mut LinearizePointOut {
                d_res_d_xi: Some(&mut d_res_d_xi),
                d_res_d_p: None,
                proj: None,
            },
        )
        .is_ok();
        if options.use_valid_projections_only && !valid {
            continue;
        }
        if !d_res_d_xi.iter().all(|v| v.to_f64().is_finite()) {
            log::warn!(
                "d_res_d_xi is not valid in the frame update, lm = {:?}",
                obs.lm_id
            );
            d_res_d_xi.fill(S::zero());
        }

        let res_squared: S = res[0] * res[0] + res[1] * res[1];
        let (weighted_error, weight) = compute_error_weight(res_squared, options);
        let sqrt_weight: S = weight.sqrt() / options.obs_std_dev;
        error += weighted_error / std2;

        d_res_d_xi *= sqrt_weight;
        let jacobian: Matrix2x6<S> = d_res_d_xi * rel.d_rel_d_t;
        let residual: Vector2<S> = res * sqrt_weight;
        // Accumulate symmetric upper triangle of `J^T J` (21 ops instead of 36).
        for j in 0..POSE_SIZE {
            let j0 = jacobian[(0, j)];
            let j1 = jacobian[(1, j)];
            for i in 0..=j {
                h6[(i, j)] += jacobian[(0, i)] * j0 + jacobian[(1, i)] * j1;
            }
            b6[j] += j0 * residual[0] + j1 * residual[1];
        }
    }
    for j in 0..POSE_SIZE {
        for i in 0..=j {
            let v = h6[(i, j)];
            h[(i, j)] = v;
            h[(j, i)] = v;
        }
        b[j] = b6[j];
    }

    // The previous state is fixed, so form only the newest-state contribution.
    let start_state: &PoseVelBiasStateWithLin<S> =
        ba.frame_states
            .get(&prev_t_ns)
            .ok_or(EstimatorError::ImuFactorStateMissing {
                start_t_ns: prev_t_ns,
                end_t_ns: t_ns,
                missing_t_ns: prev_t_ns,
            })?;
    let end_state: &PoseVelBiasStateWithLin<S> =
        ba.frame_states
            .get(&t_ns)
            .ok_or(EstimatorError::ImuFactorStateMissing {
                start_t_ns: prev_t_ns,
                end_t_ns: t_ns,
                missing_t_ns: t_ns,
            })?;
    let imu_error: S =
        ImuBlock::add_end_state_h_b(meas, imu_lin, start_state, end_state, h, b);
    error += imu_error;

    Ok((error, imu_error))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use nalgebra::{Vector3, Vector4};

    use super::*;
    use crate::calib::Calibration;
    use crate::camera::SlamCamera;
    use crate::config::VioConfig;
    use crate::landmark::{Landmark, StereographicParam};
    use crate::lie::So3;
    use crate::types::{LandmarkId, PoseStateWithLin, PoseVelBiasState};
    use kornia_staging_sensors::imu::ImuNoise;
    use kornia_staging_slam::factors::compute_rel_pose;

    const CALIB: &str = include_str!("../../tests/fixtures/msdmi_calib.json");
    const CONFIG: &str = include_str!("../../../../configs/msdmi_config.json");
    /// The four-camera MGO rig, which is what MGO09 replays.
    const CALIB_4: &str = include_str!("../../tests/fixtures/msdmg_calib.json");
    /// See [`CALIB_4`].
    const CONFIG_4: &str = include_str!("../../../../configs/msdmg_config.json");

    /// The host keyframe, the previous state and the newest state.
    const HOST_T_NS: i64 = 0;
    /// See [`HOST_T_NS`].
    const PREV_T_NS: i64 = 20_000_000;
    /// See [`HOST_T_NS`].
    const CURRENT_T_NS: i64 = 40_000_000;

    /// A window whose IMU factor and whose observations both point at one pose.
    ///
    /// The host keyframe sits at the origin and hosts twelve landmarks two
    /// metres out. The truth is *defined* as the preintegration's prediction from
    /// the previous state, so the IMU residual is zero there, and every pixel is
    /// the projection of a landmark through that same pose, so the reprojection
    /// residual is zero there too. The global minimum is therefore the truth at
    /// cost zero, which is what makes this a known answer rather than a
    /// regression baseline.
    ///
    /// Returns the estimator with the newest state left **at** the truth, and the
    /// truth beside it.
    fn a_window(iterations: i32) -> (SqrtKeypointVio<f64>, PoseVelBiasState<f64>) {
        a_window_on(CALIB, CONFIG, iterations, None)
    }

    /// [`a_window`] on a named rig, so the same known answer can be asked of a
    /// two-camera and a four-camera window.
    ///
    /// `skip_camera` files no observation from that target camera, which is how
    /// a test asks what one camera was contributing.
    fn a_window_on(
        calib: &str,
        config: &str,
        iterations: i32,
        skip_camera: Option<usize>,
    ) -> (SqrtKeypointVio<f64>, PoseVelBiasState<f64>) {
        let mut config: VioConfig = VioConfig::from_json_str(config).unwrap();
        config.port_frame_update_max_iterations = iterations;
        let calibration: Calibration<f64> = Calibration::from_json_str(calib).unwrap();
        let gravity: Vector3<f64> = Vector3::new(0.0, 0.0, -9.81);
        let mut vio: SqrtKeypointVio<f64> = SqrtKeypointVio::new(calibration, config).unwrap();

        // The host keyframe, frozen as a marginalized pose block is.
        vio.kf_ids.insert(HOST_T_NS);
        vio.ba.frame_poses.insert(
            HOST_T_NS,
            PoseStateWithLin::new(HOST_T_NS, Se3::identity(), true),
        );

        // The previous state, half a metre along `x` and looking the same way.
        let zero: Vector3<f64> = Vector3::zeros();
        let previous: PoseVelBiasState<f64> = PoseVelBiasState::new(
            PREV_T_NS,
            Se3::new(So3::identity(), Vector3::new(0.5, 0.0, 0.0)),
            Vector3::new(0.1, 0.0, 0.0),
            zero,
            zero,
        );
        vio.ba
            .frame_states
            .insert(PREV_T_NS, PoseVelBiasStateWithLin::new(previous, false));

        // One preintegrated interval over the 20 ms between them, folded sample
        // by sample at the rig's own rate and with the rig's own noise, exactly
        // as `process_frame` folds it: a single wide step leaves the covariance
        // stiff enough that the whitened problem has no significant digits left.
        // Gravity is cancelled, so the motion is the previous velocity plus a
        // small turn.
        let noise: ImuNoise<f64> = crate::imu::noise_from_calibration(&vio.ba.calib).unwrap();
        let mut meas: IntegratedImuMeasurement<f64> =
            IntegratedImuMeasurement::new(PREV_T_NS, &zero, &zero);
        let step_ns: i64 = (1e9 / vio.ba.calib.imu_update_rate) as i64;
        let mut t_ns: i64 = PREV_T_NS + step_ns;
        while t_ns <= CURRENT_T_NS {
            meas.integrate(
                &CombinedImuSample {
                    timestamp_ns: t_ns,
                    gyro: kornia_algebra::Vec3F64::new(0.05, -0.03, 0.02),
                    accel: kornia_algebra::Vec3F64::new(0.0, 0.0, 9.81),
                },
                &noise,
            )
            .unwrap();
            t_ns += step_ns;
        }
        let predicted = meas.predict_state(&previous.pose_vel_state(), &gravity);
        let truth: PoseVelBiasState<f64> = PoseVelBiasState::new(
            CURRENT_T_NS,
            predicted.t_w_i,
            predicted.vel_w_i,
            previous.bias_gyro,
            previous.bias_accel,
        );
        vio.imu_meas.insert(PREV_T_NS, meas);
        vio.ba
            .frame_states
            .insert(CURRENT_T_NS, PoseVelBiasStateWithLin::new(truth, false));
        vio.last_state_t_ns = CURRENT_T_NS;
        vio.opt_started = true;

        // Twelve landmarks in a grid two metres in front of the host camera,
        // each observed by every camera that can see it — at the pixel the truth
        // projects it to, which is what makes the truth a zero-cost point.
        let cameras: Vec<SlamCamera<f64>> = vio.ba.cameras().to_vec();
        let host: TimeCamId = TimeCamId::new(HOST_T_NS, 0);
        let mut next_id: u64 = 0;
        for row in -1..=1_i32 {
            for column in -2..=1_i32 {
                let point: Vector4<f64> =
                    Vector4::new(f64::from(column) * 0.3, f64::from(row) * 0.3, 2.0, 0.0);
                let landmark: Landmark<f64> = Landmark::new(
                    LandmarkId(next_id),
                    host,
                    StereographicParam::project(&point),
                    1.0 / point.fixed_rows::<3>(0).norm(),
                );
                next_id += 1;

                let mut filed: bool = false;
                for (cam_id, camera) in cameras.iter().enumerate() {
                    if skip_camera == Some(cam_id) {
                        continue;
                    }
                    let rel: Se3<f64> = compute_rel_pose(
                        &Se3::identity(),
                        &vio.ba.calib.t_i_c[host.cam_id],
                        &truth.t_w_i,
                        &vio.ba.calib.t_i_c[cam_id],
                        None,
                        None,
                    );
                    let mut pixel: Vector2<f64> = Vector2::zeros();
                    let visible: bool = linearize_point(
                        &Vector2::zeros(),
                        &landmark,
                        &rel.matrix(),
                        camera,
                        &mut pixel,
                        &mut LinearizePointOut::default(),
                    );
                    if !visible {
                        continue;
                    }
                    if !filed {
                        vio.ba.lmdb.add_landmark(landmark.id, &landmark);
                        filed = true;
                    }
                    vio.ba
                        .lmdb
                        .add_observation(TimeCamId::new(CURRENT_T_NS, cam_id), landmark.id, pixel)
                        .unwrap();
                }
            }
        }
        let least: usize = if skip_camera.is_some() { 1 } else { 12 };
        assert!(
            vio.ba.lmdb.num_observations() >= least,
            "the fixture has to give the pose something to see: {}",
            vio.ba.lmdb.num_observations()
        );

        (vio, truth)
    }

    /// How far the recovered state may sit from the truth: the fixture's minimum
    /// is exact, so this is convergence and not agreement. Measured from the
    /// perturbation below, which converges in three LM steps
    /// (2.0e6 -> 9.1e-2 -> 5.3e-9 -> 3.6e-17): 2.1e-13 m, 3.6e-15 rad and
    /// 1.9e-11 m/s.
    const CONVERGENCE_TOLERANCE: f64 = 1e-9;

    #[test]
    fn failed_steps_are_refused_before_state_mutation() {
        for joint in [false, true] {
            let (mut vio, _) = a_window(2);
            // Force exhausted solve attempts after construction; production
            // configuration validation normally excludes this input.
            vio.config.vio_lm_lambda_initial = f64::NAN;
            if joint {
                vio.marg_data.order.push(HOST_T_NS, POSE_SIZE).unwrap();
                vio.marg_data.h = DMatrix::zeros(0, POSE_SIZE);
                vio.marg_data.b = DVector::zeros(0);
            }
            let states = vio.ba.frame_states.clone();
            let poses = vio.ba.frame_poses.clone();
            let result = if joint {
                vio.optimize(CURRENT_T_NS, None).map(|_| ())
            } else {
                vio.frame_update(CURRENT_T_NS).map(|_| ())
            };
            assert_eq!(
                result.unwrap_err(),
                EstimatorError::NumericallyInvalid { t_ns: CURRENT_T_NS }
            );
            assert_eq!(vio.ba.frame_states, states);
            assert_eq!(vio.ba.frame_poses, poses);
        }
    }

    /// The known answer: a state pushed off a zero-cost minimum comes back to it.
    ///
    /// Both factor groups agree at the truth by construction, so the frame update
    /// has one thing to find and the assertion is against that value rather than
    /// against a recorded run.
    #[test]
    fn the_frame_update_recovers_a_state_pushed_off_a_zero_cost_minimum() {
        let (mut vio, truth) = a_window(5);
        let mut perturbation: Vector15<f64> = Vector15::zeros();
        perturbation
            .fixed_rows_mut::<3>(0)
            .copy_from(&Vector3::new(0.02, -0.015, 0.01));
        perturbation
            .fixed_rows_mut::<3>(3)
            .copy_from(&Vector3::new(0.004, 0.006, -0.003));
        perturbation
            .fixed_rows_mut::<3>(6)
            .copy_from(&Vector3::new(0.05, -0.04, 0.03));
        vio.ba
            .frame_states
            .get_mut(&CURRENT_T_NS)
            .unwrap()
            .apply_inc(&perturbation);

        let (lm, _, _) = vio.frame_update(CURRENT_T_NS).unwrap().unwrap();
        assert!(!lm.is_empty(), "the loop has to take at least one step");
        let last = lm.last().unwrap();
        assert!(
            last.error_after < 1e-12,
            "the minimum is exact, so the cost has to reach it: {}",
            last.error_after
        );
        assert!(
            lm.iter().all(|step| step.accepted),
            "a quadratic with an exact minimum should not need a backtrack"
        );

        let recovered: &PoseVelBiasState<f64> = vio.ba.frame_states[&CURRENT_T_NS].state();
        let position: f64 = (recovered.t_w_i.translation - truth.t_w_i.translation).norm();
        let rotation: f64 = (recovered.t_w_i.rotation * truth.t_w_i.rotation.inverse())
            .log()
            .norm();
        let velocity: f64 = (recovered.vel_w_i - truth.vel_w_i).norm();
        assert!(position < CONVERGENCE_TOLERANCE, "position {position}");
        assert!(rotation < CONVERGENCE_TOLERANCE, "rotation {rotation}");
        assert!(velocity < CONVERGENCE_TOLERANCE, "velocity {velocity}");
    }

    /// The step cap is the knob's, and it counts accepted and backtracked steps
    /// together as `vio_max_iterations` does (D12).
    #[test]
    fn the_knob_caps_the_steps() {
        for cap in 1..=3_i32 {
            let (mut vio, _) = a_window(cap);
            let mut perturbation: Vector15<f64> = Vector15::zeros();
            perturbation
                .fixed_rows_mut::<3>(0)
                .copy_from(&Vector3::new(0.2, -0.15, 0.1));
            vio.ba
                .frame_states
                .get_mut(&CURRENT_T_NS)
                .unwrap()
                .apply_inc(&perturbation);
            let (lm, _, _) = vio.frame_update(CURRENT_T_NS).unwrap().unwrap();
            assert!(
                i32::try_from(lm.len()).unwrap() <= cap + 1,
                "cap {cap} took {} steps",
                lm.len()
            );
        }
    }

    /// A frameset the frame update cannot serve goes back to the joint solve
    /// rather than being solved wrong, and each refusal names the precondition
    /// that made it.
    ///
    /// The names are the load-bearing part: they are what
    /// [`FrameUpdateOutcome`] carries out to `FrameStats` and to the Python
    /// snapshot, so "the update never engaged on this clip" can be answered with
    /// a count per precondition instead of a guess. Every test reads the window
    /// alone, so a replay repeats the choice.
    #[test]
    fn every_refusal_names_its_precondition() {
        // No preintegration joining the two states.
        let (mut vio, _) = a_window(2);
        vio.imu_meas.clear();
        assert_eq!(
            vio.frame_update(CURRENT_T_NS).unwrap().unwrap_err(),
            FrameUpdateDecline::NoImuFactor
        );

        // A preintegration that starts at the predecessor but ends short of this
        // frameset: it is not the factor the joint solve would use, and the
        // interval it covers is not the one being solved over. One IMU sample of
        // an interval is enough to see it.
        let (mut vio, _) = a_window(2);
        let short: IntegratedImuMeasurement<f64> = {
            let noise = crate::imu::noise_from_calibration(&vio.ba.calib).unwrap();
            let zero: Vector3<f64> = Vector3::zeros();
            let mut meas = IntegratedImuMeasurement::new(PREV_T_NS, &zero, &zero);
            let step_ns: i64 = (1e9 / vio.ba.calib.imu_update_rate) as i64;
            let mut t_ns: i64 = PREV_T_NS + step_ns;
            while t_ns <= CURRENT_T_NS - step_ns {
                meas.integrate(
                    &CombinedImuSample {
                        timestamp_ns: t_ns,
                        gyro: kornia_algebra::Vec3F64::ZERO,
                        accel: kornia_algebra::Vec3F64::new(0.0, 0.0, 9.81),
                    },
                    &noise,
                )
                .unwrap();
                t_ns += step_ns;
            }
            meas
        };
        assert_eq!(
            PREV_T_NS + short.dt_ns(),
            CURRENT_T_NS - (1e9 / vio.ba.calib.imu_update_rate) as i64,
            "the fixture has to end one IMU sample short of the frameset"
        );
        vio.imu_meas.insert(PREV_T_NS, short);
        assert_eq!(
            vio.frame_update(CURRENT_T_NS).unwrap().unwrap_err(),
            FrameUpdateDecline::ImuIntervalGap
        );

        // A frameset that is not the newest state.
        let (mut vio, _) = a_window(2);
        assert_eq!(
            vio.frame_update(PREV_T_NS).unwrap().unwrap_err(),
            FrameUpdateDecline::NotNewest
        );

        // No previous state to hold.
        let (mut vio, _) = a_window(2);
        vio.ba.frame_states.remove(&PREV_T_NS);
        assert_eq!(
            vio.frame_update(CURRENT_T_NS).unwrap().unwrap_err(),
            FrameUpdateDecline::NoPredecessor
        );

        // A prior that orders the newest state: its gradient would not be zero.
        let (mut vio, _) = a_window(2);
        vio.marg_data
            .order
            .push(CURRENT_T_NS, POSE_VEL_BIAS_SIZE)
            .unwrap();
        assert_eq!(
            vio.frame_update(CURRENT_T_NS).unwrap().unwrap_err(),
            FrameUpdateDecline::PriorOrdersState
        );
    }

    /// The four-camera rig: the vision half of the normal equations is the
    /// gradient of the vision cost, camera by camera.
    ///
    /// The known-minimum fixture above cannot say this. Its truth is the
    /// preintegration's own prediction, so the IMU factor alone already puts the
    /// minimum where the pixels do, and the state would come back to it with the
    /// observations dropped entirely. This asks the independent question: with
    /// the IMU contribution subtracted off, does `b` equal a central finite
    /// difference of the vision cost in the same chart `apply_inc` moves the
    /// state through?
    ///
    /// It has to hold coordinate by coordinate, and on the four-camera MGO rig —
    /// the one MGO09 replays — every landmark is hosted by camera 0 and observed
    /// by whichever cameras can see it, so a residual formed through camera *i*
    /// carries camera *i*'s extrinsic on the target side and `d_rel_d_t` for
    /// that pair. A wrong extrinsic or a wrong Jacobian on a non-host camera
    /// moves that camera's rows of `b` away from the true gradient, which is
    /// what this measures. The last block then removes one camera at a time and
    /// requires the gradient to move, so a camera silently contributing nothing
    /// cannot pass either.
    ///
    /// `b` is the gradient and not half of it: the vision cost accumulates
    /// `0.5 * res_squared` per observation inside the Huber radius while `b`
    /// accumulates `Jᵀr`, both whitened by the same `sqrt_weight`. The
    /// perturbation is small enough to keep every residual inside that radius,
    /// where the weight is one and the cost is smooth.
    ///
    /// The FEJ branch is deliberately not exercised: with a frozen host whose
    /// pose has moved off its linearization point, `d_rel_d_t` is at the old
    /// point while the residual is at the new one, and disagreeing with the
    /// finite difference is exactly what first-estimates-Jacobian means. The
    /// host here sits at its linearization point, so the two must agree.
    #[test]
    fn the_four_camera_vision_gradient_is_the_vision_cost_gradient() {
        let (mut vio, _) = a_window_on(CALIB_4, CONFIG_4, 1, None);
        assert_eq!(vio.ba.cameras().len(), 4);

        // Off the minimum, but only just: the residuals have to stay inside the
        // Huber radius for the cost to be the smooth `0.5 * rᵀr`.
        let mut perturbation: Vector15<f64> = Vector15::zeros();
        perturbation
            .fixed_rows_mut::<3>(0)
            .copy_from(&Vector3::new(0.004, -0.003, 0.002));
        perturbation
            .fixed_rows_mut::<3>(3)
            .copy_from(&Vector3::new(0.001, 0.0015, -0.0008));
        vio.ba
            .frame_states
            .get_mut(&CURRENT_T_NS)
            .unwrap()
            .apply_inc(&perturbation);

        let imu_lin: ImuLinData<f64> = vio.imu_lin_data();
        let options: LandmarkBlockOptions<f64> = LandmarkBlockOptions {
            huber_parameter: vio.ba.huber_thresh,
            obs_std_dev: vio.ba.obs_std_dev,
            ..LandmarkBlockOptions::default()
        };
        let meas: IntegratedImuMeasurement<f64> = vio.imu_meas[&PREV_T_NS];

        // The vision cost and the vision gradient at whatever point the window is
        // standing on, both read off one `linearize_state`.
        let vision = |vio: &mut SqrtKeypointVio<f64>| -> (f64, Vector15<f64>) {
            let mut h: DMatrix<f64> = DMatrix::zeros(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
            let mut b: DVector<f64> = DVector::zeros(POSE_VEL_BIAS_SIZE);
            let mut rel_poses: Vec<RelPose<f64>> = Vec::new();
            let mut pair_keys: Vec<(TimeCamId, usize)> = Vec::new();
            let mut observations = Vec::new();
            frame_observations(&vio.ba, CURRENT_T_NS, &mut observations, &mut pair_keys).unwrap();
            let (total, imu_error) = linearize_state(
                &vio.ba,
                &meas,
                &imu_lin,
                PREV_T_NS,
                CURRENT_T_NS,
                &options,
                &observations,
                &pair_keys,
                &mut h,
                &mut b,
                &mut rel_poses,
            )
            .unwrap();
            let block = ImuBlock::linearize(
                &meas,
                &imu_lin,
                &vio.ba.frame_states[&PREV_T_NS],
                &vio.ba.frame_states[&CURRENT_T_NS],
            );
            let full_gradient = nalgebra::SMatrix::<f64, 15, 30>::from(block.jp).transpose()
                * nalgebra::SVector::<f64, 15>::from(block.r);
            let gradient: Vector15<f64> =
                Vector15::from_fn(|i, _| b[i] - full_gradient[POSE_VEL_BIAS_SIZE + i]);
            (total - imu_error, gradient)
        };

        let (_, analytic): (f64, Vector15<f64>) = vision(&mut vio);
        assert!(
            analytic.fixed_rows::<6>(0).norm() > 1e-3,
            "the perturbation has to leave the pixels something to say: {}",
            analytic.fixed_rows::<6>(0).norm()
        );

        let step: f64 = 1e-6;
        for index in 0..POSE_VEL_BIAS_SIZE {
            let mut probe = |sign: f64| -> f64 {
                let mut increment: Vector15<f64> = Vector15::zeros();
                increment[index] = sign * step;
                let state = vio.ba.frame_states.get_mut(&CURRENT_T_NS).unwrap();
                state.backup();
                state.apply_inc(&increment);
                let (cost, _) = vision(&mut vio);
                vio.ba
                    .frame_states
                    .get_mut(&CURRENT_T_NS)
                    .unwrap()
                    .restore();
                cost
            };
            let difference: f64 = (probe(1.0) - probe(-1.0)) / (2.0 * step);
            // The pose rows carry the whole vision gradient; velocity and both
            // biases are invisible to a reprojection, so their rows are zero on
            // both sides and the tolerance is absolute.
            assert!(
                (difference - analytic[index]).abs() < 1e-4 * (1.0 + analytic[index].abs()),
                "coordinate {index}: analytic {} against finite difference {difference}",
                analytic[index]
            );
            if index >= POSE_SIZE {
                assert_eq!(analytic[index], 0.0, "coordinate {index} is not a pixel's");
            }
        }

        // Every camera that sees something has to move the gradient: build the
        // same window with that camera filing nothing and the vision half of the
        // system has to change.
        let observed: Vec<usize> = (0..4)
            .filter(|cam_id| {
                vio.ba
                    .lmdb
                    .landmarks()
                    .iter()
                    .any(|lm| lm.obs.contains_key(&TimeCamId::new(CURRENT_T_NS, *cam_id)))
            })
            .collect();
        assert!(
            observed.len() >= 2,
            "the fixture has to exercise a non-host camera: {observed:?}"
        );
        for cam_id in observed {
            let (mut without, _) = a_window_on(CALIB_4, CONFIG_4, 1, Some(cam_id));
            without
                .ba
                .frame_states
                .get_mut(&CURRENT_T_NS)
                .unwrap()
                .apply_inc(&perturbation);
            let (_, dropped): (f64, Vector15<f64>) = vision(&mut without);
            assert!(
                (dropped - analytic).norm() > 1e-6,
                "camera {cam_id} contributes nothing to the vision gradient"
            );
        }
    }

    /// Offline mode lets nothing but the data reach a decision: the same window
    /// solved twice gives the same state, coefficient for coefficient.
    #[test]
    fn a_repeat_frame_update_is_bit_identical() {
        /// The state the solve left behind and the trail it took to get there.
        type Solved = (PoseVelBiasState<f64>, Vec<(i32, f64, f64, bool)>);
        let solve = || -> Solved {
            let (mut vio, _) = a_window(3);
            let mut perturbation: Vector15<f64> = Vector15::zeros();
            perturbation
                .fixed_rows_mut::<3>(0)
                .copy_from(&Vector3::new(0.02, -0.015, 0.01));
            vio.ba
                .frame_states
                .get_mut(&CURRENT_T_NS)
                .unwrap()
                .apply_inc(&perturbation);
            let (lm, _, _) = vio.frame_update(CURRENT_T_NS).unwrap().unwrap();
            (
                *vio.ba.frame_states[&CURRENT_T_NS].state(),
                lm.iter()
                    .map(|step| (step.iteration, step.error_after, step.l_diff, step.accepted))
                    .collect(),
            )
        };
        assert_eq!(solve(), solve());
    }
}
