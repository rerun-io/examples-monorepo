//! The bundle-adjustment base: sliding-window state, reprojection residuals and DLT triangulation.
//!
//! This module owns the state maps, landmark database, per-observation residuals,
//! relative poses, objective cost and backup/restore operations.
//!
//! Three conventions determine the estimator's updates:
//! * The residual is `pi(...) - z`, opposite to Paper 1 Eq. (8). The solver
//!   negates its increment before back-substitution. Changing either sign alone
//!   reverses the update.
//! * Huber weighting uses raw pixel residuals before division by `obs_std_dev^2`.
//!   A 1 px threshold with a 0.5 px deviation is therefore a 2-sigma threshold.
//! * Pose increments are decoupled and left-multiplied; the pose Jacobians
//!   differentiate that increment.
//!
//! Error accumulation uses a fixed-order fold over host-frame partial results
//! (decision D31). This keeps the floating-point sum deterministic.

use kornia_staging_algebra::Scalar;
use kornia_staging_slam::sqrt_ba::PriorLinearization;
use std::collections::BTreeMap;

use kornia_staging_slam::factors::{LinearizePointOut, compute_rel_pose, irls_huber_cost};
use nalgebra::{DMatrix, DVector, Matrix4, Vector2, Vector4};
use rayon::prelude::*;

use crate::calib::Calibration;
use crate::camera::{CameraError, SlamCamera};
use crate::frontend::parallel::WorkPool;
use crate::landmark::{Landmark, LandmarkDatabase, LandmarkError};
use crate::lie::{Se3, c};
use crate::types::{
    AbsOrderMap, CamId, FrameId, LandmarkId, MargLinData, POSE_SIZE, POSE_VEL_BIAS_SIZE,
    PoseStateWithLin, PoseVelBiasStateWithLin, TimeCamId,
};

/// What the bundle-adjustment base refuses to do.
///
/// Data errors must return typed errors: a panic while the estimator runs with
/// the GIL released can abort the process (decision D32, trap 15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BaError {
    /// `getPoseStateWithLin` found the timestamp in neither map and called
    /// `std::abort()`.
    #[error("no pose or state for frame {t_ns} ns")]
    UnknownFrame {
        /// The timestamp that was looked up.
        t_ns: FrameId,
    },
    /// An image names a camera absent from the calibration.
    #[error("camera {cam_id} is not in the calibration ({camera_count} cameras)")]
    UnknownCamera {
        /// The camera index that was asked for.
        cam_id: CamId,
        /// Cameras the calibration carries.
        camera_count: usize,
    },
    /// The adjacency names a missing landmark or an observation absent from its target.
    #[error("landmark {0:?} is missing from the database or from that target")]
    InconsistentLandmark(LandmarkId),
    /// The delta computation met a block that is neither a pose nor a full state.
    #[error("frame {frame_id}: block size {size} is neither {POSE_SIZE} nor {POSE_VEL_BIAS_SIZE}")]
    UnexpectedBlockSize {
        /// The frame the ordering names.
        frame_id: FrameId,
        /// The size it was given.
        size: usize,
    },
    /// The block is not frozen at its linearization point, so its delta is undefined.
    #[error("frame {frame_id} is in the marginalization ordering but is not linearized")]
    NotLinearized {
        /// The frame the ordering names.
        frame_id: FrameId,
    },
    /// The marginalization prior's matrix does not match its own ordering, or
    /// the destination system is too small (assert).
    #[error("marginalization prior has {cols} columns, expected {total_size}")]
    MargPriorSize {
        /// The prior's column count.
        cols: usize,
        /// What its ordering says it should be.
        total_size: usize,
    },
    /// The prior's ordering disagrees with the window's block ordering.
    #[error("frame {frame_id} has a different offset in the prior than in the window")]
    MargOrderMismatch {
        /// The frame that disagrees.
        frame_id: FrameId,
    },
    /// A calibration this module cannot project with.
    #[error(transparent)]
    Camera(#[from] CameraError),
    /// A landmark-database refusal.
    #[error(transparent)]
    Landmark(#[from] LandmarkError),
}

/// One observation's residual and optional Jacobians.
///
/// The residual is `pi(T_t_h * q) - z`, where `q` is the homogeneous landmark
/// `[unproject(direction), inv_dist]`. See the module docs for the sign convention.
/// Returns `false` if the camera rejects the point or the pixel is non-finite.
/// In that case the caller must ignore `res`, which may still have been written.
#[inline]
pub fn linearize_point<S: Scalar>(
    kpt_obs: &Vector2<S>,
    kpt_pos: &Landmark<S>,
    t_t_h: &Matrix4<S>,
    cam: &SlamCamera<S>,
    res: &mut Vector2<S>,
    out: &mut LinearizePointOut<'_, S>,
) -> bool {
    kornia_staging_slam::factors::linearize_point(
        kpt_obs,
        &kpt_pos.direction,
        kpt_pos.inv_dist,
        t_t_h,
        &cam.inner,
        res,
        out,
    )
    .is_ok()
}

// ─── the sliding-window state ──────────────────────────────────────────────

/// `BundleAdjustmentBase<Scalar>` : the window the estimator
/// optimises over.
///
/// `frame_poses` holds keyframes as 6-dof pose blocks, `frame_states` the
/// newest few frames as 15-dof pose/velocity/bias blocks, and `lmdb` the
/// landmarks hosted by live keyframes. A frame is in exactly one of the two
/// maps; [`Self::get_pose_state_with_lin`] hides which.
#[derive(Debug, Clone)]
pub struct BundleAdjustmentBase<S: Scalar> {
    /// Full states, newest frames.
    pub frame_states: BTreeMap<FrameId, PoseVelBiasStateWithLin<S>>,
    /// Pose-only blocks, keyframes.
    pub frame_poses: BTreeMap<FrameId, PoseStateWithLin<S>>,
    /// The landmark database.
    pub lmdb: LandmarkDatabase<S>,
    /// `vio_obs_std_dev`, the pixel noise the residual is whitened by
    pub obs_std_dev: S,
    /// `vio_obs_huber_thresh`, in **raw pixels**.
    pub huber_thresh: S,
    /// The rig calibration.
    pub calib: Calibration<S>,
    /// Projection models resolved once when the window is built.
    ///
    /// Resolving [`crate::calib::BasaltCamera`] into [`SlamCamera`] rejects unsupported
    /// models at construction, before the residual loop.
    cameras: Vec<SlamCamera<S>>,
}

impl<S: Scalar> BundleAdjustmentBase<S> {
    /// An empty window over one calibration.
    pub fn new(calib: Calibration<S>, obs_std_dev: S, huber_thresh: S) -> Result<Self, BaError> {
        let cameras: Vec<SlamCamera<S>> = calib
            .intrinsics
            .iter()
            .map(SlamCamera::from_model)
            .collect::<Result<_, CameraError>>()?;
        Ok(Self {
            frame_states: BTreeMap::new(),
            frame_poses: BTreeMap::new(),
            lmdb: LandmarkDatabase::new(),
            obs_std_dev,
            huber_thresh,
            calib,
            cameras,
        })
    }

    /// The projection models, in camera order.
    pub fn cameras(&self) -> &[SlamCamera<S>] {
        &self.cameras
    }

    /// Look up a pose block by timestamp, searching `frame_poses` first.
    /// A full state is promoted to a pose block with its first six delta entries and
    /// `linearized` flag. A timestamp in neither map returns [`BaError::UnknownFrame`].
    pub fn get_pose_state_with_lin(&self, t_ns: FrameId) -> Result<PoseStateWithLin<S>, BaError> {
        if let Some(pose) = self.frame_poses.get(&t_ns) {
            return Ok(*pose);
        }
        match self.frame_states.get(&t_ns) {
            Some(state) => Ok(PoseStateWithLin::from_pose_vel_bias(state)),
            None => Err(BaError::UnknownFrame { t_ns }),
        }
    }

    /// The camera-to-IMU transform and the projection model of one image.
    fn camera_of(&self, tcid: TimeCamId) -> Result<(&Se3<S>, &SlamCamera<S>), BaError> {
        let camera_count: usize = self.cameras.len();
        let t_i_c: &Se3<S> = self
            .calib
            .t_i_c
            .get(tcid.cam_id)
            .ok_or(BaError::UnknownCamera {
                cam_id: tcid.cam_id,
                camera_count,
            })?;
        let cam: &SlamCamera<S> = self
            .cameras
            .get(tcid.cam_id)
            .ok_or(BaError::UnknownCamera {
                cam_id: tcid.cam_id,
                camera_count,
            })?;
        Ok((t_i_c, cam))
    }

    /// `T_t_h` for one (host, target) pair.
    ///
    /// The identity when host and target are the same image, which is why a
    /// landmark hosted and observed in the same frame costs nothing.
    pub(crate) fn rel_pose_matrix(
        &self,
        tcid_h: TimeCamId,
        tcid_t: TimeCamId,
    ) -> Result<Matrix4<S>, BaError> {
        if tcid_h == tcid_t {
            return Ok(Matrix4::identity());
        }
        let state_h: PoseStateWithLin<S> = self.get_pose_state_with_lin(tcid_h.frame_id)?;
        let state_t: PoseStateWithLin<S> = self.get_pose_state_with_lin(tcid_t.frame_id)?;
        let (t_i_c_h, _) = self.camera_of(tcid_h)?;
        let (t_i_c_t, _) = self.camera_of(tcid_t)?;
        let rel: Se3<S> =
            compute_rel_pose(state_h.pose(), t_i_c_h, state_t.pose(), t_i_c_t, None, None);
        Ok(rel.matrix())
    }

    /// The window's Huber-weighted reprojection cost and contributing observation count.
    ///
    /// With `e = |res|` in raw pixels, `huber_weight = min(1, huber_thresh / e)`
    /// (with weight 1 at zero), `obs_weight = huber_weight / obs_std_dev^2`, and
    /// `error += 0.5 * (2 - huber_weight) * obs_weight * res^T res`.
    /// Huber weighting precedes noise scaling: 1 px at 0.5 px deviation is 2 sigma.
    ///
    /// If `outliers` is supplied, residuals above the threshold record `(target, e)`;
    /// rejected projections record `(target, -1)`. Both use `-2` when host and target
    /// are the same image, signalling deletion of the whole landmark.
    /// The count distinguishes zero error from a window with no valid observations.
    /// Host-frame partial sums merge sequentially in index order (D31, D65).
    pub fn compute_error(
        &self,
        mut outliers: Option<&mut BTreeMap<LandmarkId, Vec<(TimeCamId, S)>>>,
        outlier_threshold: S,
        pool: Option<&WorkPool>,
    ) -> Result<(S, usize), BaError> {
        // `host_frames`, sorted here rather than in
        // `unordered_map` order — see the `landmark` module docs.
        let host_frames: Vec<TimeCamId> = self.lmdb.host_kfs();

        if let Some(map) = outliers.as_deref_mut() {
            map.clear();
        }

        let mut error: S = S::zero();
        let mut num_points: usize = 0;
        // Outlier collection is a cold, mutating path; preserve its traversal.
        if outliers.is_none()
            && let Some(partials) = pool.and_then(|pool| {
                pool.install(|| {
                    host_frames
                        .par_iter()
                        .map(|&host| self.host_frame_error(host, None, outlier_threshold))
                        .collect::<Vec<_>>()
                })
            })
        {
            for partial in partials {
                let (host_error, host_points) = partial?;
                error += host_error;
                num_points += host_points;
            }
            return Ok((error, num_points));
        }
        for &tcid_h in &host_frames {
            let (host_error, host_points) =
                self.host_frame_error(tcid_h, outliers.as_deref_mut(), outlier_threshold)?;
            error += host_error;
            num_points += host_points;
        }
        Ok((error, num_points))
    }

    /// One host frame's contribution to [`Self::compute_error`]: the body of the
    /// TBB lambda, with its own accumulator so the
    /// fold above sees a fixed number of partial sums.
    fn host_frame_error(
        &self,
        tcid_h: TimeCamId,
        mut outliers: Option<&mut BTreeMap<LandmarkId, Vec<(TimeCamId, S)>>>,
        outlier_threshold: S,
    ) -> Result<(S, usize), BaError> {
        let mut local_error: S = S::zero();
        let mut num_points: usize = 0;
        let Some(targets) = self.lmdb.targets_for_host(tcid_h) else {
            return Ok((local_error, num_points));
        };
        for (&tcid_t, ids) in targets {
            let t_t_h: Matrix4<S> = self.rel_pose_matrix(tcid_h, tcid_t)?;
            let (_, cam) = self.camera_of(tcid_t)?;
            // `tcid_h != tcid_t ? e : -2`.
            let same_image: bool = tcid_h == tcid_t;
            for &kpt_id in ids {
                let kpt_pos: &Landmark<S> = self
                    .lmdb
                    .get_landmark(kpt_id)
                    .ok_or(BaError::InconsistentLandmark(kpt_id))?;
                let kpt_obs: &Vector2<S> = kpt_pos
                    .obs
                    .get(&tcid_t)
                    .ok_or(BaError::InconsistentLandmark(kpt_id))?;

                let mut res: Vector2<S> = Vector2::zeros();
                let valid: bool = linearize_point(
                    kpt_obs,
                    kpt_pos,
                    &t_t_h,
                    cam,
                    &mut res,
                    &mut LinearizePointOut::default(),
                );

                if valid {
                    let e: S = res.norm();
                    if let Some(map) = outliers.as_deref_mut()
                        && e > outlier_threshold
                    {
                        let flag: S = if same_image { c::<S>(-2.0) } else { e };
                        map.entry(kpt_id).or_default().push((tcid_t, flag));
                    }
                    let (_, cost) = irls_huber_cost(&res, e, self.huber_thresh, self.obs_std_dev);
                    local_error += cost;
                    num_points += 1;
                } else if let Some(map) = outliers.as_deref_mut() {
                    let flag: S = if same_image { c::<S>(-2.0) } else { -S::one() };
                    map.entry(kpt_id).or_default().push((tcid_t, flag));
                }
            }
        }
        Ok((local_error, num_points))
    }

    fn for_each_frame_projection(
        &self,
        last_state_t_ns: FrameId,
        schedule: Option<&crate::marg::MarginalizeSchedule>,
        excluded_ids: Option<&std::collections::BTreeSet<LandmarkId>>,
        mut visit: impl FnMut(usize, LandmarkId, Vector4<S>),
    ) -> Result<(), BaError> {
        if schedule.is_some_and(|s| s.removes_frame(last_state_t_ns)) {
            return Ok(());
        }
        let zero: Vector2<S> = Vector2::zeros();
        let camera_count: usize = self.cameras.len();
        let landmarks: &[Landmark<S>] = self.lmdb.landmarks();
        let range =
            TimeCamId::new(last_state_t_ns, 0)..=TimeCamId::new(last_state_t_ns, usize::MAX);
        for (&tcid_h, targets) in self.lmdb.observations() {
            if schedule.is_some_and(|s| s.kfs_to_marg.contains(&tcid_h.frame_id)) {
                continue;
            }
            for (&tcid_t, ids) in targets.range(range.clone()) {
                let t_t_h: Matrix4<S> = self.rel_pose_matrix(tcid_h, tcid_t)?;
                let (_, cam) = self.camera_of(tcid_t)?;
                if tcid_t.cam_id >= camera_count {
                    return Err(BaError::UnknownCamera {
                        cam_id: tcid_t.cam_id,
                        camera_count,
                    });
                }
                let mut cursor: usize = 0;
                for &kpt_id in ids {
                    cursor += landmarks[cursor..].partition_point(|lm| lm.id < kpt_id);
                    let kpt_pos: &Landmark<S> = landmarks
                        .get(cursor)
                        .filter(|lm| lm.id == kpt_id)
                        .ok_or(BaError::InconsistentLandmark(kpt_id))?;
                    let keep = match schedule {
                        Some(s) => {
                            kpt_pos.fate(s, excluded_ids) == crate::landmark::LandmarkFate::Keep
                        }
                        None => excluded_ids.is_none_or(|lost| !lost.contains(&kpt_id)),
                    };
                    if !keep {
                        continue;
                    }
                    let mut res: Vector2<S> = Vector2::zeros();
                    let mut proj: Vector4<S> = Vector4::zeros();
                    linearize_point(
                        &zero,
                        kpt_pos,
                        &t_t_h,
                        cam,
                        &mut res,
                        &mut LinearizePointOut {
                            proj: Some(&mut proj),
                            ..LinearizePointOut::default()
                        },
                    );
                    visit(tcid_t.cam_id, kpt_id, proj);
                }
            }
        }
        Ok(())
    }

    /// Project every landmark into the newest frame, returning one list per camera.
    /// Each entry is `[u, v, inverse depth, landmark id]`. A zero observation leaves
    /// the projection in the first two components; the id replaces the fourth.
    /// This payload is for visualization, not optimization.
    pub fn compute_projections(
        &self,
        last_state_t_ns: FrameId,
    ) -> Result<Vec<Vec<Vector4<S>>>, BaError> {
        let mut data: Vec<Vec<Vector4<S>>> = vec![Vec::new(); self.cameras.len()];
        self.for_each_frame_projection(last_state_t_ns, None, None, |cam_id, kpt_id, mut proj| {
            proj[3] = c::<S>(kpt_id.0 as f64);
            data[cam_id].push(proj);
        })?;
        Ok(data)
    }

    /// Average scene depth for `last_state_t_ns`, optionally excluding landmarks
    /// about to be removed by marginalization, preserving exact per-camera f64
    /// summation order (`cam 0`, then `cam 1`, ...). Reuses `scratch` across frames
    /// for cameras `>= 1`.
    pub(crate) fn avg_depth_guess(
        &self,
        last_state_t_ns: FrameId,
        schedule: Option<&crate::marg::MarginalizeSchedule>,
        excluded_ids: Option<&std::collections::BTreeSet<LandmarkId>>,
        default_depth: f32,
        scratch: &mut Vec<Vec<f64>>,
    ) -> Result<f32, BaError> {
        let mut avg_invdepth: f64 = 0.0;
        let mut num_features: f64 = 0.0;
        let extra_len = self.cameras.len().saturating_sub(1);
        scratch.resize_with(extra_len, Vec::new);
        for buf in &mut scratch[..extra_len] {
            buf.clear();
        }
        self.for_each_frame_projection(
            last_state_t_ns,
            schedule,
            excluded_ids,
            |cam_id, _, proj| {
                let inv_d: f64 = proj[2].to_f64();
                if cam_id == 0 {
                    avg_invdepth += inv_d;
                    num_features += 1.0;
                } else {
                    scratch[cam_id - 1].push(inv_d);
                }
            },
        )?;
        for cam in &scratch[..extra_len] {
            for &inv_d in cam {
                avg_invdepth += inv_d;
            }
            num_features += cam.len() as f64;
        }
        let avg_depth: f64 = if avg_invdepth > 0.0 && num_features > 0.0 {
            num_features / avg_invdepth
        } else {
            f64::from(default_depth)
        };
        Ok(avg_depth as f32)
    }

    /// Stack deltas in the marginalization ordering.
    /// Every block must be frozen at its linearization point or this returns
    /// [`BaError::NotLinearized`].
    pub fn compute_delta(&self, marg_order: &AbsOrderMap) -> Result<DVector<S>, BaError> {
        // Validate every block **before** allocating. `AbsOrderMap::push` accepts
        // any size that does not overflow the total, so an ordering carrying, say,
        // `usize::MAX` would abort the process in the allocator on the line below
        // instead of returning the typed error four lines later (decision D32).
        for (frame_id, _, size) in marg_order.iter() {
            if size != POSE_SIZE && size != POSE_VEL_BIAS_SIZE {
                return Err(BaError::UnexpectedBlockSize { frame_id, size });
            }
        }
        let mut delta: DVector<S> = DVector::zeros(marg_order.total_size());
        for (frame_id, offset, size) in marg_order.iter() {
            match size {
                POSE_SIZE => {
                    let pose: &PoseStateWithLin<S> = self
                        .frame_poses
                        .get(&frame_id)
                        .ok_or(BaError::UnknownFrame { t_ns: frame_id })?;
                    if !pose.is_linearized() {
                        return Err(BaError::NotLinearized { frame_id });
                    }
                    delta.rows_mut(offset, POSE_SIZE).copy_from(pose.delta());
                }
                POSE_VEL_BIAS_SIZE => {
                    let state: &PoseVelBiasStateWithLin<S> = self
                        .frame_states
                        .get(&frame_id)
                        .ok_or(BaError::UnknownFrame { t_ns: frame_id })?;
                    if !state.is_linearized() {
                        return Err(BaError::NotLinearized { frame_id });
                    }
                    delta
                        .rows_mut(offset, POSE_VEL_BIAS_SIZE)
                        .copy_from(state.delta());
                }
                // Unreachable: the validation pass above rejected every other
                // size before a single row was allocated. Kept for exhaustiveness.
                size => return Err(BaError::UnexpectedBlockSize { frame_id, size }),
            }
        }
        Ok(delta)
    }

    /// The marginalization prior's contribution to `H`, `b` and the current cost.
    ///
    /// For `P(x) = 0.5 ‖J (delta + x) + r‖²`, linearization at zero has Jacobian `J`
    /// and residual `J delta + r`. The returned cost omits `0.5 rᵀr`, so it can be
    /// negative and must only be compared across increments of this same prior.
    /// The prior ordering must be a block-for-block prefix of the window ordering;
    /// a mismatch returns [`crate::linearize::LinearizeError::MargOrderMismatch`].
    /// The matrix width and residual length must also agree with the prior ordering.
    /// Shape checks prevent out-of-bounds reads (D32).
    fn check_marg_prior_shape(mld: &MargLinData<S>) -> Result<(), BaError> {
        let marg_size: usize = mld.order.total_size();
        if mld.h.ncols() != marg_size {
            return Err(BaError::MargPriorSize {
                cols: mld.h.ncols(),
                total_size: marg_size,
            });
        }
        if mld.b.nrows() != mld.h.nrows() {
            return Err(BaError::MargPriorSize {
                cols: mld.b.nrows(),
                total_size: mld.h.nrows(),
            });
        }
        Ok(())
    }

    /// The prior's ordering must be the window's prefix, block for block
    ///
    /// Public because the square-root export needs it too: it writes the prior
    /// into the first columns of the stacked system
    ///  without checking anything, which
    /// would attach one frame's columns to another.
    pub fn check_marg_prior_order(
        &self,
        mld: &MargLinData<S>,
        aom: &AbsOrderMap,
    ) -> Result<(), BaError> {
        Self::check_marg_prior_shape(mld)?;
        let marg_size: usize = mld.order.total_size();
        for (frame_id, offset, size) in mld.order.iter() {
            match aom.get(frame_id) {
                Some((window_offset, window_size))
                    if window_offset == offset && window_size == size && offset < marg_size => {}
                _ => return Err(BaError::MargOrderMismatch { frame_id }),
            }
        }
        Ok(())
    }

    pub fn linearize_marg_prior(
        &self,
        mld: &MargLinData<S>,
        aom: &AbsOrderMap,
        abs_h: &mut DMatrix<S>,
        abs_b: &mut DVector<S>,
    ) -> Result<S, BaError> {
        let marg_size: usize = mld.order.total_size();
        // Validate the prior's matrix and residual shapes before indexing.
        self.check_marg_prior_order(mld, aom)?;
        if abs_h.nrows() < marg_size || abs_h.ncols() < marg_size || abs_b.nrows() < marg_size {
            return Err(BaError::MargPriorSize {
                cols: abs_h.ncols(),
                total_size: marg_size,
            });
        }

        let delta: DVector<S> = self.compute_delta(&mld.order)?;

        Ok(marg_prior(mld, &delta)?.add_dense(abs_h, abs_b))
    }

    /// The prior's cost at the current state, `computeMargPriorError`
    ///
    /// The same expression as [`Self::linearize_marg_prior`]'s error, without
    /// touching `H` or `b`; the constant `0.5 rᵀr` is dropped for the same
    /// reason, so this can be negative.
    pub fn compute_marg_prior_error(&self, mld: &MargLinData<S>) -> Result<S, BaError> {
        Self::check_marg_prior_shape(mld)?;
        let delta: DVector<S> = self.compute_delta(&mld.order)?;
        Ok(marg_prior(mld, &delta)?.error())
    }

    /// The prior's contribution to the predicted cost change:
    /// `l_diff = -(J inc)ᵀ (J delta + r + 0.5 (J inc))`.
    /// No scaling vector is needed because Jacobian scaling is absent (D68).
    pub fn compute_marg_prior_model_cost_change(
        &self,
        mld: &MargLinData<S>,
        marg_pose_inc: &DVector<S>,
    ) -> Result<S, BaError> {
        let marg_size: usize = mld.order.total_size();
        Self::check_marg_prior_shape(mld)?;
        if marg_pose_inc.nrows() != marg_size {
            return Err(BaError::MargPriorSize {
                cols: marg_pose_inc.nrows(),
                total_size: marg_size,
            });
        }
        let delta: DVector<S> = self.compute_delta(&mld.order)?;

        Ok(marg_prior(mld, &delta)?.model_cost_change(marg_pose_inc))
    }

    /// Save every state and every landmark parameter, `backup`
    pub fn backup(&mut self) {
        for state in self.frame_states.values_mut() {
            state.backup();
        }
        for pose in self.frame_poses.values_mut() {
            pose.backup();
        }
        self.lmdb.backup();
    }

    /// Undo the last increment everywhere, `restore`.
    ///
    /// This is what a rejected Levenberg-Marquardt step runs.
    pub fn restore(&mut self) {
        for state in self.frame_states.values_mut() {
            state.restore();
        }
        for pose in self.frame_poses.values_mut() {
            pose.restore();
        }
        self.lmdb.restore();
    }
}

/// Borrow the numerical prior after the caller checks its window ordering.
pub(crate) fn marg_prior<'a, S: Scalar>(
    mld: &'a MargLinData<S>,
    delta: &'a DVector<S>,
) -> Result<PriorLinearization<'a, S>, BaError> {
    PriorLinearization::new(&mld.h, &mld.b, delta).map_err(|_| BaError::MargPriorSize {
        cols: mld.h.ncols(),
        total_size: delta.len(),
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::types::{PoseVelBiasState, TimeCamId};
    use crate::{landmark::StereographicParam, lie::So3};
    use approx::assert_abs_diff_eq;
    use nalgebra::{Matrix2x3, Matrix2x6, Matrix6, Vector3, Vector6};

    const MSDMI: &str = include_str!("../tests/fixtures/msdmi_calib.json");
    const MSDMG: &str = include_str!("../tests/fixtures/msdmg_calib.json");

    /// `TestConstants<double>`.
    const EPS_F64: f64 = 1e-8;
    const MAX_NORM_F64: f64 = 1e-3;

    fn tcid(frame_id: i64, cam_id: usize) -> TimeCamId {
        TimeCamId::new(frame_id, cam_id)
    }

    fn calib(text: &str) -> Calibration<f64> {
        Calibration::from_json_str(text).unwrap()
    }

    /// A deterministic stand-in for `Sophus::Vector6d::Random()`, which is
    /// uniform on `[-1, 1]`.
    fn pseudo_random(seed: u64, n: usize) -> Vec<f64> {
        let mut state: u64 = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit: f64 = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                unit * 2.0 - 1.0
            })
            .collect()
    }

    fn random_se3(seed: u64, divisor: f64) -> Se3<f64> {
        let values: Vec<f64> = pseudo_random(seed, 6);
        let tangent: Vector6<f64> =
            Vector6::from_iterator(values.into_iter().map(|value| value / divisor));
        Se3::exp(&tangent)
    }

    /// `test_jacobian` :
    /// central differences at `eps`, compared with `isApprox(max_norm)`, i.e.
    /// `|Jn - Ja| <= max_norm * min(|Jn|, |Ja|)`, with an all-zero special case.
    fn test_jacobian<const R: usize, const C: usize>(
        name: &str,
        analytic: &nalgebra::SMatrix<f64, R, C>,
        f: impl Fn(&nalgebra::SVector<f64, C>) -> nalgebra::SVector<f64, R>,
    ) {
        let mut numeric: nalgebra::SMatrix<f64, R, C> = nalgebra::SMatrix::zeros();
        for i in 0..C {
            let mut inc: nalgebra::SVector<f64, C> = nalgebra::SVector::zeros();
            inc[i] = EPS_F64;
            let plus: nalgebra::SVector<f64, R> = f(&inc);
            let minus: nalgebra::SVector<f64, R> = f(&(-inc));
            numeric.set_column(i, &(plus - minus));
        }
        numeric /= 2.0 * EPS_F64;
        assert!(
            analytic.iter().all(|v| v.is_finite()),
            "{name}: Ja not finite"
        );
        assert!(
            numeric.iter().all(|v| v.is_finite()),
            "{name}: Jn not finite"
        );
        let smaller: f64 = numeric.norm().min(analytic.norm());
        let diff: f64 = (numeric - analytic).norm();
        assert!(
            diff <= MAX_NORM_F64 * smaller || (smaller == 0.0 && diff <= MAX_NORM_F64),
            "{name}: Ja != Jn (diff {diff})\nJa {analytic}\nJn {numeric}"
        );
    }

    // Bundle-adjustment invariants.

    /// `RelPoseTest`, with the deterministic
    /// tangents above in place of `Sophus::Vector6d::Random()`.
    #[test]
    fn rel_pose_jacobians_match_finite_differences() {
        let t_w_i_h: Se3<f64> = random_se3(1, 1.0);
        let t_w_i_t: Se3<f64> = random_se3(2, 1.0);
        let t_i_c_h: Se3<f64> = random_se3(3, 10.0);
        let t_i_c_t: Se3<f64> = random_se3(4, 10.0);

        let mut d_rel_d_h: Matrix6<f64> = Matrix6::zeros();
        let mut d_rel_d_t: Matrix6<f64> = Matrix6::zeros();
        let rel: Se3<f64> = compute_rel_pose(
            &t_w_i_h,
            &t_i_c_h,
            &t_w_i_t,
            &t_i_c_t,
            Some(&mut d_rel_d_h),
            Some(&mut d_rel_d_t),
        );

        test_jacobian("d_rel_d_h", &d_rel_d_h, |x| {
            let mut moved: Se3<f64> = t_w_i_h;
            moved.apply_inc(x);
            let new: Se3<f64> = compute_rel_pose(&moved, &t_i_c_h, &t_w_i_t, &t_i_c_t, None, None);
            (new * rel.inverse()).log_decoupled()
        });
        test_jacobian("d_rel_d_t", &d_rel_d_t, |x| {
            let mut moved: Se3<f64> = t_w_i_t;
            moved.apply_inc(x);
            let new: Se3<f64> = compute_rel_pose(&t_w_i_h, &t_i_c_h, &moved, &t_i_c_t, None, None);
            (new * rel.inverse()).log_decoupled()
        });
    }

    /// Check residual and pose/landmark Jacobians using the shipped kb4 and radtan8
    /// models. Projecting the landmark constructs an observation with zero residual
    /// at the linearization point; finite differences check both Jacobians.
    #[test]
    fn linearize_point_jacobians_match_finite_differences() {
        for (name, text) in [("kb4 msdmi cam0", MSDMI), ("radtan8 msdmg cam0", MSDMG)] {
            let calibration: Calibration<f64> = calib(text);
            let cam: SlamCamera<f64> = SlamCamera::from_model(&calibration.intrinsics[0]).unwrap();

            // `cam.unproject(Vector2d::Random() * 50, point3d)`.
            let mut point3d: Vector4<f64> = Vector4::zeros();
            let centre: [f64; 4] = cam.focal_and_principal_point();
            assert!(cam.unproject(
                &Vector2::new(centre[2] + 30.0, centre[3] - 20.0),
                &mut point3d
            ));

            let kpt_pos: Landmark<f64> = Landmark::new(
                LandmarkId(0),
                tcid(0, 0),
                StereographicParam::project(&point3d),
                0.123_123_1,
            );

            let t_w_h: Se3<f64> = random_se3(11, 100.0);
            let mut t_w_t: Se3<f64> = random_se3(12, 100.0);
            t_w_t.translation[0] += 0.1;

            let t_t_h_se3: Se3<f64> = t_w_t.inverse() * t_w_h;
            let t_t_h: Matrix4<f64> = t_t_h_se3.matrix();

            // The observation is where the landmark actually lands.
            let mut p_trans: Vector4<f64> = StereographicParam::unproject(&kpt_pos.direction);
            p_trans[3] = kpt_pos.inv_dist;
            p_trans = t_t_h * p_trans;
            let mut kpt_obs: Vector2<f64> = Vector2::zeros();
            assert!(
                cam.project_point(&p_trans, &mut kpt_obs, None),
                "{name}: observation"
            );

            let mut res: Vector2<f64> = Vector2::zeros();
            let mut d_res_d_xi: Matrix2x6<f64> = Matrix2x6::zeros();
            let mut d_res_d_p: Matrix2x3<f64> = Matrix2x3::zeros();
            assert!(linearize_point(
                &kpt_obs,
                &kpt_pos,
                &t_t_h,
                &cam,
                &mut res,
                &mut LinearizePointOut {
                    d_res_d_xi: Some(&mut d_res_d_xi),
                    d_res_d_p: Some(&mut d_res_d_p),
                    proj: None,
                },
            ));
            assert_abs_diff_eq!(res.norm(), 0.0, epsilon = 1e-9);

            // Differentiate the coupled left-multiplied update `se3_expd(x) * T_t_h` here.
            test_jacobian(&format!("{name} d_res_d_xi"), &d_res_d_xi, |x| {
                let moved: Matrix4<f64> = (Se3::exp(x) * t_t_h_se3).matrix();
                let mut res: Vector2<f64> = Vector2::zeros();
                linearize_point(
                    &kpt_obs,
                    &kpt_pos,
                    &moved,
                    &cam,
                    &mut res,
                    &mut LinearizePointOut::default(),
                );
                res
            });

            test_jacobian(&format!("{name} d_res_d_p"), &d_res_d_p, |x| {
                let mut moved: Landmark<f64> = kpt_pos.clone();
                moved.direction += Vector2::new(x[0], x[1]);
                moved.inv_dist += x[2];
                let mut res: Vector2<f64> = Vector2::zeros();
                linearize_point(
                    &kpt_obs,
                    &moved,
                    &t_t_h,
                    &cam,
                    &mut res,
                    &mut LinearizePointOut::default(),
                );
                res
            });
        }
    }

    // ─── stereographic Jacobians ───────────────────────────────────────────

    // ─── triangulation ─────────────────────────────────────────────────────

    // ─── the window ────────────────────────────────────────────────────────

    /// Two frames, a stereo rig, and `n` landmarks placed from known 3-D points.
    ///
    /// Both frames are full states, so `get_pose_state_with_lin` has to promote
    /// them; the landmark is hosted in (frame 0, cam 0) and observed in all four
    /// images, with the observation taken from the calibration's own `project`.
    fn a_window(text: &str, points: &[Vector3<f64>], noise: f64) -> BundleAdjustmentBase<f64> {
        let calibration: Calibration<f64> = calib(text);
        let mut ba: BundleAdjustmentBase<f64> =
            BundleAdjustmentBase::new(calibration, 0.5, 1.0).unwrap();

        let pose0: Se3<f64> = Se3::identity();
        let pose1: Se3<f64> = Se3::new(
            So3::exp(&Vector3::new(0.0, 0.02, 0.0)),
            Vector3::new(0.05, 0.01, 0.02),
        );
        for (t_ns, pose) in [(0i64, pose0), (1i64, pose1)] {
            ba.frame_states.insert(
                t_ns,
                PoseVelBiasStateWithLin::new(
                    PoseVelBiasState::new(
                        t_ns,
                        pose,
                        Vector3::zeros(),
                        Vector3::zeros(),
                        Vector3::zeros(),
                    ),
                    false,
                ),
            );
        }

        let host: TimeCamId = tcid(0, 0);
        let cam_count: usize = ba.cameras().len();
        for (i, point_host) in points.iter().enumerate() {
            let id: LandmarkId = LandmarkId(i as u64);
            let mut p4: Vector4<f64> =
                Vector4::new(point_host[0], point_host[1], point_host[2], 1.0);
            p4 /= point_host.norm();
            let direction: Vector2<f64> = StereographicParam::project(&p4);
            let inv_dist: f64 = 1.0 / point_host.norm();
            ba.lmdb
                .add_landmark(id, &Landmark::new(id, host, direction, inv_dist));

            for frame in [0i64, 1] {
                for cam_id in 0..cam_count {
                    let target: TimeCamId = tcid(frame, cam_id);
                    let t_t_h: Matrix4<f64> = ba.rel_pose_matrix(host, target).unwrap();
                    let mut q: Vector4<f64> = StereographicParam::unproject(&direction);
                    q[3] = inv_dist;
                    let in_target: Vector4<f64> = t_t_h * q;
                    let mut pixel: Vector2<f64> = Vector2::zeros();
                    if !ba.cameras()[cam_id].project_point(&in_target, &mut pixel, None) {
                        continue;
                    }
                    let jitter: f64 = noise * ((i + cam_id) as f64).sin();
                    ba.lmdb
                        .add_observation(target, id, pixel + Vector2::new(jitter, -jitter))
                        .unwrap();
                }
            }
        }
        ba
    }

    fn synthetic_points() -> Vec<Vector3<f64>> {
        (0..6)
            .map(|i| {
                let f: f64 = f64::from(i);
                Vector3::new(0.2 * (f - 2.5), 0.15 * (f - 3.0), 1.5 + 0.4 * f)
            })
            .collect()
    }

    #[test]
    fn compute_error_is_zero_without_noise() {
        for text in [MSDMI, MSDMG] {
            let ba: BundleAdjustmentBase<f64> = a_window(text, &synthetic_points(), 0.0);
            let (error, num_points) = ba.compute_error(None, 0.0, None).unwrap();
            assert!(num_points > 0);
            assert_abs_diff_eq!(error, 0.0, epsilon = 1e-18);
        }
    }

    /// `compute_error` against a sum built from the landmarks directly, at a
    /// noise level below the Huber threshold and at one well above it.
    ///
    /// The second level is the point: with the 0.4 px jitter this test used to
    /// carry, every residual norm was at most `0.4 sqrt(2) = 0.57` px against a
    /// 1.0 px threshold, so the downweighting branch never ran and replacing it
    /// with a constant weight of 1 still passed. The assertions below count the
    /// downweighted observations and require them.
    #[test]
    fn compute_error_equals_an_independent_huber_sum() {
        for (noise, want_downweighted) in [(0.2f64, false), (4.0f64, true)] {
            let ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), noise);
            let (error, num_points) = ba.compute_error(None, 0.0, None).unwrap();

            // Recomputed from the landmarks, without touching `compute_error`'s
            // machinery: project each landmark into each target and apply
            // `0.5 * (2 - w) * (w / sigma^2) * |r|^2` with `w` the raw-pixel
            // Huber weight.
            let mut want: f64 = 0.0;
            let mut count: usize = 0;
            let mut downweighted: usize = 0;
            let mut largest: f64 = 0.0;
            for lm in ba.lmdb.landmarks() {
                for (&target, observed) in &lm.obs {
                    let t_t_h: Matrix4<f64> = ba.rel_pose_matrix(lm.host_kf_id, target).unwrap();
                    let mut q: Vector4<f64> = StereographicParam::unproject(&lm.direction);
                    q[3] = lm.inv_dist;
                    let mut pixel: Vector2<f64> = Vector2::zeros();
                    assert!(ba.cameras()[target.cam_id].project_point(
                        &(t_t_h * q),
                        &mut pixel,
                        None
                    ));
                    let r: Vector2<f64> = pixel - observed;
                    let e: f64 = r.norm();
                    largest = largest.max(e);
                    let w: f64 = if e < ba.huber_thresh {
                        1.0
                    } else {
                        downweighted += 1;
                        ba.huber_thresh / e
                    };
                    want += 0.5 * (2.0 - w) * (w / (ba.obs_std_dev * ba.obs_std_dev)) * r.dot(&r);
                    count += 1;
                }
            }
            assert_eq!(num_points, count);
            assert_abs_diff_eq!(error, want, epsilon = 1e-12);
            assert!(want > 0.0);
            assert_eq!(
                downweighted > 0,
                want_downweighted,
                "noise {noise}: {downweighted} of {count} downweighted, largest residual {largest} px"
            );
            if want_downweighted {
                // A meaningful share of them, not one straggler.
                assert!(downweighted * 4 >= count, "only {downweighted} of {count}");
            }
        }
    }

    /// The independent sum above shares the port's `res.norm()`; this one does
    /// not share anything at all with the production Huber branch. Forcing the
    /// weight to 1 changes the total, which is what the old test failed to catch.
    #[test]
    fn the_huber_branch_changes_the_total() {
        let ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 4.0);
        let (error, _) = ba.compute_error(None, 0.0, None).unwrap();
        let mut unweighted: f64 = 0.0;
        for lm in ba.lmdb.landmarks() {
            for (&target, observed) in &lm.obs {
                let t_t_h: Matrix4<f64> = ba.rel_pose_matrix(lm.host_kf_id, target).unwrap();
                let mut q: Vector4<f64> = StereographicParam::unproject(&lm.direction);
                q[3] = lm.inv_dist;
                let mut pixel: Vector2<f64> = Vector2::zeros();
                assert!(ba.cameras()[target.cam_id].project_point(&(t_t_h * q), &mut pixel, None));
                let r: Vector2<f64> = pixel - observed;
                // Weight 1 everywhere: the plain squared error, whitened.
                unweighted += 0.5 * r.dot(&r) / (ba.obs_std_dev * ba.obs_std_dev);
            }
        }
        // Huber is a *down*weighting, so the real cost is the smaller one, and
        // by a wide margin at this noise level.
        assert!(error < unweighted * 0.75, "{error} vs {unweighted}");
    }

    #[test]
    fn outliers_are_collected_above_the_threshold() {
        let ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.4);
        let mut outliers: BTreeMap<LandmarkId, Vec<(TimeCamId, f64)>> = BTreeMap::new();
        let (_, _) = ba.compute_error(Some(&mut outliers), 0.1, None).unwrap();
        assert!(!outliers.is_empty());
        for entries in outliers.values() {
            for &(target, flag) in entries {
                // Host and target are the same image only for (frame 0, cam 0).
                if target == tcid(0, 0) {
                    assert_eq!(flag, -2.0);
                } else {
                    assert!(flag > 0.1);
                }
            }
        }
        // A threshold above every residual collects nothing.
        let mut none: BTreeMap<LandmarkId, Vec<(TimeCamId, f64)>> = BTreeMap::new();
        ba.compute_error(Some(&mut none), 1e6, None).unwrap();
        assert!(none.values().all(|v| v.iter().all(|&(_, f)| f == -2.0)));
    }

    #[test]
    fn pooled_host_errors_preserve_bits_and_outliers() {
        let mut ba = a_window(MSDMI, &synthetic_points(), 0.4);
        // Populate all four host buckets so the test exercises the ordered fold.
        for (index, mut landmark) in ba.lmdb.landmarks().to_vec().into_iter().enumerate() {
            landmark.host_kf_id = tcid((index % 2) as i64, (index / 2) % 2);
            ba.lmdb.add_landmark(landmark.id, &landmark);
        }
        let serial = ba.compute_error(None, 0.0, None).unwrap();
        let mut serial_outliers = BTreeMap::new();
        ba.compute_error(Some(&mut serial_outliers), 0.1, None)
            .unwrap();
        for threads in [1, 2, 4] {
            let pool = WorkPool::new(threads).unwrap();
            let parallel = ba.compute_error(None, 0.0, Some(&pool)).unwrap();
            assert_eq!(serial.0.to_bits(), parallel.0.to_bits());
            assert_eq!(serial.1, parallel.1);
            let mut outliers = BTreeMap::new();
            ba.compute_error(Some(&mut outliers), 0.1, Some(&pool))
                .unwrap();
            assert_eq!(serial_outliers, outliers);
        }
    }

    #[test]
    fn compute_projections_reports_the_newest_frame_only() {
        let ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.0);
        let data: Vec<Vec<Vector4<f64>>> = ba.compute_projections(1).unwrap();
        assert_eq!(data.len(), ba.cameras().len());
        assert!(data.iter().all(|per_cam| !per_cam.is_empty()));
        for per_cam in &data {
            for entry in per_cam {
                assert!(entry[2] > 0.0, "inverse depth in front of the camera");
                assert!(entry[3] >= 0.0, "the fourth slot carries the landmark id");
            }
        }
        // A frame with no observations produces nothing at all.
        let empty: Vec<Vec<Vector4<f64>>> = ba.compute_projections(99).unwrap();
        assert!(empty.iter().all(Vec::is_empty));
    }

    #[test]
    fn an_unknown_frame_is_an_error_not_an_abort() {
        let ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.0);
        assert_eq!(
            ba.get_pose_state_with_lin(42),
            Err(BaError::UnknownFrame { t_ns: 42 })
        );
        assert!(ba.get_pose_state_with_lin(0).is_ok());
    }

    #[test]
    fn get_pose_state_with_lin_prefers_frame_poses() {
        let mut ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.0);
        let marker: Se3<f64> = Se3::new(So3::identity(), Vector3::new(7.0, 8.0, 9.0));
        ba.frame_poses
            .insert(0, PoseStateWithLin::new(0, marker, false));
        let got: PoseStateWithLin<f64> = ba.get_pose_state_with_lin(0).unwrap();
        assert_eq!(got.pose().translation, marker.translation);
    }

    #[test]
    fn backup_and_restore_undo_a_whole_step() {
        let mut ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.2);
        let (before, _) = ba.compute_error(None, 0.0, None).unwrap();
        ba.backup();
        for state in ba.frame_states.values_mut() {
            state.apply_inc(&crate::types::Vector15::from_element(0.01));
        }
        for lm_id in ba
            .lmdb
            .landmarks()
            .iter()
            .map(|lm| lm.id)
            .collect::<Vec<_>>()
        {
            if let Some(lm) = ba.lmdb.get_landmark_mut(lm_id) {
                lm.direction += Vector2::new(0.05, -0.05);
                lm.inv_dist += 0.01;
            }
        }
        let (moved, _) = ba.compute_error(None, 0.0, None).unwrap();
        assert!((moved - before).abs() > 1e-9);
        ba.restore();
        let (after, _) = ba.compute_error(None, 0.0, None).unwrap();
        assert_abs_diff_eq!(after, before, epsilon = 1e-18);
    }

    #[test]
    fn compute_delta_stacks_the_frozen_deltas() {
        let mut ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.0);
        let pose: Se3<f64> = Se3::identity();
        let mut block: PoseStateWithLin<f64> = PoseStateWithLin::new(5, pose, false);
        block.set_linearized().unwrap();
        block.apply_inc(&Vector6::from_element(0.1));
        ba.frame_poses.insert(5, block);
        for state in ba.frame_states.values_mut() {
            state.set_linearized().unwrap();
            state.apply_inc(&crate::types::Vector15::from_element(0.2));
        }

        let mut order: AbsOrderMap = AbsOrderMap::new();
        order.push(5, POSE_SIZE).unwrap();
        order.push(0, POSE_VEL_BIAS_SIZE).unwrap();
        let delta: DVector<f64> = ba.compute_delta(&order).unwrap();
        assert_eq!(delta.len(), POSE_SIZE + POSE_VEL_BIAS_SIZE);
        assert!(delta.rows(0, POSE_SIZE).iter().all(|v| *v == 0.1));
        assert!(
            delta
                .rows(POSE_SIZE, POSE_VEL_BIAS_SIZE)
                .iter()
                .all(|v| *v == 0.2)
        );
    }

    /// `AbsOrderMap::push` accepts any size that does not overflow the total, so
    /// a corrupt ordering can name a block of `usize::MAX`. `compute_delta` must
    /// return the typed error, not abort the process in the allocator: a panic
    /// here happens on a rayon worker inside a released GIL (decision D32).
    #[test]
    fn compute_delta_validates_before_it_allocates() {
        let ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.0);
        let mut huge: AbsOrderMap = AbsOrderMap::new();
        huge.push(0, usize::MAX).unwrap();
        assert_eq!(
            ba.compute_delta(&huge),
            Err(BaError::UnexpectedBlockSize {
                frame_id: 0,
                size: usize::MAX
            })
        );
        // And a bad block behind a good one is caught before the good one is
        // allocated for, too.
        let mut mixed: AbsOrderMap = AbsOrderMap::new();
        mixed.push(0, POSE_VEL_BIAS_SIZE).unwrap();
        mixed.push(7, usize::MAX - POSE_VEL_BIAS_SIZE).unwrap();
        assert_eq!(
            ba.compute_delta(&mixed),
            Err(BaError::UnexpectedBlockSize {
                frame_id: 7,
                size: usize::MAX - POSE_VEL_BIAS_SIZE
            })
        );
    }

    /// The three marginalization-prior helpers agree with each other and with
    /// the algebra written out in.
    ///
    /// The prior is a quadratic in the drift since its own linearization point,
    /// so all three have to use the same `delta`, and each squares `J_m` on its
    /// own way to a Hessian.
    #[test]
    fn the_marginalization_prior_helpers_agree() {
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            (rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };

        // One frozen pose block, drifted from its linearization point.
        let mut estimator: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.0);
        estimator.frame_states.clear();
        estimator.frame_poses.clear();
        let delta_applied: Vector6<f64> = Vector6::from_iterator((0..6).map(|_| next() / 100.0));
        let mut pose: PoseStateWithLin<f64> = PoseStateWithLin::new(0, Se3::identity(), false);
        pose.set_linearized().unwrap();
        pose.apply_inc(&delta_applied);
        estimator.frame_poses.insert(0, pose);

        let mut order: AbsOrderMap = AbsOrderMap::new();
        order.push(0, POSE_SIZE).unwrap();
        let mut aom: AbsOrderMap = AbsOrderMap::new();
        aom.push(0, POSE_SIZE).unwrap();

        // A rectangular `J`: the prior does not have to be square.
        let rows: usize = 4;
        let mut j: DMatrix<f64> = DMatrix::zeros(rows, POSE_SIZE);
        for r in 0..rows {
            for c in 0..POSE_SIZE {
                j[(r, c)] = next();
            }
        }
        let r_vec: DVector<f64> = DVector::from_iterator(rows, (0..rows).map(|_| next()));
        let mld: MargLinData<f64> = MargLinData {
            order: order.clone(),
            h: j.clone(),
            b: r_vec.clone(),
        };

        let delta: DVector<f64> = estimator.compute_delta(&order).unwrap();
        assert_eq!(delta.as_slice(), delta_applied.as_slice());

        let mut h: DMatrix<f64> = DMatrix::zeros(POSE_SIZE, POSE_SIZE);
        let mut b: DVector<f64> = DVector::zeros(POSE_SIZE);
        let error: f64 = estimator
            .linearize_marg_prior(&mld, &aom, &mut h, &mut b)
            .unwrap();

        let want_h: DMatrix<f64> = j.transpose() * &j;
        let want_b: DVector<f64> = j.transpose() * (&r_vec + &j * &delta);
        let j_delta: DVector<f64> = &j * &delta;
        let want_error: f64 = (j_delta.transpose() * (0.5 * &j_delta + &r_vec))[(0, 0)];
        assert_abs_diff_eq!(h, want_h, epsilon = 1e-12 * want_h.norm());
        assert_abs_diff_eq!(b, want_b, epsilon = 1e-12 * want_b.norm().max(1.0));
        assert_abs_diff_eq!(
            error,
            want_error,
            epsilon = 1e-12 * want_error.abs().max(1.0)
        );

        // `computeMargPriorError` is the same number without touching H or b.
        let error_only: f64 = estimator.compute_marg_prior_error(&mld).unwrap();
        assert_eq!(error_only, error);

        // `computeMargPriorModelCostChange`.
        let inc: DVector<f64> =
            DVector::from_iterator(POSE_SIZE, (0..POSE_SIZE).map(|_| next() / 10.0));
        let l_diff: f64 = estimator
            .compute_marg_prior_model_cost_change(&mld, &inc)
            .unwrap();
        let j_inc: DVector<f64> = &j * &inc;
        let want_l_diff: f64 = -(j_inc.transpose() * (&j_delta + &r_vec + 0.5 * &j_inc))[(0, 0)];
        assert_abs_diff_eq!(
            l_diff,
            want_l_diff,
            epsilon = 1e-12 * want_l_diff.abs().max(1.0)
        );

        // An ordering the window disagrees with is rejected.
        let mut wrong: AbsOrderMap = AbsOrderMap::new();
        wrong.push(0, POSE_VEL_BIAS_SIZE).unwrap();
        let mut h3: DMatrix<f64> = DMatrix::zeros(POSE_SIZE, POSE_SIZE);
        let mut b3: DVector<f64> = DVector::zeros(POSE_SIZE);
        assert_eq!(
            estimator
                .linearize_marg_prior(&mld, &wrong, &mut h3, &mut b3)
                .unwrap_err(),
            BaError::MargOrderMismatch { frame_id: 0 }
        );

        // And a prior whose matrix does not match its own ordering.
        let ragged: MargLinData<f64> = MargLinData {
            order: order.clone(),
            h: DMatrix::zeros(rows, POSE_SIZE - 1),
            b: r_vec,
        };
        assert!(matches!(
            estimator.compute_marg_prior_error(&ragged).unwrap_err(),
            BaError::MargPriorSize { .. }
        ));

        // A residual whose length differs from the matrix height must be refused (D32).
        let empty_b: MargLinData<f64> = MargLinData {
            order: order.clone(),
            h: j,
            b: DVector::zeros(0),
        };
        for outcome in [
            estimator.compute_marg_prior_error(&empty_b),
            estimator.linearize_marg_prior(
                &empty_b,
                &aom,
                &mut DMatrix::zeros(POSE_SIZE, POSE_SIZE),
                &mut DVector::zeros(POSE_SIZE),
            ),
            estimator.compute_marg_prior_model_cost_change(&empty_b, &inc),
        ] {
            assert!(matches!(outcome, Err(BaError::MargPriorSize { .. })));
        }
    }

    #[test]
    fn compute_delta_refuses_an_unlinearized_block() {
        let ba: BundleAdjustmentBase<f64> = a_window(MSDMI, &synthetic_points(), 0.0);
        let mut order: AbsOrderMap = AbsOrderMap::new();
        order.push(0, POSE_VEL_BIAS_SIZE).unwrap();
        assert_eq!(
            ba.compute_delta(&order),
            Err(BaError::NotLinearized { frame_id: 0 })
        );
        let mut wrong: AbsOrderMap = AbsOrderMap::new();
        wrong.push(0, 9).unwrap();
        assert_eq!(
            ba.compute_delta(&wrong),
            Err(BaError::UnexpectedBlockSize {
                frame_id: 0,
                size: 9
            })
        );
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        /// Pre-marginalization depth prediction must match the post-marginalization depth
        /// bit-for-bit across random windows, eviction schedules, and lost-landmark sets.
        #[test]
        fn pre_marg_depth_matches_post_marg_depth_in_bits(
            seed in 1u64..10_000u64,
            n_poses in 2usize..=4usize,
            n_states in 3usize..=4usize,
            n_landmarks in 8usize..=24usize,
            marg_lost in proptest::bool::ANY,
        ) {
            use crate::marg::{
                MarginalizeInputs, MarginalizeOptions, MarginalizeSchedule, marginalize,
            };
            use std::collections::{BTreeMap, BTreeSet};

            let calibration: Calibration<f32> = calib(MSDMI).cast::<f32>();
            let mut ba: BundleAdjustmentBase<f32> =
                BundleAdjustmentBase::new(calibration, 1.0, 1.0).unwrap();
            let total_frames = n_poses + n_states;

            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            let last_state_t_ns = (total_frames - 1) as FrameId;
            let last_state_to_marg = (n_poses + n_states - 2) as FrameId;
            let mut marg_order = AbsOrderMap::new();
            for f in 0..n_poses {
                let fid = f as FrameId;
                let mut pose: Se3<f32> = Se3::identity();
                pose.translation = Vector3::new(0.15 * f as f32, 0.02 * (f as f32), 0.01);
                ba.frame_poses
                    .insert(fid, PoseStateWithLin::new(fid, pose, true));
                marg_order.push(fid, POSE_SIZE).unwrap();
            }
            for s in 0..n_states {
                let fid = (n_poses + s) as FrameId;
                let mut pose: Se3<f32> = Se3::identity();
                pose.translation = Vector3::new(0.15 * fid as f32, 0.02 * fid as f32, 0.01);
                let state = PoseVelBiasState::new(
                    fid,
                    pose,
                    Vector3::zeros(),
                    Vector3::zeros(),
                    Vector3::zeros(),
                );
                // Older states already anchored by the previous marginalization are frozen;
                // `last_state_to_marg` and newer states are still free.
                let linearized = fid < last_state_to_marg;
                ba.frame_states
                    .insert(fid, PoseVelBiasStateWithLin::new(state, linearized));
                if linearized {
                    marg_order.push(fid, POSE_VEL_BIAS_SIZE).unwrap();
                }
            }
            let marg_dim = marg_order.total_size();
            let mut marg_data = MargLinData {
                order: marg_order,
                h: DMatrix::identity(marg_dim, marg_dim),
                b: DVector::zeros(marg_dim),
            };

            // Choose which poses are keyframes vs non-kf poses; only keyframes host landmarks.
            let mut kfs_to_marg = BTreeSet::new();
            let mut poses_to_marg = BTreeSet::new();
            for f in 0..n_poses {
                let fid = f as FrameId;
                if (next_u64() % 3) == 0 {
                    kfs_to_marg.insert(fid);
                    poses_to_marg.insert(fid);
                }
            }

            // Add landmarks hosted in keyframes with observations across random frames/cams.
            let mut lost = BTreeSet::new();
            for idx in 0..n_landmarks {
                let host_f = (next_u64() as usize % n_poses) as FrameId;
                let host_c = next_u64() as usize % 2;
                let host = TimeCamId::new(host_f, host_c);
                let u = ((next_u64() % 200) as f32 - 100.0) * 0.002;
                let v = ((next_u64() % 200) as f32 - 100.0) * 0.002;
                let inv_d = 0.2 + ((next_u64() % 100) as f32) * 0.01;
                let lm_id = LandmarkId(idx as u64);
                ba.lmdb.add_landmark(
                    lm_id,
                    &Landmark::new(lm_id, host, Vector2::new(u, v), inv_d),
                );
                // Always observe in host plus random target (frame, cam) pairs.
                ba.lmdb
                    .add_observation(host, lm_id, Vector2::new(320.0, 240.0))
                    .unwrap();
                for f in 0..total_frames {
                    for c_id in 0..2 {
                        let target = TimeCamId::new(f as FrameId, c_id);
                        if target != host && (next_u64() % 3) != 0 {
                            ba.lmdb
                                .add_observation(target, lm_id, Vector2::new(320.0, 240.0))
                                .unwrap();
                        }
                    }
                }
                if (next_u64() % 4) == 0 {
                    lost.insert(lm_id);
                }
            }

            let mut states_to_marg_all = BTreeSet::new();
            let mut states_to_marg_vel_bias = BTreeSet::new();
            for f in n_poses..(last_state_to_marg as usize) {
                let fid = f as FrameId;
                if (next_u64() % 2) == 0 {
                    states_to_marg_all.insert(fid);
                } else {
                    states_to_marg_vel_bias.insert(fid);
                }
            }
            let schedule = MarginalizeSchedule {
                last_state_to_marg,
                kfs_to_marg,
                poses_to_marg,
                states_to_marg_all,
                states_to_marg_vel_bias,
            };

            let default_depth = 2.0f32;
            let mut scratch = Vec::new();
            let excluded = marg_lost.then_some(&lost);
            let predicted = ba
                .avg_depth_guess(last_state_t_ns, Some(&schedule), excluded, default_depth, &mut scratch)
                .unwrap();

            let mut imu_meas = BTreeMap::new();
            let inputs = MarginalizeInputs {
                schedule: &schedule,
                imu_lin_data: None,
                lost_landmarks: Some(&lost),
                fixed_frames: None,
                options: MarginalizeOptions {
                    marg_lost_landmarks: marg_lost,
                },
            };
            marginalize(&mut ba, &mut marg_data, &mut imu_meas, &inputs).unwrap();

            let actual = ba
                .avg_depth_guess(last_state_t_ns, None, None, default_depth, &mut scratch)
                .unwrap();
            proptest::prop_assert_eq!(predicted.to_bits(), actual.to_bits());
        }
    }
}
