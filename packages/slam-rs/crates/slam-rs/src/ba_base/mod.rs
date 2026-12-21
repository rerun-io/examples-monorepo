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

/// Rejection of a per-frame camera-to-IMU extrinsic slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ExtrinsicError {
    /// Slice length does not match the configured camera count.
    #[error("expected {expected} camera extrinsics, got {actual}")]
    CameraCountMismatch {
        /// Cameras in the configured rig.
        expected: usize,
        /// Extrinsics supplied for the frame.
        actual: usize,
    },
    /// One of the extrinsics has a non-finite translation or quaternion component.
    #[error("camera {camera}: per-frame extrinsic has a non-finite component")]
    NonFinite {
        /// Index of the offending camera.
        camera: usize,
    },
}

/// Validate per-frame camera-to-IMU extrinsics: exact camera count and finite components.
pub(crate) fn check_frame_extrinsics<S: Scalar>(
    expected: usize,
    t_i_c: &[Se3<S>],
) -> Result<(), ExtrinsicError> {
    if t_i_c.len() != expected {
        return Err(ExtrinsicError::CameraCountMismatch {
            expected,
            actual: t_i_c.len(),
        });
    }
    for (camera, pose) in t_i_c.iter().enumerate() {
        let q = pose.rotation.quaternion_xyzw();
        let t = pose.translation;
        if q.iter().chain(t.as_slice()).any(|v| !v.is_finite()) {
            return Err(ExtrinsicError::NonFinite { camera });
        }
    }
    Ok(())
}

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
    /// Optional per-frame camera-to-IMU extrinsics (`frame_id -> T_i_c` per camera) for
    /// articulated rigs such as a pan/tilt stereo head above a body-mounted IMU. Empty on rigid
    /// rigs, where [`Self::extrinsic`] falls through to `calib.t_i_c`.
    frame_t_i_c: BTreeMap<FrameId, Vec<Se3<S>>>,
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
            frame_t_i_c: BTreeMap::new(),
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

    /// Store validated per-frame extrinsics for `t_ns`.
    pub(crate) fn insert_frame_extrinsics(&mut self, t_ns: FrameId, t_i_c: Vec<Se3<S>>) {
        self.frame_t_i_c.insert(t_ns, t_i_c);
    }

    /// Drop per-frame extrinsics up through `through_t_ns` that are no longer in the sliding
    /// window. Entries strictly after `through_t_ns` belong to queued frames (frontend lag or a
    /// deferred keyframe solve) that have not yet entered the estimator.
    pub(crate) fn prune_frame_extrinsics(&mut self, through_t_ns: FrameId) {
        if !self.frame_t_i_c.is_empty() {
            self.frame_t_i_c.retain(|&id, _| {
                id > through_t_ns
                    || self.frame_states.contains_key(&id)
                    || self.frame_poses.contains_key(&id)
            });
        }
    }

    /// Number of per-frame extrinsic entries currently held in the sliding window.
    pub(crate) fn frame_extrinsics_len(&self) -> usize {
        self.frame_t_i_c.len()
    }

    /// The camera-to-IMU transform for one `(frame_id, cam_id)` image.
    ///
    /// Returns the per-frame override when present, falling back to [`Calibration::t_i_c`].
    #[inline]
    pub fn extrinsic(&self, tcid: TimeCamId) -> Result<&Se3<S>, BaError> {
        let slice: &[Se3<S>] = self
            .frame_t_i_c
            .get(&tcid.frame_id)
            .map_or(self.calib.t_i_c.as_slice(), Vec::as_slice);
        slice.get(tcid.cam_id).ok_or(BaError::UnknownCamera {
            cam_id: tcid.cam_id,
            camera_count: self.cameras.len(),
        })
    }

    /// The camera-to-IMU transform and the projection model of one image.
    fn camera_of(&self, tcid: TimeCamId) -> Result<(&Se3<S>, &SlamCamera<S>), BaError> {
        let camera_count: usize = self.cameras.len();
        let t_i_c: &Se3<S> = self.extrinsic(tcid)?;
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
        prune: Option<(
            &crate::marg::MarginalizeSchedule,
            Option<&std::collections::BTreeSet<LandmarkId>>,
        )>,
        mut visit: impl FnMut(usize, LandmarkId, Vector4<S>),
    ) -> Result<(), BaError> {
        if prune.is_some_and(|(s, _)| s.removes_frame(last_state_t_ns)) {
            return Ok(());
        }
        let zero: Vector2<S> = Vector2::zeros();
        let camera_count: usize = self.cameras.len();
        let landmarks: &[Landmark<S>] = self.lmdb.landmarks();
        let range =
            TimeCamId::new(last_state_t_ns, 0)..=TimeCamId::new(last_state_t_ns, usize::MAX);
        for (&tcid_h, targets) in self.lmdb.observations() {
            if prune.is_some_and(|(s, _)| s.kfs_to_marg.contains(&tcid_h.frame_id)) {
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
                    if prune.is_some_and(|(s, excluded_ids)| {
                        kpt_pos.fate(s, excluded_ids) != crate::landmark::LandmarkFate::Keep
                    }) {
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
        self.for_each_frame_projection(last_state_t_ns, None, |cam_id, kpt_id, mut proj| {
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
        prune: Option<(
            &crate::marg::MarginalizeSchedule,
            Option<&std::collections::BTreeSet<LandmarkId>>,
        )>,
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
        self.for_each_frame_projection(last_state_t_ns, prune, |cam_id, _, proj| {
            let inv_d: f64 = proj[2].to_f64();
            if cam_id == 0 {
                avg_invdepth += inv_d;
                num_features += 1.0;
            } else {
                scratch[cam_id - 1].push(inv_d);
            }
        })?;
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
mod tests;
