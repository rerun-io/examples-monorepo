//! Absolute-pose square-root linearization.
//! Landmark blocks, IMU factors and the prior form the reduced camera system.
//! Inputs are borrowed per call, allowing the estimator to retain the linearizer
//! while updating the window without self-referential storage.

use kornia_staging_algebra::Scalar;
use kornia_staging_sensors::imu::IntegratedImuMeasurement;
use std::collections::BTreeSet;

use kornia_staging_slam::sqrt_ba::{eliminate_blocks, linearize_blocks};
use nalgebra::{DMatrix, DVector, Matrix4, Matrix6};

use crate::ba_base::{BaError, BundleAdjustmentBase, marg_prior};
use crate::frontend::parallel::WorkPool;
use crate::imu::{ImuBlock, ImuLinData};
use crate::landmark::Landmark;
use crate::lie::Se3;
use crate::linearize::landmark_block::{
    LandmarkBlock, LandmarkBlockOptions, PoseProducts, pose_products,
};
use crate::linearize::{DenseSystem, LinearizeError, RelPoseLin, linearize_relative_pose};
use crate::types::{
    AbsOrderMap, FrameId, LandmarkId, MargLinData, POSE_VEL_BIAS_SIZE, PoseStateWithLin, TimeCamId,
};
use kornia_staging_slam::factors::irls_huber_cost;
use nalgebra::Vector2;
use rayon::prelude::*;

/// `LinearizationBase<Scalar, POSE_SIZE>::Options`,
/// without the `linearization_type` field: only `ABS_QR` is ported (decision D13).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearizationOptions<S: Scalar> {
    /// The landmark blocks' options.
    pub lb_options: LandmarkBlockOptions<S>,
}

impl<S: Scalar> Default for LinearizationOptions<S> {
    /// Explicit defaults avoid requiring `S: Default` beyond `Scalar`.
    fn default() -> Self {
        Self {
            lb_options: LandmarkBlockOptions::default(),
        }
    }
}

/// IMU measurements indexed by start timestamp; end time is start plus duration.
#[derive(Debug, Clone)]
pub struct ImuInput<'a, S: Scalar> {
    /// Gravity and the two bias random-walk square-root weights.
    pub lin_data: ImuLinData<S>,
    /// The preintegrated intervals, in start-timestamp order.
    pub measurements: Vec<(i64, &'a IntegratedImuMeasurement<S>)>,
}

/// Borrowed inputs needed for a linearization call.
#[derive(Debug)]
pub struct LinearizationInputs<'a, S: Scalar> {
    /// The square-root marginalization prior, if there is one.
    pub marg: Option<&'a MargLinData<S>>,
    /// The preintegrated IMU intervals, if the estimator is inertial.
    pub imu: Option<&'a ImuInput<'a, S>>,
    /// Restrict the landmarks to those hosted by these frames.
    pub used_frames: Option<&'a BTreeSet<FrameId>>,
    /// or to these landmarks.
    pub lost_landmarks: Option<&'a BTreeSet<LandmarkId>>,
    /// Frames whose pose Jacobians are zeroed and whose landmarks
    /// are not optimised.
    pub fixed_frames: Option<&'a BTreeSet<FrameId>>,
}

impl<S: Scalar> Default for LinearizationInputs<'_, S> {
    /// An unrestricted visual-only problem without an IMU factor or prior.
    fn default() -> Self {
        Self {
            marg: None,
            imu: None,
            used_frames: None,
            lost_landmarks: None,
            fixed_frames: None,
        }
    }
}

/// Where one IMU block's two states sit in the ordering, resolved once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImuMeta {
    start_t: i64,
    end_t: i64,
    start_idx: usize,
    end_idx: usize,
}

/// One target in the ordered reprojection fold. Observations are contiguous
/// and filled in landmark order as we build the blocks.
#[derive(Debug, Clone)]
struct ErrorTarget {
    slot: Option<usize>,
    target: TimeCamId,
    observations: std::ops::Range<usize>,
}

#[derive(Debug, Clone)]
struct ErrorHost {
    slot: Option<usize>,
    tcid_h: TimeCamId,
    targets: std::ops::Range<usize>,
}

// Keep the host accumulator live across target boundaries. Summing
// separate target subtotals changes the rounding of the LM acceptance test.
#[inline]
fn accumulate_target<S: Scalar>(
    obs_list: &[(usize, Vector2<S>)],
    points: &[[S; 4]],
    t_t_h: &Matrix4<S>,
    huber: S,
    obs_std: S,
    (local_error, num_points): (&mut S, &mut usize),
    camera: &kornia_staging_3d::camera::CameraModelKind<S>,
) {
    use kornia_staging_3d::camera::{CameraModel, CameraModelKind};
    let transform = |slot: usize| {
        let point = points[slot];
        std::array::from_fn(|r| {
            t_t_h[(r, 0)] * point[0]
                + t_t_h[(r, 1)] * point[1]
                + t_t_h[(r, 2)] * point[2]
                + t_t_h[(r, 3)] * point[3]
        })
    };
    let mut accumulate = |projection: Result<[S; 2], _>, pixel: Vector2<S>| {
        if let Ok(proj) = projection {
            let res = Vector2::new(proj[0] - pixel[0], proj[1] - pixel[1]);
            let e = res.norm();
            let (_, cost) = irls_huber_cost(&res, e, huber, obs_std);
            *local_error += cost;
            *num_points += 1;
        }
    };
    // Batch the arithmetic but keep the host's cost fold in observation order.
    fn evaluate<S: Scalar>(
        model: &impl CameraModel<S>,
        obs_list: &[(usize, Vector2<S>)],
        transform: impl Fn(usize) -> [S; 3],
        mut accumulate: impl FnMut(
            Result<[S; 2], kornia_staging_3d::camera::ProjectionReject>,
            Vector2<S>,
        ),
    ) {
        let (groups, tail) = obs_list.as_chunks::<4>();
        for group in groups {
            let projected = model.project_four(group.map(|(slot, _)| transform(slot)));
            for (p, &(_, pixel)) in projected.into_iter().zip(group) {
                accumulate(p, pixel);
            }
        }
        for &(slot, pixel) in tail {
            accumulate(model.project(transform(slot)), pixel);
        }
    }
    match camera {
        CameraModelKind::BrownConrady(m) => evaluate(m, obs_list, transform, accumulate),
        CameraModelKind::Kb4(m) => evaluate(m, obs_list, transform, accumulate),
        CameraModelKind::DoubleSphere(m) => evaluate(m, obs_list, transform, accumulate),
        CameraModelKind::Eucm(m) => evaluate(m, obs_list, transform, accumulate),
        CameraModelKind::Pinhole(m) => evaluate(m, obs_list, transform, accumulate),
        _ => {
            for &(slot, pixel) in obs_list {
                accumulate(camera.project(transform(slot)), pixel);
            }
        }
    }
}

type LandmarkStep<S> = Result<Option<([S; 3], S)>, LinearizeError>;

/// The linearizer: one landmark block per landmark, plus IMU and prior.
#[derive(Debug, Clone)]
pub struct LinearizationAbsQR<S: Scalar> {
    options: LinearizationOptions<S>,
    /// `landmark_ids`, sorted.
    landmark_ids: Vec<LandmarkId>,
    /// Index of each landmark in `estimator.lmdb.landmarks()` at construction (O(1) lookup).
    landmark_slots: Vec<usize>,
    /// `landmark_blocks`, parallel to `landmark_ids`.
    landmark_blocks: Vec<LandmarkBlock<S>>,
    /// Pre-indexed observations by `(tcid_h, tcid_t, lm_slot)` for full-window `compute_error`.
    error_hosts: Vec<ErrorHost>,
    error_targets: Vec<ErrorTarget>,
    error_obs: Vec<(usize, Vector2<S>)>,
    spare_blocks: Vec<LandmarkBlock<S>>,
    steps: Vec<LandmarkStep<S>>,
    /// Reusable rebuild & linearization scratch buffers (zero warm allocations).
    rebuild_frames: Vec<(FrameId, usize, usize)>,
    rel_pose_table: Vec<u32>,
    write_at: Vec<u32>,
    active_poses: Vec<usize>,
    frame_states: Vec<Result<PoseStateWithLin<S>, BaError>>,
    landmark_offsets: Vec<usize>,
    landmark_rows: usize,
    /// `relative_pose_lin` as a dense table, so the blocks hold an
    /// index rather than a pointer.
    rel_pose_pairs: Vec<(TimeCamId, TimeCamId, usize, usize)>,
    rel_pose_lin: Vec<RelPoseLin<S>>,
    pose_products: Vec<PoseProducts<S>>,
    /// True once `d_rel_d_h` and `d_rel_d_t` have been computed at a frozen linearization point.
    rel_pose_jac_cached: Vec<bool>,
    /// One per preintegrated interval.
    imu_meta: Vec<ImuMeta>,
    /// Filled by [`Self::linearize_problem`]; empty before it runs.
    imu_blocks: Vec<ImuBlock<S>>,
    /// `aom`.
    aom: AbsOrderMap,
}

impl<S: Scalar> Default for LinearizationAbsQR<S> {
    fn default() -> Self {
        Self {
            options: LinearizationOptions::default(),
            landmark_ids: Vec::new(),
            landmark_slots: Vec::new(),
            landmark_blocks: Vec::new(),
            error_hosts: Vec::new(),
            error_targets: Vec::new(),
            error_obs: Vec::new(),
            spare_blocks: Vec::new(),
            steps: Vec::new(),
            rebuild_frames: Vec::new(),
            rel_pose_table: Vec::new(),
            write_at: Vec::new(),
            active_poses: Vec::new(),
            frame_states: Vec::new(),
            landmark_offsets: Vec::new(),
            landmark_rows: 0,
            rel_pose_pairs: Vec::new(),
            rel_pose_lin: Vec::new(),
            pose_products: Vec::new(),
            rel_pose_jac_cached: Vec::new(),
            imu_meta: Vec::new(),
            imu_blocks: Vec::new(),
            aom: AbsOrderMap::new(),
        }
    }
}

impl<S: Scalar> LinearizationAbsQR<S> {
    /// Allocate relative poses and landmark blocks in sorted landmark order,
    /// then build the prefix sum of reduced row counts. Sorting fixes row order.
    /// Copy Huber threshold and observation deviation from the estimator so options
    /// cannot disagree.
    pub fn new(
        estimator: &BundleAdjustmentBase<S>,
        aom: &AbsOrderMap,
        options: LinearizationOptions<S>,
        inputs: &LinearizationInputs<'_, S>,
    ) -> Result<Self, LinearizeError> {
        let mut result = Self::default();
        result.rebuild(estimator, aom, options, inputs)?;
        Ok(result)
    }

    /// Lazily allocate a window, reusing its block buffers on subsequent calls.
    pub fn new_or_reuse<'a>(
        scratch: &'a mut Option<Self>,
        estimator: &BundleAdjustmentBase<S>,
        aom: &AbsOrderMap,
        options: LinearizationOptions<S>,
        inputs: &LinearizationInputs<'_, S>,
    ) -> Result<&'a mut Self, LinearizeError> {
        if let Some(lqr) = scratch {
            lqr.rebuild(estimator, aom, options, inputs)?;
            Ok(lqr)
        } else {
            Ok(scratch.insert(Self::new(estimator, aom, options, inputs)?))
        }
    }

    /// Replace the entire window. After an error, rebuild successfully before use.
    pub fn rebuild(
        &mut self,
        estimator: &BundleAdjustmentBase<S>,
        aom: &AbsOrderMap,
        mut options: LinearizationOptions<S>,
        inputs: &LinearizationInputs<'_, S>,
    ) -> Result<(), LinearizeError> {
        options.lb_options.huber_parameter = estimator.huber_thresh;
        options.lb_options.obs_std_dev = estimator.obs_std_dev;

        let filtered = inputs.used_frames.is_some() || inputs.lost_landmarks.is_some();
        let n_cams = estimator.calib.t_i_c.len().max(1);
        let n_tcids = aom.items() * n_cams;
        let table_len = n_tcids * n_tcids;
        self.options = options;
        self.aom.clone_from(aom);
        self.imu_blocks.clear();
        self.imu_meta.clear();
        self.landmark_ids.clear();
        self.landmark_slots.clear();
        self.landmark_offsets.clear();
        self.landmark_rows = 0;
        self.rel_pose_pairs.clear();
        self.error_hosts.clear();
        self.error_targets.clear();
        self.error_obs.clear();
        // An ordering usually contains fewer than ten frames. A short scan
        // gives both the index and the column offset without two hash probes.
        self.rebuild_frames.clear();
        self.rebuild_frames.extend(aom.iter());
        self.rel_pose_table.clear();
        self.rel_pose_table.resize(table_len, u32::MAX);
        self.write_at.clear();

        let mut outside = if filtered {
            std::collections::BTreeMap::new()
        } else {
            self.index_error_observations(estimator, aom, n_cams, n_tcids)
        };
        self.allocate_blocks(
            estimator,
            aom,
            inputs,
            filtered,
            n_cams,
            n_tcids,
            &mut outside,
        )?;
        self.resolve_imu(aom, inputs.imu)
    }

    fn index_error_observations(
        &mut self,
        estimator: &BundleAdjustmentBase<S>,
        aom: &AbsOrderMap,
        n_cams: usize,
        n_tcids: usize,
    ) -> std::collections::BTreeMap<(TimeCamId, TimeCamId), usize> {
        let mut outside = std::collections::BTreeMap::new();
        self.write_at.resize(n_tcids * n_tcids, 0);
        let mut count = 0usize;
        for (&host, targets) in estimator.lmdb.observations() {
            let first = self.error_targets.len();
            let h = aom.slot(host.frame_id).filter(|_| host.cam_id < n_cams);
            for (&target, ids) in targets {
                let t = aom.slot(target.frame_id).filter(|_| target.cam_id < n_cams);
                if let (Some(h), Some(t)) = (h, t) {
                    self.write_at
                        [(h * n_cams + host.cam_id) * n_tcids + t * n_cams + target.cam_id] =
                        count as u32;
                } else {
                    // The error fold also covers observations dropped from QR.
                    outside.insert((host, target), count);
                }
                self.error_targets.push(ErrorTarget {
                    slot: t,
                    target,
                    observations: count..count + ids.len(),
                });
                count += ids.len();
            }
            self.error_hosts.push(ErrorHost {
                slot: h,
                tcid_h: host,
                targets: first..self.error_targets.len(),
            });
        }
        self.error_obs.resize(count, (0, Vector2::zeros()));
        outside
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_blocks(
        &mut self,
        estimator: &BundleAdjustmentBase<S>,
        aom: &AbsOrderMap,
        inputs: &LinearizationInputs<'_, S>,
        filtered: bool,
        n_cams: usize,
        n_tcids: usize,
        outside: &mut std::collections::BTreeMap<(TimeCamId, TimeCamId), usize>,
    ) -> Result<(), LinearizeError> {
        // Landmarks already iterate in sorted id order.
        let landmarks_slice = estimator.lmdb.landmarks();
        self.spare_blocks
            .extend(self.landmark_blocks.drain(..).rev());
        if !filtered {
            self.landmark_blocks.reserve(landmarks_slice.len());
            self.landmark_slots.reserve(landmarks_slice.len());
            self.landmark_ids.reserve(landmarks_slice.len());
            self.landmark_offsets.reserve(landmarks_slice.len());
        }
        let frames = &self.rebuild_frames;
        let rel_pose_table = &mut self.rel_pose_table;
        let write_at = &mut self.write_at;
        let active_poses = &mut self.active_poses;
        for (slot, lm) in landmarks_slice.iter().enumerate() {
            let keep: bool = match (inputs.used_frames, inputs.lost_landmarks) {
                (None, None) => true,
                (used, lost) => {
                    used.is_some_and(|f| f.contains(&lm.host_kf_id.frame_id))
                        || lost.is_some_and(|l| l.contains(&lm.id))
                }
            };
            if !keep {
                continue;
            }
            let host = lm.host_kf_id;
            let h = aom.slot(host.frame_id).filter(|_| host.cam_id < n_cams);
            let is_fixed = inputs
                .fixed_frames
                .is_some_and(|f| f.contains(&host.frame_id));
            let block = LandmarkBlock::allocate_reusing(
                self.spare_blocks.pop(),
                lm,
                aom,
                is_fixed,
                active_poses,
                |target, pixel| {
                    let frame = frames
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.0 == target.frame_id);
                    let pair =
                        h.zip(frame)
                            .filter(|_| target.cam_id < n_cams)
                            .map(|(h, (t, _))| {
                                (
                                    (h * n_cams + host.cam_id) * n_tcids
                                        + t * n_cams
                                        + target.cam_id,
                                    h,
                                    t,
                                )
                            });
                    if !filtered {
                        let cursor = match pair {
                            Some((idx, _, _)) => {
                                let c = write_at[idx] as usize;
                                write_at[idx] = (c + 1) as u32;
                                c
                            }
                            None => {
                                let entry = outside.get_mut(&(host, target))?;
                                let c = *entry;
                                *entry = c + 1;
                                c
                            }
                        };
                        self.error_obs[cursor] = (slot, pixel);
                    }
                    let (_, &(_, offset, _)) = frame?;
                    let relative = pair.map(|(idx, h, t)| {
                        let entry = &mut rel_pose_table[idx];
                        if *entry == u32::MAX {
                            *entry = self.rel_pose_pairs.len() as u32;
                            self.rel_pose_pairs.push((host, target, h, t));
                        }
                        *entry as usize
                    });
                    Some((offset, relative))
                },
            )?;
            self.landmark_ids.push(lm.id);
            self.landmark_slots.push(slot);
            self.landmark_offsets.push(self.landmark_rows);
            self.landmark_rows = self
                .landmark_rows
                .checked_add(block.num_q2rows())
                .ok_or(kornia_staging_slam::sqrt_ba::SqrtBaError::LayoutOverflow)?;
            self.landmark_blocks.push(block);
        }
        self.rel_pose_lin.clear();
        self.pose_products
            .resize(self.rel_pose_pairs.len(), [nalgebra::Vector4::zeros(); 27]);
        self.rel_pose_lin
            .resize(self.rel_pose_pairs.len(), RelPoseLin::default());
        self.rel_pose_jac_cached.clear();
        self.rel_pose_jac_cached
            .resize(self.rel_pose_pairs.len(), false);
        Ok(())
    }

    // Resolve IMU endpoints and full-state block sizes once at construction.
    // Check timestamp addition and offsets before the repeated scatter path (D32).
    fn resolve_imu(
        &mut self,
        aom: &AbsOrderMap,
        imu: Option<&ImuInput<'_, S>>,
    ) -> Result<(), LinearizeError> {
        let Some(imu) = imu else {
            return Ok(());
        };
        for (start_t, meas) in &imu.measurements {
            let end_t: i64 =
                start_t
                    .checked_add(meas.dt_ns())
                    .ok_or(LinearizeError::ImuIntervalOverflow {
                        start: *start_t,
                        dt_ns: meas.dt_ns(),
                    })?;
            let (start_idx, start_size) =
                aom.get(*start_t).ok_or(LinearizeError::UnknownImuFrames {
                    start: *start_t,
                    end: end_t,
                })?;
            let (end_idx, end_size) = aom.get(end_t).ok_or(LinearizeError::UnknownImuFrames {
                start: *start_t,
                end: end_t,
            })?;
            // Each IMU endpoint needs 15 columns; a six-column pose slot would overwrite its neighbor.
            for (frame, size) in [(*start_t, start_size), (end_t, end_size)] {
                if size != POSE_VEL_BIAS_SIZE {
                    return Err(LinearizeError::ImuStateNotFullSize { frame, size });
                }
            }
            self.imu_meta.push(ImuMeta {
                start_t: *start_t,
                end_t,
                start_idx,
                end_idx,
            });
        }
        Ok(())
    }

    /// Linearize in fixed order: relative poses, landmark blocks, IMU blocks, prior.
    /// Relative-pose Jacobians use frozen linearization points while values are
    /// reevaluated at current states (trap 7). Landmark folds are independent of
    /// thread count. Return error and numerical validity.
    pub fn linearize_problem(
        &mut self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        pool: Option<&WorkPool>,
    ) -> Result<(S, bool), LinearizeError> {
        self.linearize_inner(estimator, inputs, pool, false)
    }

    /// Fused linearization and QR elimination in a single parallel pass so each landmark block
    /// stays L1-resident across `linearize_landmark` and `perform_qr` with half the thread barriers.
    pub fn linearize_and_qr(
        &mut self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        pool: Option<&WorkPool>,
    ) -> Result<(S, bool), LinearizeError> {
        self.linearize_inner(estimator, inputs, pool, true)
    }

    fn linearize_inner(
        &mut self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        pool: Option<&WorkPool>,
        also_qr: bool,
    ) -> Result<(S, bool), LinearizeError> {
        // 1. Relative poses; resolve each frame state once into a dense array by aom slot.
        // Borrow states in the pair loop instead of repeatedly copying
        // their deltas, backup poses and linearization points. Resolve errors
        // only when that slot is actually used by a nonidentity transform.
        self.frame_states.clear();
        self.frame_states.extend(
            self.aom
                .iter()
                .map(|(id, _, _)| estimator.get_pose_state_with_lin(id)),
        );
        let states = &self.frame_states;
        let get_cam = |cam_id: usize| -> Result<&Se3<S>, LinearizeError> {
            estimator
                .calib
                .t_i_c
                .get(cam_id)
                .ok_or(LinearizeError::UnknownCamera {
                    cam_id,
                    camera_count: estimator.calib.t_i_c.len(),
                })
        };
        for (i, ((tcid_h, tcid_t, h_slot, t_slot), rpl)) in self
            .rel_pose_pairs
            .iter()
            .zip(self.rel_pose_lin.iter_mut())
            .enumerate()
        {
            if tcid_h == tcid_t {
                rpl.t_t_h = Matrix4::identity();
                rpl.d_rel_d_h = Matrix6::zeros();
                rpl.d_rel_d_t = Matrix6::zeros();
                continue;
            }
            let state_h = states[*h_slot].as_ref().map_err(|e| *e)?;
            let state_t = states[*t_slot].as_ref().map_err(|e| *e)?;
            let t_i_c_h = get_cam(tcid_h.cam_id)?;
            let t_i_c_t = get_cam(tcid_t.cam_id)?;

            // When both endpoints have frozen linearization points and no dynamic fixed-frame
            // override is active, `d_rel_d_h`/`d_rel_d_t` are invariant across LM iterations.
            let both_frozen =
                state_h.is_linearized() && state_t.is_linearized() && inputs.fixed_frames.is_none();
            if both_frozen && self.rel_pose_jac_cached[i] {
                rpl.t_t_h = kornia_staging_slam::factors::compute_rel_pose(
                    state_h.pose(),
                    t_i_c_h,
                    state_t.pose(),
                    t_i_c_t,
                    None,
                    None,
                )
                .matrix();
                continue;
            }

            // Jacobians at the linearization point.
            let mut d_rel_d_h: Matrix6<S> = Matrix6::zeros();
            let mut d_rel_d_t: Matrix6<S> = Matrix6::zeros();
            let t_t_h: Se3<S> = linearize_relative_pose(
                state_h,
                state_t,
                t_i_c_h,
                t_i_c_t,
                Some(&mut d_rel_d_h),
                Some(&mut d_rel_d_t),
            );

            if let Some(fixed) = inputs.fixed_frames {
                if fixed.contains(&tcid_h.frame_id) {
                    d_rel_d_h = Matrix6::zeros();
                }
                if fixed.contains(&tcid_t.frame_id) {
                    d_rel_d_t = Matrix6::zeros();
                }
            }

            rpl.t_t_h = t_t_h.matrix();
            rpl.d_rel_d_h = d_rel_d_h;
            rpl.d_rel_d_t = d_rel_d_t;
            self.pose_products[i] = pose_products(rpl);
            if both_frozen {
                self.rel_pose_jac_cached[i] = true;
            }
        }

        // 2. Fold errors in landmark order and AND the validity flags.
        // Workers return one result per block; only the ordered fold adds them.
        let cameras = estimator.cameras();
        let lb_options: LandmarkBlockOptions<S> = self.options.lb_options;
        let blocks: &mut [LandmarkBlock<S>] = &mut self.landmark_blocks;
        let ids: &[LandmarkId] = &self.landmark_ids;
        let slots: &[usize] = &self.landmark_slots;
        let landmarks = estimator.lmdb.landmarks();
        let rel_pose_lin: &[RelPoseLin<S>] = &self.rel_pose_lin;
        let pack = inputs.used_frames.is_none()
            && kornia_staging_algebra::linalg::simd::has_f32_simd::<S>();
        let linearize = |index: usize, block: &mut LandmarkBlock<S>| {
            let lm_id = ids[index];
            let slot = slots[index];
            let lm: &Landmark<S> = match landmarks.get(slot) {
                Some(lm) if lm.id == lm_id => lm,
                _ => estimator
                    .lmdb
                    .get_landmark(lm_id)
                    .ok_or(LinearizeError::UnknownLandmark(lm_id))?,
            };
            let contribution: S =
                block.linearize_with_pairs(lm, rel_pose_lin, cameras, &lb_options, |slot, j| {
                    self.pose_products[slot][j]
                })?;
            let valid = !block.is_numerical_failure();
            if also_qr {
                block.eliminate(&lb_options, pack)?;
            }
            Ok::<_, LinearizeError>((contribution, valid))
        };
        // Rayon needs two chunks of eight before it can share the work.
        let workers = pool
            .filter(|_| blocks.len() >= 16)
            .and_then(WorkPool::thread_pool);
        let (mut error, numerically_valid) = linearize_blocks(blocks, workers, linearize)?;

        // 3a. the IMU blocks.
        self.imu_blocks.clear();
        if let Some(imu) = inputs.imu {
            for (meta, (_, meas)) in self.imu_meta.iter().zip(imu.measurements.iter()) {
                let start_state = estimator.frame_states.get(&meta.start_t).ok_or(
                    LinearizeError::UnknownImuFrames {
                        start: meta.start_t,
                        end: meta.end_t,
                    },
                )?;
                let end_state = estimator.frame_states.get(&meta.end_t).ok_or(
                    LinearizeError::UnknownImuFrames {
                        start: meta.start_t,
                        end: meta.end_t,
                    },
                )?;
                let block: ImuBlock<S> =
                    ImuBlock::linearize(meas, &imu.lin_data, start_state, end_state);
                error += block.error;
                self.imu_blocks.push(block);
            }
        }

        // 3b. the marginalization prior.
        if let Some(marg) = inputs.marg {
            error += estimator.compute_marg_prior_error(marg)?;
        }

        Ok((error, numerically_valid))
    }

    /// `performQR()` : eliminate every block's landmark columns.
    pub fn perform_qr(&mut self, pool: Option<&WorkPool>) -> Result<(), LinearizeError> {
        let options: LandmarkBlockOptions<S> = self.options.lb_options;
        eliminate_blocks(
            &mut self.landmark_blocks,
            pool.and_then(WorkPool::thread_pool),
            |block| {
                block.eliminate(
                    &options,
                    kornia_staging_algebra::linalg::simd::has_f32_simd::<S>(),
                )
            },
        )
    }

    /// Build the dense reduced camera system with a reusable accumulator.
    /// Fold landmarks in deterministic order, then add IMU factors and the prior.
    /// There are no pose-damping rows (D68).
    pub fn get_dense_h_b(
        &self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
    ) -> Result<(DMatrix<S>, DVector<S>), LinearizeError> {
        let mut workspace: DenseSystem<S> = DenseSystem::default();
        self.get_dense_h_b_into(estimator, inputs, &mut workspace)?;
        // The workspace is this call's own, so the assembled system moves out of
        // it rather than being copied: the borrow above ends with the statement.
        Ok(workspace.into_result())
    }

    /// [`Self::get_dense_h_b`] into buffers the caller keeps.
    ///
    /// The workspace lends its accumulator to the caller, which may pin fixed
    /// keyframe rows in place. The next assembly clears the whole system.
    /// LM retries reuse it until the next linearization.
    pub fn get_dense_h_b_into<'w>(
        &self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        workspace: &'w mut DenseSystem<S>,
    ) -> Result<(&'w mut DMatrix<S>, &'w mut DVector<S>), LinearizeError> {
        self.get_dense_h_b_into_with_pool(estimator, inputs, workspace, None)
    }

    /// Parallel variant of [`Self::get_dense_h_b_into`] using `pool` for bit-exact dense SYRK.
    pub fn get_dense_h_b_into_with_pool<'w>(
        &self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        workspace: &'w mut DenseSystem<S>,
        pool: Option<&WorkPool>,
    ) -> Result<(&'w mut DMatrix<S>, &'w mut DVector<S>), LinearizeError> {
        let opt_size: usize = self.aom.total_size();
        let (h, b) = workspace.reduce(opt_size, &self.landmark_blocks, pool)?;

        // `add_dense_H_b_imu`.
        for (block, meta) in self.imu_blocks.iter().zip(self.imu_meta.iter()) {
            block.add_dense_h_b(meta.start_idx, meta.end_idx, h, b);
        }

        // `add_dense_H_b_marg_prior`. 's pose-damping
        // diagonal is not here: nothing sets it (D68).
        if let Some(marg) = inputs.marg {
            estimator.linearize_marg_prior(marg, &self.aom, h, b)?;
        }

        Ok((h, b))
    }

    /// Export the stacked square-root system for marginalization.
    /// Rows are landmark contributions, 15 per IMU interval, then the prior.
    /// No unused pose-damping rows are reserved (D68).
    pub fn get_dense_q2jp_q2r(
        &self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
    ) -> Result<(DMatrix<S>, DVector<S>), LinearizeError> {
        self.stack_into(estimator, inputs, Vec::new(), Vec::new())
    }

    pub(crate) fn stack_into(
        &self,
        estimator: &BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        mut matrix: Vec<S>,
        mut residual: Vec<S>,
    ) -> Result<(DMatrix<S>, DVector<S>), LinearizeError> {
        let poses_size = self.aom.total_size();
        let imu_start_idx = self.landmark_rows;
        let marg_start_idx = self
            .imu_meta
            .len()
            .checked_mul(POSE_VEL_BIAS_SIZE)
            .and_then(|n| imu_start_idx.checked_add(n))
            .ok_or(kornia_staging_slam::sqrt_ba::SqrtBaError::LayoutOverflow)?;
        let total_size = marg_start_idx
            .checked_add(inputs.marg.map_or(0, |m| m.h.nrows()))
            .ok_or(kornia_staging_slam::sqrt_ba::SqrtBaError::LayoutOverflow)?;
        let cells = total_size
            .checked_mul(poses_size)
            .ok_or(kornia_staging_slam::sqrt_ba::SqrtBaError::LayoutOverflow)?;

        matrix.clear();
        matrix.resize(cells, S::zero());
        // Landmark and prior residuals are overwritten. Only IMU rows accumulate.
        residual.resize(total_size, S::zero());
        residual[imu_start_idx..marg_start_idx].fill(S::zero());
        let mut q2jp = DMatrix::from_vec(total_size, poses_size, matrix);
        let mut q2r = DVector::from_vec(residual);

        for (block, &start) in self.landmark_blocks.iter().zip(&self.landmark_offsets) {
            block.get_dense_q2jp_q2r(&mut q2jp, &mut q2r, start)?;
        }

        let mut start_idx: usize = imu_start_idx;
        for (block, meta) in self.imu_blocks.iter().zip(self.imu_meta.iter()) {
            block.add_dense_q2jp_q2r(meta.start_idx, meta.end_idx, start_idx, &mut q2jp, &mut q2r);
            start_idx += POSE_VEL_BIAS_SIZE;
        }

        // `get_dense_Q2Jp_Q2r_marg_prior`, trap 8: the prior's
        // residual is re-anchored at the current state as `H * delta + b`.
        if let Some(marg) = inputs.marg {
            // Prior columns occupy the window prefix. Check ordering in both dense and
            // square-root exports to avoid attaching one frame's columns to another.
            estimator.check_marg_prior_order(marg, &self.aom)?;
            let delta: DVector<S> = estimator.compute_delta(&marg.order)?;
            marg_prior(marg, &delta)?.write_stacked(&mut q2jp, &mut q2r, marg_start_idx);
        }

        Ok((q2jp, q2r))
    }

    /// Reprojection error using cached `(tcid_h, tcid_t, lm_slot, pixel)` slices with zero
    /// `BTreeMap` lookups, preserving exact `(tcid_h, tcid_t, kpt_id)` summation order.
    pub fn compute_error(
        &self,
        estimator: &BundleAdjustmentBase<S>,
        pool: Option<&WorkPool>,
    ) -> Result<(S, usize), BaError> {
        // Every target sees the same updated landmark. Unproject it once
        // per trial and keep only the four coefficients used by projection.
        let points: Vec<[S; 4]> = estimator
            .lmdb
            .landmarks()
            .iter()
            .map(|lm| {
                let [x, y, z, _] =
                    kornia_staging_3d::pose::stereographic_unproject(lm.direction.into());
                [x, y, z, lm.inv_dist]
            })
            .collect();
        let cameras = estimator.cameras();
        let huber = estimator.huber_thresh;
        let obs_std = estimator.obs_std_dev;
        // Converting a full state to a pose applies its frozen delta.
        // Do that once per frame, shared by all hosts and cameras.
        let poses: Vec<_> = self
            .aom
            .iter()
            .map(|(id, _, _)| {
                estimator
                    .get_pose_state_with_lin(id)
                    .map(|state| *state.pose())
            })
            .collect();
        let eval_host = |host: &ErrorHost| -> Result<(S, usize), BaError> {
            let mut local_error = S::zero();
            let mut num_points = 0usize;
            for target in &self.error_targets[host.targets.clone()] {
                let tcid_t = &target.target;
                let obs_list = &self.error_obs[target.observations.clone()];
                let t_t_h = match (host.slot, target.slot) {
                    _ if host.tcid_h == *tcid_t => Matrix4::identity(),
                    (Some(h), Some(t)) => kornia_staging_slam::factors::compute_rel_pose(
                        &poses[h]?,
                        &estimator.calib.t_i_c[host.tcid_h.cam_id],
                        &poses[t]?,
                        &estimator.calib.t_i_c[tcid_t.cam_id],
                        None,
                        None,
                    )
                    .matrix(),
                    _ => estimator.rel_pose_matrix(host.tcid_h, *tcid_t)?,
                };
                let cam = &cameras[tcid_t.cam_id];
                accumulate_target(
                    obs_list,
                    &points,
                    &t_t_h,
                    huber,
                    obs_std,
                    (&mut local_error, &mut num_points),
                    &cam.inner,
                );
            }
            Ok((local_error, num_points))
        };
        if let Some(partials) = pool
            .filter(|_| self.error_hosts.len() > 1 && self.error_obs.len() >= 128)
            .and_then(|pool| {
                pool.install(|| {
                    self.error_hosts
                        .par_iter()
                        .map(eval_host)
                        .collect::<Vec<_>>()
                })
            })
        {
            let (mut error, mut num_points) = (S::zero(), 0usize);
            for partial in partials {
                let (e, n) = partial?;
                error += e;
                num_points += n;
            }
            return Ok((error, num_points));
        }
        self.error_hosts
            .iter()
            .try_fold((S::zero(), 0usize), |(error, num_points), host| {
                let (e, n) = eval_host(host)?;
                Ok((error + e, num_points + n))
            })
    }

    /// Apply pose increments to landmarks and return the predicted cost change.
    /// Sum blocks in order, then IMU factors, then the prior. The input increment
    /// must already be negated to compensate for the residual sign.
    pub fn back_substitute(
        &mut self,
        estimator: &mut BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        pose_inc: &DVector<S>,
    ) -> Result<S, LinearizeError> {
        self.back_substitute_with_pool(estimator, inputs, pose_inc, None)
    }

    /// Parallel variant of [`Self::back_substitute`]: computes per-block landmark steps in
    /// parallel and folds `l_diff` + landmark updates in deterministic landmark order (D31).
    pub fn back_substitute_with_pool(
        &mut self,
        estimator: &mut BundleAdjustmentBase<S>,
        inputs: &LinearizationInputs<'_, S>,
        pose_inc: &DVector<S>,
        pool: Option<&WorkPool>,
    ) -> Result<S, LinearizeError> {
        if pose_inc.nrows() != self.aom.total_size() {
            return Err(LinearizeError::PoseIncrementSize {
                expected: self.aom.total_size(),
                found: pose_inc.nrows(),
            });
        }

        let blocks: &mut [LandmarkBlock<S>] = &mut self.landmark_blocks;
        let ids: &[LandmarkId] = &self.landmark_ids;
        let slots: &[usize] = &self.landmark_slots;
        let lmdb: &mut crate::landmark::LandmarkDatabase<S> = &mut estimator.lmdb;
        let mut l_diff = S::zero();
        let pose_inc_is_finite = pose_inc.iter().all(|value| value.is_finite());
        let results = &mut self.steps;
        if let Some(tp) = pool
            .and_then(WorkPool::thread_pool)
            .filter(|tp| tp.current_num_threads() > 1 && blocks.len() >= 64)
        {
            tp.install(|| {
                blocks
                    .par_iter()
                    .with_min_len(16)
                    .map(|block| block.compute_back_substitute(pose_inc, pose_inc_is_finite))
                    .collect_into_vec(results)
            })
        } else {
            results.clear();
            results.extend(
                blocks
                    .iter()
                    .map(|block| block.compute_back_substitute(pose_inc, pose_inc_is_finite)),
            );
        }
        for ((res, &lm_id), &slot) in results.drain(..).zip(ids).zip(slots) {
            let Some((inc, cost_term)) = res? else {
                continue;
            };
            l_diff -= cost_term;
            let lm = if lmdb
                .landmarks_mut()
                .get(slot)
                .is_some_and(|lm| lm.id == lm_id)
            {
                &mut lmdb.landmarks_mut()[slot]
            } else {
                lmdb.get_landmark_mut(lm_id)
                    .ok_or(LinearizeError::UnknownLandmark(lm_id))?
            };
            super::landmark_block::apply_landmark_step(lm, inc);
        }

        for (block, meta) in self.imu_blocks.iter().zip(self.imu_meta.iter()) {
            block.back_substitute(meta.start_idx, meta.end_idx, pose_inc, &mut l_diff);
        }

        if let Some(marg) = inputs.marg {
            let marg_size: usize = marg.h.ncols();
            let marg_pose_inc: DVector<S> = pose_inc.rows(0, marg_size).into_owned();
            l_diff += estimator.compute_marg_prior_model_cost_change(marg, &marg_pose_inc)?;
        }

        Ok(l_diff)
    }

    /// The options the blocks were built with, `options_`
    /// including the Huber threshold and the
    /// pixel sigma copied off the estimator.
    pub fn options(&self) -> &LinearizationOptions<S> {
        &self.options
    }

    /// The landmark blocks, in the order the stacked system uses them.
    pub fn landmark_blocks(&self) -> &[LandmarkBlock<S>] {
        &self.landmark_blocks
    }

    /// The landmark ids, parallel to [`Self::landmark_blocks`].
    pub fn landmark_ids(&self) -> &[LandmarkId] {
        &self.landmark_ids
    }

    /// The relative poses, indexed as the blocks index them.
    pub fn relative_poses(&self) -> &[RelPoseLin<S>] {
        &self.rel_pose_lin
    }
}
