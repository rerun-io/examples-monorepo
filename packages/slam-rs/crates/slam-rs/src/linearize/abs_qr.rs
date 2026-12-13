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
use crate::linearize::landmark_block::{LandmarkBlock, LandmarkBlockOptions};
use crate::linearize::{DenseSystem, LinearizeError, RelPoseLin, linearize_relative_pose};
use crate::types::{AbsOrderMap, FrameId, LandmarkId, MargLinData, POSE_VEL_BIAS_SIZE, TimeCamId};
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

type ErrorTarget<S> = (TimeCamId, Vec<(usize, Vector2<S>)>);

/// Cached host-frame observations for zero-`BTreeMap` bit-exact `compute_error` in `optimize`.
#[derive(Debug, Clone)]
struct ErrorHost<S: Scalar> {
    tcid_h: TimeCamId,
    targets: Vec<ErrorTarget<S>>,
}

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
    error_hosts: Vec<ErrorHost<S>>,
    landmark_offsets: Vec<usize>,
    landmark_rows: usize,
    /// `relative_pose_lin` as a dense table, so the blocks hold an
    /// index rather than a pointer. The `(host, target)` -> slot map that
    /// builds it is a local in [`Self::new`]: nothing needs it once the blocks
    /// have their indices.
    rel_pose_pairs: Vec<(TimeCamId, TimeCamId)>,
    rel_pose_lin: Vec<RelPoseLin<S>>,
    /// True once `d_rel_d_h` and `d_rel_d_t` have been computed at a frozen linearization point.
    rel_pose_jac_cached: Vec<bool>,
    /// One per preintegrated interval.
    imu_meta: Vec<ImuMeta>,
    /// Filled by [`Self::linearize_problem`]; empty before it runs.
    imu_blocks: Vec<ImuBlock<S>>,
    /// `aom`.
    aom: AbsOrderMap,
}

impl<S: Scalar> LinearizationAbsQR<S> {
    /// Allocate relative poses and landmark blocks in sorted landmark order,
    /// then build the prefix sum of reduced row counts. Sorting fixes row order.
    /// Copy Huber threshold and observation deviation from the estimator so options
    /// cannot disagree.
    pub fn new(
        estimator: &BundleAdjustmentBase<S>,
        aom: &AbsOrderMap,
        mut options: LinearizationOptions<S>,
        inputs: &LinearizationInputs<'_, S>,
    ) -> Result<Self, LinearizeError> {
        options.lb_options.huber_parameter = estimator.huber_thresh;
        options.lb_options.obs_std_dev = estimator.obs_std_dev;

        // Landmarks already iterate in sorted id order.
        let landmarks_slice = estimator.lmdb.landmarks();
        let filtered = inputs.used_frames.is_some() || inputs.lost_landmarks.is_some();
        let n_frames = aom.items();
        let n_cams = estimator.calib.t_i_c.len().max(1);
        let n_tcids = n_frames * n_cams;
        // Flat O(1) `(host_tcid, target_tcid) -> rel_pose_idx` table replaces per-obs BTreeMap walks.
        let mut rel_pose_table: Vec<u32> = vec![u32::MAX; n_tcids * n_tcids];
        let mut rel_pose_pairs: Vec<(TimeCamId, TimeCamId)> = Vec::new();
        let tcid_slot = |tcid: TimeCamId| -> Option<usize> {
            let f = aom.slot(tcid.frame_id)?;
            (tcid.cam_id < n_cams).then_some(f * n_cams + tcid.cam_id)
        };
        let init_cap = if filtered { 0 } else { landmarks_slice.len() };
        let mut landmark_ids: Vec<LandmarkId> = Vec::with_capacity(init_cap);
        let mut landmark_slots: Vec<usize> = Vec::with_capacity(init_cap);
        let mut landmark_blocks: Vec<LandmarkBlock<S>> = Vec::with_capacity(init_cap);
        for (slot, lm) in landmarks_slice.iter().enumerate() {
            let keep: bool = match (inputs.used_frames, inputs.lost_landmarks) {
                (None, None) => true,
                (used, lost) => {
                    used.is_some_and(|f| f.contains(&lm.host_kf_id.frame_id))
                        || lost.is_some_and(|l| l.contains(&lm.id))
                }
            };
            if keep {
                if let Some(h_slot) = tcid_slot(lm.host_kf_id) {
                    let row_off = h_slot * n_tcids;
                    for &tcid_t in lm.obs.keys() {
                        if let Some(t_slot) = tcid_slot(tcid_t) {
                            let entry = &mut rel_pose_table[row_off + t_slot];
                            if *entry == u32::MAX {
                                *entry = rel_pose_pairs.len() as u32;
                                rel_pose_pairs.push((lm.host_kf_id, tcid_t));
                            }
                        }
                    }
                }
                let is_fixed: bool = inputs
                    .fixed_frames
                    .is_some_and(|f| f.contains(&lm.host_kf_id.frame_id));
                landmark_ids.push(lm.id);
                landmark_slots.push(slot);
                landmark_blocks.push(LandmarkBlock::allocate(
                    lm.id,
                    lm,
                    &|host, target| {
                        let h = tcid_slot(host)?;
                        let t = tcid_slot(target)?;
                        let idx = rel_pose_table[h * n_tcids + t];
                        (idx != u32::MAX).then_some(idx as usize)
                    },
                    aom,
                    is_fixed,
                )?);
            }
        }
        let rel_pose_lin: Vec<RelPoseLin<S>> = vec![RelPoseLin::default(); rel_pose_pairs.len()];
        let rel_pose_jac_cached: Vec<bool> = vec![false; rel_pose_pairs.len()];

        assert_eq!(landmark_blocks.len(), landmark_ids.len());
        let mut landmark_offsets = Vec::with_capacity(landmark_blocks.len());
        let mut landmark_rows = 0usize;
        for block in &landmark_blocks {
            landmark_offsets.push(landmark_rows);
            landmark_rows = landmark_rows
                .checked_add(block.num_q2rows())
                .ok_or(kornia_staging_slam::sqrt_ba::SqrtBaError::LayoutOverflow)?;
        }

        // Resolve IMU endpoints and full-state block sizes once at construction.
        // Check timestamp addition and offsets before the repeated scatter path (D32).
        let mut imu_meta: Vec<ImuMeta> = Vec::new();
        if let Some(imu) = inputs.imu {
            for (start_t, meas) in &imu.measurements {
                let end_t: i64 = start_t.checked_add(meas.dt_ns()).ok_or(
                    LinearizeError::ImuIntervalOverflow {
                        start: *start_t,
                        dt_ns: meas.dt_ns(),
                    },
                )?;
                let (start_idx, start_size) =
                    aom.get(*start_t).ok_or(LinearizeError::UnknownImuFrames {
                        start: *start_t,
                        end: end_t,
                    })?;
                let (end_idx, end_size) =
                    aom.get(end_t).ok_or(LinearizeError::UnknownImuFrames {
                        start: *start_t,
                        end: end_t,
                    })?;
                // Each IMU endpoint needs 15 columns; a six-column pose slot would overwrite its neighbor.
                for (frame, size) in [(*start_t, start_size), (end_t, end_size)] {
                    if size != POSE_VEL_BIAS_SIZE {
                        return Err(LinearizeError::ImuStateNotFullSize { frame, size });
                    }
                }
                imu_meta.push(ImuMeta {
                    start_t: *start_t,
                    end_t,
                    start_idx,
                    end_idx,
                });
            }
        }

        // Build zero-lookup error schedule for full-window optimization (exact `(tcid_h, tcid_t, kpt_id)` order).
        let mut error_hosts: Vec<ErrorHost<S>> = Vec::new();
        if !filtered {
            error_hosts.reserve(estimator.lmdb.observations().len());
            for (&tcid_h, targets) in estimator.lmdb.observations() {
                let mut target_list = Vec::with_capacity(targets.len());
                for (&tcid_t, ids) in targets {
                    let mut obs_list = Vec::with_capacity(ids.len());
                    let mut cursor = 0usize;
                    for &kpt_id in ids {
                        cursor += landmarks_slice[cursor..]
                            .binary_search_by_key(&kpt_id, |lm| lm.id)
                            .map_err(|_| LinearizeError::UnknownLandmark(kpt_id))?;
                        let pixel = *landmarks_slice[cursor].obs.get(&tcid_t).ok_or(
                            LinearizeError::MissingObservation {
                                lm_id: kpt_id,
                                target: tcid_t.frame_id,
                                target_cam: tcid_t.cam_id,
                            },
                        )?;
                        obs_list.push((cursor, pixel));
                    }
                    target_list.push((tcid_t, obs_list));
                }
                error_hosts.push(ErrorHost {
                    tcid_h,
                    targets: target_list,
                });
            }
        }

        Ok(Self {
            options,
            landmark_ids,
            landmark_slots,
            landmark_blocks,
            error_hosts,
            landmark_offsets,
            landmark_rows,
            rel_pose_pairs,
            rel_pose_lin,
            rel_pose_jac_cached,
            imu_meta,
            imu_blocks: Vec::new(),
            aom: aom.clone(),
        })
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
        // 1. the relative poses. Resolve each frame state once into a dense array by aom slot.
        let mut frame_states_cache: Vec<Option<crate::types::PoseStateWithLin<S>>> =
            vec![None; self.aom.items()];
        for (i, (tcid_h, tcid_t)) in self.rel_pose_pairs.iter().enumerate() {
            let Some(rpl) = self.rel_pose_lin.get_mut(i) else {
                // Unreachable: the two vectors are built together.
                return Err(kornia_staging_slam::sqrt_ba::SqrtBaError::LayoutOverflow.into());
            };
            if tcid_h == tcid_t {
                rpl.t_t_h = Matrix4::identity();
                rpl.d_rel_d_h = Matrix6::zeros();
                rpl.d_rel_d_t = Matrix6::zeros();
                continue;
            }
            let state_h = match self.aom.slot(tcid_h.frame_id) {
                Some(s) => match frame_states_cache[s] {
                    Some(st) => st,
                    None => {
                        let st = estimator.get_pose_state_with_lin(tcid_h.frame_id)?;
                        frame_states_cache[s] = Some(st);
                        st
                    }
                },
                None => estimator.get_pose_state_with_lin(tcid_h.frame_id)?,
            };
            let state_t = match self.aom.slot(tcid_t.frame_id) {
                Some(s) => match frame_states_cache[s] {
                    Some(st) => st,
                    None => {
                        let st = estimator.get_pose_state_with_lin(tcid_t.frame_id)?;
                        frame_states_cache[s] = Some(st);
                        st
                    }
                },
                None => estimator.get_pose_state_with_lin(tcid_t.frame_id)?,
            };
            let t_i_c_h: &Se3<S> =
                estimator
                    .calib
                    .t_i_c
                    .get(tcid_h.cam_id)
                    .ok_or(LinearizeError::UnknownCamera {
                        cam_id: tcid_h.cam_id,
                        camera_count: estimator.calib.t_i_c.len(),
                    })?;
            let t_i_c_t: &Se3<S> =
                estimator
                    .calib
                    .t_i_c
                    .get(tcid_t.cam_id)
                    .ok_or(LinearizeError::UnknownCamera {
                        cam_id: tcid_t.cam_id,
                        camera_count: estimator.calib.t_i_c.len(),
                    })?;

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
                &state_h,
                &state_t,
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
                block.linearize_landmark(lm, rel_pose_lin, cameras, &lb_options)?;
            let valid = !block.is_numerical_failure();
            if also_qr {
                block.perform_qr(&lb_options)?;
            }
            Ok::<_, LinearizeError>((contribution, valid))
        };
        let (mut error, numerically_valid) =
            linearize_blocks(blocks, pool.and_then(WorkPool::thread_pool), linearize)?;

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
            |block| block.perform_qr(&options),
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
        total_size
            .checked_mul(poses_size)
            .ok_or(kornia_staging_slam::sqrt_ba::SqrtBaError::LayoutOverflow)?;

        let mut q2jp: DMatrix<S> = DMatrix::zeros(total_size, poses_size);
        let mut q2r: DVector<S> = DVector::zeros(total_size);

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
        let landmarks = estimator.lmdb.landmarks();
        let cameras = estimator.cameras();
        let huber = estimator.huber_thresh;
        let obs_std = estimator.obs_std_dev;
        let eval_host = |host: &ErrorHost<S>| -> Result<(S, usize), BaError> {
            let mut local_error = S::zero();
            let mut num_points = 0usize;
            for (tcid_t, obs_list) in &host.targets {
                let t_t_h = estimator.rel_pose_matrix(host.tcid_h, *tcid_t)?;
                let cam = &cameras[tcid_t.cam_id];
                for &(slot, pixel) in obs_list {
                    let kpt_pos = &landmarks[slot];
                    let point =
                        kornia_staging_3d::pose::stereographic_unproject(kpt_pos.direction.into());
                    let idist = kpt_pos.inv_dist;
                    let px = t_t_h[(0, 0)] * point[0]
                        + t_t_h[(0, 1)] * point[1]
                        + t_t_h[(0, 2)] * point[2]
                        + t_t_h[(0, 3)] * idist;
                    let py = t_t_h[(1, 0)] * point[0]
                        + t_t_h[(1, 1)] * point[1]
                        + t_t_h[(1, 2)] * point[2]
                        + t_t_h[(1, 3)] * idist;
                    let pz = t_t_h[(2, 0)] * point[0]
                        + t_t_h[(2, 1)] * point[1]
                        + t_t_h[(2, 2)] * point[2]
                        + t_t_h[(2, 3)] * idist;
                    if let Ok(proj) = cam.inner.project([px, py, pz]) {
                        let res = Vector2::new(proj[0] - pixel[0], proj[1] - pixel[1]);
                        let e = res.norm();
                        let (_, cost) = irls_huber_cost(&res, e, huber, obs_std);
                        local_error += cost;
                        num_points += 1;
                    }
                }
            }
            Ok((local_error, num_points))
        };
        let partials: Vec<Result<(S, usize), BaError>> = pool
            .and_then(|pool| pool.install(|| self.error_hosts.par_iter().map(eval_host).collect()))
            .unwrap_or_else(|| self.error_hosts.iter().map(eval_host).collect());
        let (mut error, mut num_points) = (S::zero(), 0usize);
        for partial in partials {
            let (e, n) = partial?;
            error += e;
            num_points += n;
        }
        Ok((error, num_points))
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
        if let Some(tp) = pool
            .and_then(WorkPool::thread_pool)
            .filter(|tp| tp.current_num_threads() > 1 && blocks.len() >= 64)
        {
            type BackSubStep<T> = Result<Option<([T; 3], T)>, LinearizeError>;
            let results: Vec<BackSubStep<S>> = tp.install(|| {
                blocks
                    .par_iter()
                    .map(|block| block.compute_back_substitute(pose_inc, pose_inc_is_finite))
                    .collect()
            });
            for ((res, &lm_id), &slot) in results.into_iter().zip(ids).zip(slots) {
                let Some((inc, cost_term)) = res? else {
                    continue;
                };
                l_diff -= cost_term;
                let landmarks_mut = lmdb.landmarks_mut();
                let lm = if landmarks_mut.get(slot).is_some_and(|lm| lm.id == lm_id) {
                    &mut landmarks_mut[slot]
                } else {
                    lmdb.get_landmark_mut(lm_id)
                        .ok_or(LinearizeError::UnknownLandmark(lm_id))?
                };
                lm.direction[0] += inc[0];
                lm.direction[1] += inc[1];
                let updated: S = lm.inv_dist + inc[2];
                lm.inv_dist = if updated > S::zero() {
                    updated
                } else {
                    S::zero()
                };
            }
        } else {
            for ((block, &lm_id), &slot) in blocks.iter_mut().zip(ids).zip(slots) {
                let landmarks_mut = lmdb.landmarks_mut();
                let lm = if landmarks_mut.get(slot).is_some_and(|lm| lm.id == lm_id) {
                    &mut landmarks_mut[slot]
                } else {
                    lmdb.get_landmark_mut(lm_id)
                        .ok_or(LinearizeError::UnknownLandmark(lm_id))?
                };
                block.back_substitute_with_finite_pose(
                    lm,
                    pose_inc,
                    pose_inc_is_finite,
                    &mut l_diff,
                )?;
            }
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
