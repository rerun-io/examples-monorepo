//! Pre-indexed full-window reprojection error fold.
//!
//! Keeps `(tcid_h, tcid_t, lm_slot, pixel)` slices contiguous without `BTreeMap`
//! lookups while preserving the exact `(tcid_h, tcid_t, kpt_id)` host fold order.

use std::collections::BTreeMap;

use kornia_staging_algebra::Scalar;
use kornia_staging_slam::factors::irls_huber_cost;
use nalgebra::{Matrix4, Vector2};
use rayon::prelude::*;

use crate::ba_base::{BaError, BundleAdjustmentBase};
use crate::frontend::parallel::WorkPool;
use crate::types::{AbsOrderMap, TimeCamId};

/// One target in the ordered reprojection fold. Observations are contiguous
/// and filled in landmark order as blocks are allocated.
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

/// Reusable index of full-window reprojection observations in deterministic fold order.
#[derive(Debug, Clone)]
pub(super) struct ErrorIndex<S: Scalar> {
    hosts: Vec<ErrorHost>,
    targets: Vec<ErrorTarget>,
    obs: Vec<(usize, Vector2<S>)>,
    write_at: Vec<u32>,
    outside: BTreeMap<(TimeCamId, TimeCamId), usize>,
}

impl<S: Scalar> Default for ErrorIndex<S> {
    fn default() -> Self {
        Self {
            hosts: Vec::new(),
            targets: Vec::new(),
            obs: Vec::new(),
            write_at: Vec::new(),
            outside: BTreeMap::new(),
        }
    }
}

impl<S: Scalar> ErrorIndex<S> {
    pub(super) fn clear(&mut self) {
        self.hosts.clear();
        self.targets.clear();
        self.obs.clear();
        self.write_at.clear();
        self.outside.clear();
    }

    pub(super) fn rebuild(
        &mut self,
        estimator: &BundleAdjustmentBase<S>,
        aom: &AbsOrderMap,
        n_cams: usize,
        n_tcids: usize,
    ) {
        self.clear();
        self.write_at.resize(n_tcids * n_tcids, 0);
        let mut count = 0usize;
        for (&host, targets) in estimator.lmdb.observations() {
            let first = self.targets.len();
            let h = aom.slot(host.frame_id).filter(|_| host.cam_id < n_cams);
            for (&target, ids) in targets {
                let t = aom.slot(target.frame_id).filter(|_| target.cam_id < n_cams);
                if let (Some(h), Some(t)) = (h, t) {
                    self.write_at
                        [(h * n_cams + host.cam_id) * n_tcids + t * n_cams + target.cam_id] =
                        count as u32;
                } else {
                    // The error fold also covers observations dropped from QR.
                    self.outside.insert((host, target), count);
                }
                self.targets.push(ErrorTarget {
                    slot: t,
                    target,
                    observations: count..count + ids.len(),
                });
                count += ids.len();
            }
            self.hosts.push(ErrorHost {
                slot: h,
                tcid_h: host,
                targets: first..self.targets.len(),
            });
        }
        self.obs.resize(count, (0, Vector2::zeros()));
    }

    /// Record one observation for `(host, target)` into its pre-allocated contiguous slot.
    /// Returns `None` if an out-of-window `(host, target)` pair was not indexed.
    #[inline]
    pub(super) fn record(
        &mut self,
        host: TimeCamId,
        target: TimeCamId,
        pair_idx: Option<usize>,
        slot: usize,
        pixel: Vector2<S>,
    ) -> Option<()> {
        let cursor = match pair_idx {
            Some(idx) => {
                let c = self.write_at[idx] as usize;
                self.write_at[idx] = (c + 1) as u32;
                c
            }
            None => {
                let entry = self.outside.get_mut(&(host, target))?;
                let c = *entry;
                *entry = c + 1;
                c
            }
        };
        self.obs[cursor] = (slot, pixel);
        Some(())
    }

    /// Reprojection error using cached `(tcid_h, tcid_t, lm_slot, pixel)` slices with zero
    /// `BTreeMap` lookups, preserving exact `(tcid_h, tcid_t, kpt_id)` summation order.
    pub(super) fn compute_error(
        &self,
        aom: &AbsOrderMap,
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
        let poses: Vec<_> = aom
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
            for target in &self.targets[host.targets.clone()] {
                let tcid_t = &target.target;
                let obs_list = &self.obs[target.observations.clone()];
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
            .filter(|_| self.hosts.len() > 1 && self.obs.len() >= 128)
            .and_then(|pool| {
                pool.install(|| self.hosts.par_iter().map(eval_host).collect::<Vec<_>>())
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
        self.hosts
            .iter()
            .try_fold((S::zero(), 0usize), |(error, num_points), host| {
                let (e, n) = eval_host(host)?;
                Ok((error + e, num_points + n))
            })
    }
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
