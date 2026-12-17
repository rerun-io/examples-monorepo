//! Published replay trajectory guard and recovery-epoch re-anchoring.

use kornia_staging_algebra::Scalar;

#[cfg(feature = "backend")]
use crate::backend::MapResult;
use crate::estimator::FrameStats;
use crate::live::GuardCore;
use crate::{Divergence, Vio, VioError, VioResult};

/// Published (recovery-filtered) replay trajectory poses `(t_ns, [tx, ty, tz, qx, qy, qz, qw])`.
///
/// Distinct from `&[(i64, [f64; 7])]` so callers cannot accidentally pass a
/// recovery-filtered trajectory directly to [`crate::backend::MapResult::reanchor`];
/// use [`super::ReplayRun::reanchor`] instead.
#[cfg_attr(
    feature = "backend",
    doc = r#"
```compile_fail,E0308
use slam_rs::backend::MapResult;
use slam_rs::replay::PublishedPoses;

fn must_not_reanchor_published_directly(map: &MapResult, poses: &PublishedPoses) {
    let _ = map.reanchor(poses);
}
```
"#
)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PublishedPoses(Vec<(i64, [f64; 7])>);

impl PublishedPoses {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn first(&self) -> Option<&(i64, [f64; 7])> {
        self.0.first()
    }

    pub fn last(&self) -> Option<&(i64, [f64; 7])> {
        self.0.last()
    }

    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &(i64, [f64; 7])> + DoubleEndedIterator + '_ {
        self.0.iter()
    }

    #[cfg(feature = "backend")]
    pub(crate) fn as_slice(&self) -> &[(i64, [f64; 7])] {
        &self.0
    }
}

impl From<Vec<(i64, [f64; 7])>> for PublishedPoses {
    fn from(rows: Vec<(i64, [f64; 7])>) -> Self {
        Self(rows)
    }
}

/// Why [`super::ReplayRun::reanchor`] refused its inputs.
#[cfg(feature = "backend")]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReplayAnchorError {
    /// Underlying map re-anchoring error (bad timestamps, missing keyframe, or invalid quaternion).
    #[error(transparent)]
    Anchor(#[from] crate::backend::AnchorError),
    /// The passed `raw` slice is shorter than the active epoch's start offset.
    #[error("replay anchor expects at least {expected_min} raw poses, got {actual}")]
    RawSliceTooShort {
        /// Minimum number of rows required to reach the active epoch.
        expected_min: usize,
        /// Length of the `raw` slice that was supplied.
        actual: usize,
    },
    /// A published pose timestamp in `raw` was not recorded in the active epoch's estimator poses.
    #[error("published frame at {t_ns} ns is missing from the active epoch's estimator poses")]
    PublishedFrameNotEstimated {
        /// The unmatched published timestamp.
        t_ns: i64,
    },
}

/// Estimator-frame bookkeeping for the active `Vio` recovery epoch (mono or multi-camera).
///
/// [`crate::Recovery`] filters and transforms [`super::ReplayRun::published`] after `Vio` has
/// already tracked a frame and submitted any keyframe stamp to `MapBackend` (withholding poses
/// during IMU shocks without resetting `Vio`, clamping stationary translations, or resetting `Vio`
/// into a new world frame). Re-anchoring must compute `T_opt · T_raw⁻¹` against the active `Vio`
/// epoch's unmodified estimator poses so every map keyframe has its raw pose in the map's world
/// frame, then apply the resulting rigid corrections onto [`super::ReplayRun::published`].
#[cfg(feature = "backend")]
#[derive(Debug, Default)]
pub(super) struct RecoveryReanchorEpoch {
    estimator_raw: Vec<(i64, [f64; 7])>,
    raw_start: usize,
    anchor: Option<crate::lie::Se3<f64>>,
}

#[cfg(feature = "backend")]
impl RecoveryReanchorEpoch {
    fn reset(&mut self, raw_start: usize, anchor: Option<crate::lie::Se3<f64>>) {
        self.estimator_raw.clear();
        self.raw_start = raw_start;
        self.anchor = anchor;
    }

    fn reanchor(
        &self,
        raw: &[(i64, [f64; 7])],
        map: &MapResult,
    ) -> Result<Vec<[f64; 7]>, ReplayAnchorError> {
        let Some(published) = raw.get(self.raw_start..) else {
            return Err(ReplayAnchorError::RawSliceTooShort {
                expected_min: self.raw_start,
                actual: raw.len(),
            });
        };
        // Validate the active epoch unconditionally, even if shock withholding hid every published row.
        let anchored: Vec<[f64; 7]> = map.reanchor(&self.estimator_raw)?;
        let mut out: Vec<[f64; 7]> = raw.iter().map(|&(_, pose)| pose).collect();
        if published.is_empty() {
            return Ok(out);
        }
        let decode = |arr: &[f64; 7], t_ns: i64| {
            crate::pose_from_xyzw(arr).ok_or(crate::backend::AnchorError::NoRotation { t_ns })
        };
        let apply_correction =
            |est: crate::lie::Se3<f64>, anc: crate::lie::Se3<f64>, held: crate::lie::Se3<f64>| {
                crate::pose_to_xyzw(&((anc * est.inverse()) * held))
            };
        // `MonoRecovery` aligns from the first valid estimate of the epoch (before any shock
        // withholding); anchoring from `anchored[0]` preserves motion during a shock-hidden prefix.
        let epoch_align: Option<(crate::lie::Se3<f64>, crate::lie::Se3<f64>)> = match self.anchor {
            Some(anchor) => {
                let Some(&(first_t, first_est_arr)) = self.estimator_raw.first() else {
                    return Err(ReplayAnchorError::PublishedFrameNotEstimated {
                        t_ns: published[0].0,
                    });
                };
                let first_est = decode(&first_est_arr, first_t)?;
                let first_anchored = decode(&anchored[0], first_t)?;
                Some((
                    crate::pipeline::align_gravity_up(&anchor, &first_est),
                    crate::pipeline::align_gravity_up(&anchor, &first_anchored),
                ))
            }
            None => None,
        };
        let mut cursor = 0usize;
        for (offset, &(t_ns, pub_arr)) in published.iter().enumerate() {
            while self
                .estimator_raw
                .get(cursor)
                .is_some_and(|&(est_t, _)| est_t < t_ns)
            {
                cursor += 1;
            }
            let Some(&(_, est_arr)) = self
                .estimator_raw
                .get(cursor)
                .filter(|&&(est_t, _)| est_t == t_ns)
            else {
                return Err(ReplayAnchorError::PublishedFrameNotEstimated { t_ns });
            };
            let anchored_arr = anchored[cursor];
            let pose: [f64; 7] = match epoch_align {
                None if pub_arr == est_arr => anchored_arr,
                None => {
                    // Preserve stationary holds by applying the rigid correction `T_anc · T_est⁻¹`.
                    apply_correction(
                        decode(&est_arr, t_ns)?,
                        decode(&anchored_arr, t_ns)?,
                        decode(&pub_arr, t_ns)?,
                    )
                }
                Some((raw_align, post_align)) => {
                    let est_w1 = raw_align * decode(&est_arr, t_ns)?;
                    let anc_w1 = post_align * decode(&anchored_arr, t_ns)?;
                    if pub_arr == crate::pose_to_xyzw(&est_w1) {
                        crate::pose_to_xyzw(&anc_w1)
                    } else {
                        apply_correction(est_w1, anc_w1, decode(&pub_arr, t_ns)?)
                    }
                }
            };
            out[self.raw_start + offset] = pose;
            cursor += 1;
        }
        Ok(out)
    }
}

/// Re-anchors a replay's published trajectory ([`super::ReplayRun::published`]) onto its final map.
///
/// When recovery is enabled, re-anchors through the active `Vio` epoch's unmodified estimator poses
/// (handling both mono and multi-camera resets); otherwise delegates directly to
/// [`crate::backend::MapResult::reanchor`].
#[cfg(feature = "backend")]
#[derive(Debug, Default)]
pub(super) struct ReplayAnchor {
    recovery_epoch: Option<RecoveryReanchorEpoch>,
}

#[cfg(feature = "backend")]
impl ReplayAnchor {
    pub(super) fn reanchor(
        &self,
        published: &PublishedPoses,
        map: &MapResult,
    ) -> Result<Vec<[f64; 7]>, ReplayAnchorError> {
        match &self.recovery_epoch {
            None => Ok(map.reanchor(published.as_slice())?),
            Some(epoch) => epoch.reanchor(published.as_slice(), map),
        }
    }
}

/// Owns the shared [`GuardCore`] (`Recovery` + `InitGate`), the optional recovery re-anchor epoch,
/// and published pose rows so the replay loop and final flush share one guard + publishing path
/// with [`crate::live::GuardedVio`].
pub(super) struct PosePublisher {
    guard: GuardCore,
    #[cfg(feature = "backend")]
    recovery_epoch: Option<RecoveryReanchorEpoch>,
    raw: Vec<(i64, [f64; 7])>,
}

impl PosePublisher {
    pub(super) fn new(
        guard: GuardCore,
        #[cfg(feature = "backend")] backend_enabled: bool,
        capacity: usize,
    ) -> Self {
        #[cfg(feature = "backend")]
        let recovery_epoch =
            (guard.can_reset() && backend_enabled).then(RecoveryReanchorEpoch::default);
        Self {
            guard,
            #[cfg(feature = "backend")]
            recovery_epoch,
            raw: Vec::with_capacity(capacity),
        }
    }

    pub(super) fn push_imu(&mut self, t_ns: i64, gyro: [f64; 3], accel: [f64; 3]) {
        self.guard.push_imu(t_ns, gyro, accel);
    }

    pub(super) fn can_reset(&self) -> bool {
        self.guard.can_reset()
    }

    pub(super) fn should_defer_init<S: Scalar>(&mut self, vio: &mut Vio<S>) -> Result<bool, VioError> {
        self.guard.should_defer_init(vio)
    }

    pub(super) fn tracked(&self) -> usize {
        self.raw.len()
    }

    /// Filter `result` through the shared [`GuardCore`], update the active re-anchor epoch, and
    /// append any surviving published pose. When `reset_epoch` is true, divergence also starts a
    /// new epoch.
    pub(super) fn publish<S: Scalar>(
        &mut self,
        result: &mut VioResult,
        stats: Option<&FrameStats<S>>,
        reset_epoch: bool,
    ) -> Option<Divergence> {
        #[cfg(feature = "backend")]
        let est_pose: Option<[f64; 7]> = result.pose.as_ref().map(|p| p.world_from_rig);
        let diverged = self.guard.inspect(result, stats);
        if diverged.is_some() {
            #[cfg(feature = "backend")]
            if reset_epoch && let Some(epoch) = &mut self.recovery_epoch {
                epoch.reset(
                    self.raw.len(),
                    self.raw.last().and_then(|(_, p)| crate::pose_from_xyzw(p)),
                );
            }
            let _ = reset_epoch;
            return diverged;
        }
        #[cfg(feature = "backend")]
        if let (Some(epoch), Some(pose)) = (&mut self.recovery_epoch, est_pose) {
            epoch.estimator_raw.push((result.t_ns, pose));
        }
        if let Some(estimate) = &result.pose {
            self.raw.push((result.t_ns, estimate.world_from_rig));
        }
        None
    }

    #[cfg(feature = "backend")]
    pub(super) fn into_parts(self) -> (PublishedPoses, ReplayAnchor, Vec<(i64, Divergence)>) {
        let resets = self.guard.into_resets();
        (
            PublishedPoses::from(self.raw),
            ReplayAnchor {
                recovery_epoch: self.recovery_epoch,
            },
            resets,
        )
    }

    #[cfg(not(feature = "backend"))]
    pub(super) fn into_parts(self) -> (PublishedPoses, Vec<(i64, Divergence)>) {
        let resets = self.guard.into_resets();
        (PublishedPoses::from(self.raw), resets)
    }
}

#[cfg(all(test, feature = "backend"))]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::backend::{AnchorError, MapResult};
    use crate::lie::{Se3, So3};
    use nalgebra::Vector3;

    #[test]
    fn mono_anchor_handles_shock_withholding_and_preserves_stationary_holds() {
        let pose_x = |x: f64| [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let se3_x = |x: f64| {
            let mut p = Se3::<f64>::identity();
            p.translation.x = x;
            p
        };

        // Estimator produced t=10, 15, 20, 30, 40; MonoRecovery held t=10 and non-keyframe t=15
        // at x=0.0 (estimator drifted to 0.01 and 0.02) and withheld t=20 during an IMU shock.
        let epoch = RecoveryReanchorEpoch {
            estimator_raw: vec![
                (10, pose_x(0.01)),
                (15, pose_x(0.02)),
                (20, pose_x(2.0)),
                (30, pose_x(3.0)),
                (40, pose_x(4.0)),
            ],
            raw_start: 0,
            anchor: None,
        };
        let raw = vec![
            (10, pose_x(0.0)),
            (15, pose_x(0.0)),
            (30, pose_x(3.0)),
            (40, pose_x(4.0)),
        ];

        // With identity map corrections, stationary holds on both keyframe (t=10) and
        // non-keyframe (t=15) survive intact instead of restoring estimator drift.
        let identity_map = MapResult {
            keyframe_t_ns: vec![10, 20],
            keyframe_poses_before_gba: vec![se3_x(0.01), se3_x(2.0)],
            keyframe_poses: vec![se3_x(0.01), se3_x(2.0)],
            gba: None,
            gba_failure: None,
        };
        let published = PublishedPoses::from(raw.clone());
        let anchor = ReplayAnchor {
            recovery_epoch: Some(epoch),
        };
        let anchored_id = anchor.reanchor(&published, &identity_map).unwrap();
        assert!((anchored_id[0][0] - 0.0).abs() < 1e-12);
        assert!((anchored_id[1][0] - 0.0).abs() < 1e-12);
        assert!((anchored_id[2][0] - 3.0).abs() < 1e-12);
        assert!((anchored_id[3][0] - 4.0).abs() < 1e-12);

        // With t=20 (the withheld shock keyframe) shifted +0.5 m:
        // t=10 stays held at 0.0, t=15 (halfway 10->20) gets +0.25 m on top of its hold,
        // and t=30, 40 get t=20's full +0.5 m correction.
        let shifted_map = MapResult {
            keyframe_t_ns: vec![10, 20],
            keyframe_poses_before_gba: vec![se3_x(0.01), se3_x(2.5)],
            keyframe_poses: vec![se3_x(0.01), se3_x(2.5)],
            gba: None,
            gba_failure: None,
        };
        assert_eq!(
            shifted_map.reanchor(&raw),
            Err(AnchorError::KeyframeNotAFrame { t_ns: 20 })
        );
        let anchored = anchor.reanchor(&published, &shifted_map).unwrap();
        assert_eq!(anchored.len(), 4);
        assert!((anchored[0][0] - 0.0).abs() < 1e-12);
        assert!((anchored[1][0] - 0.25).abs() < 1e-12);
        assert!((anchored[2][0] - 3.5).abs() < 1e-12);
        assert!((anchored[3][0] - 4.5).abs() < 1e-12);
    }

    #[test]
    fn mono_anchor_post_reset_aligns_from_first_estimate_through_shock_prefix() {
        let se3_xy_yaw = |x: f64, y: f64, yaw: f64| {
            Se3::new(
                So3::exp(&Vector3::new(0.0, 0.0, yaw)),
                Vector3::new(x, y, 0.0),
            )
        };
        let arr = |p: Se3<f64>| crate::pose_to_xyzw(&p);

        // Pre-reset W1 ends at x=10, y=0, yaw=0.
        let anchor_w1 = se3_xy_yaw(10.0, 0.0, 0.0);
        // Post-reset epoch starts at t=30 (withheld by shock!) with non-identity local yaw=0.5,
        // then moves +1 m along local x and rotates +pi/2 by t=40 (first published), then moves
        // to (1, 1) at t=50. MonoRecovery aligned from estimator_raw[0] before shock suppression.
        let yaw0 = 0.5_f64;
        let est30 = se3_xy_yaw(0.0, 0.0, yaw0);
        let est40 = se3_xy_yaw(1.0, 0.0, yaw0 + std::f64::consts::FRAC_PI_2);
        let est50 = se3_xy_yaw(1.0, 1.0, yaw0 + std::f64::consts::FRAC_PI_2);
        let raw_align = anchor_w1 * est30.inverse();

        let raw = vec![
            (10, arr(se3_xy_yaw(9.0, 0.0, 0.0))),
            (20, arr(anchor_w1)),
            (40, arr(raw_align * est40)),
            (50, arr(raw_align * est50)),
        ];
        let mut epoch = RecoveryReanchorEpoch::default();
        epoch.reset(2, Some(anchor_w1));
        epoch.estimator_raw = vec![(30, arr(est30)), (40, arr(est40)), (50, arr(est50))];

        // Identity map corrections must preserve the exact motion & rotation from the shock prefix.
        let identity_map = MapResult {
            keyframe_t_ns: vec![30, 40],
            keyframe_poses_before_gba: vec![est30, est40],
            keyframe_poses: vec![est30, est40],
            gba: None,
            gba_failure: None,
        };
        let published = PublishedPoses::from(raw.clone());
        let anchor = ReplayAnchor {
            recovery_epoch: Some(epoch),
        };
        let anchored_id = anchor.reanchor(&published, &identity_map).unwrap();
        assert_eq!(anchored_id.len(), 4);
        assert!((anchored_id[0][0] - 9.0).abs() < 1e-12);
        assert!((anchored_id[1][0] - 10.0).abs() < 1e-12);
        for (got, expected) in anchored_id[2].iter().zip(&raw[2].1) {
            assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
        }
        for (got, expected) in anchored_id[3].iter().zip(&raw[3].1) {
            assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
        }

        // With GBA shifting t=40 by +0.5 m in W2's local frame (t=30 unchanged), post-reset
        // poses keep the shock-prefix alignment from t=30 plus the rotated +0.5 m GBA shift.
        let mut opt40 = est40;
        opt40.translation.x += 0.5;
        let gba_map = MapResult {
            keyframe_t_ns: vec![30, 40],
            keyframe_poses_before_gba: vec![est30, opt40],
            keyframe_poses: vec![est30, opt40],
            gba: None,
            gba_failure: None,
        };
        let anchored_gba = anchor.reanchor(&published, &gba_map).unwrap();
        let expected_40 = raw_align * opt40;
        let expected_40_arr = arr(expected_40);
        for (got, expected) in anchored_gba[2].iter().zip(&expected_40_arr) {
            assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
        }
    }

    #[test]
    fn mono_anchor_validates_stray_keyframes_and_shorter_slices() {
        let pose_x = |x: f64| [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let stray_map = MapResult {
            keyframe_t_ns: vec![20],
            keyframe_poses_before_gba: vec![Se3::identity()],
            keyframe_poses: vec![Se3::identity()],
            gba: None,
            gba_failure: None,
        };

        // Stray keyframe with non-empty published rows is refused.
        let anchor_with_rows = ReplayAnchor {
            recovery_epoch: Some(RecoveryReanchorEpoch {
                estimator_raw: vec![(10, pose_x(0.0)), (30, pose_x(2.0))],
                raw_start: 0,
                anchor: None,
            }),
        };
        let raw_with_rows = PublishedPoses::from(vec![(10, pose_x(0.0)), (30, pose_x(2.0))]);
        assert_eq!(
            anchor_with_rows.reanchor(&raw_with_rows, &stray_map),
            Err(ReplayAnchorError::Anchor(AnchorError::KeyframeNotAFrame {
                t_ns: 20
            }))
        );

        // Stray keyframe with an EMPTY published suffix (shock hid all post-reset rows) is still refused.
        let anchor_empty_suffix = ReplayAnchor {
            recovery_epoch: Some(RecoveryReanchorEpoch {
                estimator_raw: vec![(10, pose_x(0.0)), (30, pose_x(2.0))],
                raw_start: 2,
                anchor: None,
            }),
        };
        let raw_only_pre_reset = PublishedPoses::from(vec![(1, pose_x(0.0)), (2, pose_x(1.0))]);
        assert_eq!(
            anchor_empty_suffix.reanchor(&raw_only_pre_reset, &stray_map),
            Err(ReplayAnchorError::Anchor(AnchorError::KeyframeNotAFrame {
                t_ns: 20
            }))
        );

        // Passing a shorter raw slice than `raw_start` returns a typed error instead of panicking.
        let anchor_after_reset = ReplayAnchor {
            recovery_epoch: Some(RecoveryReanchorEpoch {
                estimator_raw: vec![(100, pose_x(0.0))],
                raw_start: 5,
                anchor: None,
            }),
        };
        let short_raw = PublishedPoses::from(vec![(1, pose_x(0.0)), (2, pose_x(1.0))]);
        assert_eq!(
            anchor_after_reset.reanchor(&short_raw, &stray_map),
            Err(ReplayAnchorError::RawSliceTooShort {
                expected_min: 5,
                actual: 2
            })
        );
    }
}
