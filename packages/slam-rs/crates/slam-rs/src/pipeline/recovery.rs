//! Unified pose-divergence recovery and 4-DoF gravity-preserving world-frame re-anchoring for
//! mono and multi-camera rigs.

use super::boundary::{
    Divergence, DivergenceLimits, VioPose, VioResult, VioStatus, pose_from_xyzw, pose_to_xyzw,
};
use crate::config::VioConfig;
use crate::estimator::FrameStats;
use crate::lie::{Se3, So3};
use kornia_staging_algebra::Scalar;
use kornia_staging_slam::init::inertial::ImuSample;
use nalgebra::Vector3;
use std::collections::VecDeque;

/// Rolling IMU observation horizon (0.5 s = 15 frames at 30 Hz): shared by shock/quiet
/// classification, stationary gyro-bias estimation, and sustained moving visual-loss confirmation
/// (long enough to ride out brief motion blur while resetting before open-loop IMU drifts meters).
const WINDOW_NS: i64 = 500_000_000;
/// Stationary accelerometer noise std ceiling (m/s^2) for handheld quiet-IMU drift-hold.
const QUIET_ACCEL_STD: f64 = 0.15;
/// Impact/drop shock threshold (~0.3 g) in rolling accelerometer magnitude std.
const SHOCK_ACCEL_STD: f64 = 3.0;
/// Gyro RMS threshold (~17 deg/s, well above stationary sway < 0.1 rad/s) confirming active
/// rotation during visual loss so staring at a blank wall while still never triggers a reset.
const MOVING_GYRO_RMS: f64 = 0.3;
/// Accelerometer magnitude std threshold (~0.15 g, half of `SHOCK_ACCEL_STD`) confirming active
/// body acceleration during visual loss.
const MOVING_ACCEL_STD: f64 = 1.5;

/// 4-DoF gravity-preserving alignment (`R_z(delta_yaw)` + translation) from a newly initialized
/// local VIO epoch (`raw_pose`) into the previous world frame (`last_world`).
///
/// Both frames are gravity-aligned (world `+Z` up). Restricting the rotation to yaw around world
/// `+Z` matches `last_world`'s heading when roll/pitch is unchanged (identical to 6-DoF alignment)
/// while keeping world `+Z` strictly vertical across large attitude changes such as lying -> standing.
pub(crate) fn align_gravity_up(last_world: &Se3<f64>, raw_pose: &Se3<f64>) -> Se3<f64> {
    let rel = (last_world.rotation * raw_pose.rotation.inverse()).matrix();
    let c = rel[(0, 0)] + rel[(1, 1)];
    let s = rel[(1, 0)] - rel[(0, 1)];
    let delta_yaw = if c * c + s * s > 1e-12 {
        s.atan2(c)
    } else {
        0.0
    };
    let rot = So3::exp(&Vector3::new(0.0, 0.0, delta_yaw));
    let trans = last_world.translation - rot * raw_pose.translation;
    Se3::new(rot, trans)
}

pub(super) struct Motion {
    span_ns: i64,
    count: usize,
    gyro_mean: Vector3<f64>,
    gyro_rms: f64,
    accel_std: f64,
}

impl Motion {
    pub(super) fn recent(samples: &VecDeque<ImuSample>, t: i64) -> Option<Self> {
        let mut gyro = Vector3::zeros();
        let (mut energy, mut sum, mut squares, mut oldest, mut count) = (0., 0., 0., t, 0usize);
        for s in samples
            .iter()
            .rev()
            .skip_while(|s| s.t_ns > t)
            .take_while(|s| s.t_ns >= t - WINDOW_NS)
        {
            oldest = s.t_ns;
            count += 1;
            gyro += s.gyro;
            energy += s.gyro.norm_squared();
            sum += s.accel.norm();
            squares += s.accel.norm_squared();
        }
        let n = count as f64;
        (count > 0).then(|| Self {
            span_ns: t - oldest,
            count,
            gyro_mean: gyro / n,
            gyro_rms: (energy / n).sqrt(),
            accel_std: (squares / n - (sum / n).powi(2)).max(0.).sqrt(),
        })
    }

    pub(super) fn stationary_bias(&self) -> Option<Vector3<f64>> {
        // A bias estimate needs a nearly full window, even on a slow sensor.
        (self.span_ns >= WINDOW_NS * 9 / 10
            && self.gyro_rms < 0.05
            && self.accel_std < QUIET_ACCEL_STD)
            .then_some(self.gyro_mean)
    }
}

/// Shared 4-DoF epoch re-anchoring state: tracks the previous raw pose in the active estimator
/// epoch (`last`), the last trusted world pose (`last_world`), and the rigid `world_from_local`
/// alignment applied after a reset.
#[derive(Debug, Default)]
struct Reanchor {
    last: Option<VioPose>,
    last_world: Option<Se3<f64>>,
    align: Option<Se3<f64>>,
}

impl Reanchor {
    fn begin_epoch(&mut self) {
        self.last = None;
    }

    fn apply(&mut self, pose: &mut VioPose, raw_pose: Se3<f64>) {
        if self.last.is_none() {
            self.align = self
                .last_world
                .map(|last| align_gravity_up(&last, &raw_pose));
        }
        self.last = Some(*pose);
        if let Some(transform) = self.align {
            pose.world_from_rig = pose_to_xyzw(&(transform * raw_pose));
            pose.velocity = (transform.rotation * Vector3::from(pose.velocity)).into();
        }
    }

    fn commit_world(&mut self, pose: &VioPose, trusted: bool) {
        if trusted {
            self.last_world = pose_from_xyzw(&pose.world_from_rig);
        }
    }

    fn world_from_local(&self) -> Se3<f64> {
        self.align.unwrap_or_else(Se3::identity)
    }
}

#[derive(Debug)]
enum RecoveryRule {
    /// Pass-through: no divergence checks, no resets.
    None,
    /// Mono/handheld recovery: shock pose suppression and quiet-IMU stationary drift hold.
    Mono {
        hold: Option<[f64; 3]>,
        shock_until: Option<i64>,
    },
    /// Multi-camera rig recovery: sustained moving visual-loss reset (`WINDOW_NS` = 0.5 s) and
    /// shock-aware `last_world` anchor gating so non-resetting sequences pass through untouched.
    Rig { visual_loss_since: Option<i64> },
}

/// Unified pose-divergence recovery shared by mono and multi-camera rigs across live and replay.
///
/// A reset discards the local estimator while preserving one gravity-aligned world frame via
/// 4-DoF re-anchoring (translation + yaw around world `+Z`).
#[derive(Debug)]
pub struct Recovery {
    limits: Option<DivergenceLimits>,
    reanchor: Reanchor,
    imu: VecDeque<ImuSample>,
    rule: RecoveryRule,
    pub resets: Vec<(i64, Divergence)>,
}

impl Default for Recovery {
    fn default() -> Self {
        Self::rig_with_limits(DivergenceLimits::default())
    }
}

impl Recovery {
    /// Pass-through recovery with no divergence checks or resets.
    pub fn none() -> Self {
        Self {
            limits: None,
            reanchor: Reanchor::default(),
            imu: VecDeque::new(),
            rule: RecoveryRule::None,
            resets: Vec::new(),
        }
    }

    /// Canonical recovery policy for a rig: mono rigs use [`Self::mono`], multi-camera rigs use
    /// [`Self::rig`].
    pub fn for_rig(config: &VioConfig, num_cameras: usize) -> Self {
        if num_cameras == 1 {
            Self::mono(config)
        } else {
            Self::rig(config)
        }
    }

    /// Mono/handheld recovery (divergence + shock suppression + quiet-IMU hold).
    pub fn mono(config: &VioConfig) -> Self {
        Self {
            // Walking with a phone allows much less speed and residual sensor bias than general rigs.
            limits: Some(if config.vio_handheld {
                DivergenceLimits::handheld()
            } else {
                DivergenceLimits::default()
            }),
            reanchor: Reanchor::default(),
            imu: VecDeque::new(),
            rule: RecoveryRule::Mono {
                hold: None,
                shock_until: None,
            },
            resets: Vec::new(),
        }
    }

    /// Multi-camera rig recovery (divergence + sustained moving visual-loss reset).
    pub fn rig(config: &VioConfig) -> Self {
        let limits = if config.vio_handheld {
            DivergenceLimits::handheld()
        } else {
            DivergenceLimits::default()
        };
        Self::rig_with_limits(limits)
    }

    /// Multi-camera rig recovery with explicit [`DivergenceLimits`].
    pub fn rig_with_limits(limits: DivergenceLimits) -> Self {
        Self {
            limits: Some(limits),
            reanchor: Reanchor::default(),
            imu: VecDeque::new(),
            rule: RecoveryRule::Rig {
                visual_loss_since: None,
            },
            resets: Vec::new(),
        }
    }

    /// Whether this recovery policy can trigger an estimator reset.
    pub fn can_reset(&self) -> bool {
        self.limits.is_some()
    }

    /// Whether this recovery policy uses mono handheld shock/hold rules.
    pub fn is_mono(&self) -> bool {
        matches!(self.rule, RecoveryRule::Mono { .. })
    }

    pub fn push_imu(&mut self, t: i64, g: [f64; 3], a: [f64; 3]) {
        if matches!(self.rule, RecoveryRule::None) {
            return;
        }
        self.imu.push_back(ImuSample {
            t_ns: t,
            gyro: g.into(),
            accel: a.into(),
        });
        // A lagged frontend can publish the previous frame after another IMU batch.
        while self.imu.front().is_some_and(|s| s.t_ns < t - 2 * WINDOW_NS) {
            self.imu.pop_front();
        }
    }

    pub fn world_from_local(&self) -> Se3<f64> {
        self.reanchor.world_from_local()
    }

    pub fn on_external_reset(&mut self) {
        self.reanchor.begin_epoch();
        match &mut self.rule {
            RecoveryRule::None => {}
            RecoveryRule::Mono { hold, .. } => *hold = None,
            RecoveryRule::Rig { visual_loss_since } => *visual_loss_since = None,
        }
    }

    fn trigger_reset(&mut self, result: &mut VioResult, reason: Divergence) -> Option<Divergence> {
        // A restart discards the local jump reference but retains the published world anchor.
        self.on_external_reset();
        self.resets.push((result.t_ns, reason));
        result.pose = None;
        result.status = VioStatus::NoVisualFeatures;
        Some(reason)
    }

    pub fn inspect<S: Scalar>(
        &mut self,
        result: &mut VioResult,
        stats: Option<&FrameStats<S>>,
    ) -> Option<Divergence> {
        let limits = self.limits?;
        let pose = result.pose.as_mut()?;
        let t = result.t_ns;
        let raw_pose = match pose.divergence(self.reanchor.last.as_ref(), &limits) {
            Some(reason) => Err(reason),
            None => pose_from_xyzw(&pose.world_from_rig).ok_or(Divergence::NonFinite),
        };
        let raw_pose = match raw_pose {
            Ok(p) => p,
            Err(reason) => return self.trigger_reset(result, reason),
        };

        let motion = Motion::recent(&self.imu, t).filter(|m| m.count >= 5);
        let (visually_supported, opt_started) =
            stats.map_or((false, false), |s| (s.visually_supported, s.opt_started));

        if let RecoveryRule::Rig { visual_loss_since } = &mut self.rule {
            let moving = motion
                .as_ref()
                .is_some_and(|m| m.gyro_rms > MOVING_GYRO_RMS || m.accel_std > MOVING_ACCEL_STD);
            if opt_started && !visually_supported {
                if moving {
                    let since = *visual_loss_since.get_or_insert(t);
                    let lost_ns = t.saturating_sub(since);
                    if lost_ns >= WINDOW_NS {
                        return self
                            .trigger_reset(result, Divergence::VisualLoss(lost_ns as f64 * 1e-9));
                    }
                }
            } else {
                *visual_loss_since = None;
            }
        }

        self.reanchor.apply(pose, raw_pose);

        match &mut self.rule {
            RecoveryRule::None => {}
            RecoveryRule::Mono { hold, shock_until } => {
                if let Some(m) = motion {
                    let (std, rate) = (m.accel_std, m.gyro_rms);
                    if std > SHOCK_ACCEL_STD {
                        *shock_until = Some(t + WINDOW_NS);
                    }
                    if shock_until.is_some_and(|end| t < end) {
                        *hold = None;
                        result.pose = None;
                        result.status = VioStatus::NoVisualFeatures;
                        return None;
                    }
                    // The IMU cannot distinguish a steady glide from rest; bound hidden motion to
                    // one half-second at onset speed.
                    const MOTION_MPS: f64 = 0.05;
                    let position = Vector3::from_row_slice(&pose.world_from_rig[..3]);
                    let moved = hold.is_some_and(|held| {
                        (position - Vector3::from(held)).norm()
                            > MOTION_MPS * WINDOW_NS as f64 * 1e-9
                    });
                    if rate > 0.5
                        || std > 0.5
                        || moved
                        || Vector3::from(pose.velocity).norm() > MOTION_MPS
                    {
                        *hold = None;
                    } else if rate < 0.1 && std < QUIET_ACCEL_STD && hold.is_none() {
                        *hold = Some(position.into());
                    }
                    if let Some(position) = *hold {
                        pose.world_from_rig[..3].copy_from_slice(&position);
                        pose.velocity = [0.; 3];
                    }
                }
                self.reanchor.commit_world(pose, true);
            }
            RecoveryRule::Rig { .. } => {
                let shocked = motion
                    .as_ref()
                    .is_some_and(|m| m.accel_std > SHOCK_ACCEL_STD);
                self.reanchor
                    .commit_world(pose, (visually_supported || !opt_started) && !shocked);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracking(t_ns: i64, x: f64, speed: f64, bias: f64) -> VioResult {
        VioResult {
            t_ns,
            status: VioStatus::Tracking,
            pose: Some(VioPose {
                world_from_rig: [x, 0., 0., 0., 0., 0., 1.],
                velocity: [speed, 0., 0.],
                accel_bias: [bias, 0., 0.],
                gyro_bias: [0.; 3],
            }),
        }
    }

    fn frame_stats(visually_supported: bool, opt_started: bool) -> FrameStats<f32> {
        FrameStats::for_recovery_test(visually_supported, opt_started)
    }

    #[test]
    fn a_handheld_restart_uses_the_last_physical_pose() {
        let mut guard = Recovery::mono(&VioConfig {
            vio_handheld: true,
            ..Default::default()
        });
        assert_eq!(guard.inspect::<f32>(&mut tracking(0, 1., 0., 0.), None), None);
        for i in 1..=10 {
            guard.push_imu(i * 10_000_000, [0.; 3], [0., 0., 20. * (i % 2) as f64]);
        }
        let mut withheld = tracking(100_000_000, 1.02, 0., 0.);
        assert!(guard.inspect::<f32>(&mut withheld, None).is_none() && withheld.pose.is_none());
        for (t_ns, speed, bias) in [(110_000_000, 0.1, 0.5), (120_000_000, 3., 0.)] {
            let mut bad = tracking(t_ns, 1.1, speed, bias);
            assert!(guard.inspect::<f32>(&mut bad, None).is_some() && bad.pose.is_none());
        }
        let mut recovered = tracking(2_000_000_000, 0., 0., 0.);
        assert_eq!(guard.inspect::<f32>(&mut recovered, None), None);
        assert_eq!(recovered.pose.map(|p| p.world_from_rig[0]), Some(1.));
    }

    #[test]
    fn quiet_imu_does_not_hide_steady_translation() {
        let mut guard = Recovery::mono(&VioConfig::default());
        let mut report = |t_ns, x, speed| {
            guard.push_imu(t_ns, [0.; 3], [0., 0., 9.81]);
            let mut result = tracking(t_ns, x, speed, 0.);
            assert_eq!(guard.inspect::<f32>(&mut result, None), None);
            result.pose.map(|p| p.world_from_rig[0])
        };
        for i in 0..=50 {
            report(i * 10_000_000, 0., 0.);
        }
        assert_eq!(report(510_000_000, 0.0001, 0.01), Some(0.));
        assert_eq!(report(520_000_000, 0.001, 0.1), Some(0.001));
        for i in 1..=150 {
            let x = 0.001 + 0.0003 * i as f64;
            assert!(
                report(520_000_000 + 10_000_000 * i, x, 0.03)
                    .is_some_and(|p| (p - x).abs() <= 0.025)
            );
        }
    }

    #[test]
    fn recovery_anchors_a_new_world_at_the_last_good_pose() {
        let mut guard = Recovery::mono(&VioConfig::default());
        let mut report = |x| {
            let mut result = tracking(0, x, 0., 0.);
            (
                guard.inspect::<f32>(&mut result, None),
                result.pose.map(|p| p.world_from_rig[0]),
            )
        };
        assert_eq!(report(1.), (None, Some(1.)));
        assert!(matches!(report(2.), (Some(Divergence::Jump(_)), None)));
        assert_eq!(report(0.2), (None, Some(1.)));
        assert!(report(0.3).1.is_some_and(|x| (x - 1.1).abs() < 1e-10));
    }

    #[test]
    fn align_gravity_up_preserves_world_z_across_lying_to_standing_pitch() {
        let yaw_old = 0.7_f64;
        let pitch_lying = std::f64::consts::FRAC_PI_2;
        let r_old = So3::exp(&Vector3::new(0., 0., yaw_old))
            * So3::exp(&Vector3::new(0., pitch_lying, 0.));
        let last_world = Se3::new(r_old, Vector3::new(1.5, -0.5, 0.2));

        let r_new = So3::exp(&Vector3::new(0., 0., -0.4));
        let raw_pose = Se3::new(r_new, Vector3::new(0.1, 0.2, 0.0));

        let align = align_gravity_up(&last_world, &raw_pose);
        let anchored = align * raw_pose;

        assert!((anchored.translation - last_world.translation).norm() < 1e-12);
        let world_up = anchored.rotation * Vector3::z();
        assert!(
            (world_up - Vector3::z()).norm() < 1e-12,
            "world_up={world_up:?}"
        );
        let forward = anchored.rotation * Vector3::x();
        assert!((forward.y.atan2(forward.x) - yaw_old).abs() < 1e-12);
    }

    #[test]
    fn rig_recovery_resets_on_moving_visual_loss_and_reanchors_upright() {
        let mut guard = Recovery::default();
        let r_lying = So3::exp(&Vector3::new(0., 0., 0.3))
            * So3::exp(&Vector3::new(0., std::f64::consts::FRAC_PI_2, 0.));
        let mut init = VioResult {
            t_ns: 0,
            status: VioStatus::Tracking,
            pose: Some(VioPose {
                world_from_rig: pose_to_xyzw(&Se3::new(r_lying, Vector3::new(2.0, 0.0, 0.0))),
                velocity: [0.; 3],
                gyro_bias: [0.; 3],
                accel_bias: [0.; 3],
            }),
        };
        let supported = frame_stats(true, true);
        let lost = frame_stats(false, true);
        let unopt = frame_stats(false, false);
        assert_eq!(guard.inspect(&mut init, Some(&supported)), None);

        // Stand-up shock + visual loss for 0.6 s -> triggers VisualLoss reset without poisoning
        // `last_world` (which stays anchored at x=2.0 from the last visually-supported lying pose).
        let mut reset_reason = None;
        for step in 1..=60 {
            let t_ns = step * 10_000_000;
            guard.push_imu(
                t_ns,
                [0.0, -2.0, 0.0],
                [0.0, 0.0, 15.0 + (step % 2) as f64 * 8.0],
            );
            let mut res = tracking(t_ns, 2.0 + step as f64 * 0.005, 0.5, 0.0);
            if let Some(reason) = guard.inspect(&mut res, Some(&lost)) {
                reset_reason = Some(reason);
                assert!(res.pose.is_none());
                break;
            }
        }
        assert!(matches!(reset_reason, Some(Divergence::VisualLoss(_))));

        // After settling upright, re-init with identity rotation at origin -> re-anchors at x=2.0, Z up.
        let t_recover = 2_000_000_000;
        for i in 0..10 {
            guard.push_imu(t_recover - (9 - i) * 10_000_000, [0.; 3], [0., 0., 9.81]);
        }
        let mut recovered = tracking(t_recover, 0.0, 0.0, 0.0);
        assert_eq!(guard.inspect(&mut recovered, Some(&unopt)), None);
        let Some(pose) = recovered.pose else {
            panic!("re-anchored pose must be published");
        };
        assert!((pose.world_from_rig[0] - 2.0).abs() < 1e-12);
        let Some(se3) = pose_from_xyzw(&pose.world_from_rig) else {
            panic!("re-anchored pose must have valid quaternion");
        };
        assert!((se3.rotation * Vector3::z() - Vector3::z()).norm() < 1e-12);
    }

    #[test]
    fn rig_recovery_passes_through_visually_supported_footstep_shocks() {
        let mut guard = Recovery::default();
        for i in 1..=10 {
            guard.push_imu(i * 10_000_000, [0.; 3], [0., 0., 20. * (i % 2) as f64]);
        }
        let mut res = tracking(100_000_000, 0.42, 0.5, 0.0);
        assert_eq!(guard.inspect(&mut res, Some(&frame_stats(true, true))), None);
        assert_eq!(res.pose.map(|p| p.world_from_rig[0]), Some(0.42));
    }

    #[test]
    fn rig_recovery_does_not_withhold_brief_visual_dip_even_on_shock() {
        let mut guard = Recovery::default();
        for i in 1..=10 {
            guard.push_imu(
                i * 10_000_000,
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 9.81 + 10.0 * (i % 2) as f64],
            );
        }
        let mut res = tracking(100_000_000, 0.25, 0.4, 0.0);
        assert_eq!(
            guard.inspect(&mut res, Some(&frame_stats(false, true))),
            None
        );
        assert_eq!(res.pose.map(|p| p.world_from_rig[0]), Some(0.25));
    }
}
