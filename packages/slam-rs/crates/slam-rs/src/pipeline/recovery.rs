use super::boundary::{
    Divergence, DivergenceLimits, VioPose, VioResult, VioStatus, pose_from_xyzw, pose_to_xyzw,
};
use crate::lie::Se3;
use kornia_staging_slam::init::inertial::ImuSample;
use nalgebra::Vector3;
use std::collections::VecDeque;

const WINDOW_NS: i64 = 500_000_000;
const QUIET_ACCEL_STD: f64 = 0.15;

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
        let (mut energy, mut sum, mut squares) = (0., 0., 0.);
        let mut oldest = t;
        let mut count = 0;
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

/// A reset discards the local estimator, but the replay keeps one world frame.
#[derive(Debug, Default)]
pub struct MonoRecovery {
    limits: DivergenceLimits,
    last: Option<VioPose>,
    last_world: Option<Se3<f64>>,
    align: Option<Se3<f64>>,
    imu: VecDeque<ImuSample>,
    hold: Option<[f64; 3]>,
    shock_until: Option<i64>,
    pub resets: Vec<(i64, Divergence)>,
}

impl MonoRecovery {
    pub fn for_config(config: &crate::config::VioConfig) -> Self {
        Self {
            // Walking with a phone allows much less speed and residual sensor
            // bias than the general rig limits, even before a jump is visible.
            limits: if config.vio_handheld {
                DivergenceLimits::handheld()
            } else {
                DivergenceLimits::default()
            },
            ..Default::default()
        }
    }

    pub fn push_imu(&mut self, t: i64, g: [f64; 3], a: [f64; 3]) {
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

    fn check(&mut self, p: &mut VioPose) -> Result<(), Divergence> {
        if let Some(reason) = p.divergence(self.last.as_ref(), &self.limits) {
            return Err(reason);
        }
        let pose = pose_from_xyzw(&p.world_from_rig).ok_or(Divergence::NonFinite)?;
        if self.last.is_none() {
            self.align = self.last_world.map(|last| last * pose.inverse());
        }
        self.last = Some(*p);
        if let Some(transform) = self.align {
            p.world_from_rig = pose_to_xyzw(&(transform * pose));
            p.velocity = (transform.rotation * Vector3::from(p.velocity)).into();
        }
        Ok(())
    }

    pub fn inspect(&mut self, result: &mut VioResult) -> Option<Divergence> {
        let pose = result.pose.as_mut()?;
        let t = result.t_ns;
        if let Err(reason) = self.check(pose) {
            // A restart discards the local jump reference but retains the published anchor.
            self.last = None;
            self.hold = None;
            self.resets.push((t, reason));
            result.pose = None;
            result.status = VioStatus::NoVisualFeatures;
            return Some(reason);
        }
        if let Some(motion) = Motion::recent(&self.imu, t).filter(|m| m.count >= 5) {
            let std = motion.accel_std;
            let rate = motion.gyro_rms;
            if std > 3. {
                self.shock_until = Some(t + WINDOW_NS);
            }
            if self.shock_until.is_some_and(|end| t < end) {
                self.hold = None;
                result.pose = None;
                result.status = VioStatus::NoVisualFeatures;
                return None;
            }
            // The IMU cannot distinguish a steady glide from rest. Bound hidden
            // motion by one half-second window at the motion onset speed.
            const MOTION_MPS: f64 = 0.05;
            let position = Vector3::from_row_slice(&pose.world_from_rig[..3]);
            let moved = self.hold.is_some_and(|held| {
                (position - Vector3::from(held)).norm() > MOTION_MPS * WINDOW_NS as f64 * 1e-9
            });
            if rate > 0.5 || std > 0.5 || moved || Vector3::from(pose.velocity).norm() > MOTION_MPS
            {
                self.hold = None;
            } else if rate < 0.1 && std < QUIET_ACCEL_STD && self.hold.is_none() {
                self.hold = Some(position.into());
            }
            if let Some(position) = self.hold {
                pose.world_from_rig[..3].copy_from_slice(&position);
                pose.velocity = [0.; 3];
            }
        }
        self.last_world = pose_from_xyzw(&pose.world_from_rig);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_handheld_restart_uses_the_last_physical_pose() {
        let mut guard = MonoRecovery::for_config(&crate::config::VioConfig {
            vio_handheld: true,
            ..Default::default()
        });
        let mut pose = VioResult {
            t_ns: 0,
            status: VioStatus::Tracking,
            pose: Some(VioPose {
                world_from_rig: [1., 0., 0., 0., 0., 0., 1.],
                velocity: [0.; 3],
                accel_bias: [0.; 3],
                gyro_bias: [0.; 3],
            }),
        };
        assert_eq!(guard.inspect(&mut pose), None);
        for i in 1..=10 {
            guard.push_imu(i * 10_000_000, [0.; 3], [0., 0., 20. * (i % 2) as f64]);
        }
        let mut withheld = pose;
        withheld.t_ns = 100_000_000;
        if let Some(p) = &mut withheld.pose {
            p.world_from_rig[0] = 1.02;
        }
        assert_eq!(guard.inspect(&mut withheld), None);
        assert!(withheld.pose.is_none());
        for (t_ns, speed, bias) in [(110_000_000, 0.1, 0.5), (120_000_000, 3., 0.)] {
            let mut bad = pose;
            bad.t_ns = t_ns;
            if let Some(p) = &mut bad.pose {
                p.world_from_rig[0] = 1.1;
                p.accel_bias[0] = bias;
                p.velocity[0] = speed;
            }
            assert!(guard.inspect(&mut bad).is_some());
            assert!(bad.pose.is_none());
        }
        pose.t_ns = 2_000_000_000;
        if let Some(p) = &mut pose.pose {
            p.world_from_rig[0] = 0.;
        }
        assert_eq!(guard.inspect(&mut pose), None);
        assert_eq!(pose.pose.map(|p| p.world_from_rig[0]), Some(1.));
    }

    #[test]
    fn quiet_imu_does_not_hide_steady_translation() {
        let mut guard = MonoRecovery::default();
        let mut report = |t_ns, x, speed| {
            guard.push_imu(t_ns, [0.; 3], [0., 0., 9.81]);
            let mut result = VioResult {
                status: VioStatus::Tracking,
                t_ns,
                pose: Some(VioPose {
                    world_from_rig: [x, 0., 0., 0., 0., 0., 1.],
                    velocity: [speed, 0., 0.],
                    accel_bias: [0.; 3],
                    gyro_bias: [0.; 3],
                }),
            };
            assert_eq!(guard.inspect(&mut result), None);
            result.pose.map(|pose| pose.world_from_rig[0])
        };
        for i in 0..=50 {
            report(i * 10_000_000, 0., 0.);
        }
        assert_eq!(report(510_000_000, 0.0001, 0.01), Some(0.));
        assert_eq!(report(520_000_000, 0.001, 0.1), Some(0.001));
        for i in 1..=150 {
            let x = 0.001 + 0.0003 * i as f64;
            let published = report(520_000_000 + 10_000_000 * i, x, 0.03);
            assert!(published.is_some_and(|p| (p - x).abs() <= 0.025));
        }
    }

    #[test]
    fn recovery_anchors_a_new_world_at_the_last_good_pose() {
        let mut guard = MonoRecovery::default();
        let mut report = |x| {
            let mut result = VioResult {
                t_ns: 0,
                status: VioStatus::Tracking,
                pose: Some(VioPose {
                    world_from_rig: [x, 0., 0., 0., 0., 0., 1.],
                    velocity: [0.; 3],
                    accel_bias: [0.; 3],
                    gyro_bias: [0.; 3],
                }),
            };
            (
                guard.inspect(&mut result),
                result.pose.map(|p| p.world_from_rig[0]),
            )
        };
        assert_eq!(report(1.), (None, Some(1.)));
        assert!(matches!(report(2.), (Some(Divergence::Jump(_)), None)));
        assert_eq!(report(0.2), (None, Some(1.)));
        assert!(report(0.3).1.is_some_and(|x| (x - 1.1).abs() < 1e-10));
    }
}
