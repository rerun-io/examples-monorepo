//! Inputs, results, and errors at the pipeline boundary.

#[cfg(doc)]
use crate::Vio;
use crate::{estimator, frontend, image};
use serde::{Deserialize, Serialize};

/// A measured frame has a state; an uncovered frame needs more IMU. A first
/// keyframe without enough stereo structure leaves the world uninitialized.
/// Lag mode buffers its first accepted frame until the next call or [`Vio::flush`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VioStatus {
    /// The frame arrived before the IMU samples that cover it. Nothing moved —
    /// not the frontend, neither IMU buffer, not the estimator. No pose is
    /// returned: push the missing samples
    /// and call `track` again with the same frameset (D17 — no arrival order may
    /// reach the trajectory).
    NeedMoreImu,
    /// The returned pose is an estimate of this frameset's rig pose.
    Tracking,
    /// The lagged frontend accepted this frameset, but no estimate is ready.
    /// Do not retry it: submit the next frame or call [`Vio::flush`].
    Buffered,
    /// No pose exists yet: the first keyframe lacked stereo structure, or the
    /// inertial bootstrap is still buffering its window. This frameset was
    /// consumed: submit the next one, keeping frontend tracks.
    NoVisualFeatures,
}

/// Wall time the frontend lane spent on the last tracked frameset, nanoseconds.
///
/// The three phases the frontend measures itself
/// ([`frontend::flow::FlowTimings`]) and the preintegration [`Vio::track`] runs
/// to seed the KLT with a pose prediction (D24) — the frontend's own inertial
/// work, and no part of the estimator's stages
/// ([`estimator::StageTimings`]). Reported, never compared, like those.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrontendTimings {
    /// Image preparation, tracking, detection, stereo and selected GPU paths.
    pub flow: frontend::flow::FlowTimings,
    /// Preintegrating the samples since the previous frameset into the KLT's prediction.
    pub imu_ns: u64,
}

/// A borrowed grayscale image: `height` rows of `width` bytes, `stride` bytes apart.
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a> {
    /// Row length in pixels.
    pub width: usize,
    /// Number of rows.
    pub height: usize,
    /// Distance between the starts of two rows, in bytes.
    pub stride: usize,
    /// Pixel bytes, at least `stride * height` long.
    pub data: &'a [u8],
}

/// What one `track` call produced.
///
/// The pose is `world_from_rig` as `[tx, ty, tz, qx, qy, qz, qw]` (translation
/// in metres, quaternion xyzw, as the Python boundary expects); the rig frame
/// is the IMU frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VioResult {
    /// Estimator state for this frame.
    pub status: VioStatus,
    /// Timestamp of the processed frameset, in nanoseconds. With frontend lag,
    /// this precedes the input timestamp on `Tracking` and `NoVisualFeatures` results.
    pub t_ns: i64,
    /// An estimate only for `Tracking`; all other statuses carry no state.
    pub pose: Option<VioPose>,
}

/// The pose, velocity and biases estimated for a tracked frameset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VioPose {
    /// Rig pose in the world frame, `[tx, ty, tz, qx, qy, qz, qw]`: the raw,
    /// causal VIO. The back end never moves it, and under the pose-graph gauge
    /// (window and newest map keyframe fixed) it is also the corrected pose of
    /// this frame. The corrected history of earlier frames is
    /// `MapSnapshot::reanchor` (feature `backend`) on these poses.
    pub world_from_rig: [f64; 7],
    /// Rig velocity in the world frame, m/s.
    pub velocity: [f64; 3],
    /// Gyroscope bias estimate, rad/s.
    pub gyro_bias: [f64; 3],
    /// Accelerometer bias estimate, m/s².
    pub accel_bias: [f64; 3],
}

/// Bounds past which a [`VioPose`] is taken as diverged. The defaults suit a walking robot or a hand-held rig.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DivergenceLimits {
    /// Rig speed, m/s.
    pub max_speed_mps: f64,
    /// Norm of the accelerometer bias, m/s².
    pub max_accel_bias: f64,
    /// Norm of the gyroscope bias, rad/s.
    pub max_gyro_bias: f64,
    /// Rig translation between two consecutive tracked framesets, m.
    pub max_jump_m: f64,
}

impl Default for DivergenceLimits {
    fn default() -> Self {
        Self {
            max_speed_mps: 8.0,
            max_accel_bias: 2.5,
            max_gyro_bias: 0.5,
            max_jump_m: 0.5,
        }
    }
}

impl DivergenceLimits {
    pub(super) const HANDHELD: Self = Self {
        max_speed_mps: 2.5,
        // Both bias bounds allow three standard deviations of the bootstrap priors.
        max_accel_bias: 0.3,
        max_gyro_bias: 0.15,
        max_jump_m: 0.5,
    };
}

/// Why [`VioPose::divergence`] rejected a pose; each value is the measured one.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum Divergence {
    #[error("non-finite pose or velocity")]
    NonFinite,
    #[error("speed {0:.2} m/s")]
    Speed(f64),
    #[error("accelerometer bias {0:.2} m/s²")]
    AccelBias(f64),
    #[error("gyroscope bias {0:.3} rad/s")]
    GyroBias(f64),
    #[error("jump of {0:.2} m since the previous pose")]
    Jump(f64),
}

impl VioPose {
    /// The first limit this pose breaks, checked against the previous tracked pose for the jump; `None` when it
    /// is plausible. On a divergence the estimate does not recover by itself: [`Vio::reset`] starts over.
    pub fn divergence(
        &self,
        previous: Option<&VioPose>,
        limits: &DivergenceLimits,
    ) -> Option<Divergence> {
        let norm = |v: [f64; 3]| nalgebra::Vector3::from(v).norm();
        let position = |pose: &VioPose| {
            nalgebra::Vector3::new(
                pose.world_from_rig[0],
                pose.world_from_rig[1],
                pose.world_from_rig[2],
            )
        };
        let speed: f64 = norm(self.velocity);
        if !self.world_from_rig.iter().all(|v| v.is_finite()) || !speed.is_finite() {
            return Some(Divergence::NonFinite);
        }
        if speed > limits.max_speed_mps {
            return Some(Divergence::Speed(speed));
        }
        let accel_bias: f64 = norm(self.accel_bias);
        if accel_bias > limits.max_accel_bias {
            return Some(Divergence::AccelBias(accel_bias));
        }
        let gyro_bias: f64 = norm(self.gyro_bias);
        if gyro_bias > limits.max_gyro_bias {
            return Some(Divergence::GyroBias(gyro_bias));
        }
        let jump: f64 =
            previous.map_or(0.0, |previous| (position(self) - position(previous)).norm());
        (jump > limits.max_jump_m).then_some(Divergence::Jump(jump))
    }
}

/// `pose` as `[tx, ty, tz, qx, qy, qz, qw]`, the layout of
/// [`VioPose::world_from_rig`].
pub fn pose_to_xyzw(pose: &crate::lie::Se3<f64>) -> [f64; 7] {
    let [x, y, z, w] = pose.rotation.quaternion_xyzw();
    [
        pose.translation.x,
        pose.translation.y,
        pose.translation.z,
        x,
        y,
        z,
        w,
    ]
}

/// The pose a `[tx, ty, tz, qx, qy, qz, qw]` row holds; `None` for a zero or
/// non-finite quaternion, which holds no rotation.
pub fn pose_from_xyzw(pose: &[f64; 7]) -> Option<crate::lie::Se3<f64>> {
    let rotation = crate::lie::So3::from_quaternion_xyzw(pose[3], pose[4], pose[5], pose[6])?;
    Some(crate::lie::Se3::new(
        rotation,
        nalgebra::Vector3::new(pose[0], pose[1], pose[2]),
    ))
}

/// Everything that can go wrong at the API boundary.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VioError {
    /// IMU samples must arrive strictly ordered; duplicates are rejected too.
    #[error("imu sample at {t_ns} ns does not follow the previous sample at {previous_t_ns} ns")]
    NonMonotonicImu {
        /// Timestamp of the last accepted sample.
        previous_t_ns: i64,
        /// Timestamp of the rejected sample.
        t_ns: i64,
    },
    /// An IMU sample has a non-finite component. Refuse it at the boundary before
    /// it contaminates both preintegrators and all following states (D32).
    #[error("imu sample at {t_ns} ns has a non-finite {field}")]
    NonFiniteImu {
        /// Timestamp of the rejected sample.
        t_ns: i64,
        /// Which of `gyro` and `accel` carries it.
        field: &'static str,
    },
    /// A GPU backend was asked for in a build without the `gpu-wgpu` feature.
    ///
    /// The variant exists in every build so the Python surface and its stub
    /// carry the same signature whether or not the feature is on: asking for a
    /// backend that is not compiled in is a refusal, not a missing argument.
    #[error("this build has no GPU backend; rebuild with the `gpu-wgpu` cargo feature")]
    GpuUnavailable,
    /// The back end refused the calibration's rig (ragged camera lists).
    #[error("the back end's rig: {0}")]
    BackendRig(String),
    /// The operating system refused the Realtime back-end thread.
    #[error("could not start the back-end thread: {0}")]
    BackendThread(String),
    /// The frameset does not hold one image per configured camera.
    #[error("expected {expected} images, got {actual}")]
    CameraCountMismatch {
        /// Cameras in the configured rig.
        expected: usize,
        /// Images in the frameset.
        actual: usize,
    },
    /// A row stride cannot be shorter than the row.
    #[error("camera {index}: stride {stride} is shorter than width {width}")]
    StrideTooSmall {
        /// Index of the offending camera.
        index: usize,
        /// Declared row length in pixels.
        width: usize,
        /// Declared row pitch in bytes.
        stride: usize,
    },
    /// `stride * height` does not fit in a `usize`, so no buffer can satisfy it.
    #[error("camera {index}: {height} rows of stride {stride} overflow the address space")]
    ImageSizeOverflow {
        /// Index of the offending camera.
        index: usize,
        /// Declared number of rows.
        height: usize,
        /// Declared row pitch in bytes.
        stride: usize,
    },
    /// The buffer does not hold `stride * height` bytes.
    #[error("camera {index}: {height} rows of stride {stride} do not fit in {len} bytes")]
    ShortImage {
        /// Index of the offending camera.
        index: usize,
        /// Declared number of rows.
        height: usize,
        /// Declared row pitch in bytes.
        stride: usize,
        /// Bytes actually supplied.
        len: usize,
    },
    /// A per-frame mask is empty or its buffer is not `width * height` bytes.
    #[error("camera {camera}: mask {width}x{height} holds {len} bytes")]
    FrameMask {
        /// Index of the offending camera.
        camera: usize,
        /// Declared mask width.
        width: usize,
        /// Declared mask height.
        height: usize,
        /// Bytes actually supplied.
        len: usize,
    },
    /// The frontend refused the configuration, the rig or a frame.
    #[error("frontend: {0}")]
    Frontend(#[from] frontend::flow::FrontendError),
    /// The estimator refused the configuration or a frame.
    #[error("estimator: {0}")]
    Estimator(#[from] estimator::EstimatorError),
    /// An image could not be widened into the frontend's `u16` buffer.
    #[error("image: {0}")]
    Image(#[from] image::IngestError),
    /// The frontend's own preintegration (D24) refused a sample.
    #[error("imu: {0}")]
    Imu(#[from] kornia_staging_sensors::SensorError),
    /// Frame-boundary IMU accumulation failed.
    #[error(transparent)]
    Accumulate(#[from] crate::imu::AccumulateError),
    /// The inertial bootstrap gave up or could not start.
    #[error(transparent)]
    Bootstrap(#[from] super::bootstrap::BootstrapError),
    /// The operating system refused the estimator thread (D84 solve or lagged frameset).
    #[error("the lagged estimator thread did not start: {0}")]
    EstimatorThread(String),
    /// The estimator thread (D84 solve or lagged frameset) panicked.
    #[error("the lagged estimator thread panicked")]
    EstimatorPanicked,
}

/// Which frontend backend a [`Vio`] runs.
///
/// The stage traits make the choice a construction-time one (decision D21): the
/// CPU implementations stay in the crate permanently and a GPU build only adds a
/// second pair. `Cpu` is the enum's default and what [`Vio::new`] builds, for
/// embedders that build the core without the GPU feature. The slam-rs tools
/// choose through [`crate::select_backend`], whose default request is `Auto`:
/// the GPU when it can run, otherwise the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    /// The ported CPU frontend.
    #[default]
    Cpu,
    /// The CubeCL frontend on this host's GPU.
    ///
    /// Available only in a build with the `gpu-wgpu` feature; [`Vio::with_backend`]
    /// returns [`VioError::GpuUnavailable`] otherwise, so the Python surface
    /// carries the same signature either way.
    Gpu,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(position: [f64; 3], speed: f64, accel_bias: f64, gyro_bias: f64) -> VioPose {
        let [x, y, z] = position;
        VioPose {
            world_from_rig: [x, y, z, 0.0, 0.0, 0.0, 1.0],
            velocity: [speed, 0.0, 0.0],
            gyro_bias: [gyro_bias, 0.0, 0.0],
            accel_bias: [accel_bias, 0.0, 0.0],
        }
    }

    #[test]
    fn handheld_accepts_a_stable_gyro_offset_inside_the_bootstrap_prior() {
        let limits = DivergenceLimits::HANDHELD;
        assert_eq!(
            pose([0.; 3], 0.1, 0.06, 0.08).divergence(None, &limits),
            None
        );
        assert_eq!(
            pose([0.; 3], 0.1, 0.06, 0.16).divergence(None, &limits),
            Some(Divergence::GyroBias(0.16))
        );
    }

    #[test]
    fn divergence_names_the_first_broken_limit() {
        let limits = DivergenceLimits::default();
        let still = pose([0.0; 3], 0.2, 0.05, 0.001);
        assert_eq!(
            pose([0.01, 0.0, 0.0], 0.2, 0.05, 0.001).divergence(Some(&still), &limits),
            None
        );
        assert_eq!(
            pose([0.0; 3], 12.0, 0.05, 0.001).divergence(None, &limits),
            Some(Divergence::Speed(12.0))
        );
        assert_eq!(
            pose([0.0; 3], 0.1, 3.5, 0.001).divergence(None, &limits),
            Some(Divergence::AccelBias(3.5))
        );
        assert_eq!(
            pose([0.0; 3], 0.1, 0.05, 0.8).divergence(None, &limits),
            Some(Divergence::GyroBias(0.8))
        );
        assert_eq!(
            pose([1.0, 0.0, 0.0], 0.1, 0.05, 0.001).divergence(Some(&still), &limits),
            Some(Divergence::Jump(1.0))
        );
        assert_eq!(
            pose([f64::NAN, 0.0, 0.0], 0.0, 0.0, 0.0).divergence(None, &limits),
            Some(Divergence::NonFinite)
        );
    }
}

#[cfg(test)]
mod recovery_tests {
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

/// A reset discards the local estimator, but the replay keeps one world frame.
#[derive(Debug, Default)]
pub struct MonoRecovery {
    limits: DivergenceLimits,
    last: Option<VioPose>,
    last_world: Option<crate::lie::Se3<f64>>,
    align: Option<crate::lie::Se3<f64>>,
    restart: bool,
    imu: std::collections::VecDeque<(i64, f64, f64)>,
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
                DivergenceLimits::HANDHELD
            } else {
                DivergenceLimits::default()
            },
            ..Default::default()
        }
    }

    pub fn push_imu(&mut self, t: i64, g: [f64; 3], a: [f64; 3]) {
        self.imu.push_back((
            t,
            nalgebra::Vector3::from(g).norm_squared(),
            nalgebra::Vector3::from(a).norm(),
        ));
        while self.imu.front().is_some_and(|s| s.0 < t - 1_000_000_000) {
            self.imu.pop_front();
        }
    }

    fn check(&mut self, p: &mut VioPose) -> Result<(), Divergence> {
        if let Some(reason) = p.divergence(
            if self.restart {
                None
            } else {
                self.last.as_ref()
            },
            &self.limits,
        ) {
            self.restart = true;
            self.hold = None;
            return Err(reason);
        }
        let pose = pose_from_xyzw(&p.world_from_rig).ok_or(Divergence::NonFinite)?;
        if self.restart {
            self.align = self.last_world.map(|last| last * pose.inverse());
            self.restart = false;
        }
        self.last = Some(*p);
        if let Some(transform) = self.align {
            p.world_from_rig = pose_to_xyzw(&(transform * pose));
            p.velocity = (transform.rotation * nalgebra::Vector3::from(p.velocity)).into();
        }
        Ok(())
    }

    /// Return a reset reason to the owner, which also owns the IMU feed cursor.
    pub fn inspect(&mut self, result: &mut VioResult) -> Option<Divergence> {
        let pose = result.pose.as_mut()?;
        let t = result.t_ns;
        if let Err(reason) = self.check(pose) {
            self.restart = true;
            self.resets.push((t, reason));
            result.pose = None;
            result.status = VioStatus::NoVisualFeatures;
            return Some(reason);
        }
        let mut n = 0.;
        let (mut energy, mut sum, mut squares) = (0., 0., 0.);
        for &(_, g, a) in self
            .imu
            .iter()
            .filter(|s| s.0 >= t - 500_000_000 && s.0 <= t)
        {
            n += 1.;
            energy += g;
            sum += a;
            squares += a * a;
        }
        if n >= 5. {
            let std = (squares / n - (sum / n).powi(2)).max(0.).sqrt();
            let rate = (energy / n).sqrt();
            if std > 3. {
                self.shock_until = Some(t + 500_000_000);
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
            let position = nalgebra::Vector3::from_row_slice(&pose.world_from_rig[..3]);
            let moved = self.hold.is_some_and(|held| {
                (position - nalgebra::Vector3::from(held)).norm() > MOTION_MPS * 0.5
            });
            if rate > 0.5
                || std > 0.5
                || moved
                || nalgebra::Vector3::from(pose.velocity).norm() > MOTION_MPS
            {
                self.hold = None;
            } else if rate < 0.1 && std < 0.15 && self.hold.is_none() {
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
