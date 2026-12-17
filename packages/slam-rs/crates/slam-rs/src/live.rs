//! Tracking for long-running tools: divergence guard around [`Vio::track`], bounded-memory stats, and IMU queue.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use kornia_staging_algebra::Scalar;
use nalgebra::Vector3;

use crate::config::VioConfig;
use crate::lie::Se3;
use crate::replay::DriftStats;
use crate::{
    Divergence, DivergenceLimits, Frameset, ImageView, MonoRecovery, RigRecovery, Vio, VioError,
    VioPose, VioResult, VioStatus,
};

mod stats;
pub use stats::{Quantiles, SampleWindow, TrackStats, TrackSummary};

#[derive(Debug, Clone, Copy, Default)]
pub struct Tracked {
    /// Timestamp of the returned pose/result (in lag mode, the previous accepted frameset).
    pub t_ns: i64,
    /// `None` when [`Vio::track`] returned an error under [`ErrorPolicy::CountAndContinue`].
    pub status: Option<VioStatus>,
    pub pose: Option<VioPose>,
    pub speed_mps: f64,
    pub track_ms: f64,
    pub num_landmarks: usize,
    pub num_kpts: usize,
    pub visually_supported: bool,
    pub took_keyframe: bool,
    pub keyframe_deferred: bool,
    pub opt_started: bool,
    pub connected_obs: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum Step {
    Tracked(Tracked),
    /// The guard reset the estimator: keypoint IDs and the world frame restart, and the frameset
    /// stamped `t_ns` has no output.
    Reset {
        t_ns: i64,
        reason: Divergence,
    },
}

/// How [`GuardedVio`] watches tracked poses for divergence or handheld shocks.
#[derive(Debug)]
pub enum GuardPolicy {
    /// No guard: every pose from [`Vio`] passes through untouched.
    None,
    /// Multi-camera divergence + moving visual-loss recovery: divergence/visual-loss reset,
    /// withholding visually-unsupported shock poses, and 4-DoF gravity-preserving world-frame
    /// re-anchoring (translation + yaw around world `+Z`) ([`RigRecovery`]).
    Divergence(Box<RigRecovery>),
    /// Mono/handheld recovery: divergence reset, 4-DoF gravity-preserving world-frame
    /// re-anchoring across resets, shock suppression, and quiet-IMU drift hold ([`MonoRecovery`]).
    Mono(Box<MonoRecovery>),
}

impl GuardPolicy {
    /// Canonical guard policy for a rig: mono rigs use [`MonoRecovery::for_config`],
    /// multi-camera rigs use [`RigRecovery::for_config`].
    pub fn for_rig(config: &VioConfig, num_cameras: usize) -> Self {
        if num_cameras == 1 {
            Self::Mono(Box::new(MonoRecovery::for_config(config)))
        } else {
            Self::Divergence(Box::new(RigRecovery::for_config(config)))
        }
    }

    pub fn push_imu(&mut self, t_ns: i64, gyro: [f64; 3], accel: [f64; 3]) {
        match self {
            Self::Mono(recovery) => recovery.push_imu(t_ns, gyro, accel),
            Self::Divergence(recovery) => recovery.push_imu(t_ns, gyro, accel),
            Self::None => {}
        }
    }

    pub fn inspect(
        &mut self,
        result: &mut VioResult,
        visually_supported: bool,
        opt_started: bool,
    ) -> Option<Divergence> {
        match self {
            Self::None => None,
            Self::Divergence(recovery) => {
                recovery.inspect(result, visually_supported, opt_started)
            }
            Self::Mono(recovery) => recovery.inspect(result),
        }
    }

    pub fn world_from_local(&self) -> Se3<f64> {
        match self {
            Self::Mono(recovery) => recovery.world_from_local(),
            Self::Divergence(recovery) => recovery.world_from_local(),
            Self::None => Se3::identity(),
        }
    }

    pub fn on_external_reset(&mut self) {
        match self {
            Self::Mono(recovery) => recovery.on_external_reset(),
            Self::Divergence(recovery) => recovery.on_external_reset(),
            Self::None => {}
        }
    }

    pub fn into_resets(self) -> Vec<(i64, Divergence)> {
        match self {
            Self::Mono(recovery) => recovery.resets,
            Self::Divergence(recovery) => recovery.resets,
            Self::None => Vec::new(),
        }
    }
}

/// How [`GuardedVio`] handles errors returned by [`Vio::track_frameset`] / [`Vio::flush`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ErrorPolicy {
    /// Log the first few errors, increment `stats.errors`, and return `Step::Tracked` with `status: None`.
    #[default]
    CountAndContinue,
    /// Increment `stats.errors` and return `Err(error)` to the caller.
    Propagate,
}

/// Calm-IMU gate that defers single-sample gravity VIO initialization during body shocks.
///
/// Tracks the worst gyro rate and accelerometer gravity error across all IMU samples since the
/// previous frame, and optionally requires a continuous calm span (`min_calm_ns`) so a brief lull
/// mid-maneuver (such as standing up or picking up a rig) cannot trigger initialization with bad
/// gravity or non-zero velocity.
#[derive(Debug, Clone, Copy)]
pub struct InitGate {
    gravity_ms2: f64,
    max_gyro_rad_s: Option<f64>,
    max_accel_err_ms2: Option<f64>,
    min_calm_ns: i64,
    window_max_gyro: f64,
    window_max_accel_err: f64,
    /// Armed once any sample exceeds the stillness limits or [`Self::reset`] runs after a VIO
    /// reset: calm startups initialize immediately, while recovery after motion/shock requires a
    /// full continuous `min_calm_ns` calm span.
    require_calm_span: bool,
    calm_since_ns: Option<i64>,
    last_t_ns: Option<i64>,
    seen: bool,
}

impl InitGate {
    /// Non-positive or non-finite thresholds disable the corresponding check.
    pub fn new(gravity_ms2: f64, max_gyro_rad_s: f64, max_accel_err_ms2: f64) -> Self {
        Self {
            gravity_ms2,
            max_gyro_rad_s: (max_gyro_rad_s.is_finite() && max_gyro_rad_s > 0.0)
                .then_some(max_gyro_rad_s),
            max_accel_err_ms2: (max_accel_err_ms2.is_finite() && max_accel_err_ms2 > 0.0)
                .then_some(max_accel_err_ms2),
            min_calm_ns: 0,
            window_max_gyro: 0.0,
            window_max_accel_err: 0.0,
            require_calm_span: false,
            calm_since_ns: None,
            last_t_ns: None,
            seen: false,
        }
    }

    /// After any motion/shock sample or [`Self::reset`], require at least `min_calm_ns` of
    /// continuous calm IMU samples (via [`Self::observe_at`]) before allowing initialization.
    pub fn with_min_calm_ns(mut self, min_calm_ns: i64) -> Self {
        self.min_calm_ns = min_calm_ns.max(0);
        self
    }

    fn is_sample_over_limit(&self, gyro_norm: f64, accel_err: f64) -> bool {
        self.max_gyro_rad_s.is_some_and(|limit| gyro_norm > limit)
            || self
                .max_accel_err_ms2
                .is_some_and(|limit| accel_err > limit)
    }

    /// Record one IMU sample (gyro in rad/s, accel in m/s^2) into the current inter-frame window.
    pub fn observe(&mut self, gyro: [f64; 3], accel: [f64; 3]) {
        self.seen = true;
        let gyro_norm = Vector3::from(gyro).norm();
        let accel_err = (Vector3::from(accel).norm() - self.gravity_ms2).abs();
        self.window_max_gyro = self.window_max_gyro.max(gyro_norm);
        self.window_max_accel_err = self.window_max_accel_err.max(accel_err);
        if self.is_sample_over_limit(gyro_norm, accel_err) {
            self.require_calm_span = true;
            self.calm_since_ns = None;
        }
    }

    /// Record one timestamped IMU sample, also updating the sustained stillness span.
    pub fn observe_at(&mut self, t_ns: i64, gyro: [f64; 3], accel: [f64; 3]) {
        self.seen = true;
        self.last_t_ns = Some(t_ns);
        let gyro_norm = Vector3::from(gyro).norm();
        let accel_err = (Vector3::from(accel).norm() - self.gravity_ms2).abs();
        self.window_max_gyro = self.window_max_gyro.max(gyro_norm);
        self.window_max_accel_err = self.window_max_accel_err.max(accel_err);
        if self.is_sample_over_limit(gyro_norm, accel_err) {
            self.require_calm_span = true;
            self.calm_since_ns = None;
        } else {
            self.calm_since_ns.get_or_insert(t_ns);
        }
    }

    fn reset_window(&mut self) {
        self.window_max_gyro = 0.0;
        self.window_max_accel_err = 0.0;
        self.seen = false;
    }

    /// Clear both the inter-frame window and any sustained stillness span, arming the post-reset
    /// calm-span requirement so re-initialization waits until motion settles.
    pub fn reset(&mut self) {
        self.reset_window();
        self.require_calm_span = true;
        self.calm_since_ns = None;
        self.last_t_ns = None;
    }

    /// Whether at least one stillness threshold is enabled.
    pub fn is_enabled(&self) -> bool {
        self.max_gyro_rad_s.is_some() || self.max_accel_err_ms2.is_some()
    }

    /// Whether initialization must be deferred (either an IMU sample in the current inter-frame
    /// window exceeded the stillness limits, or post-motion/post-reset stillness is shorter than
    /// `min_calm_ns`). Always resets the inter-frame window for the next frame.
    pub fn blocks(&mut self) -> bool {
        let enabled = self.is_enabled();
        let window_blocked = self.seen
            && self.is_sample_over_limit(self.window_max_gyro, self.window_max_accel_err);
        let span_blocked = enabled
            && self.require_calm_span
            && self.min_calm_ns > 0
            && match (self.calm_since_ns, self.last_t_ns) {
                (Some(since), Some(now)) => now.saturating_sub(since) < self.min_calm_ns,
                _ => true,
            };
        self.reset_window();
        window_blocked || span_blocked
    }
}

pub struct GuardedVio<S: Scalar> {
    vio: Vio<S>,
    policy: GuardPolicy,
    error_policy: ErrorPolicy,
    init_gate: Option<InitGate>,
    last_pose: Option<VioPose>,
    pub stats: TrackStats,
}

impl<S: Scalar> GuardedVio<S> {
    pub fn new(vio: Vio<S>, limits: Option<DivergenceLimits>, stats: TrackStats) -> Self {
        let policy = match limits {
            Some(limits) => GuardPolicy::Divergence(Box::new(RigRecovery::with_limits(limits))),
            None => GuardPolicy::None,
        };
        Self::with_policy(vio, policy, stats)
    }

    pub fn with_policy(vio: Vio<S>, policy: GuardPolicy, stats: TrackStats) -> Self {
        Self {
            vio,
            policy,
            error_policy: ErrorPolicy::CountAndContinue,
            init_gate: None,
            last_pose: None,
            stats,
        }
    }

    /// The live apps' guard: [`GuardPolicy::for_rig`] from the [`Vio`]'s own config and camera
    /// count, a 600-sample stats window, and [`ErrorPolicy::Propagate`].
    pub fn for_rig(vio: Vio<S>) -> Self {
        let policy =
            GuardPolicy::for_rig(vio.frontend().config(), vio.calibration().camera_count());
        Self::with_policy(vio, policy, TrackStats::new(600, 0))
            .with_error_policy(ErrorPolicy::Propagate)
    }

    /// Select whether tracking/flush errors are counted and swallowed or propagated to the caller.
    pub fn with_error_policy(mut self, error_policy: ErrorPolicy) -> Self {
        self.error_policy = error_policy;
        self
    }

    /// Replace the stats accumulator (e.g. for custom window capacity or GPU warmup frames).
    pub fn with_stats(mut self, stats: TrackStats) -> Self {
        self.stats = stats;
        self
    }

    /// Attach an optional calm-IMU gate that defers initialization until the rig is still.
    /// When at least one stillness threshold is active, also enables calm-window gravity
    /// averaging and initial roll/pitch + accel-bias priors on the underlying [`Vio`].
    pub fn with_init_gate(mut self, gate: InitGate) -> Self {
        if gate.is_enabled() {
            self.vio.enable_calm_init();
        }
        self.init_gate = Some(gate);
        self
    }

    pub fn vio(&self) -> &Vio<S> {
        &self.vio
    }

    pub fn vio_mut(&mut self) -> &mut Vio<S> {
        &mut self.vio
    }

    pub fn last_pose(&self) -> Option<&VioPose> {
        self.last_pose.as_ref()
    }

    /// Rigid transform from the active local [`Vio`] world frame into the continuous published
    /// world frame (identity until a recovery policy re-anchors after a reset).
    pub fn world_from_local(&self) -> Se3<f64> {
        self.policy.world_from_local()
    }

    /// Explicitly restart the underlying [`Vio`] (e.g. after a timestamp gap or caller-side failure)
    /// without counting an extra input frame.
    pub fn reset(&mut self) -> Result<(), VioError> {
        self.vio.reset()?;
        self.last_pose = None;
        if let Some(gate) = &mut self.init_gate {
            gate.reset();
        }
        self.policy.on_external_reset();
        self.stats.resets += 1;
        self.stats.segment = DriftStats::default();
        Ok(())
    }

    /// Feed an IMU sample into the optional [`InitGate`] when the caller pushes to [`Vio`] separately.
    pub fn observe_imu(&mut self, gyro: [f64; 3], accel: [f64; 3]) {
        if let Some(gate) = &mut self.init_gate {
            gate.observe(gyro, accel);
        }
    }

    /// Feed a timestamped IMU sample into the optional [`InitGate`] (for sustained stillness spans).
    pub fn observe_imu_at(&mut self, t_ns: i64, gyro: [f64; 3], accel: [f64; 3]) {
        if let Some(gate) = &mut self.init_gate {
            gate.observe_at(t_ns, gyro, accel);
        }
    }

    /// Push one IMU sample to the underlying [`Vio`], observing it in any [`InitGate`] and
    /// recovery state when accepted.
    pub fn push_imu(
        &mut self,
        t_ns: i64,
        gyro: [f64; 3],
        accel: [f64; 3],
    ) -> Result<(), VioError> {
        self.vio.push_imu(t_ns, gyro, accel)?;
        self.observe_imu_at(t_ns, gyro, accel);
        self.policy.push_imu(t_ns, gyro, accel);
        Ok(())
    }

    /// Track one frameset under the configured guard and error policy.
    pub fn track(&mut self, t_ns: i64, images: &[ImageView<'_>]) -> Result<Step, VioError> {
        self.track_frameset(&Frameset::new(t_ns, images))
    }

    /// Track one frameset with per-frame camera-to-IMU extrinsics (`T_i_c`, one per camera).
    pub fn track_with_extrinsics(
        &mut self,
        t_ns: i64,
        images: &[ImageView<'_>],
        t_i_c: &[Se3<f64>],
    ) -> Result<Step, VioError> {
        self.track_frameset(&Frameset::new(t_ns, images).with_extrinsics(t_i_c))
    }

    /// Track a [`Frameset`] (optionally carrying per-frame extrinsics) under the optional
    /// [`InitGate`] and guard policy.
    pub fn track_frameset(&mut self, frame: &Frameset<'_, '_>) -> Result<Step, VioError> {
        self.track_frameset_with_lookahead(frame, None)
    }

    /// Track a [`Frameset`] with an optional lookahead [`Frameset`] hint under the optional
    /// [`InitGate`] and guard policy.
    pub fn track_frameset_with_lookahead(
        &mut self,
        frame: &Frameset<'_, '_>,
        lookahead: Option<&Frameset<'_, '_>>,
    ) -> Result<Step, VioError> {
        // Always drain the inter-frame window so a post-reset check only sees fresh samples.
        let init_blocked = self.init_gate.as_mut().is_some_and(InitGate::blocks);
        if !self.vio.estimator().is_initialized() && init_blocked {
            if self.vio.pending_t_ns().is_some() {
                // Drop any pre-init lagged frame so a shock cannot bridge a large timestamp gap.
                self.vio.reset()?;
            }
            self.stats.record_init_deferred();
            return Ok(Step::Tracked(Tracked {
                t_ns: frame.t_ns,
                status: Some(VioStatus::NeedMoreImu),
                ..Default::default()
            }));
        }
        let started = Instant::now();
        let result = self.vio.track_frameset(*frame, lookahead.copied());
        let track_ms = started.elapsed().as_secs_f64() * 1e3;
        match result {
            Err(error) => self.track_error(frame.t_ns, track_ms, error),
            Ok(result) => self.finish_result(result, track_ms),
        }
    }

    /// Drain the pending frameset at stream end or stop (when `port.frontend_lag` is enabled),
    /// applying the same guard and stats recording as [`Self::track_frameset`].
    pub fn flush(&mut self) -> Result<Option<Step>, VioError> {
        let started = Instant::now();
        let result = self.vio.flush();
        let track_ms = started.elapsed().as_secs_f64() * 1e3;
        match result {
            Err(error) => {
                self.handle_error("flush", error)?;
                self.stats.errors += 1;
                Ok(None)
            }
            Ok(None) => Ok(None),
            Ok(Some(result)) => self.finish_result(result, track_ms).map(Some),
        }
    }

    fn track_error(&mut self, t_ns: i64, track_ms: f64, error: VioError) -> Result<Step, VioError> {
        self.handle_error("track", error)?;
        let step = Tracked {
            t_ns,
            track_ms,
            num_kpts: self.frontend_kpts(),
            ..Default::default()
        };
        self.stats.record(&step);
        Ok(Step::Tracked(step))
    }

    /// `Propagate` counts and returns the error; `CountAndContinue` logs the first five and
    /// leaves the count to the caller.
    fn handle_error(&mut self, stage: &str, error: VioError) -> Result<(), VioError> {
        if self.error_policy == ErrorPolicy::Propagate {
            self.stats.errors += 1;
            return Err(error);
        }
        if self.stats.errors < 5 {
            log::warn!("slam-rs: {stage} error #{}: {error}", self.stats.errors + 1);
        }
        Ok(())
    }

    fn finish_result(&mut self, mut result: VioResult, track_ms: f64) -> Result<Step, VioError> {
        let (visually_supported, opt_started) = self
            .vio
            .last_stats()
            .map_or((false, false), |s| (s.visually_supported, s.opt_started));
        if let Some(reason) = self.guard_result(&mut result, visually_supported, opt_started) {
            self.stats.record_reset();
            log::warn!(
                "slam-rs: divergence guard #{} at frame {} ({reason}): resetting the estimator",
                self.stats.resets,
                self.stats.frames_in
            );
            self.vio.reset()?;
            if let Some(gate) = &mut self.init_gate {
                gate.reset();
            }
            return Ok(Step::Reset {
                t_ns: result.t_ns,
                reason,
            });
        }
        let last_stats = self.vio.last_stats();
        let step = Tracked {
            t_ns: result.t_ns,
            status: Some(result.status),
            pose: result.pose,
            speed_mps: result
                .pose
                .map_or(0.0, |pose| Vector3::from(pose.velocity).norm()),
            track_ms,
            num_landmarks: last_stats.map_or(0, |stats| stats.num_landmarks),
            num_kpts: self.frontend_kpts(),
            visually_supported,
            took_keyframe: last_stats.is_some_and(|stats| stats.took_keyframe),
            keyframe_deferred: last_stats.is_some_and(|stats| stats.keyframe_deferred),
            opt_started,
            connected_obs: last_stats.map_or(0, |stats| stats.connected.iter().sum()),
        };
        self.stats.record(&step);
        Ok(Step::Tracked(step))
    }

    fn frontend_kpts(&self) -> usize {
        self.vio
            .frontend()
            .frame()
            .cameras
            .first()
            .map_or(0, |c| c.ids.len())
    }

    fn guard_result(
        &mut self,
        result: &mut VioResult,
        visually_supported: bool,
        opt_started: bool,
    ) -> Option<Divergence> {
        let reason = self.policy.inspect(result, visually_supported, opt_started);
        if matches!(self.policy, GuardPolicy::None) {
            if let Some(pose) = result.pose {
                self.last_pose = Some(pose);
            }
        } else {
            self.last_pose = result.pose;
        }
        reason
    }

    #[cfg(test)]
    fn guard(&mut self, pose: VioPose) -> Option<Divergence> {
        let mut result = VioResult {
            t_ns: 0,
            status: VioStatus::Tracking,
            pose: Some(pose),
        };
        self.guard_result(&mut result, true, true)
    }
}

pub struct ImuQueue<T> {
    buf: Mutex<VecDeque<T>>,
    ready: Condvar,
    capacity: usize,
}

impl<T> ImuQueue<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: Mutex::new(VecDeque::with_capacity(capacity.min(4096))),
            ready: Condvar::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&self, sample: T) {
        let mut buf = self.buf.lock().unwrap_or_else(PoisonError::into_inner);
        if buf.len() == self.capacity {
            buf.pop_front();
        }
        buf.push_back(sample);
        self.ready.notify_one();
    }

    fn drain_while<C>(
        &self,
        ctx: &mut C,
        timeout: Duration,
        mut is_covered: impl FnMut(&C) -> bool,
        mut feed: impl FnMut(&mut C, T),
    ) -> bool {
        let deadline = Instant::now() + timeout;
        let mut buf = self.buf.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            while !is_covered(ctx) {
                let Some(sample) = buf.pop_front() else { break };
                feed(ctx, sample);
            }
            if is_covered(ctx) {
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            buf = self
                .ready
                .wait_timeout(buf, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Feed queued samples to `vio` until [`Vio::imu_covers_frame`] holds or `timeout` elapses.
    pub fn feed_until_covers<S: Scalar>(
        &self,
        vio: &mut Vio<S>,
        t_ns: i64,
        timeout: Duration,
        feed: impl FnMut(&mut Vio<S>, T),
    ) -> bool {
        self.drain_while(vio, timeout, |v| v.imu_covers_frame(t_ns), feed)
    }

    /// Feed queued samples to `vio` until [`Vio::imu_covers_frame`] holds or `timeout` elapses.
    pub fn feed_guarded_until_covers<S: Scalar>(
        &self,
        vio: &mut GuardedVio<S>,
        t_ns: i64,
        timeout: Duration,
        feed: impl FnMut(&mut GuardedVio<S>, T),
    ) -> bool {
        self.drain_while(vio, timeout, |v| v.vio().imu_covers_frame(t_ns), feed)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    use super::*;

    pub(super) fn step(t_ns: i64, status: Option<VioStatus>, x: f64, track_ms: f64) -> Tracked {
        let pose = (status == Some(VioStatus::Tracking)).then_some(VioPose {
            world_from_rig: [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            velocity: [0.0; 3],
            gyro_bias: [0.0; 3],
            accel_bias: [0.0; 3],
        });
        Tracked {
            t_ns,
            status,
            pose,
            track_ms,
            num_landmarks: 10,
            num_kpts: 20,
            visually_supported: status == Some(VioStatus::Tracking),
            opt_started: status == Some(VioStatus::Tracking),
            ..Default::default()
        }
    }

    const MSDMI_CONFIG: &str = include_str!("../../../configs/msdmi_config.json");
    const MSDMI_CALIB: &str = include_str!("../tests/fixtures/msdmi_calib.json");
    const MONO_PHONE_CONFIG: &str = include_str!("../../../configs/mono_phone_config.json");

    fn build_vio(config: &str, mono: bool) -> Result<Vio<f32>, Box<dyn std::error::Error>> {
        let mut calib = crate::calib::Calibration::<f64>::from_json_str(MSDMI_CALIB)?;
        if mono {
            calib.t_i_c.truncate(1);
            calib.resolution.truncate(1);
            calib.intrinsics.truncate(1);
            calib.readout_s.truncate(1);
        }
        Ok(Vio::new(
            crate::config::VioConfig::from_json_str(config)?,
            calib,
            crate::frontend::flow::FrontendOptions {
                threads: 1,
                ..Default::default()
            },
        )?)
    }

    fn guarded(
        limits: Option<DivergenceLimits>,
    ) -> Result<GuardedVio<f32>, Box<dyn std::error::Error>> {
        Ok(GuardedVio::new(
            build_vio(MSDMI_CONFIG, false)?,
            limits,
            TrackStats::new(16, 0),
        ))
    }

    #[test]
    fn the_guard_rejects_a_jump_and_compares_nothing_across_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let at = |x: f64| {
            step(0, Some(VioStatus::Tracking), x, 0.0)
                .pose
                .expect("pose")
        };
        let (p0, p1, p2) = (at(0.0), at(0.1), at(5.0));
        let mut vio = guarded(Some(DivergenceLimits::default()))?;
        assert_eq!((vio.guard(p0), vio.guard(p1)), (None, None));
        assert!(matches!(vio.guard(p2), Some(Divergence::Jump(_))));
        assert!(vio.last_pose().is_none());
        assert_eq!(vio.guard(p2), None);
        let mut unguarded = guarded(None)?;
        assert_eq!((unguarded.guard(p0), unguarded.guard(p2)), (None, None));
        Ok(())
    }

    #[test]
    fn a_frameset_without_imu_is_counted_not_guarded() -> Result<(), Box<dyn std::error::Error>> {
        let mut vio = guarded(Some(DivergenceLimits::default()))?;
        let blank = vec![0u8; 960 * 960];
        let view = ImageView {
            width: 960,
            height: 960,
            stride: 960,
            data: &blank,
        };
        let Step::Tracked(tracked) = vio.track(1_000, &[view, view])? else {
            panic!("no pose, nothing to guard");
        };
        assert_eq!(
            (tracked.status, tracked.pose),
            (Some(VioStatus::NeedMoreImu), None)
        );
        let short = ImageView {
            data: &blank[..10],
            ..view
        };
        assert!(matches!(
            vio.track(2_000, &[short, short])?,
            Step::Tracked(Tracked { status: None, .. })
        ));
        let s = vio.stats.summary();
        assert_eq!((s.frames_in, s.initializing, s.errors), (2, 1, 1));
        Ok(())
    }

    #[test]
    fn the_queue_covers_a_frame_of_a_mono_inertial_start_and_times_out_otherwise()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut vio = build_vio(MONO_PHONE_CONFIG, true)?;
        assert!(vio.bootstrap_report().is_some());
        let queue = ImuQueue::new(64);
        for k in 0..=10 {
            queue.push(k * 5_000_000_i64);
        }
        let frame_t_ns = 20_000_000;
        let mut refused = Vec::new();
        let covered = queue.feed_until_covers(
            &mut vio,
            frame_t_ns,
            Duration::from_millis(50),
            |vio, t_ns| {
                if let Err(e) = vio.push_imu(t_ns, [0.0; 3], [0.0, 0.0, 9.81]) {
                    refused.push(e);
                }
            },
        );
        assert!(refused.is_empty(), "{refused:?}");
        assert!(covered && !vio.estimator().imu_covers_frame(frame_t_ns));
        assert!(vio.last_imu_t_ns().is_some_and(|t| t > frame_t_ns));
        let left = queue.buf.lock().map_or(0, |buf| buf.len());
        assert!((1..11).contains(&left), "{left} samples left");

        let mut vio2 = build_vio(MONO_PHONE_CONFIG, true)?;
        let q2 = ImuQueue::<i64>::new(4);
        q2.push(0);
        assert!(!q2.feed_until_covers(
            &mut vio2,
            frame_t_ns,
            Duration::from_millis(5),
            |vio, t_ns| {
                let _ = vio.push_imu(t_ns, [0.0; 3], [0.0, 0.0, 9.81]);
            }
        ));
        Ok(())
    }

    #[test]
    fn init_gate_blocks_on_window_peak_and_resets_each_frame() {
        let mut gate = InitGate::new(9.81, 1.0, 1.0);
        assert!(!gate.blocks());
        gate.observe([0.1, 0.0, 0.0], [0.0, 0.0, 9.81]);
        assert!(!gate.blocks());
        // A trailing calm sample must not mask an earlier shock in the same inter-frame window.
        gate.observe([1.5, 0.0, 0.0], [0.0, 0.0, 9.81]);
        gate.observe([0.0, 0.0, 0.0], [0.0, 0.0, 9.81]);
        assert!(gate.blocks());
        gate.observe([0.0, 0.0, 0.0], [0.0, 0.0, 9.81]);
        assert!(!gate.blocks());
        gate.observe([0.0, 0.0, 0.0], [0.0, 0.0, 11.5]);
        assert!(gate.blocks());
        let mut disabled = InitGate::new(9.81, 0.0, 0.0);
        disabled.observe([10.0, 0.0, 0.0], [0.0, 0.0, 30.0]);
        assert!(!disabled.blocks());
    }

    #[test]
    fn init_gate_requires_sustained_calm_span_and_resets_on_shock() {
        let mut gate = InitGate::new(9.81, 1.0, 1.0).with_min_calm_ns(250_000_000);
        // Calm startup with no prior motion opens immediately (no startup delay).
        gate.observe_at(0, [0.0; 3], [0.0, 0.0, 9.81]);
        assert!(!gate.blocks());
        // Mid-maneuver shock arms the sustained stillness requirement.
        gate.observe_at(110_000_000, [2.0, 0.0, 0.0], [0.0, 0.0, 9.81]);
        assert!(gate.blocks());
        // 200 ms calm after shock -> still blocked.
        for i in 12..=32 {
            gate.observe_at(i * 10_000_000, [0.0; 3], [0.0, 0.0, 9.81]);
        }
        assert!(gate.blocks());
        // Reaches >= 250 ms continuous calm (120 ms ..= 370 ms = 250 ms) -> opens.
        for i in 33..=37 {
            gate.observe_at(i * 10_000_000, [0.0; 3], [0.0, 0.0, 9.81]);
        }
        assert!(!gate.blocks());
        // Explicit reset (after divergence/visual-loss reset) also requires a fresh calm span.
        gate.reset();
        gate.observe_at(380_000_000, [0.0; 3], [0.0, 0.0, 9.81]);
        assert!(gate.blocks());
    }

    #[test]
    fn guarded_vio_defers_init_and_tracks_frameset_with_extrinsics()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut vio = guarded(Some(DivergenceLimits::default()))?
            .with_init_gate(InitGate::new(9.81, 1.0, 1.0));
        let blank = vec![0u8; 960 * 960];
        let view = ImageView {
            width: 960,
            height: 960,
            stride: 960,
            data: &blank,
        };
        // Shock during first frame defers initialization without invoking Vio::track.
        vio.push_imu(500, [2.0, 0.0, 0.0], [0.0, 0.0, 9.81])?;
        let Step::Tracked(deferred) = vio.track_with_extrinsics(
            1_000,
            &[view, view],
            &[Se3::identity(), Se3::identity()],
        )?
        else {
            panic!("deferred init must not reset");
        };
        assert_eq!(deferred.status, Some(VioStatus::NeedMoreImu));
        assert_eq!(deferred.track_ms, 0.0);
        let s = vio.stats.summary();
        assert_eq!((s.frames_in, s.init_deferred, s.initializing), (1, 1, 0));
        assert!(s.track_ms.is_none());

        // Calm window reaches Vio::track_frameset; wrong extrinsic length counts as an error.
        vio.observe_imu([0.0; 3], [0.0, 0.0, 9.81]);
        let views = [view, view];
        let bad_ext = [Se3::identity()];
        let bad_frame = Frameset::new(2_000, &views).with_extrinsics(&bad_ext);
        assert!(matches!(
            vio.track_frameset(&bad_frame)?,
            Step::Tracked(Tracked { status: None, .. })
        ));
        let s = vio.stats.summary();
        assert_eq!((s.frames_in, s.init_deferred, s.errors), (2, 1, 1));
        Ok(())
    }

    #[test]
    fn guard_policy_mono_error_propagate_and_flush_work() -> Result<(), Box<dyn std::error::Error>>
    {
        let cfg = VioConfig::from_json_str(MONO_PHONE_CONFIG)?;
        assert!(matches!(GuardPolicy::for_rig(&cfg, 1), GuardPolicy::Mono(_)));
        assert!(matches!(
            GuardPolicy::for_rig(&cfg, 2),
            GuardPolicy::Divergence(_)
        ));

        let mut vio = GuardedVio::for_rig(build_vio(MONO_PHONE_CONFIG, true)?);
        assert!(matches!(vio.policy, GuardPolicy::Mono(_)));
        let q = ImuQueue::new(32);
        for k in 0..=8 {
            q.push(k * 5_000_000_i64);
        }
        assert!(q.feed_guarded_until_covers(
            &mut vio,
            20_000_000,
            Duration::from_millis(50),
            |g, t_ns| {
                let _ = g.push_imu(t_ns, [0.0; 3], [0.0, 0.0, 9.81]);
            }
        ));
        let bad = [0u8; 10];
        let short = ImageView {
            width: 960,
            height: 960,
            stride: 960,
            data: &bad,
        };
        assert!(vio.track(20_000_000, &[short]).is_err());
        assert_eq!(vio.stats.errors, 1);
        assert!(vio.flush()?.is_none());

        // Lagged mode: flush returns the pending frameset with its own timestamp.
        let mut lag_cfg = VioConfig::from_json_str(MSDMI_CONFIG)?;
        lag_cfg.port_frontend_lag = true;
        let calib = crate::calib::Calibration::<f64>::from_json_str(MSDMI_CALIB)?;
        let lag_vio = Vio::<f32>::new(
            lag_cfg,
            calib,
            crate::frontend::flow::FrontendOptions {
                threads: 1,
                ..Default::default()
            },
        )?;
        let mut guarded_lag = GuardedVio::new(
            lag_vio,
            Some(DivergenceLimits::default()),
            TrackStats::new(16, 0),
        )
        .with_error_policy(ErrorPolicy::Propagate);
        for k in 0..=20 {
            guarded_lag.push_imu(k * 5_000_000, [0.0; 3], [0.0, 0.0, 9.81])?;
        }
        let blank = vec![0u8; 960 * 960];
        let view = ImageView {
            width: 960,
            height: 960,
            stride: 960,
            data: &blank,
        };
        let Step::Tracked(first) = guarded_lag.track(10_000_000, &[view, view])? else {
            panic!("first lagged frame buffers");
        };
        assert_eq!((first.t_ns, first.status), (10_000_000, Some(VioStatus::Buffered)));
        let Step::Tracked(second) = guarded_lag.track(40_000_000, &[view, view])? else {
            panic!("second lagged frame emits first");
        };
        assert_eq!(
            second.t_ns, 10_000_000,
            "lagged track must report result.t_ns, not current frame.t_ns"
        );
        let Some(Step::Tracked(flushed)) = guarded_lag.flush()? else {
            panic!("flush emits the final lagged frame");
        };
        assert_eq!(flushed.t_ns, 40_000_000);
        assert!(guarded_lag.flush()?.is_none());
        Ok(())
    }
}
