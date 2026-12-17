//! Tracking for long-running tools: divergence guard around [`Vio::track`], bounded-memory stats, and IMU queue.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use kornia_staging_algebra::Scalar;
use nalgebra::Vector3;
use serde::Serialize;

use crate::lie::Se3;
use crate::replay::{DriftStats, DriftSummary, percentile};
use crate::{Divergence, DivergenceLimits, Frameset, ImageView, Vio, VioError, VioPose, VioStatus};

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Quantiles {
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Quantiles {
    pub fn of(samples: &[f64]) -> Option<Self> {
        let mut window = SampleWindow::new(samples.len());
        samples.iter().for_each(|&v| window.push(v));
        window.quantiles()
    }
}

/// Mean and max over the whole run; percentiles over the last `window` samples (constant memory).
#[derive(Debug, Clone)]
pub struct SampleWindow {
    recent: VecDeque<f64>,
    window: usize,
    count: u64,
    sum: f64,
    max: f64,
}

impl SampleWindow {
    pub fn new(window: usize) -> Self {
        Self {
            recent: VecDeque::with_capacity(window.min(4096)),
            window: window.max(1),
            count: 0,
            sum: 0.0,
            max: f64::NEG_INFINITY,
        }
    }

    pub fn push(&mut self, value: f64) {
        if self.recent.len() == self.window {
            self.recent.pop_front();
        }
        self.recent.push_back(value);
        self.count += 1;
        self.sum += value;
        self.max = self.max.max(value);
    }

    pub fn percentiles<const N: usize>(&self, qs: [f64; N]) -> [f64; N] {
        let mut sorted: Vec<f64> = self.recent.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        qs.map(|q| percentile(&sorted, q))
    }

    pub fn quantiles(&self) -> Option<Quantiles> {
        let [p50, p95, p99] = self.percentiles([0.5, 0.95, 0.99]);
        (self.count > 0).then(|| Quantiles {
            mean: self.sum / self.count as f64,
            p50,
            p95,
            p99,
            max: self.max,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Tracked {
    pub t_ns: i64,
    /// `None` when [`Vio::track`] returned an error.
    pub status: Option<VioStatus>,
    pub pose: Option<VioPose>,
    pub speed_mps: f64,
    pub track_ms: f64,
    pub num_landmarks: usize,
    pub num_kpts: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum Step {
    Tracked(Tracked),
    /// The guard reset the estimator: keypoint IDs and the world frame restart, and this frameset has no output.
    Reset(Divergence),
}

/// Calm-IMU gate that defers single-sample gravity VIO initialization during body shocks.
///
/// Tracks the worst gyro rate and accelerometer gravity error across all IMU samples since the
/// previous frame so a single calm sample between two footstep or handling shocks cannot open
/// the gate.
#[derive(Debug, Clone)]
pub struct InitGate {
    gravity_ms2: f64,
    max_gyro_rad_s: Option<f64>,
    max_accel_err_ms2: Option<f64>,
    window_max_gyro: f64,
    window_max_accel_err: f64,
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
            window_max_gyro: 0.0,
            window_max_accel_err: 0.0,
            seen: false,
        }
    }

    /// Record one IMU sample (gyro in rad/s, accel in m/s^2) into the current inter-frame window.
    pub fn observe(&mut self, gyro: [f64; 3], accel: [f64; 3]) {
        self.seen = true;
        let gyro_norm = Vector3::from(gyro).norm();
        let accel_err = (Vector3::from(accel).norm() - self.gravity_ms2).abs();
        self.window_max_gyro = self.window_max_gyro.max(gyro_norm);
        self.window_max_accel_err = self.window_max_accel_err.max(accel_err);
    }

    /// Whether any IMU sample since the previous frame exceeded the stillness limits; always
    /// resets the window for the next frame so a post-reset check only sees fresh samples.
    pub fn blocks(&mut self) -> bool {
        let blocked = self.seen
            && (self
                .max_gyro_rad_s
                .is_some_and(|limit| self.window_max_gyro > limit)
                || self
                    .max_accel_err_ms2
                    .is_some_and(|limit| self.window_max_accel_err > limit));
        self.window_max_gyro = 0.0;
        self.window_max_accel_err = 0.0;
        self.seen = false;
        blocked
    }
}

#[derive(Debug, Clone)]
pub struct TrackStats {
    pub frames_in: u64,
    pub tracked: u64,
    pub buffered: u64,
    pub initializing: u64,
    pub init_deferred: u64,
    pub no_features: u64,
    pub errors: u64,
    pub resets: u64,
    track_ms: SampleWindow,
    warmup_frames: u64,
    kpt_sum: u64,
    landmark_sum: u64,
    max_landmarks: usize,
    pub segment: DriftStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackSummary {
    pub frames_in: u64,
    pub tracked: u64,
    pub buffered: u64,
    pub initializing: u64,
    pub init_deferred: u64,
    pub no_features: u64,
    pub errors: u64,
    pub resets: u64,
    pub track_ms: Option<Quantiles>,
    pub mean_kpts: f64,
    pub mean_landmarks: f64,
    pub max_landmarks: usize,
    pub drift: DriftSummary,
}

impl TrackStats {
    /// `warmup_frames` are excluded from `track_ms` because they include one-time GPU kernel compilation.
    pub fn new(window: usize, warmup_frames: u64) -> Self {
        Self {
            frames_in: 0,
            tracked: 0,
            buffered: 0,
            initializing: 0,
            init_deferred: 0,
            no_features: 0,
            errors: 0,
            resets: 0,
            track_ms: SampleWindow::new(window),
            warmup_frames,
            kpt_sum: 0,
            landmark_sum: 0,
            max_landmarks: 0,
            segment: DriftStats::default(),
        }
    }

    pub fn record(&mut self, step: &Tracked) {
        self.frames_in += 1;
        if self.frames_in > self.warmup_frames {
            self.track_ms.push(step.track_ms);
        }
        match step.status {
            None => self.errors += 1,
            Some(VioStatus::Tracking) => self.tracked += 1,
            Some(VioStatus::Buffered) => self.buffered += 1,
            Some(VioStatus::NeedMoreImu) => self.initializing += 1,
            Some(VioStatus::NoVisualFeatures) => self.no_features += 1,
        }
        if let Some(pose) = &step.pose {
            self.segment.push(step.t_ns, &pose.world_from_rig);
        }
        self.kpt_sum += step.num_kpts as u64;
        self.landmark_sum += step.num_landmarks as u64;
        self.max_landmarks = self.max_landmarks.max(step.num_landmarks);
    }

    pub fn record_init_deferred(&mut self) {
        self.frames_in += 1;
        self.init_deferred += 1;
    }

    pub fn record_reset(&mut self) {
        self.frames_in += 1;
        self.resets += 1;
        self.segment = DriftStats::default();
    }

    pub fn summary(&self) -> TrackSummary {
        let per_frame = |sum: u64| {
            if self.frames_in > 0 {
                sum as f64 / self.frames_in as f64
            } else {
                0.0
            }
        };
        TrackSummary {
            frames_in: self.frames_in,
            tracked: self.tracked,
            buffered: self.buffered,
            initializing: self.initializing,
            init_deferred: self.init_deferred,
            no_features: self.no_features,
            errors: self.errors,
            resets: self.resets,
            track_ms: self.track_ms.quantiles(),
            mean_kpts: per_frame(self.kpt_sum),
            mean_landmarks: per_frame(self.landmark_sum),
            max_landmarks: self.max_landmarks,
            drift: self.segment.summary(),
        }
    }
}

pub struct GuardedVio<S: Scalar> {
    vio: Vio<S>,
    limits: Option<DivergenceLimits>,
    init_gate: Option<InitGate>,
    last_pose: Option<VioPose>,
    pub stats: TrackStats,
}

impl<S: Scalar> GuardedVio<S> {
    pub fn new(vio: Vio<S>, limits: Option<DivergenceLimits>, stats: TrackStats) -> Self {
        Self {
            vio,
            limits,
            init_gate: None,
            last_pose: None,
            stats,
        }
    }

    /// Attach an optional calm-IMU gate that defers initialization until the rig is still.
    pub fn with_init_gate(mut self, gate: InitGate) -> Self {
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

    /// Feed an IMU sample into the optional [`InitGate`] when the caller pushes to [`Vio`] separately.
    pub fn observe_imu(&mut self, gyro: [f64; 3], accel: [f64; 3]) {
        if let Some(gate) = &mut self.init_gate {
            gate.observe(gyro, accel);
        }
    }

    /// Push one IMU sample to the underlying [`Vio`] and observe it in the optional [`InitGate`].
    pub fn push_imu(
        &mut self,
        t_ns: i64,
        gyro: [f64; 3],
        accel: [f64; 3],
    ) -> Result<(), VioError> {
        self.observe_imu(gyro, accel);
        self.vio.push_imu(t_ns, gyro, accel)
    }

    /// Track one frameset; a [`Vio::track`] error is counted and returned with `status: None` so the caller keeps going.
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
    /// [`InitGate`] and divergence guard.
    pub fn track_frameset(&mut self, frame: &Frameset<'_, '_>) -> Result<Step, VioError> {
        // Always drain the inter-frame window so a post-reset check only sees fresh samples.
        let init_blocked = self.init_gate.as_mut().is_some_and(InitGate::blocks);
        if !self.vio.estimator().is_initialized() && init_blocked {
            self.stats.record_init_deferred();
            return Ok(Step::Tracked(Tracked {
                t_ns: frame.t_ns,
                status: Some(VioStatus::NeedMoreImu),
                pose: None,
                speed_mps: 0.0,
                track_ms: 0.0,
                num_landmarks: 0,
                num_kpts: 0,
            }));
        }
        let started = Instant::now();
        let result = self.vio.track_frameset(*frame, None);
        let track_ms = started.elapsed().as_secs_f64() * 1e3;
        let mut step = Tracked {
            t_ns: frame.t_ns,
            status: None,
            pose: None,
            speed_mps: 0.0,
            track_ms,
            num_landmarks: 0,
            num_kpts: self
                .vio
                .frontend()
                .frame()
                .cameras
                .first()
                .map_or(0, |c| c.ids.len()),
        };
        match result {
            Err(error) => {
                if self.stats.errors < 5 {
                    log::warn!("slam-rs: track error #{}: {error}", self.stats.errors + 1);
                }
            }
            Ok(result) => {
                step.status = Some(result.status);
                if let Some(pose) = result.pose {
                    if let Some(reason) = self.guard(pose) {
                        self.stats.record_reset();
                        log::warn!(
                            "slam-rs: divergence guard #{} at frame {} ({reason}): resetting the estimator",
                            self.stats.resets,
                            self.stats.frames_in
                        );
                        self.vio.reset()?;
                        return Ok(Step::Reset(reason));
                    }
                    step.speed_mps = Vector3::from(pose.velocity).norm();
                    step.pose = Some(pose);
                }
                step.num_landmarks = self.vio.last_stats().map_or(0, |stats| stats.num_landmarks);
            }
        }
        self.stats.record(&step);
        Ok(Step::Tracked(step))
    }

    fn guard(&mut self, pose: VioPose) -> Option<Divergence> {
        let reason = self
            .limits
            .as_ref()
            .and_then(|limits| pose.divergence(self.last_pose.as_ref(), limits));
        // Clear last_pose on divergence so the jump check never compares across a reset.
        self.last_pose = reason.is_none().then_some(pose);
        reason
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

    /// Feed queued samples to `vio` until [`Vio::imu_covers_frame`] holds or `timeout` elapses.
    pub fn feed_until_covers<S: Scalar>(
        &self,
        vio: &mut Vio<S>,
        t_ns: i64,
        timeout: Duration,
        mut feed: impl FnMut(&mut Vio<S>, T),
    ) -> bool {
        let deadline = Instant::now() + timeout;
        let mut buf = self.buf.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            while !vio.imu_covers_frame(t_ns) {
                let Some(sample) = buf.pop_front() else { break };
                feed(vio, sample);
            }
            if vio.imu_covers_frame(t_ns) {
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
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    use super::*;

    fn step(t_ns: i64, status: Option<VioStatus>, x: f64, track_ms: f64) -> Tracked {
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
            speed_mps: 0.0,
            track_ms,
            num_landmarks: 10,
            num_kpts: 20,
        }
    }

    #[test]
    fn quantiles_and_window_keep_run_mean_max_and_recent_percentiles() {
        let q = Quantiles::of(&[9.0, 2.0, 20.0, 3.0]).expect("non-empty");
        assert_eq!((q.p50, q.p95, q.max), (9.0, 20.0, 20.0));
        assert!((q.mean - 8.5).abs() < 1e-12);
        assert_eq!(Quantiles::of(&[]), None);

        let mut window = SampleWindow::new(4);
        for v in [100.0, 1.0, 2.0, 3.0, 4.0] {
            window.push(v);
        }
        assert_eq!(window.percentiles([0.0, 0.5, 1.0]), [1.0, 3.0, 4.0]);
        let q = window.quantiles().expect("non-empty");
        assert_eq!((q.mean, q.max), (22.0, 100.0));
        assert!(SampleWindow::new(4).percentiles([0.5])[0].is_nan());
    }

    #[test]
    fn stats_count_statuses_skip_warmup_and_reset_drift() {
        let mut stats = TrackStats::new(3, 1);
        stats.record(&step(0, Some(VioStatus::NeedMoreImu), 0.0, 500.0));
        stats.record(&step(1, Some(VioStatus::Tracking), 0.0, 100.0));
        stats.record(&step(2, None, 0.0, 1.0));
        for t in 3..6 {
            stats.record(&step(t, Some(VioStatus::Tracking), 0.0, 2.0));
        }
        let s = stats.summary();
        assert_eq!(
            (s.frames_in, s.tracked, s.initializing, s.errors),
            (6, 4, 1, 1)
        );
        let ms = s.track_ms.expect("timed frames");
        assert_eq!((ms.p50, ms.max), (2.0, 100.0));
        assert!((ms.mean - 107.0 / 5.0).abs() < 1e-12);
        assert!((s.mean_landmarks - 10.0).abs() < 1e-12);

        let mut drift = TrackStats::new(16, 0);
        drift.record(&step(0, Some(VioStatus::Tracking), 0.0, 1.0));
        drift.record(&step(60_000_000_000, Some(VioStatus::Tracking), 0.5, 1.0));
        assert!((drift.summary().drift.endpoint_drift_m - 0.5).abs() < 1e-12);
        drift.record_reset();
        drift.record(&step(61_000_000_000, Some(VioStatus::Tracking), 7.0, 1.0));
        drift.record(&step(62_000_000_000, Some(VioStatus::Tracking), 7.1, 1.0));
        let ds = drift.summary();
        assert_eq!((ds.resets, ds.frames_in), (1, 5));
        assert!((ds.drift.endpoint_drift_m - 0.1).abs() < 1e-9);
        assert!((ds.drift.duration_s - 1.0).abs() < 1e-12);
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
}
