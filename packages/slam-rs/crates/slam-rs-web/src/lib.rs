//! A host-agnostic session over [`slam_rs::Vio`] and its wasm-bindgen face.
//!
//! The [`Session`] is plain Rust so a native replay binary and the browser run
//! the same calls. Frames are gray8, one per camera, concatenated in camera
//! order, every camera `w x h` with a tight stride.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use slam_rs::calib::Calibration;
use slam_rs::camera::SlamCamera;
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::{ImageView, Vio, VioResult, VioStatus};
use std::collections::{HashMap, VecDeque};

pub mod guard;
pub mod sync;

/// Frames the session holds while the IMU has not reached their (shifted)
/// time: at most this many, the oldest is dropped beyond it. Two frame
/// periods at 60 fps cover a 25-35 ms camera-IMU offset.
const MAX_QUEUED_FRAMES: usize = 4;
/// Re-run the time-offset search every this many accepted frames.
const SYNC_EVERY_FRAMES: usize = 15;
/// Accept an offset estimate only when visual and gyroscope rotations agree
/// this well (normalized correlation). Visloc-rs reads 0.96-0.99 on solid
/// estimates; below 0.9 the image motion is not rotation-dominated enough.
const SYNC_MIN_CORRELATION: f64 = 0.9;
/// Apply a correction only when it is at least this big: below it the
/// estimate's own spread (a few ms on hand-held motion) dominates.
const SYNC_MIN_STEP_MS: f64 = 4.0;
/// After the first correction (which removes the untold offset, up to tens
/// of ms), later estimates scatter by a few ms around the truth and full
/// steps hunt (MGO07 B: +9.0 then -4.8 ms). Later steps apply this fraction
/// of the estimate: a first-order filter whose time constant is two
/// estimates (about 1 s at 30 fps); a constant residual still converges.
const SYNC_LATER_GAIN: f64 = 0.5;
/// Rotation rate (rad/s RMS) below which the search is not trusted.
const SYNC_MIN_RATE_RAD_S: f64 = 0.15;
/// The session records its input from the start until the first offset
/// correction, so that correction can restart the VIO and replay the start
/// with the right offset (a wrong offset during the first seconds corrupts
/// the IMU-derived scale on fast motion). Recording stops after this many
/// frames: 8 s at 30 fps, 4 s at 60 fps, 74 MB of 480x640 gray.
const MAX_HISTORY_FRAMES: usize = 240;
/// Only a correction at least this big triggers the replay; smaller ones are
/// applied going forward.
const REPLAY_MIN_STEP_MS: f64 = 8.0;
/// A start-up replay re-tracks at most this many recorded frames per
/// `push_frame` call (plus nothing else), so no call blocks for long: about
/// 3 x 2.5 ms native and 3 x 7-10 ms in wasm, under the 50 ms budget. The
/// backlog shrinks by two frames per call (240 frames: 120 calls).
const REPLAY_FRAMES_PER_CALL: usize = 3;

/// Status codes of the flat state (index 0). 0-3 are [`VioStatus`]; 4-6 come
/// from the one-camera guard ([`guard`]).
pub const STATUS_WAITING_FOR_STILL: f64 = 4.0;
/// The estimator tracks, but one camera has not yet seen the translation that
/// makes the scale observable (the pose is filled in, untrusted).
pub const STATUS_INITIALIZING: f64 = 5.0;
/// A start-up replay is catching up on recorded frames; the pose (filled in)
/// belongs to the older frame named at index 1.
pub const STATUS_REPLAYING: f64 = 6.0;

/// One-camera start gate and watchdog state (see [`guard`]).
#[derive(Default)]
struct Guard {
    imu: guard::ImuRing,
    /// The estimator passed the gate and gets frames.
    running: bool,
    /// IMU time the gate started waiting.
    waiting_since_ns: Option<i64>,
    moving_start: bool,
    /// Non-still IMU time over the processed frames since the start.
    motion_ns: i64,
    last_frame_t_ns: Option<i64>,
    ever_tracking: bool,
    unsupported_since_ns: Option<i64>,
    last_pose: Option<(i64, [f64; 3])>,
    /// First processed frame time of this run (IMU clock).
    started_ns: Option<i64>,
    restarts: u32,
    last_reason: Option<guard::RestartReason>,
    /// Zero-velocity hold: the reported position while the IMU is quiet.
    hold: Option<[f64; 3]>,
    /// Estimator drift removed from reported positions (accumulated holds).
    drift: [f64; 3],
    /// Recent estimates for the metric-scale fit (moving start).
    poses: VecDeque<guard::PoseSample>,
    /// The scale fit has passed without a failure since then.
    scale_ok_since: Option<i64>,
    /// The moving start's scale was validated (latched for this run).
    scale_valid: bool,
    /// The moving start may also be promoted after the fixed probation.
    probation_ok: bool,
    /// Last frame time whose IMU window held a shock.
    last_shock_ns: Option<i64>,
}

/// Inputs recorded for the start-up replay.
#[derive(Default)]
struct History {
    imu: Vec<(i64, [f64; 3], [f64; 3])>,
    frames: Vec<(i64, Vec<u8>)>,
}

/// Length of the flat state [`Session::push_frame`] returns.
pub const STATE_LEN: usize = 18;

/// One VIO run: configuration, calibration and the estimator.
pub struct Session {
    vio: Vio<f32>,
    cameras: usize,
    /// Online camera-IMU time offset (`port.online_time_sync`): the sync, the
    /// camera it unprojects with, and the offset found so far.
    sync: Option<(sync::TimeSync, SlamCamera<f64>)>,
    /// Added to every frame timestamp before the VIO sees it (calibration
    /// `cam_time_offset_ns` plus the online estimate): t_imu = t_cam + offset.
    offset_ns: i64,
    /// Frames waiting for IMU past their shifted time: `(t_cam, t_vio, gray)`.
    queue: VecDeque<(i64, i64, Vec<u8>)>,
    last_vio_t_ns: Option<i64>,
    accepted_since_sync: usize,
    /// What the VIO is rebuilt from on a start-up replay.
    inputs: (String, String, String),
    history: Option<History>,
    replay_pending: bool,
    /// A start-up replay's recorded frames are still queued (spread over calls).
    replaying: bool,
    /// Offset corrections applied so far (the first is applied in full).
    sync_steps: u32,
    /// One camera only: start gate and watchdog. `None` for stereo, whose
    /// path is unchanged.
    guard: Option<Guard>,
    recovery: Option<slam_rs::MonoRecovery>,
}

/// `0` NeedMoreImu, `1` Tracking, `2` Buffered, `3` NoVisualFeatures.
fn status_code(status: VioStatus) -> f64 {
    match status {
        VioStatus::NeedMoreImu => 0.0,
        VioStatus::Tracking => 1.0,
        VioStatus::Buffered => 2.0,
        VioStatus::NoVisualFeatures => 3.0,
    }
}

impl Session {
    /// Build from a Basalt-style `{"value0": ...}` config, an optional flat
    /// profile overlay (`""` for none) and a Basalt calibration JSON.
    pub fn new(config_json: &str, profile_json: &str, calib_json: &str) -> Result<Self, String> {
        let config: VioConfig = if profile_json.trim().is_empty() {
            VioConfig::from_json_str(config_json)
        } else {
            VioConfig::with_overlay(config_json, profile_json)
        }
        .map_err(|error| format!("config: {error:?}"))?;
        let calibration: Calibration<f64> =
            Calibration::from_json_str(calib_json).map_err(|error| format!("calib: {error:?}"))?;
        let cameras: usize = calibration.camera_count();
        let options = FrontendOptions {
            threads: 1,
            ..FrontendOptions::default()
        };
        let offset_ns: i64 = calibration.cam_time_offset_ns;
        let inertial = config.vio_bootstrap == slam_rs::config::VioBootstrap::Inertial;
        let recovery =
            (cameras == 1 && inertial).then(|| slam_rs::MonoRecovery::for_config(&config));
        let sync_enabled: bool = config.port_online_time_sync;
        let sync = if sync_enabled {
            let camera = SlamCamera::from_model(&calibration.intrinsics[0])
                .map_err(|error| format!("sync camera: {error:?}"))?;
            let imu_from_camera = *calibration.t_i_c[0].rotation.quaternion();
            Some((sync::TimeSync::new(&imu_from_camera), camera))
        } else {
            None
        };
        let vio =
            Vio::new(config, calibration, options).map_err(|error| format!("vio: {error:?}"))?;
        Ok(Self {
            vio,
            cameras,
            sync,
            offset_ns,
            queue: VecDeque::new(),
            last_vio_t_ns: None,
            accepted_since_sync: 0,
            inputs: (
                config_json.to_owned(),
                profile_json.to_owned(),
                calib_json.to_owned(),
            ),
            history: (sync_enabled && cameras >= 2).then(History::default),
            replay_pending: false,
            replaying: false,
            sync_steps: 0,
            recovery,
            guard: (cameras == 1 && !inertial).then(Guard::default),
        })
    }

    fn build_vio(
        config_json: &str,
        profile_json: &str,
        calib_json: &str,
    ) -> Result<Vio<f32>, String> {
        let config: VioConfig = if profile_json.trim().is_empty() {
            VioConfig::from_json_str(config_json)
        } else {
            VioConfig::with_overlay(config_json, profile_json)
        }
        .map_err(|error| format!("config: {error:?}"))?;
        let calibration: Calibration<f64> =
            Calibration::from_json_str(calib_json).map_err(|error| format!("calib: {error:?}"))?;
        let options = FrontendOptions {
            threads: 1,
            ..FrontendOptions::default()
        };
        Vio::new(config, calibration, options).map_err(|error| format!("vio: {error:?}"))
    }

    /// Restart the VIO and replay everything recorded since the start with
    /// the corrected offset. The world start is the same rest start; only
    /// the frame times differ. Returns the newest replayed result.
    fn replay_start(
        &mut self,
        width: usize,
        height: usize,
    ) -> Result<Option<[f64; STATE_LEN]>, String> {
        let Some(history) = self.history.take() else {
            return Ok(None);
        };
        let (c, p, k) = self.inputs.clone();
        self.vio = Self::build_vio(&c, &p, &k)?;
        for (t_ns, gyro, accel) in &history.imu {
            self.vio
                .push_imu(*t_ns, *gyro, *accel)
                .map_err(|error| format!("push_imu: {error:?}"))?;
        }
        self.queue.clear();
        self.last_vio_t_ns = None;
        self.accepted_since_sync = 0;
        for (t_cam, gray) in history.frames {
            self.queue.push_back((t_cam, t_cam + self.offset_ns, gray));
        }
        if let Some(g) = self.guard.as_mut() {
            // The replay restarts the world at the origin: no jump test
            // against the previous run's poses.
            g.last_pose = None;
            g.unsupported_since_ns = None;
            g.last_frame_t_ns = None;
            g.hold = None;
            g.drift = [0.0; 3];
            g.poses.clear();
            g.scale_ok_since = None;
            g.scale_valid = false;
        }
        self.replaying = true;
        let out = self.drain_queue(width, height, false, REPLAY_FRAMES_PER_CALL)?;
        log_replay(self.offset_ns);
        Ok(out)
    }

    /// The one-camera start gate: `Some(state)` (status 4) while waiting for
    /// a still interval, `None` once the estimator has (re)started.
    fn gate(&mut self, t_ns: i64) -> Result<Option<[f64; STATE_LEN]>, String> {
        let mut waiting: [f64; STATE_LEN] = [f64::NAN; STATE_LEN];
        waiting[0] = STATUS_WAITING_FOR_STILL;
        waiting[1] = t_ns as f64;
        let Some(g) = self.guard.as_mut() else {
            return Ok(None);
        };
        let Some(t_imu) = g.imu.last_t_ns() else {
            return Ok(Some(waiting));
        };
        let since: i64 = *g.waiting_since_ns.get_or_insert(t_imu);
        let Some(motion) = g.imu.motion(t_imu) else {
            return Ok(Some(waiting));
        };
        let moving: bool = if motion.still() {
            false
        } else if t_imu - since >= guard::MAX_WAIT_NS {
            true
        } else {
            return Ok(Some(waiting));
        };
        // A moving start with moderate motion (the 01f36a5ca limits) may
        // still be promoted by the fixed probation; a more vigorous one only
        // by the metric-scale fit.
        let probation_ok: bool = moving && motion.moderate();
        self.start(moving)?;
        if let Some(g) = self.guard.as_mut() {
            g.probation_ok = probation_ok;
        }
        Ok(None)
    }

    /// A fresh estimator, primed with the last second of IMU (the still
    /// window the world start averages gravity over).
    fn start(&mut self, moving: bool) -> Result<(), String> {
        let (c, p, k) = self.inputs.clone();
        self.vio = Self::build_vio(&c, &p, &k)?;
        let Some(g) = self.guard.as_mut() else {
            return Ok(());
        };
        let t_last: i64 = g.imu.last_t_ns().unwrap_or(0);
        let prime: Vec<(i64, [f64; 3], [f64; 3])> = g
            .imu
            .samples
            .iter()
            .filter(|s| s.0 >= t_last - guard::IMU_PRIME_NS)
            .copied()
            .collect();
        g.running = true;
        g.waiting_since_ns = None;
        g.moving_start = moving;
        g.motion_ns = 0;
        g.last_frame_t_ns = None;
        g.ever_tracking = false;
        g.unsupported_since_ns = None;
        g.last_pose = None;
        g.started_ns = None;
        g.hold = None;
        g.drift = [0.0; 3];
        g.poses.clear();
        g.scale_ok_since = None;
        g.scale_valid = false;
        for (t, gyro, accel) in &prime {
            self.vio
                .push_imu(*t, *gyro, *accel)
                .map_err(|error| format!("push_imu: {error:?}"))?;
        }
        self.queue.clear();
        self.last_vio_t_ns = None;
        self.accepted_since_sync = 0;
        self.replay_pending = false;
        self.replaying = false;
        self.history = self.sync.is_some().then(|| History {
            imu: prime,
            frames: Vec::new(),
        });
        log_start(moving, t_last);
        Ok(())
    }

    /// Drop the estimator's run and go back to the start gate.
    fn restart(&mut self, reason: guard::RestartReason, t_ns: i64) {
        if let Some(g) = self.guard.as_mut() {
            g.restarts += 1;
            g.last_reason = Some(reason);
            g.running = false;
            g.waiting_since_ns = None;
        }
        self.queue.clear();
        self.history = None;
        self.replay_pending = false;
        self.replaying = false;
        self.last_vio_t_ns = None;
        if let Some((sync, _)) = self.sync.as_mut() {
            sync.break_chain();
        }
        log_restart(reason, t_ns);
    }

    /// The watchdog and the scale-observability rule on one processed
    /// result (one camera). May rewrite the status; returns a restart reason.
    fn inspect(
        &mut self,
        t_vio: i64,
        status: VioStatus,
        state: &mut [f64; STATE_LEN],
    ) -> Option<guard::RestartReason> {
        let replaying: bool = self.replaying;
        let g = self.guard.as_mut()?;
        let dt: i64 = g
            .last_frame_t_ns
            .map_or(0, |last| (t_vio - last).clamp(0, 100_000_000));
        g.last_frame_t_ns = Some(t_vio);
        let motion: Option<guard::Motion> = g.imu.motion(t_vio);
        let since_start: i64 = g.started_ns.map_or(0, |t0| t_vio - t0);
        if motion.is_some_and(|m| m.shock()) {
            g.last_shock_ns = Some(t_vio);
        }
        let shaken: bool = g
            .last_shock_ns
            .is_some_and(|t| t_vio - t <= guard::SHOCK_HOLDOFF_NS);
        if motion.is_some_and(|m| m.translating()) {
            g.motion_ns += dt;
        }
        if g.started_ns.is_none() {
            g.started_ns = Some(t_vio);
        }
        match status {
            VioStatus::Tracking => {
                if !state[2..STATE_LEN].iter().all(|v| v.is_finite()) {
                    return Some(guard::RestartReason::NonFinite);
                }
                let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
                let speed: f64 = norm(&state[9..12]);
                if speed > guard::MAX_SPEED_M_S {
                    return Some(guard::RestartReason::Speed);
                }
                if speed > guard::QUIET_MAX_SPEED_M_S && motion.is_some_and(|m| m.quiet()) {
                    return Some(guard::RestartReason::SpeedWhileQuiet);
                }
                let p: [f64; 3] = [state[2], state[3], state[4]];
                if let Some((t0, p0)) = g.last_pose {
                    let dt_s: f64 = ((t_vio - t0) as f64 * 1e-9).max(0.0);
                    let step: f64 = norm(&[p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]]);
                    if step > guard::MAX_SPEED_M_S * dt_s + guard::JUMP_SLACK_M {
                        return Some(guard::RestartReason::Jump);
                    }
                }
                if norm(&state[12..15]) > guard::MAX_GYRO_BIAS_RAD_S
                    || norm(&state[15..18]) > guard::MAX_ACCEL_BIAS_M_S2
                {
                    return Some(guard::RestartReason::Bias);
                }
                g.last_pose = Some((t_vio, p));
                if g.moving_start && !g.scale_valid {
                    g.poses.push_back(guard::PoseSample {
                        t_ns: t_vio,
                        p,
                        q: [state[5], state[6], state[7], state[8]],
                        bg: [state[12], state[13], state[14]],
                        ba: [state[15], state[16], state[17]],
                    });
                    while g
                        .poses
                        .front()
                        .is_some_and(|s| s.t_ns < t_vio - guard::SCALE_WINDOW_NS)
                    {
                        g.poses.pop_front();
                    }
                    let frames: Vec<guard::PoseSample> = g.poses.iter().copied().collect();
                    let fit: Option<(f64, f64)> = guard::imu_scale(&frames, &g.imu);
                    #[cfg(not(target_arch = "wasm32"))]
                    if std::env::var_os("SLAM_SCALE_DEBUG").is_some() {
                        eprintln!(
                            "scale-debug t {:.2} s: n {} fit {fit:?}",
                            t_vio as f64 * 1e-9,
                            frames.len()
                        );
                    }
                    let pass: bool = fit.is_some_and(|(k, sigma)| {
                        (k - 1.0).abs() < guard::SCALE_TOL && sigma < guard::SCALE_SIGMA_MAX
                    });
                    if pass {
                        let since: i64 = *g.scale_ok_since.get_or_insert(t_vio);
                        if t_vio - since >= guard::SCALE_VALID_NS {
                            g.scale_valid = true;
                        }
                    } else {
                        g.scale_ok_since = None;
                    }
                }
                // Zero-velocity hold on the reported pose (hysteresis test).
                let corrected: [f64; 3] = [p[0] - g.drift[0], p[1] - g.drift[1], p[2] - g.drift[2]];
                match g.hold {
                    None if motion.is_some_and(|m| m.hold_enter()) => g.hold = Some(corrected),
                    Some(h) if motion.is_none_or(|m| m.hold_exit()) => {
                        g.drift = [p[0] - h[0], p[1] - h[1], p[2] - h[2]];
                        g.hold = None;
                    }
                    _ => {}
                }
                if let Some(h) = g.hold {
                    if speed > guard::HOLD_MAX_SPEED_M_S {
                        return Some(guard::RestartReason::SpeedWhileQuiet);
                    }
                    state[2..5].copy_from_slice(&h);
                    state[9..12].fill(0.0);
                } else {
                    let c: [f64; 3] = [p[0] - g.drift[0], p[1] - g.drift[1], p[2] - g.drift[2]];
                    state[2..5].copy_from_slice(&c);
                }
                g.unsupported_since_ns = None;
                g.ever_tracking = true;
                if shaken
                    || g.motion_ns < guard::MIN_MOTION_NS
                    || (g.moving_start
                        && (since_start < guard::MOVING_START_PROBATION_NS
                            || !(g.probation_ok || g.scale_valid)))
                {
                    state[0] = STATUS_INITIALIZING;
                } else if replaying {
                    state[0] = STATUS_REPLAYING;
                }
            }
            VioStatus::NoVisualFeatures if g.ever_tracking => {
                let since: i64 = *g.unsupported_since_ns.get_or_insert(t_vio);
                if t_vio - since > guard::MAX_UNSUPPORTED_NS {
                    return Some(guard::RestartReason::NoVisualSupport);
                }
            }
            _ => {}
        }
        None
    }

    /// Restarts by the watchdog so far (one camera; 0 for stereo).
    pub fn restarts(&self) -> u32 {
        self.recovery.as_ref().map_or_else(
            || self.guard.as_ref().map_or(0, |g| g.restarts),
            |r| r.resets.len() as u32,
        )
    }

    /// Why the watchdog last restarted, `""` if never.
    pub fn last_restart_reason(&self) -> String {
        if let Some((_, reason)) = self.recovery.as_ref().and_then(|r| r.resets.last()) {
            return reason.to_string();
        }
        self.guard
            .as_ref()
            .and_then(|g| g.last_reason)
            .map_or(String::new(), |r| r.name().to_owned())
    }

    /// `[running, restarts, last_reason_code, moving_start, motion_s,
    /// time_offset_ms, replaying]`: running 1 when the estimator passed the
    /// start gate (always 1 for stereo); last_reason_code 0 none, else
    /// [`guard::RestartReason`] (1 non-finite, 2 speed, 3 jump, 4 bias, 5 no
    /// visual support, 6 speed while the IMU is quiet); moving_start 1 when the gate gave up waiting for
    /// stillness; motion_s the IMU-detected motion since the start.
    pub fn health(&self) -> [f64; 7] {
        let g = self.guard.as_ref();
        [
            g.map_or(1.0, |g| f64::from(u8::from(g.running))),
            f64::from(self.restarts()),
            g.and_then(|g| g.last_reason)
                .map_or(0.0, |r| r as i32 as f64),
            g.map_or(0.0, |g| f64::from(u8::from(g.moving_start))),
            g.map_or(0.0, |g| g.motion_ns as f64 * 1e-9),
            self.offset_ns as f64 * 1e-6,
            f64::from(u8::from(self.replaying)),
        ]
    }

    /// The camera-IMU time offset currently applied (ns, t_imu = t_cam + offset).
    pub fn time_offset_ns(&self) -> i64 {
        self.offset_ns
    }

    /// Cameras the calibration names.
    pub fn cameras(&self) -> usize {
        self.cameras
    }

    /// One raw IMU sample: rad/s and m/s² in the IMU frame.
    pub fn push_imu(&mut self, t_ns: i64, gyro: [f64; 3], accel: [f64; 3]) -> Result<(), String> {
        if let Some(g) = self.guard.as_mut() {
            if g.imu.last_t_ns().is_some_and(|last| t_ns <= last) {
                return Err(format!("push_imu: timestamp {t_ns} does not increase"));
            }
            g.imu.push(t_ns, gyro, accel);
            if !g.running {
                // Waiting at the gate: the estimator is rebuilt at the start
                // and primed from the ring.
                if let Some((sync, _)) = self.sync.as_mut() {
                    sync.push_gyro(t_ns, nalgebra::Vector3::from(gyro));
                }
                return Ok(());
            }
        }
        self.vio
            .push_imu(t_ns, gyro, accel)
            .map_err(|error| format!("push_imu: {error:?}"))?;
        if let Some(r) = self.recovery.as_mut() {
            r.push_imu(t_ns, gyro, accel);
        }
        if let Some(history) = self.history.as_mut() {
            history.imu.push((t_ns, gyro, accel));
        }
        if let Some((sync, _)) = self.sync.as_mut() {
            sync.push_gyro(t_ns, nalgebra::Vector3::from(gyro));
        }
        Ok(())
    }

    /// Track one frameset. Returns `[status, t_ns, tx, ty, tz, qx, qy, qz, qw,
    /// vx, vy, vz, bgx, bgy, bgz, bax, bay, baz]` (world_from_imu); the state
    /// entries are NaN unless status is Tracking, Initializing (5) or
    /// Replaying (6). Status: 0 NeedMoreImu, 1 Tracking, 2 Buffered, 3
    /// NoVisualFeatures, and for one camera 4 WaitingForStill (start gate or
    /// after a watchdog restart), 5 Initializing (tracking, scale not yet
    /// observable: pose untrusted), 6 Replaying (start-up replay catching up;
    /// the pose is for the older frame at index 1).
    ///
    /// With a zero camera-IMU offset (the default) the result is this
    /// frameset's. With a positive offset a frameset needs IMU samples up to
    /// `t_ns + offset`, so it may wait in a short queue; the result is then the
    /// newest frameset processed by this call, and `t_ns` (index 1) says which
    /// one (camera clock). Status 0 means nothing could be processed yet.
    pub fn push_frame(
        &mut self,
        t_ns: i64,
        gray: &[u8],
        width: usize,
        height: usize,
    ) -> Result<[f64; STATE_LEN], String> {
        let size: usize = width * height;
        if gray.len() != size * self.cameras {
            return Err(format!(
                "push_frame: {} bytes for {} cameras of {width}x{height}",
                gray.len(),
                self.cameras
            ));
        }
        if self.guard.as_ref().is_some_and(|g| !g.running)
            && let Some(waiting) = self.gate(t_ns)?
        {
            return Ok(waiting);
        }
        if self.guard.is_none() && self.sync.is_none() && self.offset_ns == 0 {
            // The stereo and default path: exactly the previous behaviour.
            let result = self.track(t_ns, gray, width, height)?;
            return Ok(state_of(&result, t_ns));
        }
        if let Some(history) = self.history.as_mut() {
            if history.frames.len() < MAX_HISTORY_FRAMES {
                history.frames.push((t_ns, gray.to_vec()));
            } else {
                self.history = None;
            }
        }
        self.queue
            .push_back((t_ns, t_ns + self.offset_ns, gray.to_vec()));
        if !self.replaying && self.queue.len() > MAX_QUEUED_FRAMES {
            self.queue.pop_front();
        }
        let mut out: [f64; STATE_LEN] = [f64::NAN; STATE_LEN];
        out[0] = 0.0;
        out[1] = t_ns as f64;
        let limit: usize = if self.replaying {
            REPLAY_FRAMES_PER_CALL
        } else {
            usize::MAX
        };
        if let Some(state) = self.drain_queue(width, height, !self.replaying, limit)? {
            out = state;
        }
        if self.replaying && self.queue.len() <= MAX_QUEUED_FRAMES {
            self.replaying = false;
        }
        if self.replay_pending {
            self.replay_pending = false;
            if let Some(state) = self.replay_start(width, height)? {
                out = state;
            }
        }
        Ok(out)
    }

    /// Track every queued frame the IMU covers; the newest result.
    fn drain_queue(
        &mut self,
        width: usize,
        height: usize,
        sync: bool,
        limit: usize,
    ) -> Result<Option<[f64; STATE_LEN]>, String> {
        let mut out: Option<[f64; STATE_LEN]> = None;
        let mut done: usize = 0;
        while let Some((t_cam, t_vio, _)) = self.queue.front() {
            if done >= limit {
                break;
            }
            let (t_cam, t_vio) = (*t_cam, *t_vio);
            if self.last_vio_t_ns.is_some_and(|last| t_vio <= last) {
                // An offset correction moved this frame behind the last one.
                self.queue.pop_front();
                continue;
            }
            let frame: Vec<u8> = self.queue.front().map(|f| f.2.clone()).unwrap_or_default();
            let result = self.track(t_vio, &frame, width, height)?;
            if result.status == VioStatus::NeedMoreImu {
                break;
            }
            self.queue.pop_front();
            self.last_vio_t_ns = Some(t_vio);
            done += 1;
            let mut state = state_of(&result, t_cam);
            if let Some(reason) = self.inspect(t_vio, result.status, &mut state) {
                self.restart(reason, t_cam);
                let mut lost: [f64; STATE_LEN] = [f64::NAN; STATE_LEN];
                lost[0] = STATUS_WAITING_FOR_STILL;
                lost[1] = t_cam as f64;
                return Ok(Some(lost));
            }
            out = Some(state);
            if sync {
                self.feed_sync(t_vio, result.status);
            }
        }
        Ok(out)
    }

    fn track(
        &mut self,
        t_ns: i64,
        gray: &[u8],
        width: usize,
        height: usize,
    ) -> Result<VioResult, String> {
        let size: usize = width * height;
        let views: Vec<ImageView<'_>> = (0..self.cameras)
            .map(|camera| ImageView {
                width,
                height,
                stride: width,
                data: &gray[camera * size..(camera + 1) * size],
            })
            .collect();
        let mut result = self.vio.track(t_ns, &views).map_err(|e| e.to_string())?;
        if self
            .recovery
            .as_mut()
            .and_then(|r| r.inspect(&mut result))
            .is_some()
        {
            self.vio.reset().map_err(|e| e.to_string())?;
        }
        Ok(result)
    }

    /// Hand the sync this frame's camera-0 tracks, and every
    /// `SYNC_EVERY_FRAMES` frames apply a solid offset estimate. A correction
    /// shifts every later frame; the one interval that straddles it is off by
    /// the correction (a few cm at walking speed), which the window absorbs,
    /// so tracking does not restart (visloc-rs restarts instead).
    fn feed_sync(&mut self, t_vio: i64, status: VioStatus) {
        let Some((sync, camera)) = self.sync.as_mut() else {
            return;
        };
        let frame = self.vio.frontend().frame();
        let mut bearings: HashMap<u64, nalgebra::Vector3<f64>> = HashMap::new();
        if let Some(keypoints) = frame.cameras.first() {
            for (slot, id) in keypoints.ids.iter().enumerate() {
                let warp: [f32; 6] = keypoints.transforms.coefficients(slot);
                let pixel = nalgebra::Vector2::new(f64::from(warp[4]), f64::from(warp[5]));
                let mut p = nalgebra::Vector4::zeros();
                if camera.unproject(&pixel, &mut p) {
                    let b = nalgebra::Vector3::new(p[0], p[1], p[2]);
                    if b.norm() > 0.0 {
                        bearings.insert(id.0, b.normalize());
                    }
                }
            }
        }
        sync.push_frame(t_vio, bearings);
        if status != VioStatus::Tracking {
            return;
        }
        self.accepted_since_sync += 1;
        if self.accepted_since_sync < SYNC_EVERY_FRAMES {
            return;
        }
        self.accepted_since_sync = 0;
        let estimate = sync.estimate();
        #[cfg(not(target_arch = "wasm32"))]
        if std::env::var_os("SLAM_SYNC_DEBUG").is_some()
            && let Some(e) = &estimate
        {
            eprintln!(
                "sync-debug t {:.2} s: offset {:+.1} ms corr {:.3} rate {:.2} focal_scale {:.4} rot_err {:.2} deg spread {:.2}",
                t_vio as f64 * 1e-9,
                e.offset_ms,
                e.correlation,
                e.rate_rad_s,
                e.focal_scale,
                e.rotation_error_deg,
                e.axis_spread
            );
        }
        if let Some(estimate) = estimate
            && estimate.correlation >= SYNC_MIN_CORRELATION
            && estimate.rate_rad_s >= SYNC_MIN_RATE_RAD_S
            && estimate.offset_ms.abs() >= SYNC_MIN_STEP_MS
        {
            let gain: f64 = if self.sync_steps == 0 {
                1.0
            } else {
                SYNC_LATER_GAIN
            };
            self.sync_steps += 1;
            let step_ns: i64 = (gain * estimate.offset_ms * 1e6).round() as i64;
            self.offset_ns += step_ns;
            sync.clear();
            log_sync(&estimate, self.offset_ns);
            if self.history.is_some() {
                if estimate.offset_ms.abs() >= REPLAY_MIN_STEP_MS {
                    self.replay_pending = true;
                } else {
                    self.history = None;
                }
            }
        }
    }

    /// The window's landmarks in the world frame, `[x, y, z]` per landmark.
    pub fn landmarks(&self) -> Vec<f32> {
        let snapshot = self.vio.estimator().snapshot();
        let mut out: Vec<f32> = Vec::with_capacity(3 * snapshot.landmarks.len());
        for landmark in &snapshot.landmarks {
            out.extend_from_slice(&[
                landmark.position_w.x,
                landmark.position_w.y,
                landmark.position_w.z,
            ]);
        }
        out
    }

    /// The last accepted frameset's keypoints: `[camera, id, x, y]` per keypoint
    /// (id as f32: exact below 2^24, enough for colouring tracks).
    pub fn tracked_features(&self) -> Vec<f32> {
        let mut out: Vec<f32> = Vec::new();
        if self.vio.frontend().t_ns().is_none() {
            return out;
        }
        for (camera, keypoints) in self.vio.frontend().frame().cameras.iter().enumerate() {
            for (slot, id) in keypoints.ids.iter().enumerate() {
                let warp: [f32; 6] = keypoints.transforms.coefficients(slot);
                out.extend_from_slice(&[camera as f32, id.0 as f32, warp[4], warp[5]]);
            }
        }
        out
    }
}

/// The flat state of one result, stamped with the caller's frame time.
fn state_of(result: &VioResult, t_cam_ns: i64) -> [f64; STATE_LEN] {
    let mut out: [f64; STATE_LEN] = [f64::NAN; STATE_LEN];
    out[0] = status_code(result.status);
    out[1] = t_cam_ns as f64;
    if let Some(pose) = &result.pose {
        out[2..9].copy_from_slice(&pose.world_from_rig);
        out[9..12].copy_from_slice(&pose.velocity);
        out[12..15].copy_from_slice(&pose.gyro_bias);
        out[15..18].copy_from_slice(&pose.accel_bias);
    }
    out
}

fn log_line(line: &str) {
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("{line}");
    #[cfg(target_arch = "wasm32")]
    let _ = line;
}

fn log_start(moving: bool, t_ns: i64) {
    log_line(&format!(
        "slam-rs-web: start at IMU t {:.3} s ({})",
        t_ns as f64 * 1e-9,
        if moving { "moving start" } else { "still" }
    ));
}

fn log_restart(reason: guard::RestartReason, t_ns: i64) {
    log_line(&format!(
        "slam-rs-web: watchdog restart at frame t {:.3} s: {}",
        t_ns as f64 * 1e-9,
        reason.name()
    ));
}

fn log_replay(offset_ns: i64) {
    let line = format!(
        "slam-rs-web: restarted and replayed the start with offset {:.1} ms",
        offset_ns as f64 * 1e-6
    );
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("{line}");
    #[cfg(target_arch = "wasm32")]
    let _ = line;
}

fn log_sync(estimate: &sync::SyncEstimate, offset_ns: i64) {
    let line = format!(
        "slam-rs-web: time sync step {:+.1} ms (corr {:.3}, rate {:.2} rad/s, {} intervals) -> offset {:.1} ms",
        estimate.offset_ms,
        estimate.correlation,
        estimate.rate_rad_s,
        estimate.intervals,
        offset_ns as f64 * 1e-6
    );
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("{line}");
    #[cfg(target_arch = "wasm32")]
    let _ = line;
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::Session;
    use wasm_bindgen::prelude::*;

    /// The browser handle. Timestamps are f64 nanoseconds (exact below 2^53 ns, 104 days).
    #[wasm_bindgen]
    pub struct SlamRs {
        inner: Session,
    }

    #[wasm_bindgen]
    impl SlamRs {
        #[wasm_bindgen(constructor)]
        pub fn new(
            config_json: &str,
            profile_json: &str,
            calib_json: &str,
        ) -> Result<SlamRs, JsError> {
            Session::new(config_json, profile_json, calib_json)
                .map(|inner| SlamRs { inner })
                .map_err(|error| JsError::new(&error))
        }

        pub fn cameras(&self) -> usize {
            self.inner.cameras()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn push_imu(
            &mut self,
            t_ns: f64,
            gx: f64,
            gy: f64,
            gz: f64,
            ax: f64,
            ay: f64,
            az: f64,
        ) -> Result<(), JsError> {
            self.inner
                .push_imu(t_ns as i64, [gx, gy, gz], [ax, ay, az])
                .map_err(|error| JsError::new(&error))
        }

        /// Float64Array of length 18; see `Session::push_frame`.
        pub fn push_frame(
            &mut self,
            t_ns: f64,
            gray: &[u8],
            w: usize,
            h: usize,
        ) -> Result<Vec<f64>, JsError> {
            self.inner
                .push_frame(t_ns as i64, gray, w, h)
                .map(|state| state.to_vec())
                .map_err(|error| JsError::new(&error))
        }

        /// Float32Array `[x, y, z]*`.
        pub fn landmarks(&self) -> Vec<f32> {
            self.inner.landmarks()
        }

        /// Float32Array `[camera, id, x, y]*`.
        pub fn tracked_features(&self) -> Vec<f32> {
            self.inner.tracked_features()
        }

        /// The camera-IMU time offset applied now (ns, t_imu = t_cam +
        /// offset): the calibration value plus the online sync's
        /// corrections. Store it per device and pass it back as
        /// `cam_time_offset_ns`.
        pub fn time_offset_ns(&self) -> f64 {
            self.inner.time_offset_ns() as f64
        }

        /// Watchdog restarts so far (one camera; 0 for stereo).
        pub fn restarts(&self) -> u32 {
            self.inner.restarts()
        }

        /// Why the watchdog last restarted, `""` if never.
        pub fn last_restart_reason(&self) -> String {
            self.inner.last_restart_reason()
        }

        /// Float64Array(7) `[running, restarts, last_reason_code,
        /// moving_start, motion_s, time_offset_ms, replaying]`; see
        /// `Session::health`.
        pub fn health(&self) -> Vec<f64> {
            self.inner.health().to_vec()
        }
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    const CONFIG: &str = include_str!("../../../configs/msdmg_config.json");
    const PROFILE: &str = include_str!("../../../configs/profiles/mono-phone-web.json");

    fn calib() -> String {
        r#"{"value0": {
          "T_imu_cam": [{"px": 0.0, "py": 0.0, "pz": 0.0, "qx": 1.0, "qy": 0.0, "qz": 0.0, "qw": 0.0}],
          "intrinsics": [{"camera_type": "pinhole", "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0}}],
          "resolution": [[320, 240]], "vignette": [],
          "calib_accel_bias": [0,0,0,0,0,0,0,0,0], "calib_gyro_bias": [0,0,0,0,0,0,0,0,0,0,0,0],
          "imu_update_rate": 60.0,
          "accel_noise_std": [0.0144, 0.0144, 0.0144], "gyro_noise_std": [0.0072, 0.0072, 0.0072],
          "accel_bias_std": [2.1e-5, 2.1e-5, 2.1e-5], "gyro_bias_std": [5.1e-6, 5.1e-6, 5.1e-6],
          "cam_time_offset_ns": 0}}"#
            .to_owned()
    }

    /// A one-camera session waits at the gate (status 4) until it has 0.5 s
    /// of still IMU, and a still device is never reported as Tracking.
    #[test]
    fn a_still_device_waits_then_never_reports_tracking() {
        let mut s = Session::new(CONFIG, PROFILE, &calib()).unwrap();
        let gray: Vec<u8> = (0..320 * 240)
            .map(|i| (((i % 320) / 8 * 37 + (i / 320) / 8 * 91) % 251) as u8)
            .collect();
        let mut imu_t: i64 = 0;
        let mut statuses: Vec<f64> = Vec::new();
        for frame in 0..60 {
            let t: i64 = frame * 33_333_333;
            while imu_t <= t + 40_000_000 {
                s.push_imu(imu_t, [0.001, 0.0, 0.0], [0.0, 9.81, 0.0])
                    .unwrap();
                imu_t += 16_666_667;
            }
            statuses.push(s.push_frame(t, &gray, 320, 240).unwrap()[0]);
        }
        assert_eq!(statuses[0], STATUS_WAITING_FOR_STILL);
        assert!(statuses.iter().all(|&c| c != 1.0), "{statuses:?}");
        assert_eq!(s.health()[0], 1.0, "passed the gate");
        assert_eq!(s.restarts(), 0);
    }
}
