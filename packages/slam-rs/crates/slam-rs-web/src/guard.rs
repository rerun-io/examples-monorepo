//! Start gate and divergence watchdog for a ONE-camera session (phone use).
//!
//! The monocular start (estimator, `MONO_GRAVITY_WINDOW_NS`) assumes the
//! device is at rest: zero velocity, attitude from the averaged specific
//! force. A start while moving integrates the wrong velocity, triangulates the
//! first landmarks against drifted poses and diverges while the window still
//! looks visually supported. One camera also cannot see scale until the device
//! translates. This module holds the IMU-side judgements; the [`crate::Session`]
//! acts on them. Adapted from visloc-rs `bindings/wasm/src/vio.rs`
//! (`StillStart`, `Watchdog`; MIT OR Apache-2.0), with an IMU-only still test
//! instead of visloc-rs's image-flow test, and the thresholds re-derived below.
//!
//! Every decision uses sample timestamps only (no wall clock), so native and
//! wasm runs take the same decisions.

use std::collections::VecDeque;

/// Length of the stillness test window: about 0.5 s, the window the
/// estimator averages gravity over (`MONO_GRAVITY_WINDOW_NS`), so a passed
/// gate means the gravity estimate came from a still stretch.
pub const STILL_WINDOW_NS: i64 = 500_000_000;
/// The window must hold IMU over at least this part of its length.
const STILL_MIN_SPAN: f64 = 0.8;
/// Samples are averaged into bins of this length before the statistics, so
/// that the test does not depend on the IMU rate: hand motion is below 10 Hz
/// and survives 20 ms bins, while white sensor noise drops by sqrt(samples
/// per bin) (1 kHz MSD data and 60 Hz phone data then look alike).
const BIN_NS: i64 = 20_000_000;
/// Still: RMS of the binned angular rate below this (rad/s). Consumer phone
/// gyros: white noise about 0.005 rad/s per sample, uncalibrated bias up to
/// about 0.02 rad/s, hand tremor of a device held still 0.01-0.03 rad/s;
/// deliberate motion is above 0.15 rad/s (the time sync's own floor).
/// Same value as the page module's `HEALTH_DEFAULTS.stillGyroRad`.
pub const STILL_GYRO_RAD_S: f64 = 0.05;
/// Still: standard deviation of the binned specific-force norm below this
/// (m/s^2). Phone accelerometer white noise is about 0.01-0.02 m/s^2 per
/// sample, a still hand adds a few 0.01; a 10 cm hand stroke in 0.5 s peaks
/// near 1.6 m/s^2. Same value as `HEALTH_DEFAULTS.stillAccelStd`.
pub const STILL_ACCEL_STD: f64 = 0.15;
/// Wait this long for a still interval before a moving start is allowed:
/// two still-test windows; a user who walks on does not stop for us. Any
/// motion may start (the estimator then runs untrusted, status 5); see the
/// limits below for what promotes such a start to Tracking.
pub const MAX_WAIT_NS: i64 = 1_000_000_000;
/// A moving start is promoted after the probation without further evidence
/// only with moderate motion at the start: turning below
/// 1 rad/s (visloc-rs `StillStart::max_gyro_rad_s`: above it, camera-IMU
/// timing errors of a few ms make the rotation prediction unreliable) and a
/// specific-force norm std below 3 m/s^2 (walking with a phone in hand gives
/// 0.6-1.1 m/s^2 on ADVIO advio-02; running or shaking is above 3). The
/// rest assumption is then wrong by the walking speed; the probation and the
/// watchdog below catch the starts that do not recover. A more vigorous
/// start also needs the metric-scale fit (`imu_scale`) to pass.
pub const MOVING_START_GYRO_RAD_S: f64 = 1.0;
pub const MOVING_START_ACCEL_STD: f64 = 3.0;
/// IMU history kept for a restart: covers the gravity window and the first
/// frame's interval.
pub const IMU_KEEP_NS: i64 = 2_000_000_000;
/// IMU fed to a fresh estimator at its start (before the first frame).
pub const IMU_PRIME_NS: i64 = 1_000_000_000;

/// Scale observability (one camera): Tracking is reported only after the IMU
/// has seen at least this much motion (non-still windows, summed over the
/// processed frames) since the start. The scale comes from accelerations
/// seen while the camera translates; half a second is one hand stroke.
pub const MIN_MOTION_NS: i64 = 500_000_000;

/// Watchdog: speed above this is a divergence for a hand-held device
/// (walking 1-2 m/s, a fast arm swing up to about 3 m/s; visloc-rs uses the
/// same 3 m/s). The MSD head-mounted clips peak at 2.0 m/s by ground truth.
pub const MAX_SPEED_M_S: f64 = 3.0;
/// Watchdog: estimated speed above this while the IMU is quiet (gyro RMS
/// below `QUIET_GYRO_RAD_S`, specific-force norm std below
/// `STILL_ACCEL_STD`) is a divergence: carrying a phone or a head at more
/// than 0.5 m/s means steps or hand strokes, whose accelerations are well
/// above 0.15 m/s^2 std. Same value as the module's `stillMaxSpeedMps`.
pub const QUIET_MAX_SPEED_M_S: f64 = 0.5;
/// Gyro bound for the quiet test: the time sync's own motion floor; a slow
/// head or hand turn below it does not translate the device by itself.
pub const QUIET_GYRO_RAD_S: f64 = 0.15;
/// After a MOVING start (the rest assumption is wrong by the start speed),
/// Tracking is withheld for this long: the velocity error either decays
/// inside the window or the run diverges, which on MSD showed 1.4-3 s after
/// the start (watchdog restarts at 1.4, 1.8, 2.8 and 3.0 s).
pub const MOVING_START_PROBATION_NS: i64 = 4_000_000_000;
/// Watchdog: a position step larger than `MAX_SPEED_M_S * dt` plus this
/// slack (m) between consecutive reported results is a jump (the window may
/// re-linearise by centimetres, not by tens of centimetres).
pub const JUMP_SLACK_M: f64 = 0.2;
/// Watchdog: bias magnitudes no phone IMU reaches (visloc-rs values).
pub const MAX_GYRO_BIAS_RAD_S: f64 = 0.1;
pub const MAX_ACCEL_BIAS_M_S2: f64 = 1.0;
/// Watchdog: after the first Tracking, this long in a row without visual
/// support (status 3) means the window is IMU dead reckoning, whose position
/// error grows with t^2 (visloc-rs `max_unconnected_s`).
pub const MAX_UNSUPPORTED_NS: i64 = 2_000_000_000;

/// Zero-velocity hold (one camera): the reported position is held while the
/// IMU is quiet by a two-threshold (hysteresis) test on the binned 0.5 s
/// statistics, and the drift the estimator accumulates meanwhile is removed
/// from later reported positions (the output-side form of a zero-velocity
/// update; the estimator itself is unchanged). Enter: gyro RMS below
/// 0.1 rad/s and specific-force norm std below 0.15 m/s^2 (`STILL_ACCEL_STD`):
/// a phone or head held still shows 0.01-0.03 rad/s of tremor plus up to
/// 0.02 rad/s of uncalibrated bias, and a standing person's sway plus 60 Hz
/// phone accelerometer noise (one sample per 20 ms bin, no averaging) reach
/// about 0.13 m/s^2; at 0.1 rad/s a 10 cm lever arm moves the camera 1 cm/s.
/// Leave: gyro RMS above 0.5 rad/s or norm std above 0.5 m/s^2 (several
/// times the entry values, so noise near one line does not toggle the hold):
/// walking gives step accelerations of 0.6 m/s^2 norm std and more (ADVIO
/// phone walk 0.6-1.1), a deliberate hand stroke more than 1; a head turn on
/// the spot below 0.5 rad/s does not translate the device. A slow steady
/// glide (car, elevator) passes the test too; the IMU cannot tell it from
/// rest.
pub const HOLD_ENTER_GYRO_RAD_S: f64 = 0.1;
pub const HOLD_ENTER_ACCEL_STD: f64 = STILL_ACCEL_STD;
pub const HOLD_EXIT_GYRO_RAD_S: f64 = 0.5;
pub const HOLD_EXIT_ACCEL_STD: f64 = 0.5;
/// While held, an estimated speed above this contradicts the IMU (no
/// hand-held or head-mounted translation at 0.25 m/s keeps the specific-force
/// norm std below the exit bound for 0.5 s: steps and strokes give 0.5-2 m/s^2),
/// so the estimate is diverging: restart (reason SpeedWhileQuiet), well
/// before the 0.5 m/s bound outside the hold.
pub const HOLD_MAX_SPEED_M_S: f64 = 0.25;
/// Shock: a specific-force norm std above the moving-start limit (3 m/s^2:
/// running, shaking, a knock on the device) means accelerations that the
/// 60 Hz phone sample period does not resolve (an impulse shorter than one
/// 16.7 ms sample is aliased), so the IMU propagation over the window is
/// unreliable. Tracking is withheld (status 5) while the 0.5 s window holds
/// such a shock and for `SHOCK_HOLDOFF_NS` after it.
pub const SHOCK_ACCEL_STD: f64 = MOVING_START_ACCEL_STD;
pub const SHOCK_HOLDOFF_NS: i64 = 500_000_000;
/// Translation evidence for scale observability: the specific-force norm is
/// invariant to rotation, so a norm std above the still bound (0.15 m/s^2)
/// means linear acceleration; gyro energy alone (a turn on the spot) does
/// not make the scale observable.
pub const TRANSLATION_ACCEL_STD: f64 = STILL_ACCEL_STD;

/// Why the watchdog restarted the session. The code is what
/// [`crate::Session::health`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestartReason {
    NonFinite = 1,
    Speed = 2,
    Jump = 3,
    Bias = 4,
    NoVisualSupport = 5,
    SpeedWhileQuiet = 6,
}

impl RestartReason {
    pub const fn name(self) -> &'static str {
        match self {
            Self::NonFinite => "non-finite state",
            Self::Speed => "implausible speed",
            Self::Jump => "position jump",
            Self::Bias => "implausible IMU bias",
            Self::NoVisualSupport => "no visual support",
            Self::SpeedWhileQuiet => "speed while the IMU is quiet",
        }
    }
}

/// Binned motion statistics over the window ending at the newest sample.
#[derive(Debug, Clone, Copy)]
pub struct Motion {
    pub gyro_rms: f64,
    pub accel_std: f64,
}

impl Motion {
    pub fn still(&self) -> bool {
        self.gyro_rms < STILL_GYRO_RAD_S && self.accel_std < STILL_ACCEL_STD
    }
    pub fn quiet(&self) -> bool {
        self.gyro_rms < QUIET_GYRO_RAD_S && self.accel_std < STILL_ACCEL_STD
    }
    pub fn hold_enter(&self) -> bool {
        self.gyro_rms < HOLD_ENTER_GYRO_RAD_S && self.accel_std < HOLD_ENTER_ACCEL_STD
    }
    pub fn hold_exit(&self) -> bool {
        self.gyro_rms > HOLD_EXIT_GYRO_RAD_S || self.accel_std > HOLD_EXIT_ACCEL_STD
    }
    pub fn shock(&self) -> bool {
        self.accel_std > SHOCK_ACCEL_STD
    }
    pub fn translating(&self) -> bool {
        self.accel_std > TRANSLATION_ACCEL_STD
    }
    pub fn moderate(&self) -> bool {
        self.gyro_rms < MOVING_START_GYRO_RAD_S && self.accel_std < MOVING_START_ACCEL_STD
    }
}

/// The last [`IMU_KEEP_NS`] of raw IMU samples.
#[derive(Default)]
pub struct ImuRing {
    pub samples: VecDeque<(i64, [f64; 3], [f64; 3])>,
}

impl ImuRing {
    pub fn push(&mut self, t_ns: i64, gyro: [f64; 3], accel: [f64; 3]) {
        self.samples.push_back((t_ns, gyro, accel));
        while self
            .samples
            .front()
            .is_some_and(|s| s.0 < t_ns - IMU_KEEP_NS)
        {
            self.samples.pop_front();
        }
    }

    pub fn last_t_ns(&self) -> Option<i64> {
        self.samples.back().map(|s| s.0)
    }

    /// Statistics over `[t_end - STILL_WINDOW_NS, t_end]`, or `None` when the
    /// window holds too little IMU.
    pub fn motion(&self, t_end: i64) -> Option<Motion> {
        let t0 = t_end - STILL_WINDOW_NS;
        let mut bins: Vec<([f64; 3], f64, usize)> = Vec::new();
        let mut bin_start: Option<i64> = None;
        let (mut first, mut last) = (i64::MAX, i64::MIN);
        for &(t, g, a) in self.samples.iter().filter(|s| s.0 >= t0 && s.0 <= t_end) {
            first = first.min(t);
            last = last.max(t);
            let norm = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if bin_start.is_none_or(|b| t - b >= BIN_NS) {
                bin_start = Some(t);
                bins.push(([0.0; 3], 0.0, 0));
            }
            let bin = bins.last_mut().expect("pushed above");
            for (sum, value) in bin.0.iter_mut().zip(g) {
                *sum += value;
            }
            bin.1 += norm;
            bin.2 += 1;
        }
        if bins.len() < 5 || ((last - first) as f64) < STILL_MIN_SPAN * STILL_WINDOW_NS as f64 {
            return None;
        }
        let n = bins.len() as f64;
        let mut g2 = 0.0;
        let (mut s, mut s2) = (0.0, 0.0);
        for (g, a, c) in &bins {
            let c = *c as f64;
            g2 += (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) / (c * c);
            let an = a / c;
            s += an;
            s2 += an * an;
        }
        let mean = s / n;
        Some(Motion {
            gyro_rms: (g2 / n).sqrt(),
            accel_std: (s2 / n - mean * mean).max(0.0).sqrt(),
        })
    }
}

/// Metric-scale validation (one camera, moving start): over the last
/// `SCALE_WINDOW_NS` of processed frames, the estimator's displacements d_i
/// are fitted to the accelerometer's double integral D_i (rotated by the
/// estimator's attitude, its biases removed, world gravity added) with an
/// unknown start velocity v0: k d_i - t_i v0 = D_i (the linear
/// visual-inertial alignment of strategy B, with the attitude taken from the
/// estimator). k = 1 means the estimate is metric. One second holds one or
/// two walking steps (1.5-2 Hz), whose accelerations make k observable.
pub const SCALE_WINDOW_NS: i64 = 1_000_000_000;
/// The fit passes when |k - 1| is below this (a 10 % scale error is 10 cm
/// over a 1 m walk; the still-start lives reach 0.95-1.05 by ground truth)
pub const SCALE_TOL: f64 = 0.1;
/// ... and the standard error of k below this, so that a window without
/// acceleration (constant velocity: k unobservable) cannot pass.
pub const SCALE_SIGMA_MAX: f64 = 0.03;
/// A moving start is promoted to Tracking once the fit has passed without a
/// failure for this long: two consecutive, non-overlapping windows.
pub const SCALE_VALID_NS: i64 = SCALE_WINDOW_NS;

/// One processed frame's estimate, for the scale fit.
#[derive(Debug, Clone, Copy)]
pub struct PoseSample {
    pub t_ns: i64,
    pub p: [f64; 3],
    /// world_from_imu rotation, (x, y, z, w).
    pub q: [f64; 4],
    pub bg: [f64; 3],
    pub ba: [f64; 3],
}

/// `(k, sigma_k)` of the fit over `frames` (oldest first), or `None` when
/// the IMU does not cover the frames.
pub fn imu_scale(frames: &[PoseSample], imu: &ImuRing) -> Option<(f64, f64)> {
    use nalgebra::{Matrix4, Quaternion, UnitQuaternion, Vector3, Vector4};
    if frames.len() < 10 {
        return None;
    }
    let f0 = frames[0];
    let first_imu = imu.samples.front()?.0;
    if first_imu > f0.t_ns || imu.last_t_ns()? < frames[frames.len() - 1].t_ns {
        return None;
    }
    let gw = Vector3::new(0.0, 0.0, -9.81);
    let quat =
        |q: [f64; 4]| UnitQuaternion::from_quaternion(Quaternion::new(q[3], q[0], q[1], q[2]));
    let (mut vel, mut pos) = (Vector3::<f64>::zeros(), Vector3::<f64>::zeros());
    let mut ata = Matrix4::<f64>::zeros();
    let mut atb = Vector4::<f64>::zeros();
    let mut rows: Vec<([f64; 4], f64)> = Vec::new();
    let mut fi = 0usize;
    let mut rot = quat(f0.q);
    let mut t_prev = f0.t_ns;
    let mut last: Option<(i64, [f64; 3], [f64; 3])> = None;
    for &(t, g, a) in imu.samples.iter() {
        if t <= f0.t_ns {
            last = Some((t, g, a));
            continue;
        }
        let (_, g0, a0) = last.unwrap_or((t, g, a));
        // Integrate [t_prev, t] with the previous sample (zero-order hold),
        // stopping at every frame time in between.
        let mut tc = t_prev;
        while tc < t {
            let next_frame = frames.get(fi + 1).map(|f| f.t_ns);
            let tn = next_frame.map_or(t, |tf| tf.min(t));
            let dt = (tn - tc) as f64 * 1e-9;
            let fr = frames[fi];
            let aw = rot * Vector3::from(a0) + gw;
            pos += vel * dt + 0.5 * aw * dt * dt;
            vel += aw * dt;
            rot *=
                UnitQuaternion::from_scaled_axis((Vector3::from(g0) - Vector3::from(fr.bg)) * dt);
            tc = tn;
            if next_frame == Some(tn) {
                fi += 1;
                let f = frames[fi];
                rot = quat(f.q);
                let ti = (f.t_ns - f0.t_ns) as f64 * 1e-9;
                for axis in 0..3 {
                    let mut row = [0.0; 4];
                    row[0] = f.p[axis] - f0.p[axis];
                    row[1 + axis] = -ti;
                    rows.push((row, pos[axis]));
                }
                if fi + 1 >= frames.len() {
                    break;
                }
            }
        }
        t_prev = t;
        last = Some((t, g, a));
        if fi + 1 >= frames.len() {
            break;
        }
    }
    if fi + 1 < frames.len() {
        return None;
    }
    for (row, b) in &rows {
        let r = Vector4::from(*row);
        ata += r * r.transpose();
        atb += r * *b;
    }
    let inv = ata.try_inverse()?;
    let x = inv * atb;
    let mut sse = 0.0;
    for (row, b) in &rows {
        let e = Vector4::from(*row).dot(&x) - b;
        sse += e * e;
    }
    let dof = (rows.len() as f64 - 4.0).max(1.0);
    let sigma = (sse / dof * inv[(0, 0)]).max(0.0).sqrt();
    Some((x[0], sigma))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(rate_hz: f64, seconds: f64, f: impl Fn(f64) -> ([f64; 3], [f64; 3])) -> ImuRing {
        let mut r = ImuRing::default();
        let n = (rate_hz * seconds) as usize;
        for i in 0..n {
            let t = i as f64 / rate_hz;
            let (g, a) = f(t);
            r.push((t * 1e9) as i64, g, a);
        }
        r
    }

    #[test]
    fn a_resting_imu_is_still_at_60_hz_and_1_khz() {
        for rate in [60.0, 1000.0] {
            let r = ring(rate, 1.0, |_| ([0.01, -0.01, 0.005], [0.0, 9.81, 0.0]));
            let m = r.motion(r.last_t_ns().unwrap()).unwrap();
            assert!(m.still(), "{rate} Hz: {m:?}");
        }
    }

    #[test]
    fn a_small_shake_is_not_still_but_moderate() {
        // 2 Hz vertical shake, 0.5 m/s^2 amplitude (3 mm): norm std 0.35 m/s^2.
        let r = ring(60.0, 1.0, |t| {
            let a = 0.5 * (2.0 * std::f64::consts::PI * 2.0 * t).sin();
            ([0.0; 3], [0.0, 9.81 + a, 0.0])
        });
        let m = r.motion(r.last_t_ns().unwrap()).unwrap();
        assert!(!m.still(), "{m:?}");
        assert!(m.moderate(), "{m:?}");
    }

    #[test]
    fn too_little_imu_gives_no_verdict() {
        let r = ring(60.0, 0.2, |_| ([0.0; 3], [0.0, 9.81, 0.0]));
        assert!(r.motion(r.last_t_ns().unwrap()).is_none());
    }

    #[test]
    fn the_hold_has_hysteresis() {
        let m = |g: f64, a: f64| Motion {
            gyro_rms: g,
            accel_std: a,
        };
        assert!(m(0.05, 0.1).hold_enter());
        assert!(
            !m(0.15, 0.1).hold_enter() && !m(0.15, 0.1).hold_exit(),
            "between the lines: keep the state"
        );
        assert!(m(0.6, 0.1).hold_exit() && m(0.05, 0.6).hold_exit());
        assert!(
            !m(0.4, 0.1).translating() && m(0.05, 0.3).translating(),
            "rotation alone is no translation evidence"
        );
        assert!(m(0.5, 3.5).shock() && !m(2.0, 1.0).shock());
    }

    /// A device swinging along x (1 Hz, 0.3 m) with level attitude: the
    /// accelerometer double integral matches the true displacements (k = 1)
    /// and is half of doubled displacements (k = 0.5).
    fn swing(scale: f64) -> Option<(f64, f64)> {
        let w = 2.0 * std::f64::consts::PI;
        let r = ring(200.0, 2.0, |t| {
            ([0.0; 3], [-0.3 * w * w * (w * t).sin(), 0.0, 9.81])
        });
        let frames: Vec<PoseSample> = (0..30)
            .map(|i| {
                let t = 0.9 + i as f64 / 30.0;
                PoseSample {
                    t_ns: (t * 1e9) as i64,
                    p: [scale * 0.3 * (w * t).sin(), 0.0, 0.0],
                    q: [0.0, 0.0, 0.0, 1.0],
                    bg: [0.0; 3],
                    ba: [0.0; 3],
                }
            })
            .collect();
        imu_scale(&frames, &r)
    }

    #[test]
    fn the_scale_fit_sees_a_metric_and_a_wrong_scale() {
        let (k, sigma) = swing(1.0).unwrap();
        assert!(
            (k - 1.0).abs() < 0.05 && sigma < SCALE_SIGMA_MAX,
            "{k} {sigma}"
        );
        let (k, _) = swing(2.0).unwrap();
        assert!((k - 0.5).abs() < 0.05, "{k}");
    }
}
