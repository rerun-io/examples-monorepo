//! Live tracking on the device's own sensors: CoreMotion gyro and accelerometer plus camera frames (AVFoundation, or
//! ARKit's frames when ARKit runs beside slam-rs for comparison).

use nalgebra::{Matrix3, Vector3};
use slam_rs::catalog::ImuRow;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// CoreMotion reports acceleration in g with the opposite sign of the specific force the estimator wants (the
/// ARKitScenes fix, #1031: at rest, face up, CoreMotion's z is -1 g).
pub const STANDARD_GRAVITY: f64 = 9.80665;

pub fn specific_force_from_coremotion(accel_g: [f64; 3]) -> [f64; 3] {
    accel_g.map(|a| -a * STANDARD_GRAVITY)
}

/// CoreMotion delivers gyro and accelerometer as separate streams with their own times. The estimator wants both at
/// once: gyro samples are held until the accelerometer has passed them, then get the accelerometer linearly
/// interpolated to their time (as the clip builder does for recorded data).
/// One timed 3-axis sample.
type Sample = (i64, [f64; 3]);

#[derive(Default)]
pub struct ImuPairer {
    gyro: VecDeque<Sample>,
    /// The newest accelerometer sample and the one before it.
    accel: Option<(Sample, Option<Sample>)>,
}

impl ImuPairer {
    pub fn push_gyro(&mut self, t_ns: i64, gyro: [f64; 3]) -> Vec<ImuRow> {
        self.gyro.push_back((t_ns, gyro));
        self.drain()
    }

    /// `accel` is specific force in m/s^2.
    pub fn push_accel(&mut self, t_ns: i64, accel: [f64; 3]) -> Vec<ImuRow> {
        self.accel = Some(match self.accel {
            Some((last, _)) if last.0 < t_ns => ((t_ns, accel), Some(last)),
            Some(pair) => pair,
            None => ((t_ns, accel), None),
        });
        self.drain()
    }

    fn drain(&mut self) -> Vec<ImuRow> {
        let mut out = Vec::new();
        let Some((newest, previous)) = self.accel else {
            return out;
        };
        while let Some(&(t, gyro)) = self.gyro.front() {
            if t > newest.0 {
                break;
            }
            self.gyro.pop_front();
            let accel = match previous {
                Some(older) if t >= older.0 => {
                    let w = (t - older.0) as f64 / (newest.0 - older.0) as f64;
                    std::array::from_fn(|k| older.1[k] + w * (newest.1[k] - older.1[k]))
                }
                // Before the second accelerometer sample: nearest value.
                Some(older) => older.1,
                None => newest.1,
            };
            out.push(ImuRow { t_ns: t, gyro, accel });
        }
        out
    }
}

/// IMU samples from the sensor thread for the tracking thread. `slam_rs::live::ImuQueue` asks the estimator whether
/// the IMU covers a frame, but during the one-camera inertial start the samples go to the bootstrap, not the
/// estimator, so it never does; this feeder applies the replay's rule (`feed_imu_through`) itself.
pub struct ImuFeed {
    buf: Mutex<VecDeque<ImuRow>>,
    ready: Condvar,
    newest_fed: Mutex<Option<i64>>,
}

/// Drops the oldest sample beyond this (40 s at 100 Hz), so a stalled tracker cannot grow memory.
const IMU_FEED_CAPACITY: usize = 4096;

impl Default for ImuFeed {
    fn default() -> Self {
        Self {
            buf: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            newest_fed: Mutex::new(None),
        }
    }
}

impl ImuFeed {
    pub fn push(&self, row: ImuRow) {
        let mut buf = self.buf.lock().unwrap_or_else(|p| p.into_inner());
        if buf.len() >= IMU_FEED_CAPACITY {
            buf.pop_front();
        }
        buf.push_back(row);
        self.ready.notify_one();
    }

    /// Feed samples up to and including the first one after `t_ns`, waiting up to `timeout` for it.
    ///
    /// # Returns
    /// Whether the IMU now reaches past the frame; on `false` the caller drops the frame.
    pub fn feed_through(&self, t_ns: i64, timeout: Duration, mut feed: impl FnMut(ImuRow)) -> bool {
        let deadline = Instant::now() + timeout;
        let mut newest = *self.newest_fed.lock().unwrap_or_else(|p| p.into_inner());
        let mut buf = self.buf.lock().unwrap_or_else(|p| p.into_inner());
        let covered = loop {
            while newest.is_none_or(|n| n <= t_ns) {
                let Some(row) = buf.pop_front() else { break };
                newest = Some(row.t_ns);
                feed(row);
            }
            if newest.is_some_and(|n| n > t_ns) {
                break true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break false;
            }
            buf = self.ready.wait_timeout(buf, left).unwrap_or_else(|p| p.into_inner()).0;
        };
        *self.newest_fed.lock().unwrap_or_else(|p| p.into_inner()) = newest;
        covered
    }
}

/// Area (box) downscale of an 8-bit plane by an integer factor: the same filter as the catalog clips' `AREA`
/// downscale, so live frames look like the frames the phone configuration was tuned on.
pub fn downscale_area(plane: &[u8], width: usize, height: usize, stride: usize, factor: usize) -> Result<Vec<u8>, String> {
    if factor == 0 || stride < width || plane.len() < stride * (height.saturating_sub(1)) + width {
        return Err(format!("downscale: {width}x{height} stride {stride} factor {factor} for {} bytes", plane.len()));
    }
    let (w, h) = (width / factor, height / factor);
    let area = (factor * factor) as u32;
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0u32;
            for dy in 0..factor {
                let row = (y * factor + dy) * stride + x * factor;
                sum += plane[row..row + factor].iter().map(|&v| u32::from(v)).sum::<u32>();
            }
            out[y * w + x] = ((sum + area / 2) / area) as u8;
        }
    }
    Ok(out)
}

/// The largest relative change of `[fx, fy, cx, cy]` from the run's first K, in percent: focus moves the intrinsics,
/// and the estimator keeps the first frame's, so a run states how far they moved.
pub fn k_spread_pct(first: &[f64; 4], k: &[f64; 4]) -> f64 {
    first.iter().zip(k).map(|(a, b)| ((b - a) / a).abs() * 100.0).fold(0.0, f64::max)
}

/// The downscale factor that brings a sensor frame to about 640 px wide, the phone configuration's frame size.
pub fn downscale_factor(width: usize) -> usize {
    (width / 640).max(1)
}

/// Pinhole intrinsics in pixels of a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Intrinsics {
    /// The same intrinsics after an area downscale by `factor`: pixel centres map `(c + 0.5) / d - 0.5`.
    pub fn downscaled(self, factor: usize) -> Self {
        let d = factor as f64;
        Self {
            fx: self.fx / d,
            fy: self.fy / d,
            cx: (self.cx + 0.5) / d - 0.5,
            cy: (self.cy + 0.5) / d - 0.5,
        }
    }
}

/// The phone IMU noise of the ARKitScenes clips (mono-init-r2's phone values x0.5).
pub const GYRO_NOISE: f64 = 0.0036;
pub const ACCEL_NOISE: f64 = 0.0072;
pub const GYRO_BIAS: f64 = 2.55e-6;
pub const ACCEL_BIAS: f64 = 1.05e-5;

/// imu_from_camera rotation `[qx, qy, qz, qw]` for an unrotated sensor buffer: the nominal iPad mount rule
/// `rig_R_imu = Rz((3 - q) * 90 deg) * Rx(180 deg)` (#1031) at q = 0, inverted, the rotation the 41126458 clip uses.
/// Camera buffers arrive in the sensor's own landscape orientation whatever the interface orientation, so q is 0.
pub const IMU_FROM_CAMERA_Q0: [f64; 4] = [std::f64::consts::FRAC_1_SQRT_2, -std::f64::consts::FRAC_1_SQRT_2, 0.0, 0.0];

/// A Basalt calibration for one live camera. The translation stays zero so the configuration's
/// `vio_mono_camera_offset_m` (the phone lever arm) applies.
pub fn calibration_json(k: Intrinsics, width: usize, height: usize, imu_rate_hz: f64) -> String {
    let [qx, qy, qz, qw] = IMU_FROM_CAMERA_Q0;
    serde_json::json!({"value0": {
        "T_imu_cam": [{"px": 0.0, "py": 0.0, "pz": 0.0, "qx": qx, "qy": qy, "qz": qz, "qw": qw}],
        "intrinsics": [{"camera_type": "pinhole", "intrinsics": {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy}}],
        "resolution": [[width, height]],
        "vignette": [],
        "calib_accel_bias": vec![0.0; 9],
        "calib_gyro_bias": vec![0.0; 12],
        "imu_update_rate": imu_rate_hz,
        "gyro_noise_std": vec![GYRO_NOISE; 3],
        "accel_noise_std": vec![ACCEL_NOISE; 3],
        "gyro_bias_std": vec![GYRO_BIAS; 3],
        "accel_bias_std": vec![ACCEL_BIAS; 3],
        "cam_time_offset_ns": 0,
        "gravity_ms2": 9.81,
    }})
    .to_string()
}

/// Rigid (or similarity) alignment of `src` onto `dst` (Umeyama): `dst ~ s R src + t`.
#[derive(Debug, Clone, Copy)]
pub struct Alignment {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
    pub scale: f64,
    /// RMSE of the aligned points, metres.
    pub rmse_m: f64,
    /// Error of the newest pair after alignment, metres.
    pub last_m: f64,
}

pub fn umeyama(src: &[Vector3<f64>], dst: &[Vector3<f64>], with_scale: bool) -> Option<Alignment> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    let mean = |p: &[Vector3<f64>]| p.iter().sum::<Vector3<f64>>() / n as f64;
    let (ms, md) = (mean(src), mean(dst));
    let mut cov = Matrix3::zeros();
    let mut var = 0.0;
    for (s, d) in src.iter().zip(dst) {
        cov += (d - md) * (s - ms).transpose();
        var += (s - ms).norm_squared();
    }
    cov /= n as f64;
    var /= n as f64;
    let svd = cov.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    let mut sign = Matrix3::identity();
    if (u * v_t).determinant() < 0.0 {
        sign[(2, 2)] = -1.0;
    }
    let rotation = u * sign * v_t;
    let scale = if with_scale && var > 1e-12 {
        (Matrix3::from_diagonal(&svd.singular_values) * sign).trace() / var
    } else {
        1.0
    };
    let translation = md - scale * rotation * ms;
    let err = |s: &Vector3<f64>, d: &Vector3<f64>| (scale * rotation * s + translation - d).norm();
    let rmse_m = (src.iter().zip(dst).map(|(s, d)| err(s, d).powi(2)).sum::<f64>() / n as f64).sqrt();
    let last_m = err(&src[n - 1], &dst[n - 1]);
    Some(Alignment {
        rotation,
        translation,
        scale,
        rmse_m,
        last_m,
    })
}

/// slam-rs against ARKit on the same frames: camera positions of both, aligned over the run so far.
#[derive(Default)]
pub struct Drift {
    pub slam: Vec<Vector3<f64>>,
    pub arkit: Vec<Vector3<f64>>,
}

/// The drift numbers after an alignment.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct DriftReport {
    pub pairs: usize,
    pub arkit_path_m: f64,
    pub se3_rmse_m: f64,
    pub se3_last_m: f64,
    pub sim3_rmse_m: f64,
    pub sim3_scale: f64,
}

impl Drift {
    pub fn push(&mut self, slam_camera: Vector3<f64>, arkit_camera: Vector3<f64>) {
        self.slam.push(slam_camera);
        self.arkit.push(arkit_camera);
    }

    /// A new slam-rs world (an estimator reset) starts a new comparison.
    pub fn clear(&mut self) {
        self.slam.clear();
        self.arkit.clear();
    }

    pub fn report(&self) -> Option<(DriftReport, Alignment)> {
        let se3 = umeyama(&self.slam, &self.arkit, false)?;
        let sim3 = umeyama(&self.slam, &self.arkit, true)?;
        let arkit_path_m = self.arkit.windows(2).map(|w| (w[1] - w[0]).norm()).sum();
        Some((
            DriftReport {
                pairs: self.slam.len(),
                arkit_path_m,
                se3_rmse_m: se3.rmse_m,
                se3_last_m: se3.last_m,
                sim3_rmse_m: sim3.rmse_m,
                sim3_scale: sim3.scale,
            },
            se3,
        ))
    }
}

/// The ARKit camera position of a column-major 4x4 `world_from_camera` (simd_float4x4 as 16 floats).
pub fn arkit_position(m: &[f32; 16]) -> Vector3<f64> {
    Vector3::new(f64::from(m[12]), f64::from(m[13]), f64::from(m[14]))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use nalgebra::Rotation3;

    #[test]
    fn coremotion_gravity_becomes_upward_specific_force() {
        assert_eq!(specific_force_from_coremotion([0.0, 0.0, -1.0]), [-0.0, -0.0, STANDARD_GRAVITY]);
    }

    #[test]
    fn gyro_waits_for_the_accelerometer_and_gets_it_interpolated() {
        let mut pairer = ImuPairer::default();
        assert!(pairer.push_gyro(10, [1.0, 0.0, 0.0]).is_empty());
        let rows = pairer.push_accel(0, [0.0, 0.0, 0.0]);
        assert!(rows.is_empty(), "the accelerometer has not passed the gyro yet");
        let rows = pairer.push_accel(20, [2.0, 0.0, 0.0]);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].t_ns, 10);
        assert_eq!(rows[0].accel, [1.0, 0.0, 0.0]);
        let rows = pairer.push_gyro(15, [0.0; 3]);
        assert_eq!((rows[0].t_ns, rows[0].accel[0]), (15, 1.5));
        assert!(pairer.push_gyro(25, [0.0; 3]).is_empty());
        assert_eq!(pairer.push_accel(30, [3.0, 0.0, 0.0])[0].accel[0], 2.5);
    }

    #[test]
    fn an_out_of_order_accelerometer_sample_is_ignored() {
        let mut pairer = ImuPairer::default();
        pairer.push_accel(10, [1.0; 3]);
        pairer.push_accel(5, [9.0; 3]);
        assert_eq!(pairer.push_gyro(10, [0.0; 3])[0].accel, [1.0; 3]);
    }

    fn row(t_ns: i64) -> ImuRow {
        ImuRow { t_ns, gyro: [0.0; 3], accel: [0.0; 3] }
    }

    #[test]
    fn the_feed_stops_after_the_first_sample_past_the_frame() {
        let feed = ImuFeed::default();
        for t in [10, 20, 30, 40] {
            feed.push(row(t));
        }
        let mut fed = Vec::new();
        assert!(feed.feed_through(25, Duration::ZERO, |r| fed.push(r.t_ns)));
        assert_eq!(fed, vec![10, 20, 30]);
        fed.clear();
        assert!(feed.feed_through(28, Duration::ZERO, |r| fed.push(r.t_ns)), "30 already covers 28");
        assert!(fed.is_empty());
        assert!(!feed.feed_through(45, Duration::from_millis(5), |r| fed.push(r.t_ns)), "nothing past 45 yet");
        assert_eq!(fed, vec![40]);
    }

    #[test]
    fn the_feed_waits_for_a_sample_from_another_thread() {
        let feed = std::sync::Arc::new(ImuFeed::default());
        let sender = feed.clone();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            sender.push(row(100));
        });
        assert!(feed.feed_through(50, Duration::from_secs(2), |_| {}));
        thread.join().unwrap();
    }

    #[test]
    fn downscale_averages_blocks_and_honours_the_stride() {
        // 6x3 plane, stride 8 (two padding bytes per row), factor 3 -> 2x1.
        let mut plane = vec![255u8; 8 * 3];
        for y in 0..3 {
            for x in 0..6 {
                plane[y * 8 + x] = if x < 3 { 30 } else { (y * 3 + x - 3) as u8 * 10 };
            }
        }
        assert_eq!(downscale_area(&plane, 6, 3, 8, 3).unwrap(), vec![30, 40]);
        assert!(downscale_area(&plane[..10], 6, 3, 8, 3).is_err());
        assert_eq!(downscale_factor(1920), 3);
        assert_eq!(downscale_factor(320), 1);
    }

    #[test]
    fn the_k_spread_is_the_largest_relative_change() {
        let first = [1500.0, 1500.0, 960.0, 720.0];
        assert_eq!(k_spread_pct(&first, &first), 0.0);
        let spread = k_spread_pct(&first, &[1531.5, 1500.0, 960.0, 720.0]);
        assert!((spread - 2.1).abs() < 1e-9, "{spread}");
    }

    #[test]
    fn intrinsics_scale_with_pixel_centres() {
        let k = Intrinsics { fx: 1500.0, fy: 1500.0, cx: 959.5, cy: 719.5 }.downscaled(3);
        assert_eq!((k.fx, k.cx, k.cy), (500.0, 319.5, 239.5));
    }

    #[test]
    fn the_live_calibration_loads_and_uses_the_mount_rule() {
        let text = calibration_json(Intrinsics { fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0 }, 640, 480, 100.0);
        let calib: slam_rs::calib::Calibration<f64> = slam_rs::calib::Calibration::from_json_str(&text).unwrap();
        assert_eq!(calib.camera_count(), 1);
        let clip: serde_json::Value =
            serde_json::from_str(r#"{"qx":0.7071067811865475,"qy":-0.7071067811865476,"qz":-4.3e-17,"qw":-4.3e-17}"#).unwrap();
        let q = calib.t_i_c[0].rotation.quaternion();
        // Same rotation as the 41126458 clip's T_imu_cam (q and -q are one rotation).
        let dot = q.i * clip["qx"].as_f64().unwrap() + q.j * clip["qy"].as_f64().unwrap();
        assert!((dot.abs() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn umeyama_recovers_a_similarity_and_reports_zero_error() {
        let r = Rotation3::from_euler_angles(0.3, -0.2, 1.1).into_inner();
        let src: Vec<Vector3<f64>> = (0..20).map(|i| Vector3::new(i as f64 * 0.1, (i as f64).sin(), (i % 3) as f64 * 0.2)).collect();
        let dst: Vec<Vector3<f64>> = src.iter().map(|p| 2.0 * r * p + Vector3::new(1.0, 2.0, 3.0)).collect();
        let sim = umeyama(&src, &dst, true).unwrap();
        assert!((sim.scale - 2.0).abs() < 1e-9 && sim.rmse_m < 1e-9);
        let se3 = umeyama(&src, &dst, false).unwrap();
        assert!(se3.scale == 1.0 && se3.rmse_m > 0.1);
        assert!(umeyama(&src[..2], &dst[..2], false).is_none());
    }

    #[test]
    fn drift_reports_path_length_and_clears() {
        let mut drift = Drift::default();
        for i in 0..5 {
            let p = Vector3::new(i as f64, 0.0, (i * i) as f64 * 0.1);
            drift.push(p, p + Vector3::new(0.0, 0.0, 1.0));
        }
        let (report, _) = drift.report().unwrap();
        assert_eq!(report.pairs, 5);
        assert!(report.se3_rmse_m < 1e-9 && (report.sim3_scale - 1.0).abs() < 1e-9);
        assert!(report.arkit_path_m > 4.0);
        drift.clear();
        assert!(drift.report().is_none());
    }

    #[test]
    fn arkit_position_is_the_last_column() {
        let mut m = [0.0f32; 16];
        m[12] = 1.0;
        m[13] = 2.0;
        m[14] = 3.0;
        assert_eq!(arkit_position(&m), Vector3::new(1.0, 2.0, 3.0));
    }
}
