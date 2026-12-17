//! Live sensor helpers: CoreMotion gyro/accel pairing, 3x area downscale, live mono calibration, and Umeyama drift.

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use slam_rs::calib::{Calibration, CameraParts, ImuParts};
use slam_rs::catalog::ImuRow;
use std::collections::VecDeque;

/// CoreMotion reports acceleration in g with the opposite sign of specific force.
pub const STANDARD_GRAVITY: f64 = 9.80665;

pub fn specific_force_from_coremotion(accel_g: [f64; 3]) -> [f64; 3] {
    accel_g.map(|a| -a * STANDARD_GRAVITY)
}

type Sample = (i64, [f64; 3]);

/// Pair CoreMotion's separate gyro and accelerometer streams by interpolating accel onto each gyro timestamp.
#[derive(Default)]
pub struct ImuPairer {
    gyro: VecDeque<Sample>,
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
                Some(older) => older.1,
                None => newest.1,
            };
            out.push(ImuRow {
                t_ns: t,
                gyro,
                accel,
            });
        }
        out
    }
}

/// Area (box) downscale of an 8-bit luma plane by an integer factor, reusing `kornia-staging-imgproc`'s
/// NEON-accelerated 3x3 area kernel when `factor > 1`.
pub fn downscale_area(
    plane: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    factor: usize,
) -> Result<Vec<u8>, String> {
    if factor == 0 || stride < width || plane.len() < stride * (height.saturating_sub(1)) + width {
        return Err(format!(
            "downscale: {width}x{height} stride {stride} factor {factor} for {} bytes",
            plane.len()
        ));
    }
    let (w, h) = (width / factor, height / factor);
    let mut out = vec![0u8; w * h];
    if factor == 1 {
        for (src, dst) in plane.chunks(stride).take(h).zip(out.chunks_exact_mut(w)) {
            dst.copy_from_slice(&src[..w]);
        }
    } else {
        kornia_staging_imgproc::resize::resize_area_u8_into::<1>(
            plane,
            (w * factor, h * factor),
            stride,
            &mut out,
            (w, h),
        )
        .map_err(|e| format!("downscale: {e}"))?;
    }
    Ok(out)
}

/// Largest relative change of `[fx, fy, cx, cy]` from the first frame's K, in percent.
pub fn k_spread_pct(first: &[f64; 4], k: &[f64; 4]) -> f64 {
    first
        .iter()
        .zip(k)
        .map(|(a, b)| ((b - a) / a).abs() * 100.0)
        .fold(0.0, f64::max)
}

/// Downscale factor bringing a sensor frame to ~640 px wide (matching `mono_phone_config.json`).
pub fn downscale_factor(width: usize) -> usize {
    (width / 640).max(1)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Intrinsics {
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

/// Phone IMU noise model from `slam.toml`'s `[arkitscenes]` (mono-init-r2 phone values x0.5).
pub const GYRO_NOISE: f64 = 0.0036;
pub const ACCEL_NOISE: f64 = 0.0072;
pub const GYRO_BIAS: f64 = 2.55e-6;
pub const ACCEL_BIAS: f64 = 1.05e-5;

/// Nominal iPad `imu_from_camera` rotation `[qx, qy, qz, qw]` at sensor orientation (`q = 0`).
pub const IMU_FROM_CAMERA_Q0: [f64; 4] = [
    std::f64::consts::FRAC_1_SQRT_2,
    -std::f64::consts::FRAC_1_SQRT_2,
    0.0,
    0.0,
];

/// Typed Basalt calibration for one live wide camera; translation is zero so `vio_mono_camera_offset_m` applies.
pub fn calibration(
    k: Intrinsics,
    width: usize,
    height: usize,
    imu_rate_hz: f64,
) -> Result<Calibration<f64>, String> {
    let [qx, qy, qz, qw] = IMU_FROM_CAMERA_Q0;
    let r = UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz)).to_rotation_matrix();
    let m = r.matrix();
    let camera = CameraParts {
        width: width as u32,
        height: height as u32,
        fx: k.fx,
        fy: k.fy,
        cx: k.cx,
        cy: k.cy,
        model: "pinhole".to_owned(),
        distortion: Vec::new(),
        distortion_valid_radius: None,
        readout_s: None,
        imu_t_cam_row_major: [
            m[(0, 0)],
            m[(0, 1)],
            m[(0, 2)],
            0.0,
            m[(1, 0)],
            m[(1, 1)],
            m[(1, 2)],
            0.0,
            m[(2, 0)],
            m[(2, 1)],
            m[(2, 2)],
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
    };
    let imu = ImuParts {
        frequency_hz: imu_rate_hz,
        gyro_noise_std: GYRO_NOISE,
        accel_noise_std: ACCEL_NOISE,
        gyro_bias_std: GYRO_BIAS,
        accel_bias_std: ACCEL_BIAS,
        cam_time_offset_ns: 0,
        gravity_ms2: Some(9.81),
    };
    Calibration::from_catalog_parts(&[camera], &imu).map_err(|e| format!("calib: {e:?}"))
}

/// Rigid (SE(3)) or similarity (Sim(3)) alignment of `src` onto `dst`: `dst ~ s * R * src + t`.
#[derive(Debug, Clone, Copy)]
pub struct Alignment {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
    pub scale: f64,
    pub rmse_m: f64,
    pub last_m: f64,
}

#[cfg(test)]
fn umeyama(src: &[Vector3<f64>], dst: &[Vector3<f64>], with_scale: bool) -> Option<Alignment> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    let inv_n = 1.0 / n as f64;
    let ms: Vector3<f64> = src.iter().copied().sum::<Vector3<f64>>() * inv_n;
    let md: Vector3<f64> = dst.iter().copied().sum::<Vector3<f64>>() * inv_n;
    let mut cov = Matrix3::<f64>::zeros();
    let mut var = 0.0;
    for (s, d) in src.iter().zip(dst) {
        let ds = s - ms;
        let dd = d - md;
        var += ds.norm_squared();
        cov += dd * ds.transpose();
    }
    cov *= inv_n;
    var *= inv_n;
    let svd = cov.svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return None;
    };
    let mut sign = Matrix3::<f64>::identity();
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
    let rmse_m = (src
        .iter()
        .zip(dst)
        .map(|(s, d)| err(s, d).powi(2))
        .sum::<f64>()
        * inv_n)
        .sqrt();
    let last_m = err(&src[n - 1], &dst[n - 1]);
    Some(Alignment {
        rotation,
        translation,
        scale,
        rmse_m,
        last_m,
    })
}

/// Online slam-rs vs ARKit camera trajectory comparison in O(1) memory and O(1) time per frame.
/// Running sums are shifted by the first pair `(s0, d0)` to avoid catastrophic cancellation.
#[derive(Default)]
pub struct Drift {
    n: usize,
    origin: Option<(Vector3<f64>, Vector3<f64>)>,
    sum_s: Vector3<f64>,
    sum_d: Vector3<f64>,
    sum_ds_t: Matrix3<f64>,
    sum_s2: f64,
    sum_d2: f64,
    arkit_path_m: f64,
    last: Option<(Vector3<f64>, Vector3<f64>)>,
}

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
        let (s0, d0) = *self.origin.get_or_insert((slam_camera, arkit_camera));
        if let Some((_, prev_d)) = self.last {
            self.arkit_path_m += (arkit_camera - prev_d).norm();
        }
        let ds = slam_camera - s0;
        let dd = arkit_camera - d0;
        self.n += 1;
        self.sum_s += ds;
        self.sum_d += dd;
        self.sum_ds_t += dd * ds.transpose();
        self.sum_s2 += ds.norm_squared();
        self.sum_d2 += dd.norm_squared();
        self.last = Some((slam_camera, arkit_camera));
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    fn align(&self, with_scale: bool) -> Option<Alignment> {
        if self.n < 3 {
            return None;
        }
        let (s0, d0) = self.origin?;
        let (last_s, last_d) = self.last?;
        let inv_n = 1.0 / self.n as f64;
        let ms_rel = self.sum_s * inv_n;
        let md_rel = self.sum_d * inv_n;
        let ms = s0 + ms_rel;
        let md = d0 + md_rel;
        let cov = self.sum_ds_t * inv_n - md_rel * ms_rel.transpose();
        let var_s = (self.sum_s2 * inv_n - ms_rel.norm_squared()).max(0.0);
        let var_d = (self.sum_d2 * inv_n - md_rel.norm_squared()).max(0.0);
        let svd = cov.svd(true, true);
        let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
            return None;
        };
        let mut sign = Matrix3::<f64>::identity();
        if (u * v_t).determinant() < 0.0 {
            sign[(2, 2)] = -1.0;
        }
        let rotation = u * sign * v_t;
        let trace = (Matrix3::from_diagonal(&svd.singular_values) * sign).trace();
        let scale = if with_scale && var_s > 1e-12 {
            trace / var_s
        } else {
            1.0
        };
        let translation = md - scale * rotation * ms;
        let mse = (scale * scale * var_s + var_d - 2.0 * scale * trace).max(0.0);
        let rmse_m = mse.sqrt();
        let last_m = (scale * rotation * last_s + translation - last_d).norm();
        Some(Alignment {
            rotation,
            translation,
            scale,
            rmse_m,
            last_m,
        })
    }

    pub fn se3(&self) -> Option<Alignment> {
        self.align(false)
    }

    pub fn report(&self) -> Option<(DriftReport, Alignment)> {
        let se3 = self.align(false)?;
        let sim3 = self.align(true)?;
        Some((
            DriftReport {
                pairs: self.n,
                arkit_path_m: self.arkit_path_m,
                se3_rmse_m: se3.rmse_m,
                se3_last_m: se3.last_m,
                sim3_rmse_m: sim3.rmse_m,
                sim3_scale: sim3.scale,
            },
            se3,
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use nalgebra::Rotation3;

    #[test]
    fn coremotion_gravity_becomes_upward_specific_force() {
        assert_eq!(
            specific_force_from_coremotion([0.0, 0.0, -1.0]),
            [-0.0, -0.0, STANDARD_GRAVITY]
        );
    }

    #[test]
    fn gyro_waits_for_the_accelerometer_and_gets_it_interpolated() {
        let mut pairer = ImuPairer::default();
        assert!(pairer.push_gyro(10, [1.0, 0.0, 0.0]).is_empty());
        assert!(pairer.push_accel(0, [0.0, 0.0, 0.0]).is_empty());
        let rows = pairer.push_accel(20, [2.0, 0.0, 0.0]);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].t_ns, rows[0].accel[0]), (10, 1.0));
        let rows = pairer.push_gyro(15, [0.0; 3]);
        assert_eq!((rows[0].t_ns, rows[0].accel[0]), (15, 1.5));
    }

    #[test]
    fn downscale_averages_blocks_and_honours_stride() {
        let mut plane = vec![255u8; 8 * 3];
        for y in 0..3 {
            for x in 0..6 {
                plane[y * 8 + x] = if x < 3 {
                    30
                } else {
                    (y * 3 + x - 3) as u8 * 10
                };
            }
        }
        assert_eq!(downscale_area(&plane, 6, 3, 8, 3).unwrap(), vec![30, 40]);
        assert_eq!(downscale_factor(1920), 3);
        assert_eq!(downscale_factor(320), 1);
    }

    #[test]
    fn live_calibration_loads_and_matches_mount_rule() {
        let calib = calibration(
            Intrinsics {
                fx: 500.0,
                fy: 500.0,
                cx: 320.0,
                cy: 240.0,
            },
            640,
            480,
            100.0,
        )
        .unwrap();
        assert_eq!(calib.camera_count(), 1);
        assert_eq!(calib.resolution[0], [640, 480]);
        let q = calib.t_i_c[0].rotation.quaternion();
        let dot = q.i * IMU_FROM_CAMERA_Q0[0]
            + q.j * IMU_FROM_CAMERA_Q0[1]
            + q.k * IMU_FROM_CAMERA_Q0[2]
            + q.w * IMU_FROM_CAMERA_Q0[3];
        assert!((dot.abs() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn umeyama_recovers_similarity_with_zero_error() {
        let r = Rotation3::from_euler_angles(0.3, -0.2, 1.1).into_inner();
        let src: Vec<Vector3<f64>> = (0..20)
            .map(|i| Vector3::new(i as f64 * 0.1, (i as f64).sin(), (i % 3) as f64 * 0.2))
            .collect();
        let dst: Vec<Vector3<f64>> = src
            .iter()
            .map(|p| 2.0 * r * p + Vector3::new(1.0, 2.0, 3.0))
            .collect();
        let sim = umeyama(&src, &dst, true).unwrap();
        assert!((sim.scale - 2.0).abs() < 1e-9 && sim.rmse_m < 1e-9);
    }

    #[test]
    fn running_drift_matches_batch_umeyama() {
        let r = Rotation3::from_euler_angles(0.3, -0.2, 1.1).into_inner();
        let offset = Vector3::new(1000.0, -500.0, 250.0);
        let src: Vec<Vector3<f64>> = (0..50)
            .map(|i| {
                let f = i as f64;
                offset + Vector3::new(f * 0.1, f.sin(), (i % 5) as f64 * 0.25)
            })
            .collect();
        let dst: Vec<Vector3<f64>> = src
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let noise = Vector3::new(
                    ((i * 7) % 11) as f64 * 0.003,
                    ((i * 3) % 13) as f64 * -0.002,
                    ((i * 5) % 7) as f64 * 0.004,
                );
                1.35 * r * p + Vector3::new(1.0, 2.0, 3.0) + noise
            })
            .collect();
        let mut drift = Drift::default();
        for (&s, &d) in src.iter().zip(&dst) {
            drift.push(s, d);
        }
        let (report, running_se3) = drift.report().unwrap();
        let batch_se3 = umeyama(&src, &dst, false).unwrap();
        let batch_sim3 = umeyama(&src, &dst, true).unwrap();
        let batch_path: f64 = dst.windows(2).map(|w| (w[1] - w[0]).norm()).sum();

        assert_eq!(report.pairs, src.len());
        assert!((report.arkit_path_m - batch_path).abs() < 1e-11);
        assert!((report.se3_rmse_m - batch_se3.rmse_m).abs() < 1e-11);
        assert!((report.se3_last_m - batch_se3.last_m).abs() < 1e-11);
        assert!((report.sim3_rmse_m - batch_sim3.rmse_m).abs() < 1e-11);
        assert!((report.sim3_scale - batch_sim3.scale).abs() < 1e-11);
        assert!((running_se3.rotation - batch_se3.rotation).norm() < 1e-11);
        assert!((running_se3.translation - batch_se3.translation).norm() < 1e-9);

        drift.clear();
        assert!(drift.report().is_none());
    }
}
