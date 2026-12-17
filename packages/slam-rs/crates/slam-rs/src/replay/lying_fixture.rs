//! Physically consistent synthetic lying-down -> stand-up -> walk stereo-inertial fixture for
//! recovery and cross-entry-point parity tests (CLI, iOS/iPad, K1, RoboCap).
//!
//! Driven from one C2-continuous pose trajectory `T_w_i(t)` with exact body angular velocity
//! `omega_b(t)` and specific force `a_b(t) = R(t)^T (a_w(t) + g)` plus optional zero-mean shock
//! excitation, using [`VioConfig::default()`]'s canonical init-gate thresholds.

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};

use crate::calib::{BasaltCamera, Calibration, PinholeParams};
use crate::catalog::ImuRow;
use crate::config::VioConfig;
use crate::lie::{Se3, So3};
use crate::replay::{Clip, PixelSource, ReplayInput};

const WIDTH: usize = 320;
const HEIGHT: usize = 240;
const FOCAL: f64 = 180.0;
const BASELINE_M: f64 = 0.07;
const FRAME_NS: i64 = 33_333_333; // 30 Hz
const IMU_NS: i64 = 5_000_000; // 200 Hz
const GRAVITY: f64 = 9.81;
const Z_LIE_BLANK: f64 = 0.25;
const Z_LIE_TEXTURED: f64 = 0.65;
const Z_STAND: f64 = 0.90;

/// Which initial ground view / stand-up transition to synthesize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LyingToStandingMode {
    /// Starts lying face-down on a featureless floor (`NoVisualFeatures`), stands up through a
    /// C2 pitch + 0.65 m rise with zero-mean shock vibration + brief lulls, then initializes
    /// upright once calm for `vio_init_min_calm_ms` and walks.
    BlankFloor,
    /// Starts lying face-down on a textured floor (`z = 0.65 m`), then executes a smooth C2 90 deg
    /// stand-up with a real `0.25 m` rise (`z = 0.65 -> 0.90 m`) and visible room texture so VIO
    /// tracks continuously through the entire stand-up and walk with 0 resets.
    SmoothTracked,
    /// Starts lying face-down on a textured floor (`z = 0.65 m`) so VIO initializes while lying
    /// (gravity along body `+X`), then undergoes a C2 90 deg stand-up + `0.25 m` rise with
    /// zero-mean shock vibration and motion-blur visual loss, resets once (`VisualLoss`),
    /// re-anchors 4-DoF upright in the same gravity-aligned world frame, and walks.
    TexturedFloorWithShock,
}

/// Ground-truth timing and geometry metadata for a [`LyingToStandingFixture`].
#[derive(Debug, Clone, Copy)]
pub struct LyingToStandingMeta {
    pub mode: LyingToStandingMode,
    pub t0_ns: i64,
    pub yaw_rad: f64,
    pub z_lie: f64,
    pub z_stand: f64,
    pub stand_start_s: f64,
    pub stand_end_s: f64,
    pub walk_start_s: f64,
}

impl LyingToStandingMeta {
    /// Ground-truth rig pose `T_w_i(t_ns)` on the smooth C2 trajectory.
    pub fn ground_truth_pose(&self, t_ns: i64) -> Se3<f64> {
        let t_s = (t_ns - self.t0_ns) as f64 * 1e-9;
        trajectory_at(
            t_s,
            self.yaw_rad,
            self.z_lie,
            self.z_stand,
            self.stand_start_s,
            self.stand_end_s,
            self.walk_start_s,
        )
        .0
    }
}

/// Complete synthetic lying-down -> stand-up replay input, canonical config, and timing metadata.
pub struct LyingToStandingFixture {
    pub meta: LyingToStandingMeta,
    pub input: ReplayInput,
    pub config: VioConfig,
}

impl LyingToStandingFixture {
    /// Ground-truth rig pose `T_w_i(t_ns)` on the smooth C2 trajectory.
    pub fn ground_truth_pose(&self, t_ns: i64) -> Se3<f64> {
        self.meta.ground_truth_pose(t_ns)
    }

    /// Write this fixture as an `exoego:v2` `.rrd` (static calibration, `simplecv.Gravity`,
    /// `simplecv.ImuCalibration`, `simplecv.ImuTimeShift`, temporal `cam_0{0,1}` `Transform3D`
    /// extrinsics, IMU, and `pinhole/luma` images) for cross-entry-point CLI/iOS/live parity.
    #[cfg(feature = "catalog")]
    pub fn to_rrd(&self, path: &std::path::Path) -> Result<(), String> {
        use std::sync::Arc;

        use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
        use re_chunk::external::re_log_types::{
            StoreId, external::re_types_core::ComponentDescriptor,
        };
        use re_chunk::{Chunk, RowId, TimeInt, TimePoint, Timeline};
        use re_log_encoding::Encoder;
        use re_log_msg::LogMsg;
        use re_sdk_types::archetypes::{Image, Pinhole, Scalars, Transform3D};
        use re_sdk_types::encodings::Quaternion as RrQuat;

        let PixelSource::Memory(ref bytes) = self.input.pixels else {
            return Err("LyingToStandingFixture::to_rrd expects in-memory pixels".into());
        };
        let exts = self
            .input
            .frame_extrinsics
            .as_ref()
            .ok_or("fixture missing frame_extrinsics")?;
        let calib = &self.input.calibration;
        let desc = ComponentDescriptor::partial;
        let f64_arr = |v: &[f64]| -> ArrayRef { Arc::new(Float64Array::from(v.to_vec())) };
        let str_arr = |v: &[&str]| -> ArrayRef { Arc::new(StringArray::from(v.to_vec())) };
        let i64_arr = |v: &[i64]| -> ArrayRef { Arc::new(Int64Array::from(v.to_vec())) };
        let timeline = Timeline::new_duration("robot_time");
        let tp = |t_ns: i64| TimePoint::from([(timeline, TimeInt::new_temporal(t_ns))]);

        let mut chunks: Vec<Chunk> = vec![
            Chunk::builder("/world")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [(
                        desc("simplecv.Gravity:magnitude_ms2"),
                        f64_arr(&[calib.gravity_ms2]),
                    )],
                )
                .build()
                .map_err(|e| e.to_string())?,
            Chunk::builder("/world/rig_00")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [(desc("reference"), str_arr(&["imu_00"]))],
                )
                .build()
                .map_err(|e| e.to_string())?,
            Chunk::builder("/world/rig_00/imu_00")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [
                        (
                            desc("simplecv.ImuCalibration:gyro_noise_density"),
                            f64_arr(&[calib.gyro_noise_std.x]),
                        ),
                        (
                            desc("simplecv.ImuCalibration:accel_noise_density"),
                            f64_arr(&[calib.accel_noise_std.x]),
                        ),
                        (
                            desc("simplecv.ImuCalibration:gyro_bias_random_walk"),
                            f64_arr(&[calib.gyro_bias_std.x]),
                        ),
                        (
                            desc("simplecv.ImuCalibration:accel_bias_random_walk"),
                            f64_arr(&[calib.accel_bias_std.x]),
                        ),
                        (desc("simplecv.ImuTimeShift:applied_ns"), i64_arr(&[0])),
                    ],
                )
                .with_archetype_auto_row(
                    TimePoint::STATIC,
                    &Transform3D::from_translation_rotation([0.0f32; 3], RrQuat::IDENTITY),
                )
                .build()
                .map_err(|e| e.to_string())?,
        ];

        for cam in 0..2 {
            let [w, h] = calib.resolution[cam];
            let BasaltCamera::Pinhole(pin) = calib.intrinsics[cam] else {
                return Err("fixture expects pinhole intrinsics".into());
            };
            chunks.push(
                Chunk::builder(format!("/world/rig_00/cam_0{cam}"))
                    .with_row(
                        RowId::new(),
                        TimePoint::STATIC,
                        [(desc("camera_model"), str_arr(&["pinhole"]))],
                    )
                    .build()
                    .map_err(|e| e.to_string())?,
            );
            chunks.push(
                Chunk::builder(format!("/world/rig_00/cam_0{cam}/pinhole"))
                    .with_archetype_auto_row(
                        TimePoint::STATIC,
                        &Pinhole::from_focal_length_and_resolution(
                            [pin.fx as f32, pin.fy as f32],
                            [w as f32, h as f32],
                        ),
                    )
                    .build()
                    .map_err(|e| e.to_string())?,
            );
        }

        let mut gyro_b = Chunk::builder("/world/rig_00/imu_00/gyro");
        let mut accel_b = Chunk::builder("/world/rig_00/imu_00/accel");
        for row in &self.input.imu {
            let t = tp(row.t_ns);
            gyro_b = gyro_b.with_archetype_auto_row(t.clone(), &Scalars::new(row.gyro));
            accel_b = accel_b.with_archetype_auto_row(t, &Scalars::new(row.accel));
        }
        chunks.push(gyro_b.build().map_err(|e| e.to_string())?);
        chunks.push(accel_b.build().map_err(|e| e.to_string())?);

        let cam_bytes = WIDTH * HEIGHT;
        let frame_bytes = 2 * cam_bytes;
        for cam in 0..2 {
            let mut tf_b = Chunk::builder(format!("/world/rig_00/cam_0{cam}"));
            let mut luma_b = Chunk::builder(format!("/world/rig_00/cam_0{cam}/pinhole/luma"));
            for (i, &t_ns) in self.input.clip.frame_t_ns.iter().enumerate() {
                let t = tp(t_ns);
                let base = i * frame_bytes;
                let ext = &exts[i][cam];
                let q = ext.rotation.quaternion();
                let tf = Transform3D::from_translation_rotation(
                    [
                        ext.translation.x as f32,
                        ext.translation.y as f32,
                        ext.translation.z as f32,
                    ],
                    RrQuat::from_xyzw([q.i as f32, q.j as f32, q.k as f32, q.w as f32]),
                );
                tf_b = tf_b.with_archetype_auto_row(t.clone(), &tf);
                let slice = &bytes[base + cam * cam_bytes..base + (cam + 1) * cam_bytes];
                luma_b = luma_b.with_archetype_auto_row(
                    t,
                    &Image::from_l8(slice, [WIDTH as u32, HEIGHT as u32]),
                );
            }
            chunks.push(tf_b.build().map_err(|e| e.to_string())?);
            chunks.push(luma_b.build().map_err(|e| e.to_string())?);
        }

        let store_id = StoreId::recording(
            "slam_rs_lying_fixture",
            self.input.clip.segment_id.as_str(),
        );
        let mut encoder = Encoder::local().map_err(|e| e.to_string())?;
        for chunk in &chunks {
            let arrow_msg = chunk.to_arrow_msg().map_err(|e| e.to_string())?;
            encoder
                .append(&LogMsg::ArrowMsg(store_id.clone(), arrow_msg))
                .map_err(|e| e.to_string())?;
        }
        encoder.finish().map_err(|e| e.to_string())?;
        std::fs::write(path, encoder.into_inner().map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())
    }
}

/// Quintic C2 smoothstep `s(u) = 10 u^3 - 15 u^4 + 6 u^5` and its first two derivatives.
fn quintic(u: f64) -> (f64, f64, f64) {
    let u = u.clamp(0.0, 1.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let s = u3 * (10.0 - 15.0 * u + 6.0 * u2);
    let ds = 30.0 * u2 * (1.0 - u) * (1.0 - u);
    let d2s = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u);
    (s, ds, d2s)
}

/// Smooth post-stand-up walking displacement `(dp, world_accel)` at `t_s` after `walk_start_s`.
pub fn walk_displacement(t_s: f64, walk_start_s: f64, yaw_rad: f64) -> (Vector3<f64>, Vector3<f64>) {
    if t_s <= walk_start_s {
        return (Vector3::zeros(), Vector3::zeros());
    }
    let tau = t_s - walk_start_s;
    let w = std::f64::consts::TAU / 3.0;
    let ax = 0.20;
    let ay = 0.10;
    let local_p = Vector3::new(
        ax * (1.0 - (w * tau).cos()),
        ay * (1.0 - (w * tau).cos()),
        0.0,
    );
    let local_a = Vector3::new(
        ax * w * w * (w * tau).cos(),
        ay * w * w * (w * tau).cos(),
        0.0,
    );
    let r = So3::exp(&Vector3::new(0.0, 0.0, yaw_rad));
    (r * local_p, r * local_a)
}

/// Exact C2 trajectory `(T_w_i, omega_body, accel_world)` at time `t_s`.
///
/// With constant world yaw and pitch `theta(t)` about body `+Y`, `R(t) = R_z(yaw) * R_y(theta(t))`
/// satisfies `R_dot = R * [omega_b]_x` with exact body angular rate `omega_b = [0, theta_dot, 0]`.
fn trajectory_at(
    t_s: f64,
    yaw_rad: f64,
    z_lie: f64,
    z_stand: f64,
    stand_start_s: f64,
    stand_end_s: f64,
    walk_start_s: f64,
) -> (Se3<f64>, Vector3<f64>, Vector3<f64>) {
    let r_yaw = So3::exp(&Vector3::new(0.0, 0.0, yaw_rad));
    if t_s < stand_start_s {
        let r = r_yaw * So3::exp(&Vector3::new(0.0, std::f64::consts::FRAC_PI_2, 0.0));
        return (
            Se3::new(r, Vector3::new(0.0, 0.0, z_lie)),
            Vector3::zeros(),
            Vector3::zeros(),
        );
    }
    if t_s < stand_end_s {
        let dur = stand_end_s - stand_start_s;
        let u = (t_s - stand_start_s) / dur;
        let (s, ds, d2s) = quintic(u);
        let pitch = std::f64::consts::FRAC_PI_2 * (1.0 - s);
        let pitch_dot = -std::f64::consts::FRAC_PI_2 * ds / dur;
        let z = z_lie + (z_stand - z_lie) * s;
        let z_ddot = (z_stand - z_lie) * d2s / (dur * dur);
        let r = r_yaw * So3::exp(&Vector3::new(0.0, pitch, 0.0));
        return (
            Se3::new(r, Vector3::new(0.0, 0.0, z)),
            Vector3::new(0.0, pitch_dot, 0.0),
            Vector3::new(0.0, 0.0, z_ddot),
        );
    }
    let (dp, world_a) = walk_displacement(t_s, walk_start_s, yaw_rad);
    (
        Se3::new(r_yaw, Vector3::new(0.0, 0.0, z_stand) + dp),
        Vector3::zeros(),
        world_a,
    )
}

/// 4-DoF (yaw about world `+Z` + translation) optimal alignment RMSE (ATE in metres) between
/// estimated positions and ground-truth positions at the same timestamps.
pub fn aligned_ate_4dof(est: &[Vector3<f64>], gt: &[Vector3<f64>]) -> f64 {
    assert_eq!(est.len(), gt.len());
    assert!(!est.is_empty());
    let n = est.len() as f64;
    let mu_e: Vector3<f64> = est.iter().copied().sum::<Vector3<f64>>() / n;
    let mu_g: Vector3<f64> = gt.iter().copied().sum::<Vector3<f64>>() / n;
    let (mut c, mut s) = (0.0_f64, 0.0_f64);
    for (e, g) in est.iter().zip(gt) {
        let de = e - mu_e;
        let dg = g - mu_g;
        c += de.x * dg.x + de.y * dg.y;
        s += de.x * dg.y - de.y * dg.x;
    }
    let yaw = s.atan2(c);
    let r = So3::exp(&Vector3::new(0.0, 0.0, yaw));
    let t = mu_g - r * mu_e;
    let sq: f64 = est
        .iter()
        .zip(gt)
        .map(|(e, g)| (r * *e + t - *g).norm_squared())
        .sum();
    (sq / n).sqrt()
}

fn head_extrinsics(head_pitch_rad: f64) -> [Se3<f64>; 2] {
    // Optical frame (RDF) mounted on a pitching head above the body IMU (FLU: +X fwd, +Y left, +Z up).
    let r_flu_rdf = So3::from_unit_quaternion(UnitQuaternion::from_rotation_matrix(
        &Rotation3::from_matrix_unchecked(Matrix3::new(
            0.0, 0.0, 1.0, //
            -1.0, 0.0, 0.0, //
            0.0, -1.0, 0.0,
        )),
    ));
    let r_pitch = So3::exp(&Vector3::new(0.0, head_pitch_rad, 0.0));
    let t_neck = Vector3::new(0.06, 0.035, 0.25);
    let left = Se3::new(r_pitch * r_flu_rdf, t_neck);
    let right = left * Se3::new(So3::identity(), Vector3::new(BASELINE_M, 0.0, 0.0));
    [left, right]
}

fn stereo_calibration() -> Calibration<f64> {
    let ext = head_extrinsics(0.0);
    let cam = BasaltCamera::Pinhole(PinholeParams {
        fx: FOCAL,
        fy: FOCAL,
        cx: WIDTH as f64 / 2.0,
        cy: HEIGHT as f64 / 2.0,
    });
    Calibration {
        t_i_c: ext.to_vec(),
        intrinsics: vec![cam, cam],
        resolution: vec![[WIDTH as u32, HEIGHT as u32]; 2],
        readout_s: vec![None; 2],
        imu_update_rate: 200.0,
        gravity_ms2: GRAVITY,
        gyro_noise_std: Vector3::from_element(5e-4),
        accel_noise_std: Vector3::from_element(1.5e-2),
        gyro_bias_std: Vector3::from_element(1e-5),
        accel_bias_std: Vector3::from_element(1e-3),
        cam_time_offset_ns: 0,
        calib_gyro_bias: crate::calib::CalibGyroBias::default(),
        calib_accel_bias: crate::calib::CalibAccelBias::default(),
        vignette: Vec::new(),
        unknown: Default::default(),
    }
}

fn stereo_config() -> VioConfig {
    // Inherits VioConfig::default()'s canonical InitGate limits (1.0 rad/s, 1.0 m/s^2, 250 ms).
    VioConfig {
        optical_flow_detection_grid_size: 24,
        optical_flow_image_safe_radius: 0.0,
        port_redetect_survivor_ratio: 0.85,
        port_frame_update_max_iterations: 5,
        port_frontend_lag: true,
        port_keyframe_solve_deferred: true,
        ..VioConfig::default()
    }
}

fn hash_tex(u: f64, v: f64, cell: f64) -> u8 {
    let (gx, gy) = (u / cell, v / cell);
    let (ix, iy) = (gx.floor(), gy.floor());
    let (fx, fy) = (gx - ix, gy - iy);
    let val = |i: f64, j: f64| {
        let h = ((i as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (j as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_mul(0x1656_67B1_9E37_79F9);
        30.0 + (h >> 56) as f64 * (195.0 / 255.0)
    };
    let top = val(ix, iy) * (1.0 - fx) + val(ix + 1.0, iy) * fx;
    let bot = val(ix, iy + 1.0) * (1.0 - fx) + val(ix + 1.0, iy + 1.0) * fx;
    (top * (1.0 - fy) + bot * fy).round() as u8
}

fn render_room(t_w_c: &Se3<f64>, blank_floor: bool) -> Vec<u8> {
    let mut pixels = vec![128u8; WIDTH * HEIGHT];
    let o = t_w_c.translation;
    for v in 0..HEIGHT {
        let dy = (v as f64 - HEIGHT as f64 / 2.0) / FOCAL;
        for u in 0..WIDTH {
            let dx = (u as f64 - WIDTH as f64 / 2.0) / FOCAL;
            let d = t_w_c.rotation * Vector3::new(dx, dy, 1.0);
            let mut best_t = f64::INFINITY;
            let mut color = 128u8;
            if d.z < -1e-6 {
                let t = -o.z / d.z;
                if t > 0.05 && t < best_t {
                    best_t = t;
                    let p = o + d * t;
                    color = if blank_floor {
                        120
                    } else {
                        hash_tex(p.x, p.y, 0.06)
                    };
                }
            }
            if d.z > 1e-6 {
                let t = (3.0 - o.z) / d.z;
                if t > 0.05 && t < best_t {
                    best_t = t;
                    let p = o + d * t;
                    color = hash_tex(p.x + 11.0, p.y, 0.12);
                }
            }
            for (wall_x, seed) in [(3.0, 23.0), (-3.0, 37.0)] {
                if d.x.abs() > 1e-6 {
                    let t = (wall_x - o.x) / d.x;
                    if t > 0.05 && t < best_t {
                        best_t = t;
                        let p = o + d * t;
                        color = hash_tex(p.y + seed, p.z, 0.10);
                    }
                }
            }
            for (wall_y, seed) in [(3.0, 53.0), (-3.0, 71.0)] {
                if d.y.abs() > 1e-6 {
                    let t = (wall_y - o.y) / d.y;
                    if t > 0.05 && t < best_t {
                        best_t = t;
                        let p = o + d * t;
                        color = hash_tex(p.x + seed, p.z, 0.10);
                    }
                }
            }
            pixels[v * WIDTH + u] = color;
        }
    }
    pixels
}

/// Build a deterministic, physically consistent synthetic stereo-inertial lying-down -> stand-up
/// -> walk sequence with per-frame pitching head extrinsics (`frame_extrinsics`).
pub fn lying_to_standing_fixture(mode: LyingToStandingMode) -> LyingToStandingFixture {
    let t0_ns = 1_000_000_000_i64;
    let (yaw_rad, z_lie, stand_start_s, stand_end_s, walk_start_s, total_s, seg_id) = match mode {
        LyingToStandingMode::BlankFloor => (
            0.3,
            Z_LIE_BLANK,
            0.5,
            1.9,
            2.7,
            4.7,
            "lying-to-standing-blank",
        ),
        LyingToStandingMode::SmoothTracked => (
            0.4,
            Z_LIE_TEXTURED,
            1.0,
            2.8,
            3.5,
            5.5,
            "lying-to-standing-smooth",
        ),
        LyingToStandingMode::TexturedFloorWithShock => (
            0.5,
            Z_LIE_TEXTURED,
            1.0,
            2.4,
            3.3,
            5.3,
            "lying-to-standing-shock",
        ),
    };
    let n_frames = (total_s * 30.0) as usize;
    let frame_t_ns: Vec<i64> = (0..n_frames)
        .map(|i| t0_ns + i as i64 * FRAME_NS)
        .collect();
    let last_t_ns = frame_t_ns.last().copied().unwrap_or(t0_ns);

    let mut imu = Vec::new();
    let mut imu_t = t0_ns - 300_000_000;
    while imu_t <= last_t_ns + 2 * IMU_NS {
        let ts = (imu_t - t0_ns) as f64 * 1e-9;
        let (pose, omega_b, accel_w) = trajectory_at(
            ts,
            yaw_rad,
            z_lie,
            Z_STAND,
            stand_start_s,
            stand_end_s,
            walk_start_s,
        );
        // Optional zero-mean shock excitation added on top of the exact C2 trajectory.
        let shock_z = if ts >= stand_start_s && ts < stand_end_s {
            let u = (ts - stand_start_s) / (stand_end_s - stand_start_s);
            match mode {
                LyingToStandingMode::SmoothTracked => 0.0,
                LyingToStandingMode::BlankFloor => {
                    // Zero-mean shock pulses separated by brief (<250 ms) lulls to prove sustained
                    // calm-span gating.
                    if ((ts * 5.0).fract() - 0.5).abs() < 0.05 {
                        0.0
                    } else {
                        6.0 * (std::f64::consts::TAU * 6.0 * u).sin()
                    }
                }
                LyingToStandingMode::TexturedFloorWithShock => {
                    8.0 * (std::f64::consts::TAU * 6.0 * u).sin()
                }
            }
        } else {
            0.0
        };
        let a_body = pose.rotation.inverse() * (accel_w + Vector3::new(0.0, 0.0, GRAVITY + shock_z));
        imu.push(ImuRow {
            t_ns: imu_t,
            gyro: [omega_b.x, omega_b.y, omega_b.z],
            accel: [a_body.x, a_body.y, a_body.z],
        });
        imu_t += IMU_NS;
    }

    let blank_img = vec![120u8; WIDTH * HEIGHT];
    let mut pixels = Vec::with_capacity(n_frames * 2 * WIDTH * HEIGHT);
    let mut frame_extrinsics = Vec::with_capacity(n_frames);

    for &t_ns in &frame_t_ns {
        let t_s = (t_ns - t0_ns) as f64 * 1e-9;
        let head_pitch = match mode {
            LyingToStandingMode::BlankFloor => {
                if t_s < stand_start_s {
                    0.35
                } else if t_s < stand_end_s {
                    let (s, _, _) = quintic((t_s - stand_start_s) / (stand_end_s - stand_start_s));
                    0.35 - 0.2 * s
                } else {
                    0.15
                }
            }
            LyingToStandingMode::SmoothTracked | LyingToStandingMode::TexturedFloorWithShock => {
                if t_s < stand_start_s {
                    0.0
                } else if t_s < stand_end_s {
                    let (s, _, _) = quintic((t_s - stand_start_s) / (stand_end_s - stand_start_s));
                    0.15 * s
                } else {
                    0.15
                }
            }
        };
        let ext = head_extrinsics(head_pitch);
        frame_extrinsics.push(ext.to_vec());

        if mode == LyingToStandingMode::TexturedFloorWithShock
            && t_s >= stand_start_s
            && t_s < stand_end_s
        {
            pixels.extend_from_slice(&blank_img);
            pixels.extend_from_slice(&blank_img);
            continue;
        }
        let (t_w_i, _, _) = trajectory_at(
            t_s,
            yaw_rad,
            z_lie,
            Z_STAND,
            stand_start_s,
            stand_end_s,
            walk_start_s,
        );
        let blank_floor = mode == LyingToStandingMode::BlankFloor && t_s < stand_start_s;
        pixels.extend_from_slice(&render_room(&(t_w_i * ext[0]), blank_floor));
        pixels.extend_from_slice(&render_room(&(t_w_i * ext[1]), blank_floor));
    }

    LyingToStandingFixture {
        meta: LyingToStandingMeta {
            mode,
            t0_ns,
            yaw_rad,
            z_lie,
            z_stand: Z_STAND,
            stand_start_s,
            stand_end_s,
            walk_start_s,
        },
        input: ReplayInput {
            clip: Clip {
                segment_id: seg_id.to_owned(),
                num_cameras: 2,
                framesets: n_frames,
                frame_t_ns,
                resolution_wh: vec![(WIDTH, HEIGHT); 2],
            },
            calibration: stereo_calibration(),
            imu,
            pixels: PixelSource::Memory(pixels),
            frame_extrinsics: Some(frame_extrinsics),
            video_tracks: Vec::new(),
        },
        config: stereo_config(),
    }
}
