//! Reusable synthetic lying-down -> stand-up stereo-inertial fixture for recovery and
//! cross-entry-point parity tests (CLI, iOS/iPad, K1, RoboCap).

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};

use crate::calib::{BasaltCamera, Calibration, PinholeParams};
use crate::catalog::ImuRow;
use crate::config::VioConfig;
use crate::lie::{Se3, So3};
use crate::live::InitGate;
use crate::replay::{Clip, PixelSource, ReplayInput};

const WIDTH: usize = 320;
const HEIGHT: usize = 240;
const FOCAL: f64 = 180.0;
const BASELINE_M: f64 = 0.07;
const FRAME_NS: i64 = 33_333_333; // 30 Hz
const IMU_NS: i64 = 5_000_000; // 200 Hz
const GRAVITY: f64 = 9.81;

/// Which initial ground view / stand-up transition to synthesize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LyingToStandingMode {
    /// Starts lying face-down on a featureless floor (`NoVisualFeatures`), stands up through
    /// IMU shocks + brief lulls, then initializes upright and walks.
    BlankFloor,
    /// Starts lying face-down on a textured floor so VIO initializes while lying (gravity along
    /// body `-X`), then undergoes a violent stand-up with motion-blur visual loss, resets once,
    /// re-anchors 4-DoF upright in the same world frame, and walks.
    TexturedFloorWithShock,
}

/// Complete synthetic lying-down -> stand-up replay input, config, gate, and ground-truth timing.
pub struct LyingToStandingFixture {
    pub input: ReplayInput,
    pub config: VioConfig,
    pub init_gate: InitGate,
    pub t0_ns: i64,
    pub yaw_rad: f64,
    pub stand_start_s: f64,
    pub stand_end_s: f64,
    pub walk_start_s: f64,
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

/// Build a deterministic synthetic stereo-inertial lying-down -> stand-up -> walk sequence with
/// per-frame pitching head extrinsics (`frame_extrinsics`), ready for `run_replay` or `GuardedVio`.
pub fn lying_to_standing_fixture(mode: LyingToStandingMode) -> LyingToStandingFixture {
    let t0_ns = 1_000_000_000_i64;
    let (yaw_rad, stand_start_s, stand_end_s, walk_start_s, total_s, seg_id) = match mode {
        LyingToStandingMode::BlankFloor => (0.3, 0.5, 1.8, 2.6, 4.6, "lying-to-standing-blank"),
        LyingToStandingMode::TexturedFloorWithShock => {
            (0.5, 1.0, 2.4, 3.3, 5.3, "lying-to-standing-shock")
        }
    };
    let r_yaw = So3::exp(&Vector3::new(0.0, 0.0, yaw_rad));
    let r_lying = r_yaw * So3::exp(&Vector3::new(0.0, std::f64::consts::FRAC_PI_2, 0.0));
    let n_frames = (total_s * 30.0) as usize;
    let frame_t_ns: Vec<i64> = (0..n_frames)
        .map(|i| t0_ns + i as i64 * FRAME_NS)
        .collect();
    let last_t_ns = frame_t_ns.last().copied().unwrap_or(t0_ns);

    let mut imu = Vec::new();
    let mut imu_t = t0_ns - 300_000_000;
    while imu_t <= last_t_ns + 2 * IMU_NS {
        let ts = (imu_t - t0_ns) as f64 * 1e-9;
        let (gyro, accel) = if ts < stand_start_s {
            let a = r_lying.inverse() * Vector3::new(0.0, 0.0, GRAVITY);
            ([0.0; 3], [a.x, a.y, a.z])
        } else if ts < stand_end_s {
            let phase = (ts - stand_start_s) / (stand_end_s - stand_start_s);
            let pitch = std::f64::consts::FRAC_PI_2 * (1.0 - phase);
            let r = r_yaw * So3::exp(&Vector3::new(0.0, pitch, 0.0));
            match mode {
                LyingToStandingMode::BlankFloor => {
                    let lull = ((ts * 5.0).fract() - 0.5).abs() < 0.05;
                    let (gy, shock_z) = if lull {
                        (0.1, 0.1)
                    } else {
                        (-2.2, 8.0 * (ts * 25.0).sin())
                    };
                    let a = r.inverse() * Vector3::new(0.0, 0.0, GRAVITY + shock_z);
                    ([0.0, gy, 0.0], [a.x, a.y, a.z])
                }
                LyingToStandingMode::TexturedFloorWithShock => {
                    let shock = 9.0 * (ts * 30.0).sin();
                    let a = r.inverse() * Vector3::new(0.0, 0.0, GRAVITY + shock);
                    ([0.2, -2.5, 0.1], [a.x, a.y, a.z])
                }
            }
        } else {
            let (_, world_a) = walk_displacement(ts, walk_start_s, yaw_rad);
            let a = r_yaw.inverse() * (world_a + Vector3::new(0.0, 0.0, GRAVITY));
            ([0.0; 3], [a.x, a.y, a.z])
        };
        imu.push(ImuRow {
            t_ns: imu_t,
            gyro,
            accel,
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
                    let phase = (t_s - stand_start_s) / (stand_end_s - stand_start_s);
                    0.35 - 0.2 * phase
                } else {
                    0.15
                }
            }
            LyingToStandingMode::TexturedFloorWithShock => {
                if t_s < stand_start_s {
                    0.0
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
        let (t_w_i, blank_floor) = if t_s < stand_start_s {
            let z = match mode {
                LyingToStandingMode::BlankFloor => 0.25,
                LyingToStandingMode::TexturedFloorWithShock => 0.65,
            };
            (
                Se3::new(r_lying, Vector3::new(0.0, 0.0, z)),
                mode == LyingToStandingMode::BlankFloor,
            )
        } else if t_s < stand_end_s {
            let phase = (t_s - stand_start_s) / (stand_end_s - stand_start_s);
            let pitch = std::f64::consts::FRAC_PI_2 * (1.0 - phase);
            let z = 0.25 + 0.65 * phase;
            let r = r_yaw * So3::exp(&Vector3::new(0.0, pitch, 0.0));
            (Se3::new(r, Vector3::new(0.0, 0.0, z)), false)
        } else {
            let (dp, _) = walk_displacement(t_s, walk_start_s, yaw_rad);
            (Se3::new(r_yaw, Vector3::new(0.0, 0.0, 0.90) + dp), false)
        };
        pixels.extend_from_slice(&render_room(&(t_w_i * ext[0]), blank_floor));
        pixels.extend_from_slice(&render_room(&(t_w_i * ext[1]), blank_floor));
    }

    LyingToStandingFixture {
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
        },
        config: stereo_config(),
        init_gate: InitGate::new(GRAVITY, 0.5, 0.8).with_min_calm_ns(250_000_000),
        t0_ns,
        yaw_rad,
        stand_start_s,
        stand_end_s,
        walk_start_s,
    }
}
