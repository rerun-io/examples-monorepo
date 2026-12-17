//! End-to-end synthetic lying-down -> stand-up tests for stereo-inertial `GuardedVio::for_rig`
//! with `InitGate` and per-frame head-pitch extrinsics.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use slam_rs::calib::{BasaltCamera, Calibration, PinholeParams};
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::lie::{Se3, So3};
use slam_rs::live::{GuardedVio, InitGate, Step};
use slam_rs::{ImageView, Vio, VioStatus, pose_from_xyzw};

const WIDTH: usize = 320;
const HEIGHT: usize = 240;
const FOCAL: f64 = 180.0;
const BASELINE_M: f64 = 0.07;
const FRAME_NS: i64 = 33_333_333; // 30 Hz
const IMU_NS: i64 = 5_000_000; // 200 Hz
const GRAVITY: f64 = 9.81;

fn stereo_calibration() -> Calibration<f64> {
    let mut calib = Calibration::from_json_str(include_str!(
        "../../../configs/robocap_calib_downscale3.json"
    ))
    .unwrap();
    calib.t_i_c.truncate(2);
    calib.intrinsics.truncate(2);
    calib.resolution.truncate(2);
    calib.readout_s.truncate(2);
    calib.imu_update_rate = 200.0;
    calib.gravity_ms2 = GRAVITY;
    let ext = head_extrinsics(0.0);
    for (cam, ext_cam) in ext.iter().enumerate() {
        calib.t_i_c[cam] = *ext_cam;
        calib.resolution[cam] = [WIDTH as u32, HEIGHT as u32];
        calib.intrinsics[cam] = BasaltCamera::Pinhole(PinholeParams {
            fx: FOCAL,
            fy: FOCAL,
            cx: WIDTH as f64 / 2.0,
            cy: HEIGHT as f64 / 2.0,
        });
    }
    calib
}

fn stereo_config() -> VioConfig {
    let mut cfg =
        VioConfig::from_json_str(include_str!("../../../configs/msdmo_config.json")).unwrap();
    cfg.port_redetect_survivor_ratio = 0.85;
    cfg.port_frame_update_max_iterations = 5;
    cfg.optical_flow_image_safe_radius = 0.0;
    cfg.port_frontend_lag = true;
    cfg.port_keyframe_solve_deferred = true;
    cfg.optical_flow_detection_grid_size = 24;
    cfg
}

/// Optical frame (RDF) mounted on a pitching head above the body IMU (FLU: +X forward, +Y left, +Z up).
fn head_extrinsics(head_pitch_rad: f64) -> [Se3<f64>; 2] {
    // At zero head pitch: cam +Z -> body +X, cam +X -> body -Y, cam +Y -> body -Z.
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

/// Raycast a textured room: floor at `z = 0`, front wall at `x = 3.0`, side walls at `y = ±3.0`,
/// back wall at `x = -3.0`, ceiling at `z = 3.0`.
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
            // Floor z = 0
            if d.z < -1e-6 {
                let t = (0.0 - o.z) / d.z;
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
            // Ceiling z = 3.0
            if d.z > 1e-6 {
                let t = (3.0 - o.z) / d.z;
                if t > 0.05 && t < best_t {
                    best_t = t;
                    let p = o + d * t;
                    color = hash_tex(p.x + 11.0, p.y, 0.12);
                }
            }
            // Front/back walls x = ±3.0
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
            // Side walls y = ±3.0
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

fn render_stereo(t_w_i: &Se3<f64>, ext: &[Se3<f64>; 2], blank_floor: bool) -> [Vec<u8>; 2] {
    [
        render_room(&(*t_w_i * ext[0]), blank_floor),
        render_room(&(*t_w_i * ext[1]), blank_floor),
    ]
}

fn build_guarded_stereo() -> GuardedVio<f32> {
    let vio = Vio::<f32>::new(
        stereo_config(),
        stereo_calibration(),
        FrontendOptions {
            threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    GuardedVio::for_rig(vio).with_init_gate(InitGate::new(GRAVITY, 0.5, 0.8).with_min_calm_ns(250_000_000))
}

/// Smoothly walk `(dx, dy)` in world frame starting at `t_walk_start`, returning `(pos_offset, world_accel)`.
fn walk_motion(t_s: f64, t_start: f64, yaw: f64) -> (Vector3<f64>, Vector3<f64>) {
    if t_s <= t_start {
        return (Vector3::zeros(), Vector3::zeros());
    }
    let tau = t_s - t_start;
    let w = std::f64::consts::TAU / 3.0;
    let ax = 0.20;
    let ay = 0.10;
    let local_p = Vector3::new(ax * (1.0 - (w * tau).cos()), ay * (1.0 - (w * tau).cos()), 0.0);
    let local_a = Vector3::new(ax * w * w * (w * tau).cos(), ay * w * w * (w * tau).cos(), 0.0);
    let r = So3::exp(&Vector3::new(0.0, 0.0, yaw));
    (r * local_p, r * local_a)
}

#[test]
fn lying_to_standing_blank_floor_defers_init_and_tracks_upright() {
    let mut vio = build_guarded_stereo();
    let t0 = 1_000_000_000_i64;
    let yaw = 0.3_f64;
    let r_yaw = So3::exp(&Vector3::new(0.0, 0.0, yaw));
    let r_lying = r_yaw * So3::exp(&Vector3::new(0.0, std::f64::consts::FRAC_PI_2, 0.0));
    let stand_start = 0.5_f64;
    let stand_end = 1.8_f64;
    let walk_start = 2.6_f64;
    let total_s = 4.6_f64;

    let mut imu_t = t0 - 300_000_000;
    let mut tracked_after_walk = Vec::new();
    let n_frames = (total_s * 30.0) as usize;

    for i in 0..n_frames {
        let t_ns = t0 + i as i64 * FRAME_NS;
        let t_s = (t_ns - t0) as f64 * 1e-9;

        while imu_t <= t_ns + IMU_NS {
            let ts = (imu_t - t0) as f64 * 1e-9;
            let (gyro, accel) = if ts < stand_start {
                // Lying face-down on blank floor: gravity along body -X.
                let a = r_lying.inverse() * Vector3::new(0.0, 0.0, GRAVITY);
                ([0.0; 3], [a.x, a.y, a.z])
            } else if ts < stand_end {
                // Violent stand-up with shocks AND brief 20 ms lulls mid-maneuver.
                let phase = (ts - stand_start) / (stand_end - stand_start);
                let pitch = std::f64::consts::FRAC_PI_2 * (1.0 - phase);
                let r = r_yaw * So3::exp(&Vector3::new(0.0, pitch, 0.0));
                let lull = ((ts * 5.0).fract() - 0.5).abs() < 0.05;
                let (gy, shock_z) = if lull {
                    (0.1, 0.1)
                } else {
                    (-2.2, 8.0 * (ts * 25.0).sin())
                };
                let a = r.inverse() * Vector3::new(0.0, 0.0, GRAVITY + shock_z);
                ([0.0, gy, 0.0], [a.x, a.y, a.z])
            } else {
                let (_, world_a) = walk_motion(ts, walk_start, yaw);
                let a = r_yaw.inverse() * (world_a + Vector3::new(0.0, 0.0, GRAVITY));
                ([0.0; 3], [a.x, a.y, a.z])
            };
            vio.push_imu(imu_t, gyro, accel).unwrap();
            imu_t += IMU_NS;
        }

        let (t_w_i, head_pitch, blank) = if t_s < stand_start {
            (Se3::new(r_lying, Vector3::new(0.0, 0.0, 0.25)), 0.35, true)
        } else if t_s < stand_end {
            let phase = (t_s - stand_start) / (stand_end - stand_start);
            let pitch = std::f64::consts::FRAC_PI_2 * (1.0 - phase);
            let z = 0.25 + 0.65 * phase;
            let r = r_yaw * So3::exp(&Vector3::new(0.0, pitch, 0.0));
            (Se3::new(r, Vector3::new(0.0, 0.0, z)), 0.35 - 0.2 * phase, false)
        } else {
            let (dp, _) = walk_motion(t_s, walk_start, yaw);
            (
                Se3::new(r_yaw, Vector3::new(0.0, 0.0, 0.90) + dp),
                0.15,
                false,
            )
        };
        let ext = head_extrinsics(head_pitch);
        let imgs = render_stereo(&t_w_i, &ext, blank);
        let views = [
            ImageView {
                width: WIDTH,
                height: HEIGHT,
                stride: WIDTH,
                data: &imgs[0],
            },
            ImageView {
                width: WIDTH,
                height: HEIGHT,
                stride: WIDTH,
                data: &imgs[1],
            },
        ];
        match vio.track_with_extrinsics(t_ns, &views, &ext).unwrap() {
            Step::Tracked(step) => {
                if t_s < stand_end {
                    assert!(
                        step.pose.is_none(),
                        "must not initialize on blank floor or mid-stand-up at t={t_s:.2}s"
                    );
                } else if t_s >= walk_start
                    && step.status == Some(VioStatus::Tracking)
                    && let Some(p) = step.pose
                {
                    tracked_after_walk.push((step.t_ns, p));
                }
            }
            Step::Reset { reason, .. } => {
                panic!("unexpected reset at t={t_s:.2}s: {reason}");
            }
        }
    }

    assert_eq!(vio.stats.resets, 0);
    assert!(vio.stats.init_deferred > 20, "InitGate must defer during stand-up");
    assert!(
        tracked_after_walk.len() > 40,
        "expected continuous tracking after stand-up, got {}",
        tracked_after_walk.len()
    );
    let first_p = pose_from_xyzw(&tracked_after_walk[0].1.world_from_rig).unwrap();
    let last = tracked_after_walk.last().unwrap();
    let last_p = pose_from_xyzw(&last.1.world_from_rig).unwrap();
    // World +Z stays vertical (upright robot).
    let up = last_p.rotation * Vector3::z();
    assert!(up.z > 0.995, "rig must stay upright, up={up:?}");
    // Tracked displacement matches true walk motion (within 8 cm).
    let (true_dp0, _) = walk_motion((tracked_after_walk[0].0 - t0) as f64 * 1e-9, walk_start, yaw);
    let (true_dp1, _) = walk_motion((last.0 - t0) as f64 * 1e-9, walk_start, yaw);
    let est_dist = (last_p.translation - first_p.translation).norm();
    let true_dist = (true_dp1 - true_dp0).norm();
    assert!(
        (est_dist - true_dist).abs() < 0.08,
        "walk displacement mismatch: est={est_dist:.3}m vs true={true_dist:.3}m"
    );
}

#[test]
fn lying_to_standing_initialized_on_floor_recovers_and_keeps_gravity_up() {
    let mut vio = build_guarded_stereo();
    let t0 = 1_000_000_000_i64;
    let yaw = 0.5_f64;
    let r_yaw = So3::exp(&Vector3::new(0.0, 0.0, yaw));
    let r_lying = r_yaw * So3::exp(&Vector3::new(0.0, std::f64::consts::FRAC_PI_2, 0.0));
    let stand_start = 1.0_f64;
    let stand_end = 2.4_f64;
    let walk_start = 3.3_f64;
    let total_s = 5.3_f64;

    let mut imu_t = t0 - 300_000_000;
    let mut lying_poses = Vec::new();
    let mut standing_poses = Vec::new();
    let mut resets = 0u64;
    let blank_img = vec![120u8; WIDTH * HEIGHT];

    let n_frames = (total_s * 30.0) as usize;
    for i in 0..n_frames {
        let t_ns = t0 + i as i64 * FRAME_NS;
        let t_s = (t_ns - t0) as f64 * 1e-9;

        while imu_t <= t_ns + IMU_NS {
            let ts = (imu_t - t0) as f64 * 1e-9;
            let (gyro, accel) = if ts < stand_start {
                // Lying still on textured floor: gravity along body -X.
                let a = r_lying.inverse() * Vector3::new(0.0, 0.0, GRAVITY);
                ([0.0; 3], [a.x, a.y, a.z])
            } else if ts < stand_end {
                // Violent stand-up pitch + shock + motion blur.
                let phase = (ts - stand_start) / (stand_end - stand_start);
                let pitch = std::f64::consts::FRAC_PI_2 * (1.0 - phase);
                let r = r_yaw * So3::exp(&Vector3::new(0.0, pitch, 0.0));
                let shock = 9.0 * (ts * 30.0).sin();
                let a = r.inverse() * Vector3::new(0.0, 0.0, GRAVITY + shock);
                ([0.2, -2.5, 0.1], [a.x, a.y, a.z])
            } else {
                let (_, world_a) = walk_motion(ts, walk_start, yaw);
                let a = r_yaw.inverse() * (world_a + Vector3::new(0.0, 0.0, GRAVITY));
                ([0.0; 3], [a.x, a.y, a.z])
            };
            vio.push_imu(imu_t, gyro, accel).unwrap();
            imu_t += IMU_NS;
        }

        let head_pitch = if t_s < stand_start { 0.0 } else { 0.15 };
        let ext = head_extrinsics(head_pitch);
        let imgs = if t_s < stand_start {
            // Lying face-down 0.65 m above textured floor (stereo triangulates cleanly).
            let t_w_i = Se3::new(r_lying, Vector3::new(0.0, 0.0, 0.65));
            render_stereo(&t_w_i, &ext, false)
        } else if t_s < stand_end {
            // Motion-blurred / featureless frames during stand-up shock -> visual loss.
            [blank_img.clone(), blank_img.clone()]
        } else {
            let (dp, _) = walk_motion(t_s, walk_start, yaw);
            let t_w_i = Se3::new(r_yaw, Vector3::new(0.0, 0.0, 0.90) + dp);
            render_stereo(&t_w_i, &ext, false)
        };
        let views = [
            ImageView {
                width: WIDTH,
                height: HEIGHT,
                stride: WIDTH,
                data: &imgs[0],
            },
            ImageView {
                width: WIDTH,
                height: HEIGHT,
                stride: WIDTH,
                data: &imgs[1],
            },
        ];
        match vio.track_with_extrinsics(t_ns, &views, &ext).unwrap() {
            Step::Tracked(step) => {
                if let Some(p) = step.pose {
                    if t_s < stand_start {
                        lying_poses.push((step.t_ns, p));
                    } else if t_s >= stand_end {
                        standing_poses.push((step.t_ns, p));
                    }
                }
            }
            Step::Reset { .. } => {
                resets += 1;
            }
        }
    }

    assert!(
        lying_poses.len() >= 15,
        "VIO must initialize while lying on textured floor, got {} poses",
        lying_poses.len()
    );
    assert_eq!(
        resets, 1,
        "must trigger exactly one clean recovery reset during stand-up shock (no reset storm)"
    );
    assert!(
        standing_poses.len() >= 45,
        "must recover and track continuously after stand-up, got {}",
        standing_poses.len()
    );

    let last_lying = pose_from_xyzw(&lying_poses.last().unwrap().1.world_from_rig).unwrap();
    let first_standing = pose_from_xyzw(&standing_poses[0].1.world_from_rig).unwrap();
    let last_standing = pose_from_xyzw(&standing_poses.last().unwrap().1.world_from_rig).unwrap();

    // 1. World frame stayed continuous across the reset (no teleport to origin).
    let jump = (first_standing.translation - last_lying.translation).norm();
    assert!(
        jump < 0.05,
        "re-anchored standing pose must be continuous with pre-shock world (jump={jump:.3}m)"
    );

    // 2. Gravity stayed strictly vertical (+Z up) across the 90 deg lying -> standing change.
    let lying_body_x_in_world = last_lying.rotation * Vector3::x();
    assert!(
        lying_body_x_in_world.z < -0.95,
        "while lying face-down, body +X points down: {lying_body_x_in_world:?}"
    );
    let standing_up = last_standing.rotation * Vector3::z();
    assert!(
        standing_up.z > 0.995,
        "after re-anchoring upright, body +Z must point along world +Z (not tilted 90 deg!): {standing_up:?}"
    );

    // 3. Standing world yaw matches the pre-reset lying world heading (body +Z while lying pointed forward).
    let lying_forward = last_lying.rotation * Vector3::z();
    let lying_heading = lying_forward.y.atan2(lying_forward.x);
    let standing_forward = last_standing.rotation * Vector3::x();
    let standing_heading = standing_forward.y.atan2(standing_forward.x);
    let yaw_err = (standing_heading - lying_heading).sin().atan2((standing_heading - lying_heading).cos()).abs();
    assert!(
        yaw_err < 0.15,
        "heading should stay continuous across lying->standing reset (lying={lying_heading:.2}, standing={standing_heading:.2})"
    );

    // 4. `world_from_local()` is pure yaw+translation (preserves +Z up for landmark transform).
    let w_from_l = vio.world_from_local();
    assert!(((w_from_l.rotation * Vector3::z()) - Vector3::z()).norm() < 1e-12);

    // 5. Post-stand-up walk tracks accurately without drifting or resetting.
    let walk_poses: Vec<_> = standing_poses
        .iter()
        .filter(|(t, _)| (*t - t0) as f64 * 1e-9 >= walk_start)
        .collect();
    let p_w0 = pose_from_xyzw(&walk_poses[0].1.world_from_rig).unwrap();
    let p_w1 = pose_from_xyzw(&walk_poses.last().unwrap().1.world_from_rig).unwrap();
    let (true_dp0, _) = walk_motion((walk_poses[0].0 - t0) as f64 * 1e-9, walk_start, yaw);
    let (true_dp1, _) = walk_motion((walk_poses.last().unwrap().0 - t0) as f64 * 1e-9, walk_start, yaw);
    let est_dist = (p_w1.translation - p_w0.translation).norm();
    let true_dist = (true_dp1 - true_dp0).norm();
    assert!(
        (est_dist - true_dist).abs() < 0.10,
        "post-recovery walk mismatch: est={est_dist:.3}m vs true={true_dist:.3}m"
    );
}
