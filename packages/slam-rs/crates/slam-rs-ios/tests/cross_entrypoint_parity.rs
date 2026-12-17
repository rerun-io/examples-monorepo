//! Cross-entry-point parity gate: verifies that the real `slam-rs-cli` entry point
//! (`slam_rs_cli::run_args`), the iOS/iPad entry point (`slam_rs_ios::run_request`), and the live
//! guarded tracking loop (`slam_rs::live::GuardedVio` + `ImuQueue`) produce bit-identical
//! trajectories on the same inputs — across clip directories, local `.rrd` recordings, static and
//! articulated `re_tf` extrinsics, and `--extrinsics` CSV overrides.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::json;
#[cfg(feature = "catalog")]
use nalgebra::Vector3;
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
#[cfg(feature = "catalog")]
use slam_rs::lie::{Se3, So3};
use slam_rs::live::{GuardedVio, ImuQueue, InitGate, Step};
use slam_rs::replay::{PixelSource, ReplayInput, ReplayOptions, load_clip, run_replay, trajectory_csv};
use slam_rs::{Backend, ImageView, Vio, pose_from_xyzw};
use slam_rs_ios::{Progress, ReplayRequest, run_request};

/// Minimal pinhole stereo config (backend off, synchronous CPU) shared across entry points.
#[cfg(feature = "catalog")]
fn minimal_stereo_config_json() -> &'static str {
    r#"{
      "value0": {
        "config.optical_flow_type": "frame_to_frame",
        "config.optical_flow_detection_num_points_cell": 1,
        "config.optical_flow_detection_min_threshold": 5,
        "config.optical_flow_detection_max_threshold": 40,
        "config.optical_flow_detection_nonoverlap": true,
        "config.optical_flow_max_recovered_dist2": 0.04,
        "config.optical_flow_pattern": 51,
        "config.optical_flow_max_iterations": 5,
        "config.optical_flow_levels": 3,
        "config.optical_flow_epipolar_error": 0.005,
        "config.optical_flow_skip_frames": 1,
        "config.optical_flow_matching_guess_type": "REPROJ_AVG_DEPTH",
        "config.optical_flow_matching_default_depth": 2.0,
        "config.optical_flow_image_safe_radius": 0.0,
        "config.optical_flow_recall_enable": false,
        "config.optical_flow_recall_all_cams": false,
        "config.optical_flow_recall_num_points_cell": true,
        "config.optical_flow_recall_over_tracking": false,
        "config.optical_flow_recall_update_patch_viewpoint": false,
        "config.optical_flow_recall_max_patch_dist": 3.0,
        "config.optical_flow_recall_max_patch_norms": [1.74, 0.96, 0.99, 0.44],
        "config.vio_linearization_type": "ABS_QR",
        "config.vio_sqrt_marg": true,
        "config.vio_max_states": 3,
        "config.vio_max_kfs": 5,
        "config.vio_min_frames_after_kf": 2,
        "config.vio_new_kf_keypoints_thresh": 0.7,
        "config.vio_debug": false,
        "config.vio_extended_logging": false,
        "config.vio_obs_std_dev": 0.5,
        "config.vio_obs_huber_thresh": 1.0,
        "config.vio_min_triangulation_dist": 0.05,
        "config.vio_max_iterations": 5,
        "config.vio_enforce_realtime": false,
        "config.vio_use_lm": true,
        "config.vio_lm_lambda_initial": 0.0001,
        "config.vio_lm_lambda_min": 1e-06,
        "config.vio_lm_lambda_max": 100.0,
        "config.vio_scale_jacobian": false,
        "config.vio_init_pose_weight": 100000000.0,
        "config.vio_init_ba_weight": 10.0,
        "config.vio_init_bg_weight": 100.0,
        "config.vio_fix_long_term_keyframes": false,
        "config.vio_kf_marg_feature_ratio": 0.1,
        "config.vio_kf_marg_criteria": "KF_MARG_DEFAULT",
        "backend.enabled": false
      }
    }"#
}

/// Render a 3 m non-repeating textured wall seen by two pinhole cameras at `t_i_c` (`w x h`).
/// Each tile gets a deterministic pseudo-random contrast so stereo matching is unambiguous and
/// FAST-9 detects corners regardless of camera orientation.
#[cfg(feature = "catalog")]
fn render_textured_stereo(
    w: usize,
    h: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    t_i_c: &[Se3<f64>; 2],
) -> [Vec<u8>; 2] {
    std::array::from_fn(|cam| {
        let mut img = vec![20u8; w * h];
        let o = t_i_c[cam].translation;
        let r = t_i_c[cam].rotation;
        for y in 0..h {
            let yn = (y as f64 - cy) / fy;
            for x in 0..w {
                let xn = (x as f64 - cx) / fx;
                let d = r * Vector3::new(xn, yn, 1.0);
                if d.z <= 0.05 {
                    continue;
                }
                let t = (3.0 - o.z) / d.z;
                if t <= 0.5 {
                    continue;
                }
                let wx0 = o.x + t * d.x;
                let wy0 = o.y + t * d.y;
                // Tilt wall coordinates so tile edges are never purely pixel-axis-aligned.
                let wx = 0.94 * wx0 - 0.34 * wy0;
                let wy = 0.34 * wx0 + 0.94 * wy0;
                let gx = (wx / 0.14).floor() as i32;
                let gy = (wy / 0.14).floor() as i32;
                let u = (wx / 0.14) - gx as f64;
                let v = (wy / 0.14) - gy as f64;
                let hval = (gx.wrapping_mul(73856093) ^ gy.wrapping_mul(19349663)) as u32;
                let bg = 35u8 + ((hval & 31) as u8);
                let fg = 195u8 + (((hval >> 5) & 31) as u8);
                let in_dot = (0.2..0.7).contains(&u) && (0.2..0.7).contains(&v);
                img[y * w + x] = if in_dot { fg } else { bg };
            }
        }
        img
    })
}

/// Execute the real `slam-rs-cli` entry point (`slam_rs_cli::run_args`) and return
/// `(tracked, final_out_csv, raw_vio_csv)`.
fn run_cli_csv(
    tag: &str,
    dir: &Path,
    cfg_path: &Path,
    source_args: &[OsString],
) -> (usize, String, String) {
    let out_csv = dir.join(format!("{tag}_cli.csv"));
    let out_vio_csv = dir.join(format!("{tag}_cli_vio.csv"));
    let summary_json = dir.join(format!("{tag}_cli_summary.json"));
    let mut args: Vec<OsString> = vec!["slam-rs".into(), "replay".into()];
    args.extend(source_args.iter().cloned());
    args.extend([
        "--config".into(),
        cfg_path.as_os_str().to_owned(),
        "--backend".into(),
        "cpu".into(),
        "--out".into(),
        out_csv.as_os_str().to_owned(),
        "--out-vio".into(),
        out_vio_csv.as_os_str().to_owned(),
        "--summary".into(),
        summary_json.as_os_str().to_owned(),
    ]);
    let exit = slam_rs_cli::run_args(&args);
    assert_eq!(exit, ExitCode::SUCCESS, "{tag}: slam-rs-cli failed");
    let final_csv = std::fs::read_to_string(&out_csv).unwrap();
    let vio_csv = std::fs::read_to_string(&out_vio_csv).unwrap();
    let count = vio_csv
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .count();
    (count, final_csv, vio_csv)
}

/// Execute the real `slam-rs-ios` entry point (`slam_rs_ios::run_request`) and return `out_csv`.
fn run_ios_csv(
    tag: &str,
    dir: &Path,
    cfg_path: &Path,
    mut ios_request: serde_json::Value,
) -> (usize, String) {
    let out_csv = dir.join(format!("{tag}_ios.csv"));
    ios_request["config"] = json!(cfg_path);
    ios_request["out_csv"] = json!(out_csv);
    let request: ReplayRequest = serde_json::from_value(ios_request).unwrap();
    let report = run_request(&request, &Progress::new()).unwrap();
    let csv = std::fs::read_to_string(&out_csv).unwrap();
    (report.tracked, csv)
}

/// Drive [`GuardedVio::for_rig`] + [`ImuQueue`] through a [`ReplayInput`] frame-by-frame (the
/// K1, iPad live, and RoboCap live construction) and return the trajectory CSV string.
fn run_guarded_live_csv(input: ReplayInput, config: VioConfig) -> (usize, String) {
    run_guarded_live_with_gate_csv(input, config, None)
}

fn run_guarded_live_with_gate_csv(
    input: ReplayInput,
    config: VioConfig,
    init_gate: Option<InitGate>,
) -> (usize, String) {
    let ReplayInput {
        clip,
        calibration,
        imu,
        pixels,
        frame_extrinsics,
    } = input;
    let vio_inner = Vio::<f32>::with_backend(
        config,
        calibration,
        FrontendOptions {
            threads: slam_rs::sched::default_estimator_threads(),
            ..Default::default()
        },
        Backend::Cpu,
    )
    .unwrap();
    let mut vio = GuardedVio::for_rig(vio_inner);
    if let Some(gate) = init_gate {
        vio = vio.with_init_gate(gate);
    }
    let imu_q = ImuQueue::new(imu.len() + 16);
    for row in imu {
        imu_q.push(row);
    }
    let PixelSource::Memory(buf) = pixels else {
        panic!("expected in-memory pixels for live-loop parity helper");
    };
    let mut poses: Vec<(i64, [f64; 7])> = Vec::with_capacity(clip.framesets);
    let mut offset = 0usize;
    let mut views_meta: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(clip.num_cameras);
    for (idx, &t_ns) in clip.frame_t_ns.iter().enumerate() {
        let _ = imu_q.feed_guarded_until_covers(
            &mut vio,
            t_ns,
            std::time::Duration::ZERO,
            |v, s| {
                let _ = v.push_imu(s.t_ns, s.gyro, s.accel);
            },
        );
        views_meta.clear();
        for &(w, h) in &clip.resolution_wh {
            let len = w * h;
            views_meta.push((w, h, offset, len));
            offset += len;
        }
        let views: Vec<ImageView<'_>> = views_meta
            .iter()
            .map(|&(w, h, off, len)| ImageView {
                width: w,
                height: h,
                stride: w,
                data: &buf[off..off + len],
            })
            .collect();
        let step = if let Some(ref ext) = frame_extrinsics {
            vio.track_with_extrinsics(t_ns, &views, &ext[idx]).unwrap()
        } else {
            vio.track_frameset(&slam_rs::Frameset::new(t_ns, &views))
                .unwrap()
        };
        if let Step::Tracked(tracked) = step
            && let Some(pose) = tracked.pose
        {
            poses.push((tracked.t_ns, pose.world_from_rig));
        }
    }
    if let Some(Step::Tracked(tracked)) = vio.flush().unwrap()
        && let Some(pose) = tracked.pose
    {
        poses.push((tracked.t_ns, pose.world_from_rig));
    }
    let count = poses.len();
    (count, trajectory_csv(poses))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "slam_rs_parity_{tag}_{}_{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// Run one input through the real `slam-rs-cli`, `slam-rs-ios` (`run_request`), and the live
/// [`GuardedVio`] loop, and require bit-identical trajectories across all three.
fn assert_entry_points_match(
    tag: &str,
    cli_source_args: &[OsString],
    ios_request: serde_json::Value,
    live_input: ReplayInput,
    cfg_path: &Path,
    min_tracked: usize,
) {
    let dir = TempDir::new(tag);
    let cfg = VioConfig::from_json_str(&std::fs::read_to_string(cfg_path).unwrap()).unwrap();
    let (cli_tracked, cli_final_csv, cli_vio_csv) =
        run_cli_csv(tag, &dir.0, cfg_path, cli_source_args);
    let (ios_tracked, ios_csv) = run_ios_csv(tag, &dir.0, cfg_path, ios_request);
    let (live_tracked, live_csv) = run_guarded_live_csv(live_input, cfg);

    assert!(
        cli_tracked >= min_tracked,
        "{tag}: expected >= {min_tracked} tracked frames, got {cli_tracked}"
    );
    assert_eq!(ios_tracked, cli_tracked);
    assert_eq!(live_tracked, cli_tracked);
    assert_eq!(
        ios_csv, cli_final_csv,
        "{tag}: iOS replay diverged from slam-rs-cli"
    );
    assert_eq!(
        live_csv, cli_vio_csv,
        "{tag}: GuardedVio live loop diverged from slam-rs-cli raw VIO"
    );
}

#[cfg(feature = "catalog")]
mod rrd_parity {
    use std::fmt::Write as _;
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
    use re_chunk::external::re_log_types::{StoreId, external::re_types_core::ComponentDescriptor};
    use re_chunk::{Chunk, RowId, TimeInt, TimePoint, Timeline};
    use re_log_encoding::Encoder;
    use re_log_msg::LogMsg;
    use re_sdk_types::archetypes::{Image, Pinhole, Scalars, Transform3D};
    use re_sdk_types::encodings::Quaternion as RrQuat;
    use slam_rs::calib::{Calibration, CameraParts, ImuParts};
    use slam_rs::catalog::ImuRow;
    use slam_rs::catalog::decode::DecoderPref;
    use slam_rs::catalog::reader::{ReadOptions, RrdRequest, read_rrd};
    use slam_rs::replay::{Clip, write_clip};

    use super::*;

    /// Independently built synthetic stereo fixture: produces raw analytic [`ReplayInput`], a
    /// clip directory on disk (`write_clip`), and an `exoego:v2` `.rrd` file so parity tests can
    /// compare genuinely distinct entry points and container formats without comparing one reader
    /// against itself.
    struct SyntheticStereo {
        rrd_path: PathBuf,
        clip_dir: PathBuf,
        frames_path: PathBuf,
        cfg_path: PathBuf,
        raw_input: ReplayInput,
        analytic_extrinsics: Vec<Vec<Se3<f64>>>,
    }

    fn build_synthetic_stereo(dir: &Path, articulated: bool) -> SyntheticStereo {
        let (w, h) = (480usize, 360usize);
        let (fx, fy, cx, cy) = (320.0_f64, 320.0_f64, 240.0_f64, 180.0_f64);
        let gravity = 9.80665_f64;
        // Exact binary-representable f32 translations so static RRD f32 Transform3D and f64
        // analytic Calibration agree bit-for-bit.
        let base_c0 = Se3::new(So3::identity(), Vector3::new(-0.0625, 0.0, 0.0625));
        let base_c1 = Se3::new(So3::identity(), Vector3::new(0.0625, 0.0, 0.0625));
        let pivot = Vector3::new(0.0, 0.0, 0.25);

        let desc = ComponentDescriptor::partial;
        let f64_arr = |v: &[f64]| -> ArrayRef { Arc::new(Float64Array::from(v.to_vec())) };
        let str_arr = |v: &[&str]| -> ArrayRef { Arc::new(StringArray::from(v.to_vec())) };
        let i64_arr = |v: &[i64]| -> ArrayRef { Arc::new(Int64Array::from(v.to_vec())) };

        let timeline = Timeline::new_duration("robot_time");
        let tp = |t_ns: i64| TimePoint::from([(timeline, TimeInt::new_temporal(t_ns))]);
        let cam_parent = if articulated {
            "Head_2"
        } else {
            "tf#/world/rig_00"
        };

        let mut chunks: Vec<Chunk> = vec![
            Chunk::builder("/world")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [(desc("simplecv.Gravity:magnitude_ms2"), f64_arr(&[gravity]))],
                )
                .build()
                .unwrap(),
            Chunk::builder("/world/rig_00")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [(desc("reference"), str_arr(&["imu_00"]))],
                )
                .build()
                .unwrap(),
            Chunk::builder("/world/rig_00/imu_00")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [
                        (desc("simplecv.ImuCalibration:gyro_noise_density"), f64_arr(&[5e-4])),
                        (desc("simplecv.ImuCalibration:accel_noise_density"), f64_arr(&[1.5e-2])),
                        (desc("simplecv.ImuCalibration:gyro_bias_random_walk"), f64_arr(&[2.5e-4])),
                        (desc("simplecv.ImuCalibration:accel_bias_random_walk"), f64_arr(&[2e-3])),
                        (desc("simplecv.ImuTimeShift:applied_ns"), i64_arr(&[0])),
                    ],
                )
                .build()
                .unwrap(),
        ];

        if articulated {
            chunks.push(
                Chunk::builder("/world/rig_00/urdf")
                    .with_archetype_auto_row(
                        TimePoint::STATIC,
                        &Transform3D::from_translation([0.0, 0.0, 0.0])
                            .with_parent_frame("tf#/world/rig_00")
                            .with_child_frame("Trunk"),
                    )
                    .build()
                    .unwrap(),
            );
        }

        let mut cam_parts = Vec::with_capacity(2);
        for (idx, base) in [(0usize, base_c0), (1usize, base_c1)] {
            let cam = format!("/world/rig_00/cam_{idx:02}");
            let t = base.translation;
            chunks.push(
                Chunk::builder(cam.as_str())
                    .with_archetype_auto_row(
                        TimePoint::STATIC,
                        &Transform3D::from_translation([t.x as f32, t.y as f32, t.z as f32])
                            .with_parent_frame(cam_parent)
                            .with_child_frame(format!("tf#{cam}")),
                    )
                    .build()
                    .unwrap(),
            );
            chunks.push(
                Chunk::builder(cam.as_str())
                    .with_row(
                        RowId::new(),
                        TimePoint::STATIC,
                        [(desc("camera_model"), str_arr(&["pinhole"]))],
                    )
                    .build()
                    .unwrap(),
            );
            chunks.push(
                Chunk::builder(format!("{cam}/pinhole"))
                    .with_archetype_auto_row(
                        TimePoint::STATIC,
                        &Pinhole::from_focal_length_and_resolution(
                            [fx as f32, fy as f32],
                            [w as f32, h as f32],
                        ),
                    )
                    .build()
                    .unwrap(),
            );
            cam_parts.push(CameraParts {
                width: w as u32,
                height: h as u32,
                fx,
                fy,
                cx,
                cy,
                model: "pinhole".into(),
                distortion: Vec::new(),
                distortion_valid_radius: None,
                readout_s: None,
                imu_t_cam_row_major: [
                    1.0, 0.0, 0.0, t.x,
                    0.0, 1.0, 0.0, t.y,
                    0.0, 0.0, 1.0, t.z,
                    0.0, 0.0, 0.0, 1.0,
                ],
            });
        }

        let n_frames = 12usize;
        let dt_frame_ns = 33_000_000_i64;
        let dt_imu_ns = 5_000_000_i64;
        let imu_steps = (n_frames as i64 + 1) * dt_frame_ns / dt_imu_ns + 5;

        let mut gyro_b = Chunk::builder("/world/rig_00/imu_00/gyro");
        let mut accel_b = Chunk::builder("/world/rig_00/imu_00/accel");
        let mut imu_rows = Vec::with_capacity(imu_steps as usize + 1);
        for k in 0..=imu_steps {
            let t_ns = k * dt_imu_ns;
            let t = tp(t_ns);
            gyro_b = gyro_b.with_archetype_auto_row(t.clone(), &Scalars::new([0.0, 0.0, 0.0]));
            accel_b = accel_b.with_archetype_auto_row(t, &Scalars::new([0.0, 0.0, gravity]));
            imu_rows.push(ImuRow {
                t_ns,
                gyro: [0.0, 0.0, 0.0],
                accel: [0.0, 0.0, gravity],
            });
        }
        chunks.extend([gyro_b.build().unwrap(), accel_b.build().unwrap()]);

        let mut joint_b = Chunk::builder("/world/rig_00/urdf/joints");
        let mut img_b0 = Chunk::builder("/world/rig_00/cam_00/pinhole/luma");
        let mut img_b1 = Chunk::builder("/world/rig_00/cam_01/pinhole/luma");
        let mut frame_t_ns = Vec::with_capacity(n_frames);
        let mut pixels = Vec::with_capacity(n_frames * 2 * w * h);
        let mut analytic_extrinsics = Vec::with_capacity(n_frames);

        for i in 0..n_frames {
            let t_ns = (i as i64 + 1) * dt_frame_ns;
            frame_t_ns.push(t_ns);
            let yaw = if articulated {
                (10.0 * (i as f64 / (n_frames - 1) as f64)).to_radians()
            } else {
                0.0
            };
            let t_head = if articulated {
                let r = So3::exp(&Vector3::new(0.0, 0.0, yaw));
                let t = pivot - r * pivot;
                let (s, c) = (yaw * 0.5).sin_cos();
                joint_b = joint_b.with_archetype_auto_row(
                    tp(t_ns),
                    &Transform3D::from_translation_rotation(
                        [t.x as f32, t.y as f32, t.z as f32],
                        RrQuat::from_xyzw([0.0, 0.0, s as f32, c as f32]),
                    )
                    .with_parent_frame("Trunk")
                    .with_child_frame("Head_2"),
                );
                Se3::new(r, t)
            } else {
                Se3::identity()
            };
            let ext = [t_head * base_c0, t_head * base_c1];
            analytic_extrinsics.push(ext.to_vec());
            let imgs = render_textured_stereo(w, h, fx, fy, cx, cy, &ext);
            pixels.extend_from_slice(&imgs[0]);
            pixels.extend_from_slice(&imgs[1]);
            img_b0 = img_b0.with_archetype_auto_row(
                tp(t_ns),
                &Image::from_l8(imgs[0].as_slice(), [w as u32, h as u32]),
            );
            img_b1 = img_b1.with_archetype_auto_row(
                tp(t_ns),
                &Image::from_l8(imgs[1].as_slice(), [w as u32, h as u32]),
            );
        }
        if articulated {
            chunks.push(joint_b.build().unwrap());
        }
        chunks.push(img_b0.build().unwrap());
        chunks.push(img_b1.build().unwrap());

        let rrd_path = dir.join("synthetic.rrd");
        let store_id = StoreId::recording("slam_rs_parity", "synthetic");
        let mut encoder = Encoder::local().unwrap();
        for chunk in &chunks {
            encoder
                .append(&LogMsg::ArrowMsg(
                    store_id.clone(),
                    chunk.to_arrow_msg().unwrap(),
                ))
                .unwrap();
        }
        encoder.finish().unwrap();
        std::fs::write(&rrd_path, encoder.into_inner().unwrap()).unwrap();

        let imu_parts = ImuParts {
            frequency_hz: 200.0,
            gyro_noise_std: 5e-4,
            accel_noise_std: 1.5e-2,
            gyro_bias_std: 2.5e-4,
            accel_bias_std: 2e-3,
            cam_time_offset_ns: 0,
            gravity_ms2: Some(gravity),
        };
        let calibration = Calibration::from_catalog_parts(&cam_parts, &imu_parts).unwrap();
        let raw_input = ReplayInput {
            clip: Clip {
                segment_id: "synthetic_stereo".into(),
                num_cameras: 2,
                resolution_wh: vec![(w, h), (w, h)],
                framesets: n_frames,
                frame_t_ns,
            },
            calibration,
            imu: imu_rows,
            pixels: PixelSource::Memory(pixels),
            frame_extrinsics: articulated.then(|| analytic_extrinsics.clone()),
        };

        let clip_dir = dir.join("clip");
        write_clip(&raw_input, &clip_dir).unwrap();
        let frames_path = clip_dir.join("frames.u8");

        let cfg_path = dir.join("config.json");
        std::fs::write(&cfg_path, minimal_stereo_config_json()).unwrap();

        SyntheticStereo {
            rrd_path,
            clip_dir,
            frames_path,
            cfg_path,
            raw_input,
            analytic_extrinsics,
        }
    }

    fn write_extrinsics_csv(path: &Path, frame_t_ns: &[i64], extrinsics: &[Vec<Se3<f64>>]) {
        let mut csv = String::from("#t_ns,cam_idx,px,py,pz,qx,qy,qz,qw\n");
        for (&t_ns, cams) in frame_t_ns.iter().zip(extrinsics) {
            for (cam_idx, pose) in cams.iter().enumerate() {
                let t = pose.translation;
                let q = pose.rotation.quaternion();
                let _ = writeln!(
                    csv,
                    "{t_ns},{cam_idx},{:?},{:?},{:?},{:?},{:?},{:?},{:?}",
                    t.x, t.y, t.z, q.i, q.j, q.k, q.w
                );
            }
        }
        std::fs::write(path, csv).unwrap();
    }

    fn parse_csv_positions(csv: &str) -> Vec<(i64, Vector3<f64>)> {
        csv.lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| {
                let cols: Vec<&str> = l.split(',').collect();
                (
                    cols[0].parse::<i64>().unwrap(),
                    Vector3::new(
                        cols[1].parse::<f64>().unwrap(),
                        cols[2].parse::<f64>().unwrap(),
                        cols[3].parse::<f64>().unwrap(),
                    ),
                )
            })
            .collect()
    }

    fn rrd_input(
        path: &Path,
        imu_noise: Option<[f64; 4]>,
        imu_time_shift_ns: Option<i64>,
    ) -> ReplayInput {
        let request = RrdRequest {
            paths: vec![path.to_path_buf()],
            options: ReadOptions {
                imu_noise,
                imu_time_shift_ns,
                ..ReadOptions::default()
            },
        };
        read_rrd(&request)
            .unwrap()
            .into_parts()
            .into_replay_input(1, DecoderPref::Auto, false)
            .unwrap()
    }

    /// Compares five genuinely distinct entry points / input formats on static stereo:
    /// 1. `slam-rs-cli replay --rrd`
    /// 2. `slam-rs-cli replay --clip`
    /// 3. `slam-rs-ios run_request({ rrd })`
    /// 4. `slam-rs-ios run_request({ clip_dir })`
    /// 5. Live `GuardedVio::for_rig` + `ImuQueue` fed from the raw analytic fixture (no `read_rrd`)
    #[test]
    fn synthetic_static_stereo_rrd_clip_cli_ios_and_live_are_bit_identical() {
        let dir = TempDir::new("static_stereo");
        let fixture = build_synthetic_stereo(&dir.0, false);
        let cfg = VioConfig::from_json_str(minimal_stereo_config_json()).unwrap();

        let (cli_rrd_n, cli_rrd_csv, cli_rrd_vio_csv) = run_cli_csv(
            "cli_rrd",
            &dir.0,
            &fixture.cfg_path,
            &["--rrd".into(), fixture.rrd_path.as_os_str().to_owned()],
        );
        assert_eq!(cli_rrd_vio_csv, cli_rrd_csv);
        let (cli_clip_n, cli_clip_csv, _) = run_cli_csv(
            "cli_clip",
            &dir.0,
            &fixture.cfg_path,
            &[
                "--clip".into(),
                fixture.clip_dir.as_os_str().to_owned(),
                "--frames".into(),
                fixture.frames_path.as_os_str().to_owned(),
            ],
        );
        let (ios_rrd_n, ios_rrd_csv) = run_ios_csv(
            "ios_rrd",
            &dir.0,
            &fixture.cfg_path,
            json!({ "rrd": { "paths": [fixture.rrd_path] } }),
        );
        let (ios_clip_n, ios_clip_csv) = run_ios_csv(
            "ios_clip",
            &dir.0,
            &fixture.cfg_path,
            json!({ "clip_dir": fixture.clip_dir }),
        );
        let (live_n, live_csv) = run_guarded_live_csv(fixture.raw_input, cfg);

        assert!(cli_rrd_n >= 8, "expected >= 8 tracked frames, got {cli_rrd_n}");
        assert_eq!((cli_clip_n, ios_rrd_n, ios_clip_n, live_n), (cli_rrd_n, cli_rrd_n, cli_rrd_n, cli_rrd_n));
        assert_eq!(cli_clip_csv, cli_rrd_csv, "CLI --clip diverged from CLI --rrd");
        assert_eq!(ios_rrd_csv, cli_rrd_csv, "iOS rrd diverged from CLI --rrd");
        assert_eq!(ios_clip_csv, cli_rrd_csv, "iOS clip_dir diverged from CLI --rrd");
        assert_eq!(live_csv, cli_rrd_csv, "GuardedVio live loop diverged from CLI --rrd");
    }

    /// Compares articulated head-pose extrinsics across distinct entry points:
    /// 1. `slam-rs-cli replay --rrd` (`re_tf` latest-at)
    /// 2. `slam-rs-ios run_request({ rrd })` (`re_tf` latest-at)
    /// 3. `slam-rs-cli replay --clip --extrinsics <csv>` (CSV extrinsics reader)
    /// 4. Live `GuardedVio::track_with_extrinsics` on resolved extrinsics (bit-identical to 1–3)
    ///
    /// Plus verifies `re_tf` matches the analytic `So3::exp` head trajectory within 1e-6 and that
    /// live `GuardedVio` on raw analytic f64 extrinsics (no `read_rrd`) agrees within 1e-4 m
    /// (accounting only for Rerun's f32 Transform3D storage quantization).
    #[test]
    fn synthetic_articulated_stereo_re_tf_csv_ios_and_live_are_bit_identical() {
        let dir = TempDir::new("articulated_stereo");
        let fixture = build_synthetic_stereo(&dir.0, true);
        let cfg = VioConfig::from_json_str(minimal_stereo_config_json()).unwrap();

        let rrd_loaded = rrd_input(&fixture.rrd_path, None, None);
        let resolved_ext = rrd_loaded
            .frame_extrinsics
            .as_ref()
            .expect("articulated .rrd must produce per-frame extrinsics");
        assert_eq!(resolved_ext.len(), fixture.analytic_extrinsics.len());
        for (res_cams, ref_cams) in resolved_ext.iter().zip(&fixture.analytic_extrinsics) {
            for (res, ref_p) in res_cams.iter().zip(ref_cams) {
                assert!((res.translation - ref_p.translation).norm() < 1e-6);
                let d_rot = (res.rotation.inverse() * ref_p.rotation).log().norm();
                assert!(d_rot < 1e-6, "re_tf rotation error {d_rot}");
            }
        }

        let ext_csv_path = dir.0.join("extrinsics.csv");
        write_extrinsics_csv(&ext_csv_path, &rrd_loaded.clip.frame_t_ns, resolved_ext);

        let (cli_rrd_n, cli_rrd_csv, cli_rrd_vio_csv) = run_cli_csv(
            "cli_rrd",
            &dir.0,
            &fixture.cfg_path,
            &["--rrd".into(), fixture.rrd_path.as_os_str().to_owned()],
        );
        assert_eq!(cli_rrd_vio_csv, cli_rrd_csv);
        let (cli_ext_n, cli_ext_csv, _) = run_cli_csv(
            "cli_clip_ext",
            &dir.0,
            &fixture.cfg_path,
            &[
                "--clip".into(),
                fixture.clip_dir.as_os_str().to_owned(),
                "--frames".into(),
                fixture.frames_path.as_os_str().to_owned(),
                "--extrinsics".into(),
                ext_csv_path.as_os_str().to_owned(),
            ],
        );
        let (ios_rrd_n, ios_rrd_csv) = run_ios_csv(
            "ios_rrd",
            &dir.0,
            &fixture.cfg_path,
            json!({ "rrd": { "paths": [fixture.rrd_path] } }),
        );
        let (live_resolved_n, live_resolved_csv) = run_guarded_live_csv(rrd_loaded, cfg.clone());

        assert!(cli_rrd_n >= 8, "expected >= 8 tracked frames, got {cli_rrd_n}");
        assert_eq!(
            (cli_ext_n, ios_rrd_n, live_resolved_n),
            (cli_rrd_n, cli_rrd_n, cli_rrd_n)
        );
        assert_eq!(cli_ext_csv, cli_rrd_csv, "CLI --clip --extrinsics diverged from CLI --rrd");
        assert_eq!(ios_rrd_csv, cli_rrd_csv, "iOS rrd diverged from CLI --rrd");
        assert_eq!(
            live_resolved_csv, cli_rrd_csv,
            "GuardedVio live loop diverged from CLI --rrd"
        );

        // Independent raw analytic f64 live run (never touches read_rrd): must match within f32
        // Transform3D quantization noise.
        let (live_raw_n, live_raw_csv) = run_guarded_live_csv(fixture.raw_input, cfg);
        assert_eq!(live_raw_n, cli_rrd_n);
        let cli_poses = parse_csv_positions(&cli_rrd_csv);
        let raw_poses = parse_csv_positions(&live_raw_csv);
        for ((t_a, p_a), (t_b, p_b)) in cli_poses.iter().zip(&raw_poses) {
            assert_eq!(t_a, t_b);
            let err = (p_a - p_b).norm();
            assert!(err < 1e-4, "analytic live vs RRD diverged by {err} m at {t_a}");
        }
    }

    #[test]
    fn synthetic_lying_to_standing_cli_ios_and_live_are_bit_identical() {
        let dir = TempDir::new("lying_to_standing");
        let (w, h) = (320usize, 240usize);
        let focal = 180.0_f64;
        let baseline_m = 0.07_f64;
        let frame_ns = 33_333_333_i64;
        let imu_ns = 5_000_000_i64;
        let gravity = 9.81_f64;

        let mut cfg = VioConfig::from_json_str(include_str!(
            "../../../configs/msdmo_config.json"
        ))
        .unwrap();
        cfg.port_redetect_survivor_ratio = 0.85;
        cfg.port_frame_update_max_iterations = 5;
        cfg.optical_flow_image_safe_radius = 0.0;
        cfg.port_frontend_lag = true;
        cfg.port_keyframe_solve_deferred = true;
        cfg.optical_flow_detection_grid_size = 24;
        cfg.backend_enabled = false;
        let cfg_path = dir.0.join("lying_config.json");
        std::fs::write(&cfg_path, cfg.to_json_string().unwrap()).unwrap();

        let r_flu_rdf = So3::from_unit_quaternion(nalgebra::UnitQuaternion::from_rotation_matrix(
            &nalgebra::Rotation3::from_matrix_unchecked(nalgebra::Matrix3::new(
                0.0, 0.0, 1.0, //
                -1.0, 0.0, 0.0, //
                0.0, -1.0, 0.0,
            )),
        ));
        let t_neck = Vector3::new(0.06, 0.035, 0.25);
        let head_ext = |pitch: f64| -> [Se3<f64>; 2] {
            let r_pitch = So3::exp(&Vector3::new(0.0, pitch, 0.0));
            let left = Se3::new(r_pitch * r_flu_rdf, t_neck);
            let right = left * Se3::new(So3::identity(), Vector3::new(baseline_m, 0.0, 0.0));
            [left, right]
        };
        let hash_tex = |u: f64, v: f64, cell: f64| -> u8 {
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
        };
        let render_room = |t_w_c: &Se3<f64>| -> Vec<u8> {
            let mut pixels = vec![128u8; w * h];
            let o = t_w_c.translation;
            for v in 0..h {
                let dy = (v as f64 - h as f64 / 2.0) / focal;
                for u in 0..w {
                    let dx = (u as f64 - w as f64 / 2.0) / focal;
                    let d = t_w_c.rotation * Vector3::new(dx, dy, 1.0);
                    let mut best_t = f64::INFINITY;
                    let mut color = 128u8;
                    if d.z < -1e-6 {
                        let t = (0.0 - o.z) / d.z;
                        if t > 0.05 && t < best_t {
                            best_t = t;
                            let p = o + d * t;
                            color = hash_tex(p.x, p.y, 0.06);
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
                    pixels[v * w + u] = color;
                }
            }
            pixels
        };
        let walk_motion = |t_s: f64, t_start: f64, yaw: f64| -> (Vector3<f64>, Vector3<f64>) {
            if t_s <= t_start {
                return (Vector3::zeros(), Vector3::zeros());
            }
            let tau = t_s - t_start;
            let omega = std::f64::consts::TAU / 3.0;
            let (ax, ay) = (0.20, 0.10);
            let local_p =
                Vector3::new(ax * (1.0 - (omega * tau).cos()), ay * (1.0 - (omega * tau).cos()), 0.0);
            let local_a = Vector3::new(
                ax * omega * omega * (omega * tau).cos(),
                ay * omega * omega * (omega * tau).cos(),
                0.0,
            );
            let r = So3::exp(&Vector3::new(0.0, 0.0, yaw));
            (r * local_p, r * local_a)
        };

        let t0 = 1_000_000_000_i64;
        let yaw = 0.5_f64;
        let r_yaw = So3::exp(&Vector3::new(0.0, 0.0, yaw));
        let r_lying = r_yaw * So3::exp(&Vector3::new(0.0, std::f64::consts::FRAC_PI_2, 0.0));
        let stand_start = 1.0_f64;
        let stand_end = 2.4_f64;
        let walk_start = 3.3_f64;
        let n_frames = (5.3_f64 * 30.0) as usize;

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
                    [(desc("simplecv.Gravity:magnitude_ms2"), f64_arr(&[gravity]))],
                )
                .build()
                .unwrap(),
            Chunk::builder("/world/rig_00")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [(desc("reference"), str_arr(&["imu_00"]))],
                )
                .build()
                .unwrap(),
            Chunk::builder("/world/rig_00/imu_00")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [
                        (desc("simplecv.ImuCalibration:gyro_noise_density"), f64_arr(&[5e-4])),
                        (desc("simplecv.ImuCalibration:accel_noise_density"), f64_arr(&[1.5e-2])),
                        (desc("simplecv.ImuCalibration:gyro_bias_random_walk"), f64_arr(&[2.5e-4])),
                        (desc("simplecv.ImuCalibration:accel_bias_random_walk"), f64_arr(&[2e-3])),
                        (desc("simplecv.ImuTimeShift:applied_ns"), i64_arr(&[0])),
                    ],
                )
                .build()
                .unwrap(),
        ];

        for idx in 0..2usize {
            let cam = format!("/world/rig_00/cam_{idx:02}");
            chunks.push(
                Chunk::builder(cam.as_str())
                    .with_row(
                        RowId::new(),
                        TimePoint::STATIC,
                        [(desc("camera_model"), str_arr(&["pinhole"]))],
                    )
                    .build()
                    .unwrap(),
            );
            chunks.push(
                Chunk::builder(format!("{cam}/pinhole"))
                    .with_archetype_auto_row(
                        TimePoint::STATIC,
                        &Pinhole::from_focal_length_and_resolution(
                            [focal as f32, focal as f32],
                            [w as f32, h as f32],
                        ),
                    )
                    .build()
                    .unwrap(),
            );
        }

        let mut gyro_b = Chunk::builder("/world/rig_00/imu_00/gyro");
        let mut accel_b = Chunk::builder("/world/rig_00/imu_00/accel");
        let mut imu_t = t0 - 300_000_000;
        let last_frame_ns = t0 + (n_frames as i64 - 1) * frame_ns;
        while imu_t <= last_frame_ns + imu_ns {
            let ts = (imu_t - t0) as f64 * 1e-9;
            let (gyro, accel) = if ts < stand_start {
                let a = r_lying.inverse() * Vector3::new(0.0, 0.0, gravity);
                ([0.0; 3], [a.x, a.y, a.z])
            } else if ts < stand_end {
                let phase = (ts - stand_start) / (stand_end - stand_start);
                let pitch = std::f64::consts::FRAC_PI_2 * (1.0 - phase);
                let r = r_yaw * So3::exp(&Vector3::new(0.0, pitch, 0.0));
                let shock = 9.0 * (ts * 30.0).sin();
                let a = r.inverse() * Vector3::new(0.0, 0.0, gravity + shock);
                ([0.2, -2.5, 0.1], [a.x, a.y, a.z])
            } else {
                let (_, world_a) = walk_motion(ts, walk_start, yaw);
                let a = r_yaw.inverse() * (world_a + Vector3::new(0.0, 0.0, gravity));
                ([0.0; 3], [a.x, a.y, a.z])
            };
            gyro_b = gyro_b.with_archetype_auto_row(tp(imu_t), &Scalars::new(gyro));
            accel_b = accel_b.with_archetype_auto_row(tp(imu_t), &Scalars::new(accel));
            imu_t += imu_ns;
        }
        chunks.extend([gyro_b.build().unwrap(), accel_b.build().unwrap()]);

        let blank_img = vec![120u8; w * h];
        let mut cam0_tf = Chunk::builder("/world/rig_00/cam_00");
        let mut cam1_tf = Chunk::builder("/world/rig_00/cam_01");
        let mut img_b0 = Chunk::builder("/world/rig_00/cam_00/pinhole/luma");
        let mut img_b1 = Chunk::builder("/world/rig_00/cam_01/pinhole/luma");
        for i in 0..n_frames {
            let t_ns = t0 + i as i64 * frame_ns;
            let t_s = (t_ns - t0) as f64 * 1e-9;
            let head_pitch = if t_s < stand_start { 0.0 } else { 0.15 };
            let ext = head_ext(head_pitch);
            let q0 = ext[0].rotation.quaternion();
            let q1 = ext[1].rotation.quaternion();
            cam0_tf = cam0_tf.with_archetype_auto_row(
                tp(t_ns),
                &Transform3D::from_translation_rotation(
                    [ext[0].translation.x as f32, ext[0].translation.y as f32, ext[0].translation.z as f32],
                    RrQuat::from_xyzw([q0.i as f32, q0.j as f32, q0.k as f32, q0.w as f32]),
                ),
            );
            cam1_tf = cam1_tf.with_archetype_auto_row(
                tp(t_ns),
                &Transform3D::from_translation_rotation(
                    [ext[1].translation.x as f32, ext[1].translation.y as f32, ext[1].translation.z as f32],
                    RrQuat::from_xyzw([q1.i as f32, q1.j as f32, q1.k as f32, q1.w as f32]),
                ),
            );
            let imgs = if t_s < stand_start {
                let t_w_i = Se3::new(r_lying, Vector3::new(0.0, 0.0, 0.65));
                [render_room(&(t_w_i * ext[0])), render_room(&(t_w_i * ext[1]))]
            } else if t_s < stand_end {
                [blank_img.clone(), blank_img.clone()]
            } else {
                let (dp, _) = walk_motion(t_s, walk_start, yaw);
                let t_w_i = Se3::new(r_yaw, Vector3::new(0.0, 0.0, 0.90) + dp);
                [render_room(&(t_w_i * ext[0])), render_room(&(t_w_i * ext[1]))]
            };
            img_b0 = img_b0.with_archetype_auto_row(
                tp(t_ns),
                &Image::from_l8(imgs[0].as_slice(), [w as u32, h as u32]),
            );
            img_b1 = img_b1.with_archetype_auto_row(
                tp(t_ns),
                &Image::from_l8(imgs[1].as_slice(), [w as u32, h as u32]),
            );
        }
        chunks.extend([
            cam0_tf.build().unwrap(),
            cam1_tf.build().unwrap(),
            img_b0.build().unwrap(),
            img_b1.build().unwrap(),
        ]);

        let rrd_path = dir.0.join("lying_to_standing.rrd");
        let store_id = StoreId::recording("slam_rs_parity", "lying_to_standing");
        let mut encoder = Encoder::local().unwrap();
        for chunk in &chunks {
            encoder
                .append(&LogMsg::ArrowMsg(
                    store_id.clone(),
                    chunk.to_arrow_msg().unwrap(),
                ))
                .unwrap();
        }
        encoder.finish().unwrap();
        std::fs::write(&rrd_path, encoder.into_inner().unwrap()).unwrap();

        let (cli_n, cli_csv, cli_vio_csv) = run_cli_csv(
            "lying_cli",
            &dir.0,
            &cfg_path,
            &["--rrd".into(), rrd_path.as_os_str().to_owned()],
        );
        assert_eq!(cli_vio_csv, cli_csv);
        let (ios_n, ios_csv) = run_ios_csv(
            "lying_ios",
            &dir.0,
            &cfg_path,
            json!({ "rrd": { "paths": [rrd_path] } }),
        );
        let (live_n, live_csv) =
            run_guarded_live_csv(rrd_input(&rrd_path, None, None), cfg.clone());

        assert_eq!((ios_n, live_n), (cli_n, cli_n));
        assert_eq!(ios_csv, cli_csv, "iOS diverged from CLI on lying->standing");
        assert_eq!(live_csv, cli_csv, "GuardedVio live diverged from CLI on lying->standing");

        // Verify gravity-preserving recovery invariants across all entry points.
        let rows: Vec<(i64, [f64; 7])> = cli_csv
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| {
                let c: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
                (c[0] as i64, [c[1], c[2], c[3], c[5], c[6], c[7], c[4]])
            })
            .collect();
        let lying: Vec<_> = rows
            .iter()
            .filter(|(t, _)| (*t - t0) as f64 * 1e-9 < stand_start)
            .collect();
        let standing: Vec<_> = rows
            .iter()
            .filter(|(t, _)| (*t - t0) as f64 * 1e-9 >= stand_end)
            .collect();
        assert!(lying.len() >= 15, "expected >= 15 lying poses, got {}", lying.len());
        assert!(standing.len() >= 45, "expected >= 45 standing poses, got {}", standing.len());
        let last_lying = pose_from_xyzw(&lying.last().unwrap().1).unwrap();
        let first_standing = pose_from_xyzw(&standing[0].1).unwrap();
        let last_standing = pose_from_xyzw(&standing.last().unwrap().1).unwrap();
        let jump = (first_standing.translation - last_lying.translation).norm();
        assert!(jump < 0.05, "re-anchor jump too large: {jump:.3} m");
        let up = last_standing.rotation * Vector3::z();
        let tilt_deg = up.z.clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            up.z > 0.99985,
            "world +Z must stay within 1 deg of vertical after stand-up (up={up:?}, tilt={tilt_deg:.4} deg)"
        );

        // Also verify `InitGate` parity between `run_replay` and `GuardedVio::with_init_gate`.
        let gate = InitGate::new(gravity, 0.5, 0.8).with_min_calm_ns(250_000_000);
        let replay_run = run_replay(
            rrd_input(&rrd_path, None, None),
            cfg.clone(),
            ReplayOptions {
                backend: Backend::Cpu,
                threads: slam_rs::sched::default_estimator_threads(),
                init_gate: Some(gate),
                ..ReplayOptions::default()
            },
            None,
            |_| {},
        )
        .unwrap();
        let replay_gate_csv = trajectory_csv(replay_run.published.iter().copied());
        let (_, live_gate_csv) =
            run_guarded_live_with_gate_csv(rrd_input(&rrd_path, None, None), cfg, Some(gate));
        assert_eq!(replay_run.resets.len(), 1, "expected exactly 1 recovery reset");
        assert_eq!(
            live_gate_csv, replay_gate_csv,
            "InitGate GuardedVio live diverged from run_replay on lying->standing"
        );
    }

    #[test]
    #[ignore = "requires K1 walk.rrd (SLAM_RS_PARITY_K1_WALK_RRD) and config (SLAM_RS_PARITY_K1_CONFIG)"]
    fn real_k1_walk_rrd_cli_ios_and_live_are_bit_identical() {
        let rrd_path = env_path("SLAM_RS_PARITY_K1_WALK_RRD");
        let k1_noise = [5.0e-4, 1.5e-2, 2.5e-4, 2.0e-3];
        assert_entry_points_match(
            "k1_walk",
            &[
                "--rrd".into(),
                rrd_path.as_os_str().to_owned(),
                "--imu-noise".into(),
                "5e-4,1.5e-2,2.5e-4,2e-3".into(),
                "--imu-time-shift-ns".into(),
                "0".into(),
            ],
            json!({
                "rrd": {
                    "paths": [rrd_path],
                    "imu_noise": k1_noise,
                    "imu_time_shift_ns": 0
                }
            }),
            rrd_input(&rrd_path, Some(k1_noise), Some(0)),
            &env_path("SLAM_RS_PARITY_K1_CONFIG"),
            // Canonical VioConfig InitGate defers ~140 violent startup frames on walk.rrd (~1977/3260 tracked).
            1950,
        );
    }
}

fn assert_clip_entry_points_match(tag: &str, clip_var: &str, cfg_var: &str, min_tracked: usize) {
    let clip_dir = env_path(clip_var);
    let frames_path = clip_dir.join("frames.u8");
    assert_entry_points_match(
        tag,
        &[
            "--clip".into(),
            clip_dir.as_os_str().to_owned(),
            "--frames".into(),
            frames_path.as_os_str().to_owned(),
        ],
        json!({ "clip_dir": clip_dir }),
        load_clip(&clip_dir, None, Some(&frames_path), false).unwrap(),
        &env_path(cfg_var),
        min_tracked,
    );
}

#[test]
#[ignore = "requires EuRoC MH_01 clip (SLAM_RS_PARITY_EUROC_CLIP) and config (SLAM_RS_PARITY_EUROC_CONFIG)"]
fn real_euroc_mh01_cli_ios_and_live_are_bit_identical() {
    assert_clip_entry_points_match(
        "euroc_mh01",
        "SLAM_RS_PARITY_EUROC_CLIP",
        "SLAM_RS_PARITY_EUROC_CONFIG",
        3600,
    );
}

#[test]
#[ignore = "requires RoboCap 4-cam clip (SLAM_RS_PARITY_ROBOCAP_CLIP) and config (SLAM_RS_PARITY_ROBOCAP_CONFIG)"]
fn real_robocap_4cam_cli_ios_and_live_are_bit_identical() {
    assert_clip_entry_points_match(
        "robocap_4cam",
        "SLAM_RS_PARITY_ROBOCAP_CLIP",
        "SLAM_RS_PARITY_ROBOCAP_CONFIG",
        500,
    );
}
