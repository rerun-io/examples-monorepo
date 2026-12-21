//! Per-frame camera-to-IMU extrinsics (`T_i_c(t)`) for articulated rigs.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use kornia_staging_sensors::imu::CombinedImuSample;
use nalgebra::{Matrix2x4, Vector2, Vector3, Vector4};
use slam_rs::camera::SlamCamera;
use slam_rs::estimator::{
    EstimatorError, FlowObservations, FrameOutcome, FrameUpdateOutcome, SqrtKeypointVio,
};
use slam_rs::lie::{Se3, So3};
use slam_rs::replay::{
    Clip, PixelSource, ReplayInput, ReplayOptions, read_frame_extrinsics, run_replay,
};
use slam_rs::types::{KeypointId, TimeCamId};
use slam_rs::{Backend, ExtrinsicError, ImageView, Vio, VioError, VioStatus};

mod common;

fn head_extrinsics(base: &[Se3<f64>], yaw: f64, pitch: f64) -> Vec<Se3<f64>> {
    let r_head = So3::exp(&Vector3::new(0.0, 0.0, yaw)) * So3::exp(&Vector3::new(0.0, pitch, 0.0));
    let pivot = Vector3::new(0.0, 0.0, 0.2);
    let t_head = Se3::new(r_head, pivot - r_head * pivot);
    base.iter().map(|t_i_c| t_head * *t_i_c).collect()
}

fn project_stereo(
    t_ns: i64,
    calib: &slam_rs::calib::Calibration<f64>,
    t_i_c: &[Se3<f64>],
    points_w: &[Vector3<f64>],
) -> Arc<FlowObservations> {
    let mut frame = FlowObservations::new(t_ns, t_i_c.len());
    let models: Vec<_> = calib
        .intrinsics
        .iter()
        .map(|m| SlamCamera::from_model(m).unwrap())
        .collect();
    for (id, point_w) in points_w.iter().enumerate() {
        for (cam, pixels) in frame.cameras.iter_mut().enumerate() {
            let p_c = t_i_c[cam].inverse() * *point_w;
            let mut pixel = Vector2::zeros();
            let ok = models[cam].project_point(
                &Vector4::new(p_c.x, p_c.y, p_c.z, 1.0),
                &mut pixel,
                Some(&mut Matrix2x4::zeros()),
            );
            assert!(ok, "point {id} must project into cam {cam}");
            pixels.insert(KeypointId(id as u64), pixel.cast());
        }
    }
    Arc::new(frame)
}

#[test]
fn per_frame_extrinsics_tracks_articulated_head_without_body_drift() {
    let calib = common::calibration();
    let mut cfg = common::config();
    cfg.vio_max_states = 3;
    cfg.vio_max_kfs = 4;
    cfg.vio_min_frames_after_kf = 1;

    // 25 static world landmarks in front of the camera across a 3..5 m depth range.
    let points_w: Vec<Vector3<f64>> = (0..25)
        .map(|id| {
            let depth = 3.0 + (id % 3) as f64;
            calib.t_i_c[0]
                * Vector3::new(
                    (id % 5) as f64 * 0.2 - 0.4,
                    (id / 5) as f64 * 0.2 - 0.4,
                    depth,
                )
        })
        .collect();

    let mut articulated = SqrtKeypointVio::<f64>::new(calib.clone(), cfg.clone()).unwrap();
    let mut static_rig = SqrtKeypointVio::<f64>::new(calib.clone(), cfg).unwrap();

    let dt_imu_ns = 5_000_000i64;
    let dt_frame_ns = 50_000_000i64;
    let n_frames = 24usize;
    for k in 0..=(n_frames as i64 * dt_frame_ns / dt_imu_ns + 5) {
        let sample = CombinedImuSample {
            timestamp_ns: k * dt_imu_ns,
            gyro: kornia_algebra::Vec3F64::ZERO,
            accel: [0.0, 0.0, calib.gravity_ms2].into(),
        };
        articulated.push_imu(sample);
        static_rig.push_imu(sample);
    }

    let mut max_art_pos = 0.0f64;
    let mut max_art_rot_deg = 0.0f64;
    let mut max_static_pos = 0.0f64;
    let mut max_static_rot_deg = 0.0f64;

    for i in 0..n_frames {
        let t_ns = (i as i64 + 1) * dt_frame_ns;
        let alpha = i as f64 / (n_frames - 1) as f64;
        let yaw = (20.0 * alpha).to_radians();
        let pitch = (10.0 * alpha).to_radians();
        let ext = head_extrinsics(&calib.t_i_c, yaw, pitch);
        let obs = project_stereo(t_ns, &calib, &ext, &points_w);

        articulated.set_frame_extrinsics(t_ns, &ext).unwrap();
        let art_out = articulated.process_frame(Arc::clone(&obs), None).unwrap();
        let sta_out = static_rig.process_frame(obs, None).unwrap();
        assert!(matches!(art_out, FrameOutcome::Measured(_)));
        assert!(matches!(sta_out, FrameOutcome::Measured(_)));

        let art_pose = articulated.state().unwrap().t_w_i;
        let sta_pose = static_rig.state().unwrap().t_w_i;
        max_art_pos = max_art_pos.max(art_pose.translation.norm());
        max_art_rot_deg = max_art_rot_deg.max(art_pose.rotation.log().norm().to_degrees());
        max_static_pos = max_static_pos.max(sta_pose.translation.norm());
        max_static_rot_deg = max_static_rot_deg.max(sta_pose.rotation.log().norm().to_degrees());
    }

    assert!(
        max_art_pos < 1e-3 && max_art_rot_deg < 0.1,
        "articulated rig must hold body stationary: pos={max_art_pos:.6} m rot={max_art_rot_deg:.4} deg"
    );
    assert!(
        max_static_pos > 0.05 || max_static_rot_deg > 1.0,
        "static rig should show significant conflict under a 20 deg head sweep: pos={max_static_pos:.4} m rot={max_static_rot_deg:.3} deg"
    );
    // Marginalization must prune old per-frame extrinsics so the map stays bounded by the window.
    let window_cap = (articulated.kf_ids().count() + 5).max(8);
    assert!(
        articulated.frame_extrinsics_len() <= window_cap,
        "frame_t_i_c leaked {} entries (window cap {window_cap})",
        articulated.frame_extrinsics_len()
    );
}

#[test]
fn constant_per_frame_extrinsics_match_static_track_bit_for_bit() {
    let calib = common::calibration();
    let cfg = common::config();
    let mut vio_static =
        Vio::<f32>::with_backend(cfg.clone(), calib.clone(), Default::default(), Backend::Cpu)
            .unwrap();
    let mut vio_ext =
        Vio::<f32>::with_backend(cfg, calib.clone(), Default::default(), Backend::Cpu).unwrap();

    let (w, h) = (
        calib.resolution[0][0] as usize,
        calib.resolution[0][1] as usize,
    );
    let img: Vec<u8> = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            if (((x / 12) ^ (y / 12)) & 1) != 0 {
                210
            } else {
                40
            }
        })
        .collect();
    let views = [
        ImageView {
            width: w,
            height: h,
            stride: w,
            data: &img,
        },
        ImageView {
            width: w,
            height: h,
            stride: w,
            data: &img,
        },
    ];

    // Wrong camera count and non-finite extrinsics are refused before any mutation.
    assert!(matches!(
        vio_ext.track_with_extrinsics(10_000_000, &views, &calib.t_i_c[..1]),
        Err(VioError::Extrinsic(ExtrinsicError::CameraCountMismatch {
            expected: 2,
            actual: 1
        }))
    ));
    let mut bad = calib.t_i_c.clone();
    bad[0].translation.x = f64::NAN;
    assert!(matches!(
        vio_ext.track_with_extrinsics(10_000_000, &views, &bad),
        Err(VioError::Extrinsic(ExtrinsicError::NonFinite { camera: 0 }))
    ));
    let mut est = SqrtKeypointVio::<f64>::new(calib.clone(), common::config()).unwrap();
    assert!(matches!(
        est.set_frame_extrinsics(10_000_000, &bad),
        Err(EstimatorError::Extrinsic(ExtrinsicError::NonFinite {
            camera: 0
        }))
    ));

    for k in 0..=40 {
        let t = k * 5_000_000;
        vio_static
            .push_imu(t, [0.0; 3], [0.0, 0.0, calib.gravity_ms2])
            .unwrap();
        vio_ext
            .push_imu(t, [0.0; 3], [0.0, 0.0, calib.gravity_ms2])
            .unwrap();
    }
    for i in 1..=5 {
        let t_ns = i * 33_000_000;
        let a = vio_static.track(t_ns, &views).unwrap();
        let b = vio_ext
            .track_with_extrinsics(t_ns, &views, &calib.t_i_c)
            .unwrap();
        assert_eq!(a.status, b.status);
        assert_eq!(a.pose, b.pose);
    }
}

#[test]
fn read_frame_extrinsics_parses_and_validates_csv() {
    let dir = std::env::temp_dir().join(format!("slam_rs_frame_ext_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("extrinsics.csv");
    std::fs::write(
        &path,
        "# timestamp_ns,cam_idx,px,py,pz,qx,qy,qz,qw\n\
         100,0,0.1,0.2,0.3,0.0,0.0,0.0,1.0\n\
         100,1,0.1,-0.07,0.3,0.0,0.0,0.0,1.0\n\
         200,0,0.2,0.2,0.3,0.0,0.0,0.0,1.0\n\
         200,1,0.2,-0.07,0.3,0.0,0.0,0.0,1.0\n",
    )
    .unwrap();

    let parsed = read_frame_extrinsics(&path, &[100, 200], 2).unwrap();
    assert_eq!(parsed.len(), 2);
    assert!((parsed[0][0].translation.x - 0.1).abs() < 1e-12);
    assert!((parsed[1][0].translation.x - 0.2).abs() < 1e-12);
    assert!((parsed[0][1].translation.y + 0.07).abs() < 1e-12);

    // Missing frame timestamp and extra trailing columns are errors.
    assert!(read_frame_extrinsics(&path, &[100, 200, 300], 2).is_err());
    let extra = dir.join("extra.csv");
    std::fs::write(&extra, "100,0,0.1,0.2,0.3,0.0,0.0,0.0,1.0,extra\n").unwrap();
    assert!(read_frame_extrinsics(&extra, &[100], 1).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_replay_rejects_mismatched_frame_extrinsics_len() {
    let calib = common::calibration();
    let cfg = common::config();
    let (w, h) = (
        calib.resolution[0][0] as usize,
        calib.resolution[0][1] as usize,
    );
    let input = ReplayInput {
        clip: Clip {
            segment_id: "short-ext".to_owned(),
            num_cameras: 2,
            framesets: 2,
            frame_t_ns: vec![100, 200],
            resolution_wh: vec![(w, h), (w, h)],
        },
        calibration: calib,
        imu: Vec::new(),
        pixels: PixelSource::Memory(vec![0u8; 2 * 2 * w * h]),
        frame_extrinsics: Some(Vec::new()),
        video_tracks: Vec::new(),
    };
    let err = match run_replay(
        input,
        cfg,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 1,
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    ) {
        Ok(_) => panic!("mismatched frame_extrinsics length must return an error"),
        Err(err) => err,
    };
    assert!(err.contains("frame_extrinsics"), "unexpected error: {err}");
}

#[test]
fn per_frame_extrinsics_survive_deferred_keyframe_solve() {
    let calib = common::calibration();
    let mut cfg = common::config();
    cfg.vio_max_states = 3;
    cfg.vio_max_kfs = 4;
    cfg.vio_min_frames_after_kf = 1;
    cfg.vio_new_kf_keypoints_thresh = 1.01;
    cfg.port_keyframe_solve_deferred = true;
    cfg.port_frame_update_max_iterations = 5;

    let points_w: Vec<Vector3<f64>> = (0..25)
        .map(|id| {
            let depth = 3.0 + (id % 3) as f64;
            calib.t_i_c[0]
                * Vector3::new(
                    (id % 5) as f64 * 0.2 - 0.4,
                    (id / 5) as f64 * 0.2 - 0.4,
                    depth,
                )
        })
        .collect();

    let mut articulated = SqrtKeypointVio::<f64>::new(calib.clone(), cfg).unwrap();

    let dt_imu_ns = 5_000_000i64;
    let dt_frame_ns = 50_000_000i64;
    let n_frames = 24usize;
    for k in 0..=(n_frames as i64 * dt_frame_ns / dt_imu_ns + 5) {
        articulated.push_imu(CombinedImuSample {
            timestamp_ns: k * dt_imu_ns,
            gyro: kornia_algebra::Vec3F64::ZERO,
            accel: [0.0, 0.0, calib.gravity_ms2].into(),
        });
    }

    let mut deferred_kfs = 0usize;
    let mut max_art_pos = 0.0f64;
    let mut max_art_rot_deg = 0.0f64;

    for i in 0..n_frames {
        let t_ns = (i as i64 + 1) * dt_frame_ns;
        let alpha = (i + 1) as f64 / n_frames as f64;
        let yaw = (20.0 * alpha).to_radians();
        let pitch = (10.0 * alpha).to_radians();
        let ext = head_extrinsics(&calib.t_i_c, yaw, pitch);
        let obs = project_stereo(t_ns, &calib, &ext, &points_w);

        articulated.set_frame_extrinsics(t_ns, &ext).unwrap();
        let out = articulated.process_frame(obs, None).unwrap();
        let FrameOutcome::Measured(stats) = out else {
            panic!("frame {i} must be measured, got {out:?}");
        };
        if stats.took_keyframe && stats.frame_update == FrameUpdateOutcome::Taken {
            deferred_kfs += 1;
        }
        // The current frame's per-frame extrinsic must still be active (not pruned by the
        // preceding deferred keyframe's marginalization before this frame entered the window).
        let used = articulated
            .frame_extrinsic(TimeCamId::new(t_ns, 0))
            .unwrap();
        assert_eq!(
            *used, ext[0],
            "frame {i} lost its per-frame extrinsic after deferred keyframe solve"
        );
        let pose = articulated.state().unwrap().t_w_i;
        max_art_pos = max_art_pos.max(pose.translation.norm());
        max_art_rot_deg = max_art_rot_deg.max(pose.rotation.log().norm().to_degrees());
    }

    assert!(
        deferred_kfs > 0,
        "test must exercise at least one deferred keyframe"
    );
    assert!(
        max_art_pos < 1e-3 && max_art_rot_deg < 0.1,
        "deferred keyframe solve must hold articulated body stationary: pos={max_art_pos:.6} m rot={max_art_rot_deg:.4} deg"
    );
    let window_cap = (articulated.kf_ids().count() + 5).max(8);
    assert!(
        articulated.frame_extrinsics_len() <= window_cap,
        "frame_t_i_c leaked {} entries (window cap {window_cap})",
        articulated.frame_extrinsics_len()
    );
}

#[test]
fn per_frame_extrinsics_survive_frontend_lag() {
    let calib = common::calibration();
    let mut cfg = common::config();
    cfg.vio_max_states = 3;
    cfg.vio_max_kfs = 4;
    cfg.vio_min_frames_after_kf = 1;
    cfg.port_frontend_lag = true;

    let (w, h) = (
        calib.resolution[0][0] as usize,
        calib.resolution[0][1] as usize,
    );
    let blank = vec![0u8; w * h];
    let models: Vec<SlamCamera<f64>> = calib
        .intrinsics
        .iter()
        .map(|m| SlamCamera::from_model(m).unwrap())
        .collect();
    let rays: Vec<Vec<Option<Vector3<f64>>>> = models
        .iter()
        .map(|cam| {
            let mut out = Vec::with_capacity(w * h);
            let mut p = Vector4::zeros();
            for y in 0..h {
                for x in 0..w {
                    if cam.unproject(&Vector2::new(x as f64, y as f64), &mut p) && p.z > 0.05 {
                        out.push(Some(Vector3::new(p.x, p.y, p.z)));
                    } else {
                        out.push(None);
                    }
                }
            }
            out
        })
        .collect();
    let t_c0_i = calib.t_i_c[0].inverse();
    let render_wall = |ext: &[Se3<f64>]| -> [Vec<u8>; 2] {
        std::array::from_fn(|cam| {
            let t_c0_c = t_c0_i * ext[cam];
            let o = t_c0_c.translation;
            rays[cam]
                .iter()
                .map(|ray| {
                    let Some(d_c) = ray else {
                        return 20u8;
                    };
                    let d = t_c0_c.rotation * *d_c;
                    if d.z <= 0.05 {
                        return 20u8;
                    }
                    let t = (3.0 - o.z) / d.z;
                    if t <= 0.5 {
                        return 20u8;
                    }
                    let wx = o.x + t * d.x;
                    let wy = o.y + t * d.y;
                    if (((wx / 0.20).floor() as i32) ^ ((wy / 0.20).floor() as i32)) & 1 != 0 {
                        210u8
                    } else {
                        40u8
                    }
                })
                .collect()
        })
    };
    let blank_views = [
        ImageView {
            width: w,
            height: h,
            stride: w,
            data: &blank,
        },
        ImageView {
            width: w,
            height: h,
            stride: w,
            data: &blank,
        },
    ];

    let mut vio_ext =
        Vio::<f32>::with_backend(cfg.clone(), calib.clone(), Default::default(), Backend::Cpu)
            .unwrap();
    let mut vio_static_late =
        Vio::<f32>::with_backend(cfg, calib.clone(), Default::default(), Backend::Cpu).unwrap();

    let dt_imu_ns = 5_000_000i64;
    let dt_frame_ns = 33_000_000i64;
    let n_frames = 18usize;
    for k in 0..=(n_frames as i64 * dt_frame_ns / dt_imu_ns + 10) {
        let t = k * dt_imu_ns;
        vio_ext
            .push_imu(t, [0.0; 3], [0.0, 0.0, calib.gravity_ms2])
            .unwrap();
        vio_static_late
            .push_imu(t, [0.0; 3], [0.0, 0.0, calib.gravity_ms2])
            .unwrap();
    }

    // Frame 0 is blank: with `port_frontend_lag`, frame 0 returns `Buffered` and triggers
    // `NoVisualFeatures` when frame 1 arrives. Frame 1's queued extrinsic must survive that prune.
    let t0 = dt_frame_ns;
    let ext0 = head_extrinsics(&calib.t_i_c, 0.05, 0.02);
    let r0 = vio_ext
        .track_with_extrinsics(t0, &blank_views, &ext0)
        .unwrap();
    assert_eq!(r0.status, VioStatus::Buffered);
    let _ = vio_static_late
        .track_with_extrinsics(t0, &blank_views, &ext0)
        .unwrap();

    let mut prev_t_ns: Option<i64> = None;
    let mut prev_ext: Option<Vec<Se3<f64>>> = None;
    let mut tracked_count = 0usize;
    let mut last_pose_ext = None;
    let mut last_pose_static_late = None;

    for i in 1..=n_frames {
        let t_ns = (i as i64 + 1) * dt_frame_ns;
        let alpha = i as f64 / n_frames as f64;
        let yaw = (15.0 * alpha).to_radians();
        let pitch = (8.0 * alpha).to_radians();
        let ext = head_extrinsics(&calib.t_i_c, yaw, pitch);
        let rendered = render_wall(&ext);
        let views = [
            ImageView {
                width: w,
                height: h,
                stride: w,
                data: &rendered[0],
            },
            ImageView {
                width: w,
                height: h,
                stride: w,
                data: &rendered[1],
            },
        ];

        let res = vio_ext.track_with_extrinsics(t_ns, &views, &ext).unwrap();
        if i == 1 {
            assert_eq!(res.status, VioStatus::NoVisualFeatures);
        } else if res.status == VioStatus::Tracking {
            tracked_count += 1;
            last_pose_ext = res.pose.as_ref().map(|p| p.world_from_rig);
        }
        // The just-queued lagged frame `t_ns` must keep its extrinsic across the previous frame's
        // NoVisualFeatures or marginalization prune.
        let queued = vio_ext
            .estimator()
            .frame_extrinsic(TimeCamId::new(t_ns, 0))
            .unwrap();
        let expected_queued: Se3<f32> = ext[0].cast();
        assert_eq!(
            *queued, expected_queued,
            "lagged frame {i} (t={t_ns}) lost its queued per-frame extrinsic"
        );
        // The lagged frame that just entered the estimator (`prev_t_ns`) must also have used its
        // per-frame extrinsic when `i >= 2`.
        if let (Some(pt), Some(pext)) = (prev_t_ns, &prev_ext) {
            let processed = vio_ext
                .estimator()
                .frame_extrinsic(TimeCamId::new(pt, 0))
                .unwrap();
            let expected_prev: Se3<f32> = pext[0].cast();
            assert_eq!(
                *processed,
                expected_prev,
                "estimator frame {} (t={pt}) fell back to static calib under frontend_lag",
                i - 1
            );
        }

        // Compare against a run that stops passing per-frame extrinsics once marginalization runs
        // (frame 8+): if the lagged extrinsics are actually used, the two trajectories must differ.
        let res_late = if i < 8 {
            vio_static_late
                .track_with_extrinsics(t_ns, &views, &ext)
                .unwrap()
        } else {
            vio_static_late.track(t_ns, &views).unwrap()
        };
        if res_late.status == VioStatus::Tracking {
            last_pose_static_late = res_late.pose.as_ref().map(|p| p.world_from_rig);
        }

        prev_t_ns = Some(t_ns);
        prev_ext = Some(ext);
    }

    assert!(
        tracked_count >= 10,
        "expected >=10 tracked lagged frames, got {tracked_count}"
    );
    assert_ne!(
        last_pose_ext, last_pose_static_late,
        "lagged per-frame extrinsics had no effect on estimated pose"
    );
    let window_cap = (vio_ext.estimator().kf_ids().count() + 6).max(10);
    assert!(
        vio_ext.estimator().frame_extrinsics_len() <= window_cap,
        "frame_t_i_c leaked {} entries under frontend_lag (window cap {window_cap})",
        vio_ext.estimator().frame_extrinsics_len()
    );
}
