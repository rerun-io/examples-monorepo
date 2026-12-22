//! Timed replay and its trajectory/summary outputs.

use crate::{GuardArg, ReplayOutputs};
use slam_rs::backend::{BackendCounters, LoopCounts};
use slam_rs::config::VioConfig;
use slam_rs::live::Quantiles;
use slam_rs::replay::{
    DriftStats, FinishedReplay, PublishedPoses, ReplayInput, ReplayOptions, read_text, run_replay,
    trajectory_csv,
};
use slam_rs::{Backend, BackendRequest, select_backend};
use std::path::Path;

#[derive(Clone, Copy, Default)]
pub(super) struct Pacing {
    pub(super) fps: Option<f64>,
    pub(super) drop_late: bool,
}

fn backend_json(
    counters: Option<BackendCounters>,
    loop_counts: Option<LoopCounts>,
) -> serde_json::Value {
    let Some(c) = counters else {
        return serde_json::Value::Null;
    };
    let query_total_ms = c.query.total_ns as f64 / 1e6;
    let query_mean_ms = if c.query.steps > 0 {
        query_total_ms / c.query.steps as f64
    } else {
        0.0
    };
    let mut obj = serde_json::json!({
        "stamps": c.stamps,
        "queries_run": c.queries_run,
        "queries_dropped": c.queries_dropped,
        "max_pending_stamps": c.max_pending_stamps,
        "pgo_steps": c.pgo.steps,
        "query_mean_ms": query_mean_ms,
        "query_total_ms": query_total_ms,
    });
    if let Some(loops) = loop_counts {
        obj["without_images"] = loops.without_images.into();
        obj["images_stripped"] = loops.images_stripped.into();
        obj["loops_verified"] = loops.verified.into();
    }
    obj
}

#[allow(clippy::too_many_arguments)]
pub(super) fn replay(
    input: ReplayInput,
    config_path: &Path,
    request: BackendRequest,
    guard: GuardArg,
    run_gba: bool,
    threads: usize,
    load_s: f64,
    pacing: Pacing,
    outputs: &ReplayOutputs,
) -> Result<(), String> {
    let config_text: String = if config_path == Path::new("-") {
        use std::io::Read as _;
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| error.to_string())?;
        text
    } else {
        read_text(config_path)?
    };
    let config: VioConfig = VioConfig::from_json_str(&config_text)
        .map_err(|error| format!("{}: {error:?}", config_path.display()))?;
    let backend: Backend =
        select_backend(request).map_err(|error| format!("--backend gpu: {error}"))?;
    eprintln!("slam-rs: frontend backend {}", backend.name());
    let mut run = run_replay(
        input,
        config,
        ReplayOptions {
            backend,
            threads,
            pace_fps: pacing.fps,
            drop_late: pacing.drop_late,
            guard: guard.enabled(),
        },
        None,
        |_| {},
    )?;
    let backend_post_flush = run.vio.backend_counters();
    let loop_counts_post: Option<LoopCounts> = run
        .vio
        .read_map(|map| map.loop_closing().map(|loops| loops.counts()))
        .flatten();
    let unexpected_without_images = run.vio.offline_unexpected_without_images();
    if unexpected_without_images > 0 {
        let counts = loop_counts_post.unwrap_or_default();
        eprintln!(
            "slam-rs: warning: Offline loop closing unexpectedly lost images on {unexpected_without_images} keyframe(s) (without_images={}, images_stripped={}); this is a bug",
            counts.without_images, counts.images_stripped,
        );
    }
    let resets: Vec<_> = run
        .resets
        .iter()
        .map(|(t, reason)| serde_json::json!({"t_ns": t, "reason": reason.to_string()}))
        .collect();
    let tracked = run.published.len();
    let track_q: Option<Quantiles> = Quantiles::of(&run.track_ms);
    let denom = run.processed_frames.max(1);
    let timing = run.timing_summary(backend);
    let online = pacing.fps.filter(|&fps| fps > 0.0).map(|_| {
        serde_json::json!({
            "pace_fps": pacing.fps,
            "drop_late": pacing.drop_late,
            "processed_frames": run.processed_frames,
            "dropped_frames": run.dropped_frames,
            "late_frames": run.late_frames,
            "call_latency_ms": Quantiles::of(&run.call_latency_ms),
            "pose_latency_ms": Quantiles::of(&run.pose_latency_ms),
        })
    });
    let report = serde_json::json!({
        "segment_id": run.clip.segment_id,
        "lane": backend.name(),
        "guard": guard.as_str(),
        "gpu_adapter": (backend == Backend::Gpu).then(slam_rs::gpu_adapter_name).flatten(),
        "gpu_path_frames": timing.gpu_path_frames,
        "threads": threads,
        "framesets": run.clip.framesets,
        "processed_frames": run.processed_frames,
        "tracked": tracked,
        "clip_duration_s": run.clip_duration_s,
        "load_s": load_s,
        "io_read_s": run.io_read_s,
        "setup_s": run.setup_s,
        "resets": resets,
        "wall_s": run.wall_s,
        "total_wall_s": run.total_wall_s,
        "real_time_factor": if run.wall_s > 0.0 { run.clip_duration_s / run.wall_s } else { 0.0 },
        "wall_ms_per_frameset": run.wall_s * 1e3 / denom as f64,
        "track_ms": track_q,
        "frontend_ms_mean": timing.frontend_ms_mean,
        "estimator_ms_mean": timing.estimator_ms_mean,
        "backend": backend_json(backend_post_flush, Some(loop_counts_post.unwrap_or_default())),
        "online": online,
        "drift": run.published.iter().fold(DriftStats::default(), |mut drift, (t_ns, pose)| {
            drift.push(*t_ns, pose);
            drift
        }).summary(),
        "track_ms_per_frame": run.track_ms,
    });
    let camera = outputs
        .out_camera
        .map(|index| {
            run.vio
                .calibration()
                .t_i_c
                .get(index)
                .map(|t| t.cast::<f64>())
                .ok_or_else(|| format!("--out-camera {index} is outside the calibrated rig"))
        })
        .transpose()?;
    write_raw_and_summary(outputs, &run.published, &report)?;
    let finished = run.finish(run_gba)?;
    write_final_outputs(outputs, &run.published, report, camera, finished)?;
    let q = track_q.unwrap_or(Quantiles {
        mean: 0.0,
        p50: f64::NAN,
        p95: f64::NAN,
        p99: f64::NAN,
        max: f64::NAN,
    });
    println!(
        "{}: {tracked}/{} tracked (proc {}, drop {}), wall {:.2} s = {:.2} ms/frameset (track mean {:.2}, p50 {:.2}, p95 {:.2}, p99 {:.2})",
        run.clip.segment_id,
        run.clip.framesets,
        run.processed_frames,
        run.dropped_frames,
        run.wall_s,
        run.wall_s * 1e3 / denom as f64,
        q.mean,
        q.p50,
        q.p95,
        q.p99,
    );
    Ok(())
}

fn write_summary(path: &Path, report: &serde_json::Value) -> Result<(), String> {
    let text: String = serde_json::to_string_pretty(report).map_err(|error| error.to_string())?;
    std::fs::write(path, text).map_err(|error| format!("{}: {error}", path.display()))
}

/// Write raw VIO and summary before finishing the map so a failing GBA or re-anchor still leaves tracked outputs.
fn write_raw_and_summary(
    outputs: &ReplayOutputs,
    raw: &PublishedPoses,
    report: &serde_json::Value,
) -> Result<(), String> {
    if let Some(path) = &outputs.out_vio {
        std::fs::write(path, trajectory_csv(raw.iter().copied()))
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    write_summary(&outputs.summary, report)
}

fn write_final_outputs(
    outputs: &ReplayOutputs,
    raw: &PublishedPoses,
    mut report: serde_json::Value,
    camera: Option<slam_rs::lie::Se3<f64>>,
    mut finished: FinishedReplay,
) -> Result<(), String> {
    if let Some(reason) = &finished.gba_failure {
        eprintln!(
            "slam-rs: warning: the global BA failed ({reason}); --out is re-anchored on the map as loops and PGO left it"
        );
    }
    if let Some(t_i_c) = camera {
        for row in &mut finished.final_poses {
            let t_w_i = slam_rs::pose_from_xyzw(row).ok_or("invalid rig rotation")?;
            *row = slam_rs::pose_to_xyzw(&(t_w_i * t_i_c));
        }
    }
    let final_rows = raw.iter().map(|&(t_ns, _)| t_ns).zip(finished.final_poses);
    std::fs::write(&outputs.out, trajectory_csv(final_rows))
        .map_err(|error| format!("{}: {error}", outputs.out.display()))?;

    let finish_map_s = finished.finish_map_s;
    report["finish_map_s"] = finish_map_s.into();
    if let (Some(wall_s), Some(clip_s)) = (
        report["wall_s"].as_f64(),
        report["clip_duration_s"].as_f64(),
    ) {
        let e2e_s = wall_s + finish_map_s;
        report["e2e_wall_s"] = e2e_s.into();
        report["e2e_real_time_factor"] = (if e2e_s > 0.0 { clip_s / e2e_s } else { 0.0 }).into();
    }
    report["gba"] = serde_json::to_value(&finished.gba).map_err(|error| error.to_string())?;
    write_summary(&outputs.summary, &report)
}

#[cfg(test)]
mod tests {
    use super::{
        FinishedReplay, PublishedPoses, ReplayOutputs, trajectory_csv, write_final_outputs,
        write_raw_and_summary,
    };
    use slam_rs::backend::{GbaDriverError, MapResult};
    use slam_rs::lie::Se3;
    use slam_rs::replay::GbaSummary;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    fn write_outputs(
        outputs: &ReplayOutputs,
        raw: &[(i64, [f64; 7])],
        report: serde_json::Value,
        camera: Option<slam_rs::lie::Se3<f64>>,
        finish_map: impl FnOnce() -> Option<MapResult>,
    ) -> Result<(), String> {
        let published = PublishedPoses::from(raw.to_vec());
        write_raw_and_summary(outputs, &published, &report)?;
        let finish_started = Instant::now();
        let map = finish_map();
        let finish_map_s = finish_started.elapsed().as_secs_f64();
        let (gba, gba_failure) = GbaSummary::from_map(map.as_ref());
        let final_poses = match &map {
            Some(map) => map
                .reanchor(raw)
                .map_err(|error| format!("re-anchoring: {error}"))?,
            None => raw.iter().map(|&(_, pose)| pose).collect(),
        };
        write_final_outputs(
            outputs,
            &published,
            report,
            camera,
            FinishedReplay {
                finish_map_s,
                gba,
                gba_failure,
                final_poses,
            },
        )
    }

    const RAW: [(i64, [f64; 7]); 2] = [
        (10, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        (20, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    ];

    fn outputs(name: &str) -> ReplayOutputs {
        let dir: PathBuf =
            std::env::temp_dir().join(format!("slam-rs-cli-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["slam_rs.csv", "slam_rs_vio.csv", "summary.json"] {
            let _ = std::fs::remove_file(dir.join(file));
        }
        ReplayOutputs {
            out_camera: None,
            out: dir.join("slam_rs.csv"),
            out_vio: Some(dir.join("slam_rs_vio.csv")),
            summary: dir.join("summary.json"),
        }
    }

    fn lc_map() -> MapResult {
        let mut moved: Se3<f64> = Se3::identity();
        moved.translation.x = 2.0;
        MapResult {
            keyframe_t_ns: vec![10],
            keyframe_poses_before_gba: vec![moved],
            keyframe_poses: vec![moved],
            gba: None,
            gba_failure: None,
        }
    }

    fn summary(path: &Path) -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn camera_output_rotates_the_lever_arm_and_preserves_raw_rig_poses() {
        let outputs = outputs("camera");
        let mut camera = Se3::<f64>::identity();
        camera.translation.x = 0.07;
        let rig = [(10, [1., 0., 0., 0., 0., 1., 0.])];
        write_outputs(&outputs, &rig, serde_json::json!({}), Some(camera), || None).unwrap();
        let expected = [(10, [1. - 0.07, 0., 0., 0., 0., 1., 0.])];
        assert_eq!(
            std::fs::read_to_string(&outputs.out).unwrap(),
            trajectory_csv(expected)
        );
        assert_eq!(
            std::fs::read_to_string(outputs.out_vio.unwrap()).unwrap(),
            trajectory_csv(rig)
        );
    }

    #[test]
    fn a_failed_gba_falls_back_to_the_map_after_loops_and_pgo() {
        let outputs = outputs("gba-fails");
        let failed = MapResult {
            gba_failure: Some(GbaDriverError::NoRig),
            ..lc_map()
        };
        write_outputs(
            &outputs,
            &RAW,
            serde_json::json!({"tracked": 2}),
            None,
            || Some(failed),
        )
        .unwrap();
        let raw_csv: String = trajectory_csv(RAW);
        assert_eq!(
            std::fs::read_to_string(outputs.out_vio.as_ref().unwrap()).unwrap(),
            raw_csv
        );
        let lc_final = RAW
            .iter()
            .map(|&(t_ns, _)| t_ns)
            .zip(lc_map().reanchor(&RAW).unwrap());
        assert_eq!(
            std::fs::read_to_string(&outputs.out).unwrap(),
            trajectory_csv(lc_final)
        );
        let report = summary(&outputs.summary);
        assert_eq!(report["tracked"], 2);
        assert_eq!(
            report["gba"]["failed"],
            format!("global BA: {}", GbaDriverError::NoRig),
            "{report}"
        );
        assert!(report["finish_map_s"].as_f64().unwrap() >= 0.0);
    }

    #[test]
    fn the_raw_vio_and_the_summary_are_written_before_the_map_is_finished() {
        let outputs = outputs("finish-fails");
        // A keyframe that is not one of the frames: re-anchoring refuses it.
        let stray = MapResult {
            keyframe_t_ns: vec![15],
            ..lc_map()
        };
        let error = write_outputs(
            &outputs,
            &RAW,
            serde_json::json!({"tracked": 2}),
            None,
            || Some(stray),
        )
        .unwrap_err();
        assert!(error.contains("re-anchoring"), "{error}");
        assert_eq!(
            std::fs::read_to_string(outputs.out_vio.as_ref().unwrap()).unwrap(),
            trajectory_csv(RAW)
        );
        assert_eq!(summary(&outputs.summary)["tracked"], 2);
        assert!(!outputs.out.exists());
    }

    #[test]
    fn without_the_gba_the_summary_says_none() {
        let outputs = outputs("no-gba");
        write_outputs(&outputs, &RAW, serde_json::json!({}), None, || {
            Some(lc_map())
        })
        .unwrap();
        assert!(summary(&outputs.summary)["gba"].is_null());
    }

    #[test]
    fn backend_json_reports_without_images_and_images_stripped() {
        let counters = slam_rs::backend::BackendCounters {
            stamps: 10,
            queries_run: 5,
            ..slam_rs::backend::BackendCounters::default()
        };
        let loops = slam_rs::backend::LoopCounts {
            without_images: 3,
            images_stripped: 2,
            ..slam_rs::backend::LoopCounts::default()
        };
        let val = super::backend_json(Some(counters), Some(loops));
        assert_eq!(val["without_images"], 3);
        assert_eq!(val["images_stripped"], 2);
        let pre = super::backend_json(Some(counters), None);
        assert!(pre.get("without_images").is_none());
        assert!(pre.get("images_stripped").is_none());
    }

    #[test]
    fn replay_guard_setting_reaches_the_run_and_the_summary() {
        use crate::GuardArg;
        use slam_rs::BackendRequest;
        use slam_rs::calib::Calibration;
        use slam_rs::catalog::ImuRow;
        use slam_rs::replay::{Clip, PixelSource, ReplayInput};

        const CALIB_JSON: &str = include_str!("../../slam-rs/tests/fixtures/msdmi_calib.json");
        const CONFIG_JSON: &str = include_str!("../../../configs/msdmi_config.json");

        let calib = Calibration::<f64>::from_json_str(CALIB_JSON).unwrap();
        let res: Vec<(usize, usize)> = calib
            .resolution
            .iter()
            .map(|&[w, h]| (w as usize, h as usize))
            .collect();
        let frameset_bytes: usize = res.iter().map(|&(w, h)| w * h).sum();

        for (arg, expected, tracked_framesets) in
            [(GuardArg::On, "on", 0), (GuardArg::Off, "off", 2)]
        {
            let outputs = outputs(&format!("guard-{expected}"));
            let cfg_path = outputs.summary.parent().unwrap().join("config.json");
            std::fs::write(&cfg_path, CONFIG_JSON).unwrap();
            let input = ReplayInput {
                clip: Clip {
                    segment_id: format!("guard-test-{expected}"),
                    num_cameras: res.len(),
                    framesets: 2,
                    frame_t_ns: vec![1_000_000_000, 1_033_333_333],
                    resolution_wh: res.clone(),
                },
                calibration: calib.clone(),
                imu: (0..10)
                    .map(|k| ImuRow {
                        t_ns: 995_000_000 + k * 5_000_000,
                        gyro: [0.0; 3],
                        // Far from gravity: the guard's `InitGate` defers every frameset.
                        accel: [0.0, 0.0, 30.0],
                    })
                    .collect(),
                pixels: PixelSource::Memory(vec![0u8; 2 * frameset_bytes]),
                frame_extrinsics: None,
                video_tracks: Vec::new(),
            };
            super::replay(
                input,
                &cfg_path,
                BackendRequest::Cpu,
                arg,
                false,
                1,
                0.0,
                super::Pacing::default(),
                &outputs,
            )
            .unwrap();
            let report = summary(&outputs.summary);
            assert_eq!(report["guard"], expected);
            assert_eq!(
                report["track_ms_per_frame"].as_array().unwrap().len(),
                tracked_framesets,
                "--guard {expected}"
            );
        }
    }
}
