//! Timed replay and its trajectory/summary outputs.

use crate::ReplayOutputs;
use crate::clip::ReplayInput;
use slam_rs::backend::{BackendCounters, LoopCounts, MapResult};
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::replay::{DriftStats, feed_imu_through, percentile};
use slam_rs::{Backend, BackendRequest, ImageView, Vio, VioResult, select_backend};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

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

fn quantiles_json(samples: &[f64]) -> serde_json::Value {
    if samples.is_empty() {
        return serde_json::Value::Null;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    serde_json::json!({
        "mean": mean,
        "p50": percentile(&sorted, 0.5),
        "p95": percentile(&sorted, 0.95),
        "p99": percentile(&sorted, 0.99),
        "max": sorted.last().copied().unwrap_or(f64::NAN),
    })
}

fn slice_views<'a>(resolution_wh: &[(usize, usize)], data: &'a [u8]) -> Vec<ImageView<'a>> {
    let mut offset = 0usize;
    resolution_wh
        .iter()
        .map(|&(width, height)| {
            let view = ImageView {
                width,
                height,
                stride: width,
                data: &data[offset..offset + width * height],
            };
            offset += width * height;
            view
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn replay(
    input: ReplayInput,
    config_path: &Path,
    request: BackendRequest,
    run_gba: bool,
    threads: usize,
    load_s: f64,
    pacing: Pacing,
    outputs: &ReplayOutputs,
) -> Result<(), String> {
    let ReplayInput {
        clip,
        calibration,
        imu,
        mut pixels,
    } = input;
    let config_text: String = if config_path == Path::new("-") {
        use std::io::Read as _;
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| error.to_string())?;
        text
    } else {
        std::fs::read_to_string(config_path)
            .map_err(|error| format!("{}: {error}", config_path.display()))?
    };
    let config: VioConfig = VioConfig::from_json_str(&config_text)
        .map_err(|error| format!("{}: {error:?}", config_path.display()))?;
    let mut recovery = (clip.num_cameras == 1).then(|| slam_rs::MonoRecovery::for_config(&config));
    let mut attempts = 0usize;
    let mut rejected = std::collections::BTreeMap::new();
    let mut first_start = None;
    let mut first_solve_ms = None;
    let mut corrections = Vec::new();
    // A reset destroys the estimator report. Keep only the counters and first solve.
    let mut record_run = |vio: &Vio<f32>| {
        if let Some(report) = vio.bootstrap_report() {
            attempts += report.attempts.len();
            first_start = first_start.or(report.start_t_ns);
            first_solve_ms = first_solve_ms.or(report.accept_solve_ms);
            for a in report.attempts.iter().filter(|a| !a.accepted()) {
                let reason = slam_rs::bootstrap::verdict_name(&a.verdict);
                *rejected.entry(reason).or_insert(0usize) += 1;
            }
        }
        for (t, s, sigma) in vio.scale_corrections() {
            corrections.push(serde_json::json!({"t_ns": t, "s": s, "sigma": sigma}));
        }
    };
    let framesets = clip.framesets;
    let frameset_bytes: usize = clip.resolution_wh.iter().map(|&(w, h)| w * h).sum();

    let backend: Backend =
        select_backend(request).map_err(|error| format!("--backend gpu: {error}"))?;
    eprintln!("slam-rs: frontend backend {}", backend.name());
    let options = FrontendOptions {
        threads,
        ..FrontendOptions::default()
    };
    let setup_started: Instant = Instant::now();
    let mut vio: Vio<f32> = Vio::with_backend(config, calibration, options, backend)
        .map_err(|error| format!("Vio: {error}"))?;
    if pacing.fps.is_some() && backend == Backend::Gpu {
        vio.warm_up()
            .map_err(|error| format!("Vio warm_up: {error}"))?;
    }
    let setup_s: f64 = setup_started.elapsed().as_secs_f64();

    let mut raw: Vec<(i64, [f64; 7])> = Vec::with_capacity(framesets);
    let mut track_ms: Vec<f64> = Vec::with_capacity(framesets);
    let (mut call_latency_ms, mut pose_latency_ms): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut arrival_by_t_ns: HashMap<i64, Instant> = HashMap::new();
    let (mut dropped_frames, mut late_frames, mut processed_frames, mut tracked) =
        (0usize, 0, 0, 0);
    let (mut pyramid_ns, mut detect_ns, mut track_ns, mut stereo_ns, mut imu_ns) =
        (0u64, 0, 0, 0, 0);
    let (mut gpu_lookahead_frames, mut gpu_one_wait_frames) = (0usize, 0usize);
    let pace_period_s: Option<f64> = pacing.fps.filter(|&fps| fps > 0.0).map(|fps| 1.0 / fps);
    let mut cursor: usize = 0;
    let started: Instant = Instant::now();
    let mut frame: usize = 0;
    while frame < framesets {
        let mut frame_arrival: Option<Instant> = None;
        if let Some(period_s) = pace_period_s {
            let mut arrival = started + Duration::from_secs_f64(frame as f64 * period_s);
            let now = Instant::now();
            if now < arrival {
                std::thread::sleep(arrival - now);
            } else if pacing.drop_late {
                let latest = ((now.duration_since(started).as_secs_f64() / period_s).floor()
                    as usize)
                    .min(framesets - 1);
                if latest > frame {
                    dropped_frames += latest - frame;
                    frame = latest;
                    arrival = started + Duration::from_secs_f64(frame as f64 * period_s);
                }
            }
            frame_arrival = Some(arrival);
        }
        let t_ns: i64 = clip.frame_t_ns[frame];
        if let Some(arrival) = frame_arrival {
            arrival_by_t_ns.insert(t_ns, arrival);
        }
        feed_imu_through(
            &imu,
            &mut cursor,
            t_ns,
            |row| row.t_ns,
            |row| {
                if let Some(guard) = &mut recovery {
                    guard.push_imu(row.t_ns, row.gyro, row.accel);
                }
                vio.push_imu(row.t_ns, row.gyro, row.accel)
                    .map_err(|error| format!("imu: {error}"))
            },
        )?;
        // In paced mode, lookahead is only available if the next frame has already arrived.
        let lookahead_ready = pace_period_s.is_none_or(|p| {
            Instant::now() >= started + Duration::from_secs_f64((frame + 1) as f64 * p)
        });
        let need_next = backend == Backend::Gpu && frame + 1 < framesets && lookahead_ready;
        let (cur_bytes, next_bytes) = pixels.pair(frame, need_next, frameset_bytes)?;
        let views = slice_views(&clip.resolution_wh, cur_bytes);
        let next_views = next_bytes
            .map(|bytes| slice_views(&clip.resolution_wh, bytes))
            .unwrap_or_default();
        let lookahead =
            (!next_views.is_empty()).then(|| (clip.frame_t_ns[frame + 1], next_views.as_slice()));
        let call: Instant = Instant::now();
        let mut result: VioResult = vio
            .track_with_lookahead(t_ns, &views, lookahead)
            .map_err(|error| format!("frameset {frame}: {error}"))?;
        if recovery
            .as_mut()
            .and_then(|g| g.inspect(&mut result))
            .is_some()
        {
            record_run(&vio);
            vio.reset().map_err(|e| e.to_string())?;
        }
        let done: Instant = Instant::now();
        track_ms.push(done.duration_since(call).as_secs_f64() * 1e3);
        processed_frames += 1;
        if let Some(arrival) = frame_arrival {
            let lat_ms = done.duration_since(arrival).as_secs_f64() * 1e3;
            call_latency_ms.push(lat_ms);
            if pace_period_s.is_some_and(|p| lat_ms > p * 1e3) {
                late_frames += 1;
            }
        }
        let timings = vio.frontend_timings();
        pyramid_ns += timings.flow.pyramid_ns;
        detect_ns += timings.flow.detect_ns;
        track_ns += timings.flow.track_ns;
        stereo_ns += timings.flow.stereo_ns;
        imu_ns += timings.imu_ns;
        gpu_lookahead_frames += usize::from(timings.flow.gpu_lookahead);
        gpu_one_wait_frames += usize::from(timings.flow.gpu_one_wait);
        if let Some(estimate) = &result.pose {
            tracked += 1;
            raw.push((result.t_ns, estimate.world_from_rig));
            if let Some(pose_arrival) = arrival_by_t_ns.remove(&result.t_ns) {
                pose_latency_ms.push(done.duration_since(pose_arrival).as_secs_f64() * 1e3);
            }
        }
        frame += 1;
    }
    if let Some(mut result) = vio.flush().map_err(|error| format!("flush: {error}"))?
        && recovery
            .as_mut()
            .and_then(|g| g.inspect(&mut result))
            .is_none()
        && let Some(estimate) = &result.pose
    {
        tracked += 1;
        raw.push((result.t_ns, estimate.world_from_rig));
        if let Some(pose_arrival) = arrival_by_t_ns.remove(&result.t_ns) {
            pose_latency_ms.push(pose_arrival.elapsed().as_secs_f64() * 1e3);
        }
    }
    let backend_post_flush = vio.backend_counters();
    let loop_counts_post: Option<LoopCounts> = vio
        .read_map(|map| map.loop_closing().map(|loops| loops.counts()))
        .flatten();
    let unexpected_without_images = vio.offline_unexpected_without_images();
    if unexpected_without_images > 0 {
        let counts = loop_counts_post.unwrap_or_default();
        eprintln!(
            "slam-rs: warning: Offline loop closing unexpectedly lost images on {unexpected_without_images} keyframe(s) (without_images={}, images_stripped={}); this is a bug",
            counts.without_images, counts.images_stripped,
        );
    }
    record_run(&vio);
    let resets: Vec<_> = recovery
        .iter()
        .flat_map(|g| &g.resets)
        .map(|(t, reason)| serde_json::json!({"t_ns": t, "reason": reason.to_string()}))
        .collect();
    let total_wall_s: f64 = started.elapsed().as_secs_f64();
    let io_read_s: f64 = pixels.read_s();
    let wall_s: f64 = (total_wall_s - io_read_s).max(0.0);
    let clip_duration_s: f64 = if clip.frame_t_ns.len() >= 2 {
        (clip.frame_t_ns[clip.frame_t_ns.len() - 1] - clip.frame_t_ns[0]) as f64 / 1e9
    } else {
        0.0
    };
    let mean_ms: f64 = track_ms.iter().sum::<f64>() / track_ms.len().max(1) as f64;
    let mut sorted: Vec<f64> = track_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let denom = processed_frames.max(1);
    let per_frame = |ns: u64| ns as f64 / 1e6 / denom as f64;
    let online = pace_period_s.map(|_| {
        serde_json::json!({
            "pace_fps": pacing.fps,
            "drop_late": pacing.drop_late,
            "processed_frames": processed_frames,
            "dropped_frames": dropped_frames,
            "late_frames": late_frames,
            "call_latency_ms": quantiles_json(&call_latency_ms),
            "pose_latency_ms": quantiles_json(&pose_latency_ms),
        })
    });
    let report = serde_json::json!({
        "segment_id": clip.segment_id,
        "lane": backend.name(),
        "gpu_adapter": (backend == Backend::Gpu).then(slam_rs::gpu_adapter_name).flatten(),
        "gpu_path_frames": {
            "total": if backend == Backend::Gpu { processed_frames } else { 0 },
            "lookahead": gpu_lookahead_frames,
            "one_wait": gpu_one_wait_frames,
        },
        "threads": threads,
        "framesets": framesets,
        "processed_frames": processed_frames,
        "tracked": tracked,
        "clip_duration_s": clip_duration_s,
        "load_s": load_s,
        "io_read_s": io_read_s,
        "setup_s": setup_s,
        "first_frame_t_ns": clip.frame_t_ns.first(),
        "first_tracking_t_ns": raw.first().map(|p| p.0),
        "bootstrap": {
            "attempts": attempts,
            "rejected": rejected,
            "accepted_window_start_t_ns": first_start,
            "accept_solve_ms": first_solve_ms,
        },
        "resets": resets,
        "scale_corrections": corrections,
        "wall_s": wall_s,
        "total_wall_s": total_wall_s,
        "real_time_factor": if wall_s > 0.0 { clip_duration_s / wall_s } else { 0.0 },
        "wall_ms_per_frameset": wall_s * 1e3 / denom as f64,
        "track_ms": {"mean": mean_ms, "p50": percentile(&sorted, 0.5), "p95": percentile(&sorted, 0.95),
                     "p99": percentile(&sorted, 0.99), "max": sorted.last().copied().unwrap_or(f64::NAN)},
        "frontend_ms_mean": {"pyramid": per_frame(pyramid_ns), "detect": per_frame(detect_ns), "track": per_frame(track_ns),
                             "stereo": per_frame(stereo_ns), "imu": per_frame(imu_ns)},
        "backend": backend_json(backend_post_flush, Some(loop_counts_post.unwrap_or_default())),
        "online": online,
        "drift": raw.iter().fold(DriftStats::default(), |mut drift, (t_ns, pose)| {
            drift.push(*t_ns, pose);
            drift
        }).summary(),
        "track_ms_per_frame": track_ms,
    });
    let camera = outputs
        .out_camera
        .map(|index| {
            vio.calibration()
                .t_i_c
                .get(index)
                .map(|t| t.cast::<f64>())
                .ok_or_else(|| format!("--out-camera {index} is outside the calibrated rig"))
        })
        .transpose()?;
    write_outputs(outputs, &raw, report, camera, || vio.finish_map(run_gba))?;
    println!(
        "{}: {tracked}/{framesets} tracked (proc {processed_frames}, drop {dropped_frames}), wall {wall_s:.2} s = {:.2} ms/frameset (track mean {mean_ms:.2}, p50 {:.2}, p95 {:.2}, p99 {:.2})",
        clip.segment_id,
        wall_s * 1e3 / denom as f64,
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.95),
        percentile(&sorted, 0.99),
    );
    Ok(())
}

/// Write a replay's files. The raw VIO (`--out-vio`) and the summary go first,
/// so nothing after them loses a tracked run. Then the final trajectory (DESIGN
/// §1, §2): the raw VIO re-anchored on the map `finish_map` leaves, after the
/// global BA when it ran, or the raw VIO itself with the back end off; and the
/// summary again, with the finish. A GBA that failed costs only the GBA: one
/// warning, `--out` re-anchored on the map as loops and PGO left it, and
/// `"gba": {"failed": <reason>}` in the summary.
fn write_outputs(
    outputs: &ReplayOutputs,
    raw: &[(i64, [f64; 7])],
    mut report: serde_json::Value,
    camera: Option<slam_rs::lie::Se3<f64>>,
    finish_map: impl FnOnce() -> Option<MapResult>,
) -> Result<(), String> {
    let write_summary = |report: &serde_json::Value| -> Result<(), String> {
        let text: String =
            serde_json::to_string_pretty(report).map_err(|error| error.to_string())?;
        std::fs::write(&outputs.summary, text)
            .map_err(|error| format!("{}: {error}", outputs.summary.display()))
    };
    if let Some(path) = &outputs.out_vio {
        std::fs::write(path, trajectory_csv(raw.iter().copied())?)
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    write_summary(&report)?;

    let finish_started = Instant::now();
    let map: Option<MapResult> = finish_map();
    let finish_map_s: f64 = finish_started.elapsed().as_secs_f64();
    let gba_failure: Option<String> = map
        .as_ref()
        .and_then(|map| map.gba_failure.as_ref())
        .map(|error| format!("global BA: {error}"));
    if let Some(reason) = &gba_failure {
        eprintln!(
            "slam-rs: warning: the global BA failed ({reason}); --out is re-anchored on the map as loops and PGO left it"
        );
    }
    let mut final_poses: Vec<[f64; 7]> = match &map {
        Some(map) => map
            .reanchor(raw)
            .map_err(|error| format!("re-anchoring: {error}"))?,
        None => raw.iter().map(|&(_, pose)| pose).collect(),
    };
    if let Some(t_i_c) = camera {
        for row in &mut final_poses {
            let t_w_i = slam_rs::pose_from_xyzw(row).ok_or("invalid rig rotation")?;
            *row = slam_rs::pose_to_xyzw(&(t_w_i * t_i_c));
        }
    }
    let final_rows = raw.iter().map(|&(t_ns, _)| t_ns).zip(final_poses);
    std::fs::write(&outputs.out, trajectory_csv(final_rows)?)
        .map_err(|error| format!("{}: {error}", outputs.out.display()))?;

    let gba = match (map.as_ref().and_then(|map| map.gba.as_ref()), gba_failure) {
        (_, Some(reason)) => serde_json::json!({"failed": reason}),
        (Some(gba), None) => {
            serde_json::json!({"keyframes": gba.counts.keyframes,
                                                "attempts": gba.report.iterations.len(), "build_s": gba.build_s,
                                                "solve_s": gba.solve_s, "apply_s": gba.apply_s})
        }
        (None, None) => serde_json::Value::Null,
    };
    report["finish_map_s"] = finish_map_s.into();
    if let (Some(wall_s), Some(clip_s)) = (
        report["wall_s"].as_f64(),
        report["clip_duration_s"].as_f64(),
    ) {
        let e2e_s = wall_s + finish_map_s;
        report["e2e_wall_s"] = e2e_s.into();
        report["e2e_real_time_factor"] = (if e2e_s > 0.0 { clip_s / e2e_s } else { 0.0 }).into();
    }
    report["gba"] = gba;
    write_summary(&report)
}

/// `t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z` rows from `(t_ns, [tx, ty, tz, qx, qy, qz, qw])`.
fn trajectory_csv(rows: impl Iterator<Item = (i64, [f64; 7])>) -> Result<String, String> {
    let mut text: String = String::from("#t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z\n");
    for (t_ns, pose) in rows {
        writeln!(
            text,
            "{t_ns},{:?},{:?},{:?},{:?},{:?},{:?},{:?}",
            pose[0], pose[1], pose[2], pose[6], pose[3], pose[4], pose[5]
        )
        .map_err(|error| error.to_string())?;
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{ReplayOutputs, trajectory_csv, write_outputs};
    use slam_rs::backend::{GbaDriverError, MapResult};
    use slam_rs::lie::Se3;
    use std::path::{Path, PathBuf};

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

    /// The map as loops and PGO left it: one keyframe, 2 m off the raw VIO.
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
            trajectory_csv(expected.into_iter()).unwrap()
        );
        assert_eq!(
            std::fs::read_to_string(outputs.out_vio.unwrap()).unwrap(),
            trajectory_csv(rig.into_iter()).unwrap()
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
        let raw_csv: String = trajectory_csv(RAW.iter().copied()).unwrap();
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
            trajectory_csv(lc_final).unwrap()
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
            trajectory_csv(RAW.iter().copied()).unwrap()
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
}
