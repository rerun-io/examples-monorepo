//! Timed replay and its trajectory/summary outputs.

use crate::ReplayOutputs;
use crate::clip::ReplayInput;
use slam_rs::backend::{BackendCounters, LoopCounts, MapResult, StepTiming};
use slam_rs::config::VioConfig;
use slam_rs::estimator::{FrameUpdateOutcome, StageTimings};
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::replay::{DriftStats, feed_imu_through, percentile};
use slam_rs::{
    Backend, BackendRequest, Backends, GbaRequest, ImageView, Vio, VioResult, select_backend,
};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Default)]
pub(super) struct Pacing {
    pub(super) fps: Option<f64>,
    pub(super) drop_late: bool,
}

#[derive(Default)]
struct EstimatorTotals {
    frames_measured: usize,
    keyframes: usize,
    deferred_keyframes: usize,
    frame_updates_taken: usize,
    inline: StageTimings,
    deferred: StageTimings,
    last_stats_t_ns: Option<i64>,
    last_deferred_t_ns: Option<i64>,
}

fn add_stage_timings(dst: &mut StageTimings, src: StageTimings) {
    dst.predict_ns += src.predict_ns;
    dst.keyframe_ns += src.keyframe_ns;
    dst.optimize_ns += src.optimize_ns;
    dst.linearize_ns += src.linearize_ns;
    dst.solver_ns += src.solver_ns;
    dst.back_substitution_ns += src.back_substitution_ns;
    dst.error_ns += src.error_ns;
    dst.marginalize_ns += src.marginalize_ns;
    dst.measure_ns += src.measure_ns;
}

impl EstimatorTotals {
    fn observe(&mut self, vio: &Vio<f32>) {
        if let Some(stats) = vio.last_stats()
            && self.last_stats_t_ns != Some(stats.t_ns)
        {
            self.last_stats_t_ns = Some(stats.t_ns);
            self.frames_measured += 1;
            if stats.took_keyframe {
                self.keyframes += 1;
            }
            if matches!(stats.frame_update, FrameUpdateOutcome::Taken) {
                self.frame_updates_taken += 1;
            }
            add_stage_timings(&mut self.inline, stats.timings);
        }
        if let Some(def) = vio.last_deferred_keyframe()
            && self.last_deferred_t_ns != Some(def.t_ns)
        {
            self.last_deferred_t_ns = Some(def.t_ns);
            self.deferred_keyframes += 1;
            add_stage_timings(&mut self.deferred, def.timings);
        }
    }

    fn summary(&self, denom: usize) -> serde_json::Value {
        let (i, d) = (self.inline, self.deferred);
        let stages = [
            ("predict", i.predict_ns),
            ("keyframe", i.keyframe_ns + d.keyframe_ns),
            ("optimize", i.optimize_ns + d.optimize_ns),
            ("linearize", i.linearize_ns + d.linearize_ns),
            ("solver", i.solver_ns + d.solver_ns),
            (
                "back_substitution",
                i.back_substitution_ns + d.back_substitution_ns,
            ),
            ("error", i.error_ns + d.error_ns),
            ("marginalize", i.marginalize_ns + d.marginalize_ns),
            ("measure", i.measure_ns + d.measure_ns),
        ];
        let denom_f = denom.max(1) as f64;
        let mut total: serde_json::Map<String, serde_json::Value> = stages
            .iter()
            .map(|(k, ns)| ((*k).to_owned(), serde_json::json!(*ns as f64 / 1e6)))
            .collect();
        total.insert(
            "inline_measure".into(),
            serde_json::json!(i.measure_ns as f64 / 1e6),
        );
        total.insert(
            "deferred_measure".into(),
            serde_json::json!(d.measure_ns as f64 / 1e6),
        );
        let mean: serde_json::Map<String, serde_json::Value> = stages
            .iter()
            .map(|(k, ns)| {
                (
                    (*k).to_owned(),
                    serde_json::json!(*ns as f64 / 1e6 / denom_f),
                )
            })
            .collect();
        serde_json::json!({
            "frames_measured": self.frames_measured,
            "keyframes": self.keyframes,
            "deferred_keyframes": self.deferred_keyframes,
            "frame_updates_taken": self.frame_updates_taken,
            "total_ms": total,
            "mean_ms": mean,
        })
    }
}

fn step_json(t: StepTiming) -> serde_json::Value {
    serde_json::json!({
        "steps": t.steps,
        "total_ms": t.total_ns as f64 / 1e6,
        "mean_ms": t.total_ns as f64 / 1e6 / t.steps.max(1) as f64,
        "max_ms": t.max_ns as f64 / 1e6,
    })
}

fn backend_json(
    counters: Option<BackendCounters>,
    loop_counts: Option<LoopCounts>,
) -> serde_json::Value {
    match counters {
        None => serde_json::Value::Null,
        Some(c) => {
            let mut obj = serde_json::json!({
                "stamps": c.stamps,
                "queries_run": c.queries_run,
                "queries_dropped": c.queries_dropped,
                "max_pending_stamps": c.max_pending_stamps,
                "step": step_json(c.step),
                "query": step_json(c.query),
                "publish": step_json(c.publish),
                "pgo": step_json(c.pgo),
            });
            if let Some(loops) = loop_counts {
                obj["without_images"] = loops.without_images.into();
                obj["images_stripped"] = loops.images_stripped.into();
            }
            obj
        }
    }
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

#[derive(Default)]
struct ReplayCounters {
    pyramid_ns: u64,
    detect_ns: u64,
    track_ns: u64,
    stereo_ns: u64,
    imu_ns: u64,
    overlap_estimator_ns: u64,
    overlap_wait_ns: u64,
    gpu_lookahead_frames: usize,
    gpu_one_wait_frames: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn replay(
    input: ReplayInput,
    config_path: &Path,
    (request, gba_request): (BackendRequest, GbaRequest),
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
    let framesets = clip.framesets;
    let frameset_bytes: usize = clip.resolution_wh.iter().map(|&(w, h)| w * h).sum();

    let backends: Backends = select_backend(request, gba_request)
        .map_err(|error| format!("--backend/--ba-backend gpu: {error}"))?;
    let backend: Backend = backends.frontend;
    eprintln!(
        "slam-rs: frontend backend {}, GBA lane {}",
        backend.name(),
        backends.gba.name()
    );
    let options = FrontendOptions {
        threads,
        ..FrontendOptions::default()
    };
    let setup_started: Instant = Instant::now();
    let mut vio: Vio<f32> = Vio::with_backends(config, calibration, options, backends)
        .map_err(|error| format!("Vio: {error}"))?;
    if pacing.fps.is_some() && backend == Backend::Gpu {
        vio.warm_up()
            .map_err(|error| format!("Vio warm_up: {error}"))?;
    }
    let setup_s: f64 = setup_started.elapsed().as_secs_f64();

    let mut raw: Vec<(i64, [f64; 7])> = Vec::with_capacity(framesets);
    let mut track_ms: Vec<f64> = Vec::with_capacity(framesets);
    let mut call_latency_ms: Vec<f64> = Vec::new();
    let mut pose_latency_ms: Vec<f64> = Vec::new();
    let mut arrival_by_t_ns: HashMap<i64, Instant> = HashMap::new();
    let mut dropped_frames: usize = 0;
    let mut late_frames: usize = 0;
    let mut processed_frames: usize = 0;
    let mut counters = ReplayCounters::default();
    let mut est_totals = EstimatorTotals::default();
    let mut tracked: usize = 0;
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
                let elapsed_s = now.duration_since(started).as_secs_f64();
                let latest = ((elapsed_s / period_s).floor() as usize).min(framesets - 1);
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
                vio.push_imu(row.t_ns, row.gyro, row.accel)
                    .map_err(|error| format!("imu: {error}"))
            },
        )?;
        // In paced mode, lookahead is only available if the next frame has already arrived.
        let lookahead_ready = if let Some(period_s) = pace_period_s {
            let next_arrival = started + Duration::from_secs_f64((frame + 1) as f64 * period_s);
            Instant::now() >= next_arrival
        } else {
            true
        };
        let need_next = backend == Backend::Gpu && frame + 1 < framesets && lookahead_ready;
        let (cur_bytes, next_bytes) = pixels.pair(frame, need_next, frameset_bytes)?;
        let views = slice_views(&clip.resolution_wh, cur_bytes);
        let next_views = next_bytes
            .map(|bytes| slice_views(&clip.resolution_wh, bytes))
            .unwrap_or_default();
        let lookahead =
            (!next_views.is_empty()).then(|| (clip.frame_t_ns[frame + 1], next_views.as_slice()));
        let call: Instant = Instant::now();
        let result: VioResult = vio
            .track_with_lookahead(t_ns, &views, lookahead)
            .map_err(|error| format!("frameset {frame}: {error}"))?;
        let done: Instant = Instant::now();
        let elapsed_ms = done.duration_since(call).as_secs_f64() * 1e3;
        track_ms.push(elapsed_ms);
        processed_frames += 1;
        if let Some(arrival) = frame_arrival {
            let lat_ms = done.duration_since(arrival).as_secs_f64() * 1e3;
            call_latency_ms.push(lat_ms);
            if let Some(period_s) = pace_period_s
                && lat_ms > period_s * 1e3
            {
                late_frames += 1;
            }
        }
        let overlap = vio.overlap_timings();
        counters.overlap_estimator_ns += overlap.estimator_ns;
        counters.overlap_wait_ns += overlap.wait_ns;
        let timings = vio.frontend_timings();
        counters.gpu_lookahead_frames += usize::from(timings.flow.gpu_lookahead);
        counters.gpu_one_wait_frames += usize::from(timings.flow.gpu_one_wait);
        counters.pyramid_ns += timings.flow.pyramid_ns;
        counters.detect_ns += timings.flow.detect_ns;
        counters.track_ns += timings.flow.track_ns;
        counters.stereo_ns += timings.flow.stereo_ns;
        counters.imu_ns += timings.imu_ns;
        est_totals.observe(&vio);
        if let Some(estimate) = &result.pose {
            tracked += 1;
            raw.push((result.t_ns, estimate.world_from_rig));
            if let Some(pose_arrival) = arrival_by_t_ns.remove(&result.t_ns) {
                pose_latency_ms.push(done.duration_since(pose_arrival).as_secs_f64() * 1e3);
            }
        }
        frame += 1;
    }
    let backend_pre_flush = vio.backend_counters();
    let flush_started = Instant::now();
    if let Some(result) = vio.flush().map_err(|error| format!("flush: {error}"))? {
        let done = Instant::now();
        if let Some(estimate) = &result.pose {
            tracked += 1;
            raw.push((result.t_ns, estimate.world_from_rig));
            if let Some(pose_arrival) = arrival_by_t_ns.remove(&result.t_ns) {
                pose_latency_ms.push(done.duration_since(pose_arrival).as_secs_f64() * 1e3);
            }
        }
        if result.pose.is_some() {
            counters.overlap_estimator_ns += vio.overlap_timings().estimator_ns;
        }
        est_totals.observe(&vio);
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
            counts.without_images,
            counts.images_stripped,
        );
    }
    let flush_ms = flush_started.elapsed().as_secs_f64() * 1e3;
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
    let total_ms = |ns: u64| ns as f64 / 1e6;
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
        "gba_lane": backends.gba.name(),
        "threads": threads,
        "framesets": framesets,
        "processed_frames": processed_frames,
        "tracked": tracked,
        "clip_duration_s": clip_duration_s,
        "load_s": load_s,
        "io_read_s": io_read_s,
        "setup_s": setup_s,
        "wall_s": wall_s,
        "total_wall_s": total_wall_s,
        "real_time_factor": if wall_s > 0.0 { clip_duration_s / wall_s } else { 0.0 },
        "wall_ms_per_frameset": wall_s * 1e3 / denom as f64,
        "track_ms": {"mean": mean_ms, "p50": percentile(&sorted, 0.5), "p95": percentile(&sorted, 0.95),
                     "p99": percentile(&sorted, 0.99), "max": sorted.last().copied().unwrap_or(f64::NAN)},
        "frontend_ms_mean": {"pyramid": per_frame(counters.pyramid_ns), "detect": per_frame(counters.detect_ns), "track": per_frame(counters.track_ns),
                             "stereo": per_frame(counters.stereo_ns), "imu": per_frame(counters.imu_ns)},
        "frontend_ms_total": {"pyramid": total_ms(counters.pyramid_ns), "detect": total_ms(counters.detect_ns), "track": total_ms(counters.track_ns),
                              "stereo": total_ms(counters.stereo_ns), "imu": total_ms(counters.imu_ns)},
        "estimator": est_totals.summary(denom),
        "backend_pre_flush": backend_json(backend_pre_flush, None),
        "backend": backend_json(backend_post_flush, Some(loop_counts_post.unwrap_or_default())),
        "online": online,
        "gpu_path_frames": {"lookahead": counters.gpu_lookahead_frames, "one_wait": counters.gpu_one_wait_frames},
        "overlap_ms_mean": {"estimator": per_frame(counters.overlap_estimator_ns), "wait": per_frame(counters.overlap_wait_ns)},
        "flush_ms": flush_ms,
        "drift": raw.iter().fold(DriftStats::default(), |mut drift, (t_ns, pose)| {
            drift.push(*t_ns, pose);
            drift
        }).summary(),
        "track_ms_per_frame": track_ms,
    });
    write_outputs(outputs, &raw, report, || vio.finish_map(run_gba))?;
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
    let final_poses: Vec<[f64; 7]> = match &map {
        Some(map) => map
            .reanchor(raw)
            .map_err(|error| format!("re-anchoring: {error}"))?,
        None => raw.iter().map(|&(_, pose)| pose).collect(),
    };
    let final_rows = raw.iter().map(|&(t_ns, _)| t_ns).zip(final_poses);
    std::fs::write(&outputs.out, trajectory_csv(final_rows)?)
        .map_err(|error| format!("{}: {error}", outputs.out.display()))?;

    let gba = match (map.as_ref().and_then(|map| map.gba.as_ref()), gba_failure) {
        (_, Some(reason)) => serde_json::json!({"failed": reason}),
        (Some(gba), None) => {
            serde_json::json!({"lane": gba.lane.name(), "keyframes": gba.counts.keyframes,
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
    fn a_failed_gba_falls_back_to_the_map_after_loops_and_pgo() {
        let outputs = outputs("gba-fails");
        let failed = MapResult {
            gba_failure: Some(GbaDriverError::NoRig),
            ..lc_map()
        };
        write_outputs(&outputs, &RAW, serde_json::json!({"tracked": 2}), || {
            Some(failed)
        })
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
        let error = write_outputs(&outputs, &RAW, serde_json::json!({"tracked": 2}), || {
            Some(stray)
        })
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
        write_outputs(&outputs, &RAW, serde_json::json!({}), || Some(lc_map())).unwrap();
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
