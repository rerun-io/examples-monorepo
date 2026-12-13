//! The `slam-rs replay` loop (crates/slam-rs-cli/src/replay.rs) without the back end, so the iPad runs exactly
//! what the CLI runs on a host, and its summary has the CLI's keys (plus `frontend_ms`, `adapter`, `first_track_s`).

use crate::clip::{Clip, FrameReader, parse_imu, read_clip, read_text};
use slam_rs::calib::Calibration;
use slam_rs::catalog_timing::ImuRow;
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::replay::{feed_imu_through, percentile};
use slam_rs::{Backend, BackendRequest, ImageView, Vio, VioResult, select_backend};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// What Swift asks for, as JSON. Paths are absolute (the app's Documents).
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayRequest {
    /// A clip directory on the device, or ...
    #[serde(default)]
    pub clip_dir: Option<PathBuf>,
    /// ... the transport proxy (`http://host:port`) that serves `segment` from the catalog.
    #[serde(default)]
    pub stream_url: Option<String>,
    #[serde(default)]
    pub segment: Option<String>,
    pub config: PathBuf,
    /// `auto`, `cpu` or `gpu`, as `slam-rs replay --backend`.
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default = "one")]
    pub threads: usize,
    /// Stop after this many framesets.
    #[serde(default)]
    pub max_frames: Option<usize>,
    /// Feed frames at this rate (no drops); absent = unpaced, as fast as the estimator takes them.
    #[serde(default)]
    pub pace_fps: Option<f64>,
    /// `#t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z` rows, the CLI's `--out` format.
    #[serde(default)]
    pub out_csv: Option<PathBuf>,
}

fn default_backend() -> String {
    "cpu".to_owned()
}

fn one() -> usize {
    1
}

/// Live counters the app polls from another thread while a replay runs.
pub struct Progress {
    pub frames: AtomicUsize,
    pub tracked: AtomicUsize,
    /// Last track call, microseconds.
    pub last_track_us: AtomicU64,
    pub stop: AtomicBool,
}

impl Progress {
    pub const fn new() -> Self {
        Self {
            frames: AtomicUsize::new(0),
            tracked: AtomicUsize::new(0),
            last_track_us: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        }
    }

    fn clear(&self) {
        self.frames.store(0, Ordering::Relaxed);
        self.tracked.store(0, Ordering::Relaxed);
        self.last_track_us.store(0, Ordering::Relaxed);
        self.stop.store(false, Ordering::Relaxed);
    }
}

impl Default for Progress {
    fn default() -> Self {
        Self::new()
    }
}

/// Everything a replay needs, already in memory except the frames.
pub struct ReplayInput<R> {
    pub clip: Clip,
    pub calibration_json: String,
    pub config_json: String,
    pub imu: Vec<ImuRow>,
    pub frames: FrameReader<R>,
}

pub fn load_dir(
    dir: &std::path::Path,
    request: &ReplayRequest,
) -> Result<ReplayInput<std::io::BufReader<std::fs::File>>, String> {
    let clip = read_clip(dir)?;
    let frames_path = dir.join("frames.u8");
    let file = std::fs::File::open(&frames_path)
        .map_err(|error| format!("{}: {error}", frames_path.display()))?;
    let bytes = clip.frameset_bytes();
    Ok(ReplayInput {
        calibration_json: read_text(&dir.join("calib.json"))?,
        config_json: read_text(&request.config)?,
        imu: parse_imu(&read_text(&dir.join("imu.csv"))?)?,
        frames: FrameReader::new(std::io::BufReader::with_capacity(4 << 20, file), bytes),
        clip,
    })
}

/// mean / p50 / p95 / p99 / max, the CLI's quantile block.
pub fn quantiles(samples: &[f64]) -> serde_json::Value {
    if samples.is_empty() {
        return serde_json::Value::Null;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    serde_json::json!({
        "mean": samples.iter().sum::<f64>() / samples.len() as f64,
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

fn trajectory_csv(rows: &[(i64, [f64; 7])]) -> String {
    let mut text = String::from("#t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z\n");
    for (t_ns, p) in rows {
        let _ = writeln!(
            text,
            "{t_ns},{:?},{:?},{:?},{:?},{:?},{:?},{:?}",
            p[0], p[1], p[2], p[6], p[3], p[4], p[5]
        );
    }
    text
}

/// One line for logs and the app: the fields Pablo compares across devices.
pub fn summary_line(report: &serde_json::Value) -> String {
    let f = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
    format!(
        "SLAMIOS lane={} adapter={:?} tracked={}/{} wall_s={:.2} fps={:.1} first_track_s={:.2} track_ms p50={:.2} p95={:.2} frontend_ms mean={:.2} p95={:.2}",
        report["lane"].as_str().unwrap_or("?"),
        report["adapter"].as_str().unwrap_or("?"),
        report["tracked"],
        report["framesets"],
        f(&report["wall_s"]),
        f(&report["fps"]),
        f(&report["first_track_s"]),
        f(&report["track_ms"]["p50"]),
        f(&report["track_ms"]["p95"]),
        f(&report["frontend_ms"]["mean"]),
        f(&report["frontend_ms"]["p95"]),
    )
}

/// One tracked frameset, handed to the observer after its track call (outside `track_ms`).
pub struct FrameEvent<'a> {
    pub index: usize,
    pub t_ns: i64,
    /// Camera 0's image, `resolution` gray8.
    pub gray: &'a [u8],
    pub resolution: (usize, usize),
    /// The estimate this call returned and its time (a lagged estimator may answer for an earlier frame).
    pub world_from_rig: Option<(i64, [f64; 7])>,
    pub track_ms: f64,
    pub vio: &'a Vio<f32>,
}

pub fn replay<R: std::io::Read>(
    input: ReplayInput<R>,
    request: &ReplayRequest,
    progress: &Progress,
    mut observe: impl FnMut(&FrameEvent<'_>) -> Result<(), String>,
) -> Result<serde_json::Value, String> {
    let ReplayInput {
        clip,
        calibration_json,
        config_json,
        imu,
        mut frames,
    } = input;
    let config =
        VioConfig::from_json_str(&config_json).map_err(|error| format!("config: {error:?}"))?;
    let calibration: Calibration<f64> = Calibration::from_json_str(&calibration_json)
        .map_err(|error| format!("calib: {error:?}"))?;
    let mut recovery = (clip.num_cameras == 1
        && config.vio_bootstrap == slam_rs::config::VioBootstrap::Inertial)
        .then(|| slam_rs::MonoRecovery::for_config(&config));
    let backend_request: BackendRequest = request.backend.parse()?;
    let backend: Backend = select_backend(backend_request)
        .map_err(|error| format!("--backend {}: {error}", request.backend))?;
    let options = FrontendOptions {
        threads: request.threads,
        ..FrontendOptions::default()
    };
    progress.clear();
    let setup_started = Instant::now();
    let mut vio: Vio<f32> = Vio::with_backend(config, calibration, options, backend)
        .map_err(|error| format!("Vio: {error}"))?;
    if request.pace_fps.is_some() && backend == Backend::Gpu {
        vio.warm_up()
            .map_err(|error| format!("Vio warm_up: {error}"))?;
    }
    let setup_s = setup_started.elapsed().as_secs_f64();
    let framesets = clip.framesets.min(request.max_frames.unwrap_or(usize::MAX));
    let period_s: Option<f64> = request
        .pace_fps
        .filter(|&fps| fps > 0.0)
        .map(|fps| 1.0 / fps);

    let mut raw: Vec<(i64, [f64; 7])> = Vec::with_capacity(framesets);
    let mut track_ms: Vec<f64> = Vec::with_capacity(framesets);
    let mut frontend_ms: Vec<f64> = Vec::with_capacity(framesets);
    let (mut pyramid_ns, mut detect_ns, mut track_ns, mut imu_ns) = (0u64, 0u64, 0u64, 0u64);
    let mut resets: Vec<serde_json::Value> = Vec::new();
    let mut cursor = 0usize;
    let mut processed = 0usize;
    let started = Instant::now();
    for frame in 0..framesets {
        if progress.stop.load(Ordering::Relaxed) {
            break;
        }
        if let Some(period) = period_s {
            let arrival = started + Duration::from_secs_f64(frame as f64 * period);
            if let Some(wait) = arrival.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
        let t_ns = clip.frame_t_ns[frame];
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
        let lookahead_ready = period_s.is_none_or(|p| {
            Instant::now() >= started + Duration::from_secs_f64((frame + 1) as f64 * p)
        });
        let need_next = backend == Backend::Gpu && frame + 1 < framesets && lookahead_ready;
        let (current, next) = frames.pair(frame, need_next)?;
        let views = slice_views(&clip.resolution_wh, current);
        let next_views = next
            .map(|bytes| slice_views(&clip.resolution_wh, bytes))
            .unwrap_or_default();
        let lookahead =
            (!next_views.is_empty()).then(|| (clip.frame_t_ns[frame + 1], next_views.as_slice()));
        let call = Instant::now();
        let mut result: VioResult = vio
            .track_with_lookahead(t_ns, &views, lookahead)
            .map_err(|error| format!("frameset {frame}: {error}"))?;
        if let Some(reason) = recovery.as_mut().and_then(|g| g.inspect(&mut result)) {
            resets.push(serde_json::json!({"t_ns": t_ns, "reason": reason.to_string()}));
            vio.reset().map_err(|e| e.to_string())?;
        }
        let elapsed_ms = call.elapsed().as_secs_f64() * 1e3;
        track_ms.push(elapsed_ms);
        processed += 1;
        let timings = vio.frontend_timings();
        let flow = &timings.flow;
        pyramid_ns += flow.pyramid_ns;
        detect_ns += flow.detect_ns;
        track_ns += flow.track_ns;
        imu_ns += timings.imu_ns;
        frontend_ms.push(
            (flow.pyramid_ns + flow.detect_ns + flow.track_ns + flow.stereo_ns + timings.imu_ns)
                as f64
                / 1e6,
        );
        if let Some(pose) = &result.pose {
            raw.push((result.t_ns, pose.world_from_rig));
            progress.tracked.fetch_add(1, Ordering::Relaxed);
        }
        let (w, h) = clip.resolution_wh[0];
        observe(&FrameEvent {
            index: frame,
            t_ns,
            gray: &current[..w * h],
            resolution: (w, h),
            world_from_rig: result
                .pose
                .as_ref()
                .map(|pose| (result.t_ns, pose.world_from_rig)),
            track_ms: elapsed_ms,
            vio: &vio,
        })?;
        progress.frames.store(frame + 1, Ordering::Relaxed);
        progress
            .last_track_us
            .store((elapsed_ms * 1e3) as u64, Ordering::Relaxed);
    }
    if let Some(mut result) = vio.flush().map_err(|error| format!("flush: {error}"))?
        && recovery
            .as_mut()
            .and_then(|g| g.inspect(&mut result))
            .is_none()
        && let Some(pose) = &result.pose
    {
        raw.push((result.t_ns, pose.world_from_rig));
    }
    let total_wall_s = started.elapsed().as_secs_f64();
    let wall_s = (total_wall_s - frames.read_s()).max(0.0);
    let clip_duration_s = match (
        clip.frame_t_ns.first(),
        clip.frame_t_ns.get(framesets.saturating_sub(1)),
    ) {
        (Some(a), Some(b)) => (b - a) as f64 / 1e9,
        _ => 0.0,
    };
    let denom = processed.max(1) as f64;
    let per_frame = |ns: u64| ns as f64 / 1e6 / denom;
    let first_track_s = raw
        .first()
        .map(|(t, _)| (t - clip.frame_t_ns[0]) as f64 / 1e9);
    if let Some(path) = &request.out_csv {
        std::fs::write(path, trajectory_csv(&raw))
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(serde_json::json!({
        "segment_id": clip.segment_id,
        "lane": backend.name(),
        "adapter": crate::adapter_name(backend),
        "threads": request.threads,
        "framesets": framesets,
        "processed_frames": processed,
        "tracked": raw.len(),
        "clip_duration_s": clip_duration_s,
        "io_read_s": frames.read_s(),
        "setup_s": setup_s,
        "first_frame_t_ns": clip.frame_t_ns.first(),
        "first_tracking_t_ns": raw.first().map(|p| p.0),
        "first_track_s": first_track_s,
        "resets": resets,
        "wall_s": wall_s,
        "total_wall_s": total_wall_s,
        "fps": processed as f64 / wall_s.max(1e-9),
        "real_time_factor": if wall_s > 0.0 { clip_duration_s / wall_s } else { 0.0 },
        "wall_ms_per_frameset": wall_s * 1e3 / denom,
        "track_ms": quantiles(&track_ms),
        "frontend_ms": quantiles(&frontend_ms),
        "frontend_ms_mean": {"pyramid": per_frame(pyramid_ns), "detect": per_frame(detect_ns), "track": per_frame(track_ns),
                             "imu": per_frame(imu_ns)},
        "pace_fps": request.pace_fps,
        "source": request.stream_url.as_ref().map_or("file", |_| "stream"),
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_request_needs_only_the_clip_and_config() {
        let request: ReplayRequest =
            serde_json::from_str(r#"{"clip_dir": "/c", "config": "/k.json"}"#).unwrap();
        assert_eq!(
            request.clip_dir.as_deref(),
            Some(std::path::Path::new("/c"))
        );
        assert!(request.stream_url.is_none());
        assert_eq!(request.backend, "cpu");
        assert_eq!(request.threads, 1);
        assert!(request.pace_fps.is_none() && request.max_frames.is_none());
        assert!(
            serde_json::from_str::<ReplayRequest>(
                r#"{"clip_dir": "/c", "config": "/k", "typo": 1}"#
            )
            .is_err()
        );
    }

    #[test]
    fn quantiles_match_the_cli_block() {
        let q = quantiles(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(q["mean"], 2.5);
        assert_eq!(q["max"], 4.0);
        assert!(quantiles(&[]).is_null());
    }

    #[test]
    fn the_trajectory_is_written_w_first() {
        let text = trajectory_csv(&[(5, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])]);
        assert_eq!(text.lines().nth(1), Some("5,1.0,2.0,3.0,1.0,0.0,0.0,0.0"));
    }
}
