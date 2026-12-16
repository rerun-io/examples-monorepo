//! slam-rs C ABI for iOS: runs [`slam_rs::replay::run_replay`] on the calling thread while Swift polls
//! [`slam_ios_progress`].
#![allow(clippy::missing_safety_doc)]

use slam_rs::config::VioConfig;
use slam_rs::live::Quantiles;
use slam_rs::replay::{ReplayOptions, load_clip, read_text, run_replay, trajectory_csv};
use slam_rs::{Backend, BackendRequest, select_backend};
use std::ffi::{CStr, CString, c_char};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayRequest {
    pub clip_dir: PathBuf,
    pub config: PathBuf,
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default = "one")]
    pub threads: usize,
    #[serde(default)]
    pub max_frames: Option<usize>,
    #[serde(default)]
    pub pace_fps: Option<f64>,
    #[serde(default)]
    pub out_csv: Option<PathBuf>,
}

fn default_backend() -> String {
    "cpu".to_owned()
}

fn one() -> usize {
    1
}

/// Live counters polled from Swift while a replay runs.
pub struct Progress {
    pub frames: AtomicUsize,
    pub tracked: AtomicUsize,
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

pub(crate) static PROGRESS: Progress = Progress::new();

// iOS apps have no default `log` subscriber; forward warnings to stderr (the devicectl console).
struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!(
                "SLAMIOS log {} {}: {}",
                record.level(),
                record.target(),
                record.args()
            );
        }
    }

    fn flush(&self) {}
}

static LOGGER: StderrLogger = StderrLogger;

fn init_logger() {
    if log::set_logger(&LOGGER).is_ok() {
        let level = match std::env::var("SLAM_IOS_LOG").as_deref() {
            Ok("debug") => log::LevelFilter::Debug,
            Ok("info") => log::LevelFilter::Info,
            _ => log::LevelFilter::Warn,
        };
        log::set_max_level(level);
    }
}

pub fn adapter_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cpu => "cpu",
        Backend::Gpu => slam_rs::gpu_adapter_name().unwrap_or("gpu"),
    }
}

pub fn summary_line(report: &serde_json::Value) -> String {
    let f = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
    format!(
        "SLAMIOS lane={} adapter={:?} tracked={}/{} wall_s={:.2} finish_map_s={:.2} e2e_fps={:.1} fps={:.1} first_track_s={:.2} track_ms p50={:.2} p95={:.2} frontend_ms mean={:.2} p95={:.2} est_ms={:.2}",
        report["lane"].as_str().unwrap_or("?"),
        report["adapter"].as_str().unwrap_or("?"),
        report["tracked"],
        report["framesets"],
        f(&report["wall_s"]),
        f(&report["finish_map_s"]),
        f(&report["e2e_fps"]),
        f(&report["fps"]),
        f(&report["first_track_s"]),
        f(&report["track_ms"]["p50"]),
        f(&report["track_ms"]["p95"]),
        f(&report["frontend_ms"]["mean"]),
        f(&report["frontend_ms"]["p95"]),
        f(&report["estimator_ms_mean"]["measure"]),
    )
}

pub fn run_request(
    request: &ReplayRequest,
    progress: &Progress,
) -> Result<serde_json::Value, String> {
    let frames_path = request.clip_dir.join("frames.u8");
    let input = load_clip(
        &request.clip_dir,
        request.max_frames,
        Some(&frames_path),
        true,
    )?;
    let config = VioConfig::from_json_str(&read_text(&request.config)?)
        .map_err(|error| format!("config: {error:?}"))?;
    let backend_request: BackendRequest = request.backend.parse()?;
    let backend: Backend = select_backend(backend_request)
        .map_err(|error| format!("--backend {}: {error}", request.backend))?;
    progress.clear();
    #[cfg_attr(not(feature = "backend"), allow(unused_mut))]
    let mut run = run_replay(
        input,
        config,
        ReplayOptions {
            backend,
            threads: request.threads,
            pace_fps: request.pace_fps,
            drop_late: false,
        },
        Some(&progress.stop),
        |step| {
            progress.frames.store(step.frames, Ordering::Relaxed);
            progress.tracked.store(step.tracked, Ordering::Relaxed);
            progress
                .last_track_us
                .store((step.track_ms * 1e3) as u64, Ordering::Relaxed);
        },
    )?;
    let denom = run.processed_frames.max(1) as f64;
    let per_frame = |ns: u64| ns as f64 / 1e6 / denom;
    let first_track_s = run
        .published
        .first()
        .zip(run.clip.frame_t_ns.first())
        .map(|((t, _), t0)| (t - t0) as f64 / 1e9);
    let resets: Vec<_> = run
        .resets
        .iter()
        .map(|(t, reason)| serde_json::json!({"t_ns": t, "reason": reason.to_string()}))
        .collect();
    let mut report = serde_json::json!({
        "segment_id": run.clip.segment_id,
        "lane": backend.name(),
        "adapter": adapter_name(backend),
        "gpu_path_frames": {
            "total": if backend == Backend::Gpu { run.processed_frames } else { 0 },
            "lookahead": run.gpu_lookahead_frames,
            "one_wait": run.gpu_one_wait_frames,
        },
        "threads": request.threads,
        "framesets": run.clip.framesets,
        "processed_frames": run.processed_frames,
        "tracked": run.published.len(),
        "clip_duration_s": run.clip_duration_s,
        "io_read_s": run.io_read_s,
        "setup_s": run.setup_s,
        "first_frame_t_ns": run.clip.frame_t_ns.first(),
        "first_tracking_t_ns": run.published.first().map(|p| p.0),
        "first_track_s": first_track_s,
        "resets": resets,
        "wall_s": run.wall_s,
        "total_wall_s": run.total_wall_s,
        "fps": run.processed_frames as f64 / run.wall_s.max(1e-9),
        "real_time_factor": if run.wall_s > 0.0 { run.clip_duration_s / run.wall_s } else { 0.0 },
        "wall_ms_per_frameset": run.wall_s * 1e3 / denom,
        "track_ms": Quantiles::of(&run.track_ms),
        "frontend_ms": Quantiles::of(&run.frontend_ms),
        "frontend_ms_mean": {
            "pyramid": per_frame(run.pyramid_ns),
            "detect": per_frame(run.detect_ns),
            "track": per_frame(run.track_ns),
            "stereo": per_frame(run.stereo_ns),
            "imu": per_frame(run.imu_ns),
        },
        "estimator_ms_mean": {
            "predict": per_frame(run.estimator_timings.predict_ns),
            "keyframe": per_frame(run.estimator_timings.keyframe_ns),
            "optimize": per_frame(run.estimator_timings.optimize_ns),
            "linearize": per_frame(run.estimator_timings.linearize_ns),
            "solver": per_frame(run.estimator_timings.solver_ns),
            "back_substitution": per_frame(run.estimator_timings.back_substitution_ns),
            "error": per_frame(run.estimator_timings.error_ns),
            "marginalize": per_frame(run.estimator_timings.marginalize_ns),
            "measure": per_frame(run.estimator_timings.measure_ns),
            "overlap_estimator": per_frame(run.overlap_estimator_ns),
            "overlap_wait": per_frame(run.overlap_wait_ns),
            "keyframes": run.keyframes,
            "lm_iters": run.lm_iters,
        },
        "pace_fps": request.pace_fps,
    });
    let wall_s = run.wall_s;
    let processed_frames = run.processed_frames;
    let clip_duration_s = run.clip_duration_s;
    #[cfg(feature = "backend")]
    let (finish_map_s, gba, final_rows) = {
        let finish_started = std::time::Instant::now();
        let map = run.vio.finish_map(true);
        let finish_map_s = finish_started.elapsed().as_secs_f64();
        let gba_failure = map
            .as_ref()
            .and_then(|m| m.gba_failure.as_ref())
            .map(|error| format!("global BA: {error}"));
        let gba = match (map.as_ref().and_then(|m| m.gba.as_ref()), gba_failure) {
            (_, Some(reason)) => serde_json::json!({"failed": reason}),
            (Some(gba), None) => serde_json::json!({
                "keyframes": gba.counts.keyframes,
                "attempts": gba.report.iterations.len(),
                "build_s": gba.build_s,
                "solve_s": gba.solve_s,
                "apply_s": gba.apply_s,
            }),
            (None, None) => serde_json::Value::Null,
        };
        let final_rows: Option<Vec<(i64, [f64; 7])>> = if request.out_csv.is_some() {
            let final_poses: Vec<[f64; 7]> = match &map {
                Some(map) => run
                    .reanchor(map)
                    .map_err(|error| format!("re-anchoring: {error}"))?,
                None => run.published.iter().map(|&(_, pose)| pose).collect(),
            };
            Some(
                run.published
                    .iter()
                    .map(|&(t_ns, _)| t_ns)
                    .zip(final_poses)
                    .collect(),
            )
        } else {
            None
        };
        (finish_map_s, gba, final_rows)
    };
    #[cfg(not(feature = "backend"))]
    let (finish_map_s, gba, final_rows) = {
        let rows = request
            .out_csv
            .as_ref()
            .map(|_| run.published.iter().copied().collect::<Vec<_>>());
        (0.0_f64, serde_json::Value::Null, rows)
    };
    let e2e_wall_s = wall_s + finish_map_s;
    report["finish_map_s"] = finish_map_s.into();
    report["e2e_wall_s"] = e2e_wall_s.into();
    report["e2e_fps"] = (processed_frames as f64 / e2e_wall_s.max(1e-9)).into();
    report["e2e_real_time_factor"] = (if e2e_wall_s > 0.0 {
        clip_duration_s / e2e_wall_s
    } else {
        0.0
    })
    .into();
    report["gba"] = gba;
    if let (Some(path), Some(rows)) = (&request.out_csv, final_rows) {
        std::fs::write(path, trajectory_csv(rows))
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(report)
}

/// Run one replay; returns `{"ok": <summary>}` or `{"error": "<reason>"}` as JSON. Free with [`slam_ios_free`].
pub fn run_json(request_json: &str) -> String {
    init_logger();
    let outcome = serde_json::from_str::<ReplayRequest>(request_json)
        .map_err(|error| format!("request: {error}"))
        .and_then(|request| run_request(&request, &PROGRESS));
    match outcome {
        Ok(summary) => {
            eprintln!("{}", summary_line(&summary));
            serde_json::json!({ "ok": summary }).to_string()
        }
        Err(error) => {
            eprintln!("SLAMIOS error {error}");
            serde_json::json!({ "error": error }).to_string()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_ios_replay(request_json: *const c_char) -> *mut c_char {
    let request = if request_json.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(request_json) }
            .to_string_lossy()
            .into_owned()
    };
    let text = std::panic::catch_unwind(|| run_json(&request))
        .unwrap_or_else(|_| serde_json::json!({ "error": "panic in the replay" }).to_string());
    CString::new(text).map_or(std::ptr::null_mut(), CString::into_raw)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_ios_free(text: *mut c_char) {
    if !text.is_null() {
        drop(unsafe { CString::from_raw(text) });
    }
}

/// `out[0]` framesets done, `out[1]` tracked, `out[2]` last track call in microseconds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_ios_progress(out: *mut u64) {
    if out.is_null() {
        return;
    }
    let values = [
        PROGRESS.frames.load(Ordering::Relaxed) as u64,
        PROGRESS.tracked.load(Ordering::Relaxed) as u64,
        PROGRESS.last_track_us.load(Ordering::Relaxed),
    ];
    unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out, 3) };
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_stop() {
    PROGRESS.stop.store(true, Ordering::Relaxed);
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_request_needs_only_the_clip_and_config() {
        let request: ReplayRequest =
            serde_json::from_str(r#"{"clip_dir": "/c", "config": "/k.json"}"#).unwrap();
        assert_eq!(request.clip_dir, std::path::Path::new("/c"));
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
    fn a_bad_request_is_an_error_object() {
        let out: serde_json::Value = serde_json::from_str(&run_json("{}")).unwrap();
        assert!(out["error"].as_str().unwrap().starts_with("request:"));
        let out: serde_json::Value =
            serde_json::from_str(&run_json(r#"{"config": "/x"}"#)).unwrap();
        assert!(out["error"].as_str().unwrap().starts_with("request:"));
        let out: serde_json::Value =
            serde_json::from_str(&run_json(r#"{"clip_dir": "/nonexistent", "config": "/x"}"#))
                .unwrap();
        assert!(out["error"].as_str().unwrap().contains("clip.json"));
    }
}
