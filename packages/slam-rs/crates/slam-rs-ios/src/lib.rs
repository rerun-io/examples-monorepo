//! slam-rs C ABI for iOS: runs [`slam_rs::replay::run_replay`] on the calling thread while Swift polls
//! [`slam_ios_progress`].
#![allow(clippy::missing_safety_doc)]

#[cfg(feature = "catalog")]
pub mod catalog_stream;
#[cfg(feature = "viewer")]
pub mod layers;
#[cfg(feature = "viewer")]
pub mod live;
#[cfg(feature = "viewer")]
pub mod live_run;
#[cfg(feature = "viewer")]
pub mod logtee;
#[cfg(feature = "viewer")]
pub mod orientation;
pub mod runs;
#[cfg(feature = "viewer")]
pub mod viewer;
#[cfg(feature = "viewer")]
pub mod viz;

use slam_rs::config::VioConfig;
use slam_rs::live::Quantiles;
use slam_rs::replay::{
    FinishedReplay, ReplayInput, ReplayOptions, ReplayRun, load_clip, read_text, run_replay,
    trajectory_csv,
};
use slam_rs::{Backend, BackendRequest, select_backend};
use std::ffi::{CStr, CString, c_char};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Shared serde defaults for iOS request structs.
pub(crate) mod defaults {
    pub(crate) fn cpu_backend() -> String {
        "cpu".to_owned()
    }

    #[cfg(feature = "viewer")]
    pub(crate) fn gpu_backend() -> String {
        "gpu".to_owned()
    }

    pub(crate) fn threads() -> usize {
        slam_rs::sched::default_estimator_threads()
    }

    #[cfg(feature = "catalog")]
    pub(crate) const fn one_u32() -> u32 {
        1
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayRequest {
    #[serde(default)]
    pub clip_dir: Option<PathBuf>,
    #[cfg(feature = "catalog")]
    #[serde(default)]
    pub catalog: Option<catalog_stream::CatalogStreamRequest>,
    #[cfg(feature = "catalog")]
    #[serde(default)]
    pub rrd: Option<catalog_stream::RrdStreamRequest>,
    pub config: PathBuf,
    #[serde(default = "defaults::cpu_backend")]
    pub backend: String,
    #[serde(default = "defaults::threads")]
    pub threads: usize,
    #[serde(default)]
    pub max_frames: Option<usize>,
    #[serde(default)]
    pub pace_fps: Option<f64>,
    #[serde(default)]
    pub out_csv: Option<PathBuf>,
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

pub(crate) fn init_logger() {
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

/// One mono-recovery reset event in the iOS JSON report.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ResetEvent {
    pub t_ns: i64,
    pub reason: String,
}

/// Typed iOS replay summary returned as JSON and formatted into the single-line log summary.
#[derive(Debug, Clone, serde::Serialize)]
pub struct IosReplayReport {
    pub segment_id: String,
    pub lane: &'static str,
    pub adapter: &'static str,
    pub threads: usize,
    pub framesets: usize,
    pub processed_frames: usize,
    pub tracked: usize,
    pub clip_duration_s: f64,
    pub catalog_fetch_s: f64,
    pub io_read_s: f64,
    pub setup_s: f64,
    pub first_frame_t_ns: Option<i64>,
    pub first_tracking_t_ns: Option<i64>,
    pub first_track_s: Option<f64>,
    pub resets: Vec<ResetEvent>,
    pub wall_s: f64,
    pub total_wall_s: f64,
    pub fps: f64,
    pub real_time_factor: f64,
    pub wall_ms_per_frameset: f64,
    pub track_ms: Option<Quantiles>,
    pub frontend_ms: Option<Quantiles>,
    #[serde(flatten)]
    pub timing: slam_rs::replay::ReplayTimingSummary,
    pub pace_fps: Option<f64>,
    pub finish_map_s: f64,
    pub e2e_wall_s: f64,
    pub e2e_fps: f64,
    pub e2e_real_time_factor: f64,
    pub gba: Option<slam_rs::replay::GbaSummary>,
}

impl IosReplayReport {
    pub fn from_run(
        run: &ReplayRun,
        finished: &FinishedReplay,
        backend: Backend,
        threads: usize,
        catalog_fetch_s: f64,
        pace_fps: Option<f64>,
    ) -> Self {
        let denom = run.processed_frames.max(1) as f64;
        let first_track_s = run
            .published
            .first()
            .zip(run.clip.frame_t_ns.first())
            .map(|((t, _), t0)| (t - t0) as f64 / 1e9);
        let resets: Vec<ResetEvent> = run
            .resets
            .iter()
            .map(|(t_ns, reason)| ResetEvent {
                t_ns: *t_ns,
                reason: reason.to_string(),
            })
            .collect();
        let e2e_wall_s = run.wall_s + finished.finish_map_s;
        Self {
            segment_id: run.clip.segment_id.clone(),
            lane: backend.name(),
            adapter: adapter_name(backend),
            threads,
            framesets: run.clip.framesets,
            processed_frames: run.processed_frames,
            tracked: run.published.len(),
            clip_duration_s: run.clip_duration_s,
            catalog_fetch_s,
            io_read_s: run.io_read_s,
            setup_s: run.setup_s,
            first_frame_t_ns: run.clip.frame_t_ns.first().copied(),
            first_tracking_t_ns: run.published.first().map(|p| p.0),
            first_track_s,
            resets,
            wall_s: run.wall_s,
            total_wall_s: run.total_wall_s,
            fps: run.processed_frames as f64 / run.wall_s.max(1e-9),
            real_time_factor: if run.wall_s > 0.0 {
                run.clip_duration_s / run.wall_s
            } else {
                0.0
            },
            wall_ms_per_frameset: run.wall_s * 1e3 / denom,
            track_ms: Quantiles::of(&run.track_ms),
            frontend_ms: Quantiles::of(&run.frontend_ms),
            timing: run.timing_summary(backend),
            pace_fps,
            finish_map_s: finished.finish_map_s,
            e2e_wall_s,
            e2e_fps: run.processed_frames as f64 / e2e_wall_s.max(1e-9),
            e2e_real_time_factor: if e2e_wall_s > 0.0 {
                run.clip_duration_s / e2e_wall_s
            } else {
                0.0
            },
            gba: finished.gba.clone(),
        }
    }
}

pub fn summary_line(report: &IosReplayReport) -> String {
    format!(
        "SLAMIOS lane={} adapter={:?} tracked={}/{} wall_s={:.2} finish_map_s={:.2} e2e_fps={:.1} fps={:.1} first_track_s={:.2} track_ms p50={:.2} p95={:.2} frontend_ms mean={:.2} p95={:.2} est_ms={:.2}",
        report.lane,
        report.adapter,
        report.tracked,
        report.framesets,
        report.wall_s,
        report.finish_map_s,
        report.e2e_fps,
        report.fps,
        report.first_track_s.unwrap_or(f64::NAN),
        report.track_ms.map_or(f64::NAN, |q| q.p50),
        report.track_ms.map_or(f64::NAN, |q| q.p95),
        report.frontend_ms.map_or(f64::NAN, |q| q.mean),
        report.frontend_ms.map_or(f64::NAN, |q| q.p95),
        report.timing.estimator_ms_mean.measure,
    )
}

pub(crate) unsafe fn c_str_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

pub(crate) fn into_c_string(text: String) -> *mut c_char {
    CString::new(text).map_or(std::ptr::null_mut(), CString::into_raw)
}

pub(crate) fn load_replay_input(
    clip_dir: Option<&Path>,
    #[cfg(feature = "catalog")] catalog: Option<&catalog_stream::CatalogStreamRequest>,
    #[cfg(feature = "catalog")] rrd: Option<&catalog_stream::RrdStreamRequest>,
    max_frames: Option<usize>,
) -> Result<(ReplayInput, f64), String> {
    if let Some(clip_dir) = clip_dir {
        let frames_path = clip_dir.join("frames.u8");
        let input = load_clip(clip_dir, max_frames, Some(&frames_path), true)?;
        return Ok((input, 0.0_f64));
    }
    #[cfg(feature = "catalog")]
    {
        if let Some(rrd) = rrd {
            return catalog_stream::load_rrd(rrd, max_frames);
        }
        let Some(cat) = catalog else {
            return Err("request: provide one of clip_dir, rrd, or catalog".into());
        };
        catalog_stream::load_catalog(cat, max_frames)
    }
    #[cfg(not(feature = "catalog"))]
    {
        Err("request: clip_dir is required (built without `catalog` feature)".into())
    }
}

pub(crate) type PoseRow = (i64, [f64; 7]);

pub(crate) struct ReplayExecParams<'a> {
    pub config_file: &'a Path,
    pub backend: &'a str,
    pub threads: usize,
    pub pace_fps: Option<f64>,
    pub fetch_s: f64,
    pub out_csv: Option<&'a Path>,
}

/// Execute one replay with shared config loading, backend selection, progress atomics,
/// `poses.csv` persistence, and report construction.
pub(crate) fn execute_replay(
    input: ReplayInput,
    params: &ReplayExecParams<'_>,
    progress: &Progress,
    on_start: impl FnOnce(Backend),
    mut on_step: impl FnMut(&slam_rs::replay::ReplayStep<'_>) -> Result<(), String>,
    on_before_finish: impl FnOnce(),
) -> Result<(IosReplayReport, Vec<PoseRow>), String> {
    let config = VioConfig::from_json_str(&read_text(params.config_file)?)
        .map_err(|error| format!("config: {error:?}"))?;
    let backend_request: BackendRequest = params.backend.parse()?;
    let backend: Backend = select_backend(backend_request)
        .map_err(|error| format!("--backend {}: {error}", params.backend))?;
    let threads = params.threads.max(1);
    on_start(backend);
    progress.clear();
    let mut step_error: Option<String> = None;
    let mut run = run_replay(
        input,
        config,
        ReplayOptions {
            backend,
            threads,
            pace_fps: params.pace_fps,
            ..ReplayOptions::default()
        },
        Some(&progress.stop),
        |step| {
            progress.frames.store(step.frames, Ordering::Relaxed);
            progress.tracked.store(step.tracked, Ordering::Relaxed);
            progress
                .last_track_us
                .store((step.track_ms * 1e3) as u64, Ordering::Relaxed);
            if let Err(err) = on_step(&step) {
                step_error = Some(err);
                progress.stop.store(true, Ordering::Relaxed);
            }
        },
    )?;
    if let Some(err) = step_error {
        return Err(err);
    }
    on_before_finish();
    let finished = run.finish(true)?;
    let final_rows: Vec<(i64, [f64; 7])> = run
        .published
        .iter()
        .map(|&(t_ns, _)| t_ns)
        .zip(finished.final_poses.iter().copied())
        .collect();
    if let Some(path) = params.out_csv {
        std::fs::write(path, trajectory_csv(final_rows.iter().copied()))
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    let report = IosReplayReport::from_run(
        &run,
        &finished,
        backend,
        threads,
        params.fetch_s,
        params.pace_fps,
    );
    Ok((report, final_rows))
}

pub fn run_request(
    request: &ReplayRequest,
    progress: &Progress,
) -> Result<IosReplayReport, String> {
    let (input, catalog_fetch_s) = load_replay_input(
        request.clip_dir.as_deref(),
        #[cfg(feature = "catalog")]
        request.catalog.as_ref(),
        #[cfg(feature = "catalog")]
        request.rrd.as_ref(),
        request.max_frames,
    )?;
    let (report, _) = execute_replay(
        input,
        &ReplayExecParams {
            config_file: &request.config,
            backend: &request.backend,
            threads: request.threads,
            pace_fps: request.pace_fps,
            fetch_s: catalog_fetch_s,
            out_csv: request.out_csv.as_deref(),
        },
        progress,
        |_| {},
        |_| Ok(()),
        || {},
    )?;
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
    let request = unsafe { c_str_to_string(request_json) };
    let text = std::panic::catch_unwind(|| run_json(&request))
        .unwrap_or_else(|_| serde_json::json!({ "error": "panic in the replay" }).to_string());
    into_c_string(text)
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

/// Platform-derived default worker count shared by CLI and iOS apps.
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_default_threads() -> usize {
    slam_rs::sched::default_estimator_threads()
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
        assert_eq!(request.backend, "cpu");
        assert_eq!(request.threads, slam_rs::sched::default_estimator_threads());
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
