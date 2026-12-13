//! slam-rs inside an iOS app. The app calls a C ABI with a JSON request; the replay runs on the calling thread
//! (Swift gives it a background thread) and the app polls [`slam_ios_progress`].
#![allow(clippy::missing_safety_doc)]

pub mod clip;
pub mod live;
#[cfg(feature = "viewer")]
pub mod layers;
#[cfg(feature = "viewer")]
pub mod live_run;
pub mod logtee;
pub mod orientation;
pub mod replay;
pub mod stream;
#[cfg(feature = "viewer")]
pub mod viewer;
#[cfg(feature = "viewer")]
pub mod viz;

use replay::{Progress, ReplayRequest};
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::Ordering;

pub(crate) static PROGRESS: Progress = Progress::new();

/// The GPU runtime reports why a probe or a device failed through `log`; an iOS app has no logger, so these lines
/// go to stderr (the devicectl console, and through `logtee` the app's and the run's log files). Info by default,
/// `SLAM_IOS_LOG=debug` (or `-log debug`) widens it.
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
        let debug_arg = std::env::args().collect::<Vec<_>>().windows(2).any(|w| w[0] == "-log" && w[1] == "debug");
        let level = match std::env::var("SLAM_IOS_LOG").as_deref() {
            _ if debug_arg => log::LevelFilter::Debug,
            Ok("debug") => log::LevelFilter::Debug,
            Ok("info") => log::LevelFilter::Info,
            _ => log::LevelFilter::Info,
        };
        log::set_max_level(level);
    }
}

/// The adapter the frontend runs on, for the summary: `cpu`, or the wgpu adapter's name and backend.
pub fn adapter_name(backend: slam_rs::Backend) -> String {
    match backend {
        slam_rs::Backend::Cpu => "cpu".to_owned(),
        slam_rs::Backend::Gpu => gpu_adapter_name(),
    }
}

/// The high-performance adapter of the primary backends: the one CubeCL's default device picks on a single-GPU
/// device (Metal on Apple).
#[cfg(feature = "gpu-wgpu")]
fn gpu_adapter_name() -> String {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let request = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    });
    match pollster_block_on(request) {
        Ok(adapter) => {
            let info = adapter.get_info();
            format!("{} ({:?})", info.name, info.backend)
        }
        Err(error) => format!("gpu (no adapter: {error})"),
    }
}

#[cfg(not(feature = "gpu-wgpu"))]
fn gpu_adapter_name() -> String {
    "gpu".to_owned()
}

/// A minimal executor for wgpu's adapter request, which resolves without a runtime on native backends.
#[cfg(feature = "gpu-wgpu")]
fn pollster_block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

/// Run one replay; `{"ok": <summary>}` or `{"error": "<reason>"}` as JSON. Free with [`slam_ios_free`].
pub fn run_json(request_json: &str) -> String {
    init_logger();
    let outcome = serde_json::from_str::<ReplayRequest>(request_json)
        .map_err(|error| format!("request: {error}"))
        .and_then(
            |request| match (&request.clip_dir, &request.stream_url, &request.segment) {
                (Some(dir), None, _) => replay::replay(
                    replay::load_dir(dir, &request)?,
                    &request,
                    &PROGRESS,
                    |_| Ok(()),
                ),
                (None, Some(url), Some(segment)) => {
                    let config = clip::read_text(&request.config)?;
                    replay::replay(
                        stream::load(url, segment, config)?,
                        &request,
                        &PROGRESS,
                        |_| Ok(()),
                    )
                }
                _ => Err("request: give clip_dir, or stream_url and segment".to_owned()),
            },
        );
    match outcome {
        Ok(summary) => {
            eprintln!("{}", replay::summary_line(&summary));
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
    fn a_bad_request_is_an_error_object() {
        let out: serde_json::Value = serde_json::from_str(&run_json("{}")).unwrap();
        assert!(out["error"].as_str().unwrap().starts_with("request:"));
        let out: serde_json::Value =
            serde_json::from_str(&run_json(r#"{"config": "/x"}"#)).unwrap();
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("clip_dir, or stream_url")
        );
        let out: serde_json::Value =
            serde_json::from_str(&run_json(r#"{"clip_dir": "/nonexistent", "config": "/x"}"#))
                .unwrap();
        assert!(out["error"].as_str().unwrap().contains("clip.json"));
    }
}
