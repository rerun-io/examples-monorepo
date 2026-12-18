//! SlamViewer C ABI: hosts the in-app Rerun gRPC server and drives both modes:
//! 1. Live mode (rear wide camera + CoreMotion 100 Hz, alone or beside ARKit)
//! 2. Direct `rerun+http` Catalog streaming mode (EuRoC stereo, ARKitScenes mono, or any `exoego:v2` segment)
//!
//! Both modes stream live into the in-app viewer and optionally to an external Rerun viewer URL.

use crate::defaults;
use crate::live::Intrinsics;
use crate::live_run::{LiveRequest, LiveRun};
use crate::viz::{CameraModel, FrameEvent, Viz};
use crate::{IosReplayReport, PROGRESS, ReplayExecParams, c_str_to_string, execute_replay, into_c_string};
use rerun::grpc_server::GrpcServerSink;
use slam_rs::replay::ReplayInput;
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

static SERVER: OnceLock<GrpcServerSink> = OnceLock::new();
static PORT: AtomicU16 = AtomicU16::new(0);
static LIVE: RwLock<Option<Arc<LiveRun>>> = RwLock::new(None);
static CATALOG_STATUS: Mutex<Option<CatalogRunStatus>> = Mutex::new(None);
/// The run folders a live or catalog run is writing into, which retention never deletes.
static ACTIVE_RUNS: Mutex<ActiveRuns> = Mutex::new(ActiveRuns {
    live: None,
    catalog: None,
});

struct ActiveRuns {
    live: Option<PathBuf>,
    catalog: Option<PathBuf>,
}

fn active_runs() -> std::sync::MutexGuard<'static, ActiveRuns> {
    ACTIVE_RUNS.lock().unwrap_or_else(|p| p.into_inner())
}

/// Keep `keep` run folders besides the running ones and `starting`; a failure only logs, the run goes on.
fn retain_runs(keep: usize, starting: Option<&Path>) -> Result<usize, String> {
    let runs = documents()?.join("runs");
    let protected: Vec<PathBuf> = {
        let active = active_runs();
        [active.live.clone(), active.catalog.clone(), starting.map(Path::to_path_buf)]
            .into_iter()
            .flatten()
            .collect()
    };
    let deleted = crate::runs::prune_runs(&runs, keep, &protected)
        .map_err(|e| format!("prune {}: {e}", runs.display()))?;
    eprintln!("SLAMIOS runs pruned {}", deleted.len());
    Ok(deleted.len())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogState {
    #[default]
    Fetching,
    Running,
    FinishingMap,
    Done,
    Error,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct CatalogRunStatus {
    pub state: CatalogState,
    pub segment: String,
    pub adapter: String,
    pub frames: usize,
    pub framesets: usize,
    pub tracked: usize,
    pub fetch_s: f64,
    pub wall_s: f64,
    pub finish_map_s: f64,
    pub fps: f64,
    pub e2e_fps: f64,
    pub last_track_ms: f64,
    pub track_ms_p50: f64,
    pub track_ms_p95: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewerCatalogRequest {
    #[serde(default)]
    pub clip_dir: Option<PathBuf>,
    #[cfg(feature = "catalog")]
    #[serde(default)]
    pub catalog: Option<crate::catalog_stream::CatalogStreamRequest>,
    #[cfg(feature = "catalog")]
    #[serde(default)]
    pub rrd: Option<crate::catalog_stream::RrdStreamRequest>,
    #[serde(default)]
    pub config: Option<String>,
    #[serde(default = "defaults::gpu_backend")]
    pub backend: String,
    #[serde(default = "defaults::threads")]
    pub threads: usize,
    #[serde(default)]
    pub pace_fps: Option<f64>,
    #[serde(default)]
    pub max_frames: Option<usize>,
    #[serde(default)]
    pub external_viewer_url: Option<String>,
}

fn proxy_url() -> String {
    format!(
        "rerun+http://127.0.0.1:{}/proxy",
        PORT.load(Ordering::Relaxed)
    )
}

fn documents() -> Result<PathBuf, String> {
    Ok(PathBuf::from(std::env::var_os("HOME").ok_or("no HOME")?).join("Documents"))
}

fn config_path(name: &str) -> Result<PathBuf, String> {
    let bundle = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .parent()
        .map(Path::to_path_buf)
        .ok_or("no bundle")?;
    let docs = documents()?;
    [PathBuf::from(name), docs.join(name), bundle.join(name)]
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| format!("{name} not found in Documents or app bundle"))
}

fn stamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveStartArgs {
    #[serde(default)]
    arkit: bool,
    start_ns: i64,
    #[serde(default)]
    config: Option<String>,
    #[serde(default = "defaults::gpu_backend")]
    backend: String,
    #[serde(default = "defaults::threads")]
    threads: usize,
    #[serde(default)]
    quarter_turns: u8,
    #[serde(default)]
    external_viewer_url: Option<String>,
    #[serde(default)]
    device: Option<String>,
}

fn c_json(value: &serde_json::Value) -> *mut c_char {
    into_c_string(value.to_string())
}

fn set_catalog_status(update: impl FnOnce(&mut CatalogRunStatus)) {
    if let Ok(mut guard) = CATALOG_STATUS.lock() {
        let s = guard.get_or_insert_with(CatalogRunStatus::default);
        update(s);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_visual_replay(
    mut input: ReplayInput,
    config_file: &Path,
    backend_str: &str,
    threads: usize,
    pace_fps: Option<f64>,
    fetch_s: f64,
    viz: &mut Viz,
    out_csv: &Path,
) -> Result<IosReplayReport, String> {
    let video_track = std::mem::take(&mut input.video_tracks).into_iter().next();
    let camera_model =
        CameraModel::from_calibration_for_video(&input.calibration, video_track.as_ref())?;
    let t0 = [
        input.clip.frame_t_ns.first().copied(),
        input.imu.first().map(|r| r.t_ns),
        video_track
            .as_ref()
            .and_then(|v| v.packets.first().map(|p| p.t_ns)),
    ]
    .into_iter()
    .flatten()
    .min();
    if let Some(t0) = t0 {
        viz.set_t0(t0);
    }
    if let Some(track) = &video_track {
        eprintln!(
            "SLAMIOS viz video_stream codec={:?} res={}x{} downscale={} packets={}",
            track.codec,
            track.resolution_wh[0],
            track.resolution_wh[1],
            track.downscale,
            track.packets.len(),
        );
    }
    viz.camera(&camera_model, video_track.as_ref())?;

    let framesets = input.clip.framesets;
    let cam0_res = input.clip.resolution_wh[0];
    let cam0_len = cam0_res.0 * cam0_res.1;
    let imu_for_viz: Vec<(i64, [f64; 3], [f64; 3])> = input
        .imu
        .iter()
        .map(|r| (r.t_ns, r.gyro, r.accel))
        .collect();

    let started = Instant::now();
    let mut imu_cursor = 0usize;
    let mut video_cursor = 0usize;

    let (report, final_rows) = execute_replay(
        input,
        &ReplayExecParams {
            config_file,
            backend: backend_str,
            threads,
            pace_fps,
            fetch_s,
            out_csv: Some(out_csv),
        },
        &PROGRESS,
        |backend| {
            let adapter = crate::adapter_name(backend);
            set_catalog_status(|s| {
                s.state = CatalogState::Running;
                s.adapter = adapter.to_owned();
                s.framesets = framesets;
                s.fetch_s = fetch_s;
            });
        },
        |step| {
            let imu_start = imu_cursor;
            while imu_cursor < imu_for_viz.len() && imu_for_viz[imu_cursor].0 <= step.t_ns {
                imu_cursor += 1;
            }
            if imu_cursor > imu_start {
                viz.imu_batch(&imu_for_viz[imu_start..imu_cursor]);
            }
            if let Some(track) = &video_track {
                while video_cursor < track.packets.len()
                    && track.packets[video_cursor].t_ns <= step.t_ns
                {
                    let pkt = &track.packets[video_cursor];
                    viz.video_sample(pkt.t_ns, &pkt.data)?;
                    video_cursor += 1;
                }
            }
            viz.frame(&FrameEvent {
                index: step.frame,
                t_ns: step.t_ns,
                resolution: cam0_res,
                gray: &step.frameset[..cam0_len],
                track_ms: step.track_ms,
                world_from_rig: step.pose,
                vio: step.vio,
            })?;
            if step.frames.is_multiple_of(10) || step.frames == framesets {
                let wall = started.elapsed().as_secs_f64();
                set_catalog_status(|s| {
                    s.frames = step.frames;
                    s.tracked = step.tracked;
                    s.wall_s = wall;
                    s.fps = step.frames as f64 / wall.max(1e-9);
                    s.last_track_ms = step.track_ms;
                });
            }
            Ok(())
        },
        || set_catalog_status(|s| s.state = CatalogState::FinishingMap),
    )?;
    viz.final_trajectory(&final_rows);

    set_catalog_status(|s| {
        s.state = CatalogState::Done;
        s.frames = report.processed_frames;
        s.tracked = report.tracked;
        s.wall_s = report.wall_s;
        s.finish_map_s = report.finish_map_s;
        s.fps = report.fps;
        s.e2e_fps = report.e2e_fps;
        if let Some(q) = report.track_ms {
            s.track_ms_p50 = q.p50;
            s.track_ms_p95 = q.p95;
        }
    });
    Ok(report)
}

/// Start the in-app gRPC proxy server on `127.0.0.1:<port>` with bounded history for iOS memory headroom.
///
/// Uses a bare [`GrpcServerSink`] rather than `RecordingStreamBuilder::serve_grpc_opts` so the proxy
/// never publishes an empty dummy recording ahead of real live/catalog runs. Pass `port == 0` for an
/// ephemeral port and read the bound address from [`GrpcServerSink::uri`].
pub(crate) fn serve_proxy(port: u16) -> Result<GrpcServerSink, String> {
    let server_options = rerun::ServerOptions {
        playback_behavior: rerun::PlaybackBehavior::OldestFirst,
        memory_limit: rerun::MemoryLimit::from_bytes(128 * 1024 * 1024),
        ..rerun::ServerOptions::default()
    };
    let server = GrpcServerSink::new("127.0.0.1", port, rerun::IfPortInUse::Fail, server_options)
        .map_err(|e| format!("rerun serve :{port}: {e}"))?;
    eprintln!("SLAMIOS rerun gRPC server listening on {}", server.uri());
    Ok(server)
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_start_viewer() -> u16 {
    crate::init_logger();
    let port: u16 = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .windows(2)
        .find(|w| w[0] == "-viewer_port")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(9877);
    match serve_proxy(port) {
        Ok(server) => {
            let bound_port = server.uri().origin.port;
            let _ = SERVER.set(server);
            PORT.store(bound_port, Ordering::Relaxed);
            bound_port
        }
        Err(error) => {
            eprintln!("SLAMIOS error {error}");
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_log_start() {
    if let Ok(docs) = documents() {
        let path = docs.join("logs").join(format!("app-{}.log", stamp()));
        if let Err(error) = crate::logtee::start(&path) {
            eprintln!("SLAMIOS error log tee: {error}");
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_quarter_turns(x: f64, y: f64, z: f64) -> u8 {
    crate::orientation::quarter_turns_from_gravity(crate::live::specific_force_from_coremotion([
        x, y, z,
    ]))
}

/// Start a catalog streaming (or local clip) run in `SlamViewer` on a background thread.
/// Returns `{"ok": "<run_dir>"}` or `{"error": ...}`. Free with `slam_ios_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_ios_viewer_catalog(request_json: *const c_char) -> *mut c_char {
    let text = unsafe { c_str_to_string(request_json) };
    let req: ViewerCatalogRequest = match serde_json::from_str(&text) {
        Ok(r) => r,
        Err(e) => return c_json(&serde_json::json!({"error": format!("request: {e}")})),
    };
    let segment_label = {
        #[cfg(feature = "catalog")]
        let from_cat = req.catalog.as_ref().map(|c| c.segment.clone());
        #[cfg(not(feature = "catalog"))]
        let from_cat: Option<String> = None;
        from_cat
            .or_else(|| {
                req.clip_dir
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "catalog".to_owned())
    };
    let run_name = format!("{}-{}-viewer-{}", segment_label, req.backend, stamp());
    let run_dir = match documents() {
        Ok(d) => d.join("runs").join(&run_name),
        Err(e) => return c_json(&serde_json::json!({"error": e})),
    };
    if let Err(e) = std::fs::create_dir_all(&run_dir) {
        return c_json(&serde_json::json!({"error": e.to_string()}));
    }
    if let Err(error) = retain_runs(crate::runs::KEEP_RUNS, Some(&run_dir)) {
        eprintln!("SLAMIOS error {error}");
    }
    active_runs().catalog = Some(run_dir.clone());
    if let Ok(mut guard) = CATALOG_STATUS.lock() {
        *guard = Some(CatalogRunStatus {
            state: CatalogState::Fetching,
            segment: segment_label.clone(),
            ..CatalogRunStatus::default()
        });
    }
    let run_name_ret = run_name.clone();
    if let Err(err) = std::thread::Builder::new()
        .name("slam-viewer-catalog".into())
        .spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::logtee::set_run_log(Some(&run_dir.join("log.txt")));
                eprintln!("SLAMIOS viewer catalog start run_dir={run_name}");
                let outcome = (|| -> Result<(Viz, IosReplayReport), String> {
                    let (input, fetch_s) = crate::load_replay_input(
                        req.clip_dir.as_deref(),
                        #[cfg(feature = "catalog")]
                        req.catalog.as_ref(),
                        #[cfg(feature = "catalog")]
                        req.rrd.as_ref(),
                        req.max_frames,
                    )?;
                    let default_cfg = if input.clip.num_cameras > 1 {
                        "euroc_config.json"
                    } else {
                        "mono_phone_config.json"
                    };
                    let cfg_name = req.config.as_deref().unwrap_or(default_cfg);
                    let cfg_path = config_path(cfg_name)?;
                    let mut viz = Viz::for_run(
                        &proxy_url(),
                        req.external_viewer_url.as_deref(),
                        &run_name,
                        &run_dir.join("run.rrd"),
                    )?;
                    let summary = run_visual_replay(
                        input,
                        &cfg_path,
                        &req.backend,
                        req.threads,
                        req.pace_fps,
                        fetch_s,
                        &mut viz,
                        &run_dir.join("poses.csv"),
                    )?;
                    let _ = std::fs::write(
                        run_dir.join("result.json"),
                        serde_json::json!({"ok": summary}).to_string(),
                    );
                    Ok((viz, summary))
                })();
                match outcome {
                    Ok((viz, summary)) => {
                        let line = crate::summary_line(&summary);
                        eprintln!("{line}");
                        viz.readout(&format!(
                            "| catalog | done |\n|---|---|\n| summary | {} |",
                            line.trim_start_matches("SLAMIOS ")
                        ));
                        viz.summary(&line);
                    }
                    Err(error) => {
                        eprintln!("SLAMIOS error {error}");
                        set_catalog_status(|s| {
                            s.state = CatalogState::Error;
                            s.error = Some(error);
                        });
                    }
                }
            }));
            if result.is_err() {
                eprintln!("SLAMIOS error panic in catalog worker");
                set_catalog_status(|s| {
                    s.state = CatalogState::Error;
                    s.error = Some("panic in catalog worker".into());
                });
            }
            crate::logtee::set_run_log(None);
            let mut active = active_runs();
            if active.catalog.as_ref() == Some(&run_dir) {
                active.catalog = None;
            }
        })
    {
        active_runs().catalog = None;
        let msg = format!("spawn catalog worker: {err}");
        set_catalog_status(|s| {
            s.state = CatalogState::Error;
            s.error = Some(msg.clone());
        });
        return c_json(&serde_json::json!({"error": msg}));
    }
    c_json(&serde_json::json!({"ok": run_name_ret}))
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_catalog_status() -> *mut c_char {
    let val = CATALOG_STATUS
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .map(|s| serde_json::to_value(s).unwrap_or_default())
        .unwrap_or_else(|| serde_json::json!({}));
    c_json(&val)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_live_start(request_json: *const c_char) -> *mut c_char {
    let text = unsafe { c_str_to_string(request_json) };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let options: LiveStartArgs =
            serde_json::from_str(&text).map_err(|e| format!("request: {e}"))?;
        let sequence = format!(
            "live-{}-{}",
            if options.arkit { "arkit" } else { "slam" },
            stamp()
        );
        let run_dir = documents()?.join("runs").join(&sequence);
        std::fs::create_dir_all(&run_dir).map_err(|e| e.to_string())?;
        if let Err(error) = retain_runs(crate::runs::KEEP_RUNS, Some(&run_dir)) {
            eprintln!("SLAMIOS error {error}");
        }
        crate::logtee::set_run_log(Some(&run_dir.join("log.txt")));
        eprintln!(
            "SLAMIOS live start run_dir={sequence} recording_id={}",
            crate::layers::recording_id(&sequence)
        );
        let request = LiveRequest {
            config: config_path(
                options
                    .config
                    .as_deref()
                    .unwrap_or("mono_phone_config.json"),
            )?,
            run_dir: run_dir.clone(),
            arkit: options.arkit,
            backend: options.backend,
            threads: options.threads,
            proxy_url: Some(proxy_url()),
            external_viewer_url: options
                .external_viewer_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            start_ns: options.start_ns,
            quarter_turns: options.quarter_turns % 4,
            device: options.device,
        };
        let run = LiveRun::start(request)?;
        active_runs().live = Some(run_dir);
        // Swap under the write lock, then stop the previous run outside the lock so sensor callbacks never block on join/flush.
        let previous = {
            let mut live = LIVE.write().unwrap_or_else(|p| p.into_inner());
            live.replace(Arc::new(run))
        };
        if let Some(previous) = previous {
            previous.stop();
        }
        Ok::<String, String>(sequence)
    }))
    .unwrap_or_else(|_| Err("panic in slam_live_start".into()));
    match outcome {
        Ok(sequence) => c_json(&serde_json::json!({ "ok": sequence })),
        Err(error) => {
            eprintln!("SLAMIOS error {error}");
            crate::logtee::set_run_log(None);
            c_json(&serde_json::json!({ "error": error }))
        }
    }
}

fn live() -> Option<Arc<LiveRun>> {
    LIVE.read().unwrap_or_else(|p| p.into_inner()).clone()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_live_push_video(
    t_ns: i64,
    sample: *const u8,
    len: usize,
    is_keyframe: bool,
) {
    if sample.is_null() {
        return;
    }
    if let Some(run) = live() {
        run.push_video(
            t_ns,
            unsafe { std::slice::from_raw_parts(sample, len) },
            is_keyframe,
        );
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_live_record_video_failure() {
    if let Some(run) = live() {
        run.record_video_encode_failure();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_live_push_gyro(t_ns: i64, x: f64, y: f64, z: f64) {
    if let Some(run) = live() {
        run.push_gyro(t_ns, [x, y, z]);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_live_push_accel(t_ns: i64, x: f64, y: f64, z: f64) {
    if let Some(run) = live() {
        run.push_accel(t_ns, [x, y, z]);
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn slam_live_push_frame_nv12(
    t_ns: i64,
    plane: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    uv_plane: *const u8,
    uv_stride: usize,
    k: *const f64,
    arkit_world_from_camera: *const f32,
) -> bool {
    let Some(run) = live() else {
        return false;
    };
    if plane.is_null() || k.is_null() || width == 0 || height == 0 || stride < width {
        return false;
    }
    let Some(plane_len) = stride.checked_mul(height) else {
        return false;
    };
    let plane = unsafe { std::slice::from_raw_parts(plane, plane_len) };
    let uv = (!uv_plane.is_null() && uv_stride >= width && height >= 2)
        .then(|| uv_stride.checked_mul(height / 2))
        .flatten()
        .map(|uv_len| (unsafe { std::slice::from_raw_parts(uv_plane, uv_len) }, uv_stride));
    let k = unsafe { std::slice::from_raw_parts(k, 4) };
    let arkit = (!arkit_world_from_camera.is_null())
        .then(|| unsafe { std::ptr::read_unaligned(arkit_world_from_camera.cast::<[f32; 16]>()) });
    let k = Intrinsics {
        fx: k[0],
        fy: k[1],
        cx: k[2],
        cy: k[3],
    };
    match run.push_frame_nv12(t_ns, plane, (width, height, stride), uv, k, arkit) {
        Ok(accepted) => accepted,
        Err(error) => {
            log::warn!("slam-rs live: {error}");
            false
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_live_status() -> *mut c_char {
    let value = live().map_or(serde_json::json!({}), |run| {
        serde_json::to_value(run.status()).unwrap_or_default()
    });
    c_json(&value)
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_live_stop() -> *mut c_char {
    let summary = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let run = LIVE.write().unwrap_or_else(|p| p.into_inner()).take();
        active_runs().live = None;
        let summary = run.map_or(serde_json::json!({"error": "no live run"}), |run| {
            run.stop()
        });
        eprintln!("SLAMIOS live stop {summary}");
        summary
    }))
    .unwrap_or_else(|_| serde_json::json!({"error": "panic in slam_live_stop"}));
    crate::logtee::set_run_log(None);
    c_json(&summary)
}

/// Delete every run folder under `Documents/runs` except a running one ("Clear runs" in Settings).
/// Returns `{"ok": <deleted folders>}` or `{"error": ...}`. Free with `slam_ios_free`.
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_clear_runs() -> *mut c_char {
    match retain_runs(0, None) {
        Ok(deleted) => c_json(&serde_json::json!({ "ok": deleted })),
        Err(error) => c_json(&serde_json::json!({ "error": error })),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::layers::{IMU_BATCH_SIZE, Layers, recording_id};
    use re_log_channel::{DataSourceMessage, LogReceiver, SmartMessagePayload};
    use rerun::external::{re_grpc_client, re_log_msg::LogMsg};
    use slam_rs::exoego::{self, ACCEL, GYRO, RIG};
    use std::collections::{BTreeMap, BTreeSet};
    use std::time::Duration;

    fn collect_proxy_stores(
        rx: &LogReceiver,
        timeout: Duration,
        done: impl Fn(&BTreeMap<String, BTreeSet<String>>) -> bool,
    ) -> (Vec<String>, BTreeMap<String, BTreeSet<String>>) {
        let mut stores_seen: Vec<String> = Vec::new();
        let mut chunks_by_store: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(msg) => {
                    if let SmartMessagePayload::Msg(DataSourceMessage::LogMsg(log_msg)) =
                        msg.payload
                    {
                        match log_msg {
                            LogMsg::SetStoreInfo(info) => {
                                let rid = info.info.store_id.recording_id().as_str().to_owned();
                                if !stores_seen.contains(&rid) {
                                    stores_seen.push(rid);
                                }
                            }
                            LogMsg::ArrowMsg(store_id, arrow) => {
                                let rid = store_id.recording_id().as_str().to_owned();
                                if let Ok(chunk) = re_chunk::Chunk::from_arrow_msg(&arrow) {
                                    chunks_by_store
                                        .entry(rid)
                                        .or_default()
                                        .insert(chunk.entity_path().to_string());
                                }
                            }
                            LogMsg::BlueprintActivationCommand(_) => {}
                        }
                    }
                }
                Err(_) if done(&chunks_by_store) => break,
                Err(_) => {}
            }
        }
        (stores_seen, chunks_by_store)
    }

    #[test]
    fn live_layers_stream_to_in_app_proxy_without_empty_dummy_recording() {
        let server = serve_proxy(0).expect("ephemeral in-app gRPC proxy");
        let uri = server.uri();
        let proxy_url = uri.to_string();

        let rt = tokio::runtime::Runtime::new().unwrap();
        let handle = re_async::AsyncRuntimeHandle::new_native(rt.handle().clone());
        let rx = re_grpc_client::stream(&handle, uri);

        let dir = std::env::temp_dir().join(format!(
            "slam-ios-live-proxy-{}-{}",
            std::process::id(),
            server.uri().origin.port
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let layers = Layers::open(Some(&proxy_url), None, &dir, "live-unit", 1_000, 0).unwrap();
        let noise = crate::live_run::noise();
        layers
            .statics(&noise, "slam-rs only", false, "iPad19,2")
            .unwrap();
        for i in 0..IMU_BATCH_SIZE {
            let t = 1_000 + i as i64 * 10_000_000;
            layers.imu(false, t, [0.1, 0.2, 0.3]);
            layers.imu(true, t, [0.0, 0.0, 9.81]);
        }
        layers.frame(1_000, [1500.0, 1500.0, 960.0, 720.0], [1920, 1440], None);
        layers.video_sample(1_000, &[0, 0, 0, 1, 0x65], true);
        layers.slam_tracks(1_000, vec![[100.0, 200.0]], vec![[255, 200, 0]]);
        layers.flush();

        let expected_rec = recording_id("live-unit");
        let required = [
            exoego::pinhole_path(0),
            exoego::video_path(0),
            exoego::tracks_path(0),
            GYRO.to_owned(),
            ACCEL.to_owned(),
            RIG.to_owned(),
        ];
        let (stores_seen, chunks_by_store) =
            collect_proxy_stores(&rx, Duration::from_secs(5), |by_store| {
                by_store
                    .get(&expected_rec)
                    .is_some_and(|paths| required.iter().all(|p| paths.contains(p)))
            });
        let _ = std::fs::remove_dir_all(&dir);

        // Must NOT have an empty dummy recording ahead of the real live recording.
        assert_eq!(
            stores_seen,
            vec![expected_rec.clone()],
            "proxy must only carry the live recording, not an empty dummy store"
        );
        let paths = chunks_by_store
            .get(&expected_rec)
            .expect("live recording chunks received over proxy");
        for path in &required {
            assert!(paths.contains(path), "missing expected entity path {path}");
        }
    }
}
