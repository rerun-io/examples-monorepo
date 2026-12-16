//! SlamViewer C ABI: hosts the in-app Rerun gRPC server and drives both modes:
//! 1. Live mode (rear wide camera + CoreMotion 100 Hz, alone or beside ARKit)
//! 2. Direct `rerun+http` Catalog streaming mode (EuRoC stereo, ARKitScenes mono, or any `exoego:v2` segment)
//!
//! Both modes stream live into the in-app viewer and optionally to an external Rerun viewer URL.

use crate::defaults;
use crate::live::Intrinsics;
use crate::live_run::{LiveRequest, LiveRun};
use crate::viz::{CameraModel, FrameEvent, Viz};
use crate::{IosReplayReport, PROGRESS, ResetEvent, c_str_to_string, into_c_string};
use rerun::RecordingStream;
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::live::Quantiles;
use slam_rs::replay::{
    EstimatorMsMean, FrontendMsMean, GpuPathFrames, ReplayInput, ReplayTimingSummary,
    feed_imu_through, read_text, slice_views, trajectory_csv,
};
use slam_rs::{Backend, BackendRequest, MonoRecovery, Vio, VioStatus, select_backend};
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

static SERVER: OnceLock<RecordingStream> = OnceLock::new();
static PORT: AtomicU16 = AtomicU16::new(0);
static LIVE: RwLock<Option<Arc<LiveRun>>> = RwLock::new(None);
static CATALOG_STATUS: Mutex<Option<CatalogRunStatus>> = Mutex::new(None);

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
    #[serde(default)]
    pub config: Option<String>,
    #[serde(default = "defaults::gpu_backend")]
    pub backend: String,
    #[serde(default = "defaults::viewer_threads")]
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
    #[serde(default = "defaults::viewer_threads")]
    threads: usize,
    #[serde(default)]
    quarter_turns: u8,
    #[serde(default)]
    external_viewer_url: Option<String>,
}

fn c_json(value: &serde_json::Value) -> *mut c_char {
    into_c_string(value.to_string())
}

fn empty_timing(backend: Backend, processed: usize) -> ReplayTimingSummary {
    ReplayTimingSummary {
        gpu_path_frames: GpuPathFrames {
            total: if backend == Backend::Gpu {
                processed
            } else {
                0
            },
            lookahead: 0,
            one_wait: 0,
        },
        frontend_ms_mean: FrontendMsMean {
            pyramid: 0.0,
            detect: 0.0,
            track: 0.0,
            stereo: 0.0,
            imu: 0.0,
        },
        estimator_ms_mean: EstimatorMsMean {
            predict: 0.0,
            keyframe: 0.0,
            optimize: 0.0,
            linearize: 0.0,
            solver: 0.0,
            back_substitution: 0.0,
            error: 0.0,
            marginalize: 0.0,
            measure: 0.0,
            overlap_estimator: 0.0,
            overlap_wait: 0.0,
            keyframes: 0,
            lm_iters: 0,
        },
    }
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
    let setup_started = Instant::now();
    let config =
        VioConfig::from_json_str(&read_text(config_file)?).map_err(|e| format!("config: {e:?}"))?;
    let backend_req: BackendRequest = backend_str.parse()?;
    let backend: Backend =
        select_backend(backend_req).map_err(|e| format!("--backend {backend_str}: {e}"))?;
    let adapter = crate::adapter_name(backend);
    viz.camera(&CameraModel::from_calibration(&input.calibration)?)?;

    let framesets = input.clip.framesets;
    let frameset_bytes = input.clip.frameset_bytes();
    let resolution_wh = input.clip.resolution_wh.clone();
    let frame_t_ns = input.clip.frame_t_ns.clone();
    let clip_duration_s = input.clip.duration_s();
    let segment_id = input.clip.segment_id.clone();

    set_catalog_status(|s| {
        s.state = CatalogState::Running;
        s.adapter = adapter.to_owned();
        s.framesets = framesets;
        s.fetch_s = fetch_s;
    });

    let options = FrontendOptions {
        threads: threads.max(1),
        ..FrontendOptions::default()
    };
    let mut vio = Vio::with_backend(config.clone(), input.calibration, options, backend)
        .map_err(|e| format!("Vio: {e}"))?;
    let setup_s = setup_started.elapsed().as_secs_f64();
    let mut recovery = (config.vio_bootstrap == slam_rs::config::VioBootstrap::Inertial)
        .then(|| MonoRecovery::for_config(&config));
    let mut imu_cursor = 0usize;
    let mut published: Vec<(i64, [f64; 7])> = Vec::with_capacity(framesets);
    let mut track_ms_samples: Vec<f64> = Vec::with_capacity(framesets);
    let mut resets: Vec<ResetEvent> = Vec::new();
    let mut processed = 0usize;
    let period = pace_fps.map(|fps| Duration::from_secs_f64(1.0 / fps.max(1e-3)));

    PROGRESS.clear();
    let started = Instant::now();
    for (frame, &t_ns) in frame_t_ns.iter().enumerate().take(framesets) {
        if PROGRESS.stop.load(Ordering::Relaxed) {
            break;
        }
        let frame_start = Instant::now();
        let mut imu_logged = 0usize;
        feed_imu_through(
            &input.imu,
            &mut imu_cursor,
            t_ns,
            |r| r.t_ns,
            |row| {
                if let Some(rec) = recovery.as_mut() {
                    rec.push_imu(row.t_ns, row.gyro, row.accel);
                }
                if imu_logged == 0 {
                    viz.imu(row.t_ns, row.gyro, row.accel);
                }
                imu_logged += 1;
                vio.push_imu(row.t_ns, row.gyro, row.accel)
                    .map_err(|e| format!("imu: {e}"))
            },
        )?;
        let (bytes, _next) = input.pixels.pair(frame, false, frameset_bytes)?;
        let views = slice_views(&resolution_wh, bytes);
        let call = Instant::now();
        let mut result = vio
            .track(t_ns, &views)
            .map_err(|e| format!("track {frame}: {e}"))?;
        let t_ms = call.elapsed().as_secs_f64() * 1e3;
        if let Some(reason) = recovery.as_mut().and_then(|r| r.inspect(&mut result)) {
            resets.push(ResetEvent {
                t_ns,
                reason: reason.to_string(),
            });
            vio.reset().map_err(|e| format!("reset: {e}"))?;
        }
        let pose_pair = if result.status == VioStatus::Tracking {
            result
                .pose
                .as_ref()
                .map(|p| (result.t_ns, p.world_from_rig))
        } else {
            None
        };
        if let Some(pair) = pose_pair {
            published.push(pair);
        }
        track_ms_samples.push(t_ms);
        processed += 1;

        PROGRESS.frames.store(processed, Ordering::Relaxed);
        PROGRESS.tracked.store(published.len(), Ordering::Relaxed);
        PROGRESS
            .last_track_us
            .store((t_ms * 1e3) as u64, Ordering::Relaxed);

        let cam0_len = resolution_wh[0].0 * resolution_wh[0].1;
        viz.frame(&FrameEvent {
            index: frame,
            t_ns,
            resolution: resolution_wh[0],
            gray: &bytes[..cam0_len],
            track_ms: t_ms,
            world_from_rig: pose_pair,
            vio: &vio,
        })?;

        if processed.is_multiple_of(10) || frame + 1 == framesets {
            let wall = started.elapsed().as_secs_f64();
            set_catalog_status(|s| {
                s.frames = processed;
                s.tracked = published.len();
                s.wall_s = wall;
                s.fps = processed as f64 / wall.max(1e-9);
                s.last_track_ms = t_ms;
            });
        }
        if let Some(p) = period
            && let Some(rem) = p.checked_sub(frame_start.elapsed())
        {
            std::thread::sleep(rem);
        }
    }
    let wall_s = started.elapsed().as_secs_f64();

    set_catalog_status(|s| s.state = CatalogState::FinishingMap);
    #[cfg(feature = "backend")]
    let (finish_map_s, gba, final_rows) = {
        let fin_start = Instant::now();
        let map = vio.finish_map(true);
        let finish_map_s = fin_start.elapsed().as_secs_f64();
        let (gba, _) = slam_rs::replay::GbaSummary::from_map(map.as_ref());
        let rows: Vec<(i64, [f64; 7])> = if let Some(map) = &map
            && resolution_wh.len() > 1
        {
            match map.reanchor(&published) {
                Ok(anchored) => published.iter().map(|&(t, _)| t).zip(anchored).collect(),
                Err(_) => published.clone(),
            }
        } else {
            published.clone()
        };
        (finish_map_s, gba, rows)
    };
    #[cfg(not(feature = "backend"))]
    let (finish_map_s, gba, final_rows) = (0.0_f64, None, published.clone());

    viz.final_trajectory(&final_rows);
    std::fs::write(out_csv, trajectory_csv(final_rows))
        .map_err(|e| format!("{}: {e}", out_csv.display()))?;

    let e2e_wall_s = wall_s + finish_map_s;
    let fps = processed as f64 / wall_s.max(1e-9);
    let e2e_fps = processed as f64 / e2e_wall_s.max(1e-9);
    let track_q = Quantiles::of(&track_ms_samples);
    let first_track_s = published
        .first()
        .zip(frame_t_ns.first())
        .map(|((t, _), t0)| (t - t0) as f64 / 1e9);
    set_catalog_status(|s| {
        s.state = CatalogState::Done;
        s.frames = processed;
        s.tracked = published.len();
        s.wall_s = wall_s;
        s.finish_map_s = finish_map_s;
        s.fps = fps;
        s.e2e_fps = e2e_fps;
        if let Some(q) = track_q {
            s.track_ms_p50 = q.p50;
            s.track_ms_p95 = q.p95;
        }
    });
    Ok(IosReplayReport {
        segment_id,
        lane: backend.name(),
        adapter,
        threads: threads.max(1),
        framesets,
        processed_frames: processed,
        tracked: published.len(),
        clip_duration_s,
        catalog_fetch_s: fetch_s,
        io_read_s: input.pixels.read_s(),
        setup_s,
        first_frame_t_ns: frame_t_ns.first().copied(),
        first_tracking_t_ns: published.first().map(|p| p.0),
        first_track_s,
        resets,
        wall_s,
        total_wall_s: setup_s + wall_s,
        fps,
        real_time_factor: if wall_s > 0.0 {
            clip_duration_s / wall_s
        } else {
            0.0
        },
        wall_ms_per_frameset: wall_s * 1e3 / processed.max(1) as f64,
        track_ms: track_q,
        frontend_ms: None,
        timing: empty_timing(backend, processed),
        pace_fps,
        finish_map_s,
        e2e_wall_s,
        e2e_fps,
        e2e_real_time_factor: if e2e_wall_s > 0.0 {
            clip_duration_s / e2e_wall_s
        } else {
            0.0
        },
        gba,
    })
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
    match Viz::serve(port, "slam-rs iPad") {
        Ok(viz) => {
            let _ = SERVER.set(viz);
            PORT.store(port, Ordering::Relaxed);
            port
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
pub extern "C" fn slam_ios_viewer_port() -> u16 {
    PORT.load(Ordering::Relaxed)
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
        })
    {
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
            run_dir,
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
        };
        let run = LiveRun::start(request)?;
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
pub unsafe extern "C" fn slam_live_push_video(t_ns: i64, sample: *const u8, len: usize) {
    if sample.is_null() {
        return;
    }
    if let Some(run) = live() {
        run.push_video(t_ns, unsafe { std::slice::from_raw_parts(sample, len) });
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
pub unsafe extern "C" fn slam_live_push_frame(
    t_ns: i64,
    plane: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    k: *const f64,
    arkit_world_from_camera: *const f32,
) -> bool {
    let Some(run) = live() else {
        return false;
    };
    if plane.is_null() || k.is_null() {
        return false;
    }
    let plane = unsafe { std::slice::from_raw_parts(plane, stride * height) };
    let k = unsafe { std::slice::from_raw_parts(k, 4) };
    let arkit = (!arkit_world_from_camera.is_null())
        .then(|| unsafe { std::ptr::read_unaligned(arkit_world_from_camera.cast::<[f32; 16]>()) });
    let k = Intrinsics {
        fx: k[0],
        fy: k[1],
        cx: k[2],
        cy: k[3],
    };
    match run.push_frame(t_ns, plane, (width, height, stride), k, arkit) {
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
