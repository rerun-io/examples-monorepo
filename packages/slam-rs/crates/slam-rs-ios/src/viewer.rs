//! SlamViewer C ABI: hosts the in-app Rerun gRPC server and drives both modes:
//! 1. Live mode (rear wide camera + CoreMotion 100 Hz, alone or beside ARKit)
//! 2. Direct `rerun+http` Catalog streaming mode (EuRoC stereo, ARKitScenes mono, or any `exoego:v2` segment)
//!
//! Both modes stream live into the in-app viewer and optionally to an external Rerun viewer URL.

use crate::defaults;
use crate::live::Intrinsics;
use crate::live_run::{LiveRequest, LiveRun};
use crate::viz::{CameraModel, FrameEvent, Viz};
use crate::{IosReplayReport, PROGRESS, c_str_to_string, into_c_string};
use rerun::RecordingStream;
use slam_rs::config::VioConfig;
use slam_rs::replay::{ReplayInput, ReplayOptions, read_text, run_replay, trajectory_csv};
use slam_rs::{Backend, BackendRequest, select_backend};
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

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
    input: ReplayInput,
    config_file: &Path,
    backend_str: &str,
    threads: usize,
    pace_fps: Option<f64>,
    fetch_s: f64,
    viz: &mut Viz,
    out_csv: &Path,
) -> Result<IosReplayReport, String> {
    let config =
        VioConfig::from_json_str(&read_text(config_file)?).map_err(|e| format!("config: {e:?}"))?;
    let backend_req: BackendRequest = backend_str.parse()?;
    let backend: Backend =
        select_backend(backend_req).map_err(|e| format!("--backend {backend_str}: {e}"))?;
    let adapter = crate::adapter_name(backend);
    let video_track = input.video_tracks.first().cloned();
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
    viz.camera(&camera_model, video_track.as_ref().map(|v| v.codec))?;

    let framesets = input.clip.framesets;
    let cam0_res = input.clip.resolution_wh[0];
    let cam0_len = cam0_res.0 * cam0_res.1;
    let track_scale = video_track.as_ref().map_or(1.0, |v| v.downscale as f32);
    let imu_for_viz: Vec<(i64, [f64; 3], [f64; 3])> = input
        .imu
        .iter()
        .map(|r| (r.t_ns, r.gyro, r.accel))
        .collect();

    set_catalog_status(|s| {
        s.state = CatalogState::Running;
        s.adapter = adapter.to_owned();
        s.framesets = framesets;
        s.fetch_s = fetch_s;
    });

    PROGRESS.clear();
    let started = Instant::now();
    let mut imu_cursor = 0usize;
    let mut video_cursor = 0usize;
    let mut log_error: Option<String> = None;
    let threads = threads.max(1);

    let mut run = run_replay(
        input,
        config,
        ReplayOptions {
            backend,
            threads,
            pace_fps,
            ..ReplayOptions::default()
        },
        Some(&PROGRESS.stop),
        |step| {
            PROGRESS.frames.store(step.frames, Ordering::Relaxed);
            PROGRESS.tracked.store(step.tracked, Ordering::Relaxed);
            PROGRESS
                .last_track_us
                .store((step.track_ms * 1e3) as u64, Ordering::Relaxed);

            let mut logged_imu = false;
            while imu_cursor < imu_for_viz.len() && imu_for_viz[imu_cursor].0 <= step.t_ns {
                if !logged_imu {
                    let (t, gyro, accel) = imu_for_viz[imu_cursor];
                    viz.imu(t, gyro, accel);
                    logged_imu = true;
                }
                imu_cursor += 1;
            }
            if let Some(track) = &video_track {
                while video_cursor < track.packets.len()
                    && track.packets[video_cursor].t_ns <= step.t_ns
                {
                    let pkt = &track.packets[video_cursor];
                    if let Err(err) = viz.video_sample(pkt.t_ns, &pkt.data, pkt.is_keyframe) {
                        log_error = Some(err);
                        PROGRESS.stop.store(true, Ordering::Relaxed);
                        return;
                    }
                    video_cursor += 1;
                }
            }
            if let Err(err) = viz.frame(&FrameEvent {
                index: step.frame,
                t_ns: step.t_ns,
                resolution: cam0_res,
                gray: &step.frameset[..cam0_len],
                track_ms: step.track_ms,
                world_from_rig: step.pose,
                vio: step.vio,
                has_video: video_track.is_some(),
                track_scale,
            }) {
                log_error = Some(err);
                PROGRESS.stop.store(true, Ordering::Relaxed);
                return;
            }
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
        },
    )?;
    if let Some(err) = log_error {
        return Err(err);
    }

    set_catalog_status(|s| s.state = CatalogState::FinishingMap);
    let finished = run.finish(true)?;
    let final_rows: Vec<(i64, [f64; 7])> = run
        .published
        .iter()
        .map(|&(t_ns, _)| t_ns)
        .zip(finished.final_poses.iter().copied())
        .collect();
    viz.final_trajectory(&final_rows);
    std::fs::write(out_csv, trajectory_csv(final_rows))
        .map_err(|e| format!("{}: {e}", out_csv.display()))?;

    let report = IosReplayReport::from_run(&run, &finished, backend, threads, fetch_s, pace_fps);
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
    unsafe {
        slam_live_push_frame_nv12(
            t_ns,
            plane,
            width,
            height,
            stride,
            std::ptr::null(),
            0,
            k,
            arkit_world_from_camera,
        )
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
    if plane.is_null() || k.is_null() {
        return false;
    }
    let plane = unsafe { std::slice::from_raw_parts(plane, stride * height) };
    let uv = (!uv_plane.is_null() && uv_stride > 0 && height >= 2).then(|| {
        let uv_slice = unsafe { std::slice::from_raw_parts(uv_plane, uv_stride * (height / 2)) };
        (uv_slice, uv_stride)
    });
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
