//! SlamViewer: the replay inside the native Rerun viewer app. `main.m` calls [`slam_ios_start_viewer`] before it hands
//! the main thread to the viewer (`rerun_ios_main`), which opens `--url rerun+http://127.0.0.1:<port>/proxy`.

use crate::replay::{self, ReplayRequest};
use crate::viz::{CameraModel, Viz};
use crate::live::Intrinsics;
use crate::live_run::{LiveRequest, LiveRun};
use crate::{PROGRESS, clip, stream};
use std::ffi::{CStr, CString, c_char};
use std::sync::Arc;
use std::path::{Path, PathBuf};

/// The SLAM arguments among the process's (the viewer's own `--url`, `--hide-panels`, ... are skipped).
#[derive(Debug, Clone, PartialEq)]
pub struct ViewerArgs {
    pub clip: String,
    pub stream: Option<String>,
    pub backend: String,
    pub threads: usize,
    pub pace_fps: Option<f64>,
    pub port: u16,
}

impl ViewerArgs {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut out = Self {
            clip: "41126458".to_owned(),
            stream: None,
            backend: "gpu".to_owned(),
            threads: 1,
            pace_fps: Some(60.0),
            port: 9877,
        };
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            let mut value = || {
                i += 1;
                args.get(i)
                    .cloned()
                    .ok_or_else(|| format!("{flag} needs a value"))
            };
            match flag {
                "-clip" => out.clip = value()?,
                // The viewer opens any flag value that looks like a URL, so `host:port` without the scheme is
                // accepted too (and keeps the viewer from fetching the proxy root as a recording).
                "-stream" => {
                    let v = value()?;
                    out.stream = Some(if v.contains("://") {
                        v
                    } else {
                        format!("http://{v}")
                    });
                }
                "-backend" => out.backend = value()?,
                "-threads" => {
                    out.threads = value()?.parse().map_err(|_| "bad -threads".to_owned())?
                }
                "-pace" => {
                    let v = value()?;
                    out.pace_fps = if v == "max" {
                        None
                    } else {
                        Some(v.parse().map_err(|_| format!("bad -pace {v}"))?)
                    };
                }
                "-viewer_port" => {
                    out.port = value()?
                        .parse()
                        .map_err(|_| "bad -viewer_port".to_owned())?
                }
                _ => {}
            }
            i += 1;
        }
        Ok(out)
    }

    fn request(&self, documents: &Path, config: PathBuf, run_dir: &Path) -> ReplayRequest {
        let (clip_dir, segment) = match &self.stream {
            Some(_) => (None, Some(self.clip.clone())),
            None => (Some(documents.join("clips").join(&self.clip)), None),
        };
        ReplayRequest {
            clip_dir,
            stream_url: self.stream.clone(),
            segment,
            config,
            backend: self.backend.clone(),
            threads: self.threads,
            max_frames: None,
            pace_fps: self.pace_fps,
            out_csv: Some(run_dir.join("poses.csv")),
        }
    }
}

fn run(args: &ViewerArgs, viz: &mut Viz, run_dir: &Path) -> Result<serde_json::Value, String> {
    let documents = documents()?;
    let config = config_path()?;
    let run_dir = run_dir.to_path_buf();
    let request = args.request(&documents, config, &run_dir);
    let summary = match (&request.clip_dir, &request.stream_url, &request.segment) {
        (Some(dir), None, _) => {
            let input = replay::load_dir(dir, &request)?;
            viz.camera(&CameraModel::from_calib_json(&input.calibration_json)?)?;
            replay::replay(input, &request, &PROGRESS, |event| viz.frame(event))?
        }
        (None, Some(url), Some(segment)) => {
            let input = stream::load(url, segment, clip::read_text(&request.config)?)?;
            viz.camera(&CameraModel::from_calib_json(&input.calibration_json)?)?;
            replay::replay(input, &request, &PROGRESS, |event| viz.frame(event))?
        }
        _ => return Err("viewer: no clip".to_owned()),
    };
    let _ = std::fs::write(
        run_dir.join("result.json"),
        serde_json::json!({ "ok": summary }).to_string(),
    );
    Ok(summary)
}

/// The in-app gRPC server: started once, kept for the life of the app. Each run logs its own recording into it.
static SERVER: std::sync::OnceLock<Viz> = std::sync::OnceLock::new();
static PORT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);
static LIVE: std::sync::RwLock<Option<Arc<LiveRun>>> = std::sync::RwLock::new(None);

fn proxy_url() -> String {
    format!("rerun+http://127.0.0.1:{}/proxy", PORT.load(std::sync::atomic::Ordering::Relaxed))
}

fn documents() -> Result<PathBuf, String> {
    Ok(PathBuf::from(std::env::var_os("HOME").ok_or("no HOME")?).join("Documents"))
}

fn config_path() -> Result<PathBuf, String> {
    let bundle = std::env::current_exe().map_err(|e| e.to_string())?.parent().map(Path::to_path_buf).ok_or("no bundle")?;
    [documents()?.join("mono_phone_config.json"), bundle.join("mono_phone_config.json")]
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| "mono_phone_config.json is neither in Documents nor in the app bundle".to_owned())
}

fn stamp() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn c_json(value: &serde_json::Value) -> *mut c_char {
    CString::new(value.to_string()).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Start the in-app gRPC server on the `-viewer_port` of the process's arguments (default 9877). Returns the port,
/// or 0 when the server failed (the viewer then starts empty).
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_start_viewer() -> u16 {
    crate::init_logger();
    let all: Vec<String> = std::env::args().skip(1).collect();
    let port = ViewerArgs::parse(&all).map_or(9877, |args| args.port);
    match Viz::serve(port, "slam-rs iPad") {
        Ok(viz) => {
            let _ = SERVER.set(viz);
            PORT.store(port, std::sync::atomic::Ordering::Relaxed);
            port
        }
        Err(error) => {
            eprintln!("SLAMIOS error {error}");
            0
        }
    }
}

/// Replay the clip the process's arguments name (default: Documents/clips/41126458, GPU, 60 fps) as a new recording.
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_viewer_replay() -> bool {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let Ok(args) = ViewerArgs::parse(&all) else {
        return false;
    };
    std::thread::spawn(move || {
        let outcome = (|| -> Result<(Viz, serde_json::Value), String> {
            let source = if args.stream.is_some() { "-stream" } else { "" };
            let run_dir = documents()?.join("runs").join(format!("{}-{}{source}-viewer-{}", args.clip, args.backend, stamp()));
            std::fs::create_dir_all(&run_dir).map_err(|e| e.to_string())?;
            let name = run_dir.file_name().and_then(|n| n.to_str()).unwrap_or("replay").to_owned();
            crate::logtee::set_run_log(Some(&run_dir.join("log.txt")));
            eprintln!("SLAMIOS viewer run_dir={name}");
            let mut viz = Viz::for_run(&proxy_url(), &name, &run_dir.join("run.rrd"))?;
            let summary = run(&args, &mut viz, &run_dir)?;
            Ok((viz, summary))
        })();
        match outcome {
            Ok((viz, summary)) => {
                let line = replay::summary_line(&summary);
                eprintln!("{line}");
                viz.readout(&format!("| replay | done |\n|---|---|\n| summary | {} |", line.trim_start_matches("SLAMIOS ")));
                viz.summary(&line);
            }
            Err(error) => eprintln!("SLAMIOS error {error}"),
        }
        crate::logtee::set_run_log(None);
    });
    true
}

/// Copy stderr into `Documents/logs/app-<stamp>.log` and each run's `log.txt` (`logtee`). Call first in `main`.
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_log_start() {
    if let Ok(documents) = documents() {
        let path = documents.join("logs").join(format!("app-{}.log", stamp()));
        if let Err(error) = crate::logtee::start(&path) {
            eprintln!("SLAMIOS error log tee: {error}");
        }
    }
}

/// The in-app server's port (the viewer reconnects to it after a layout switch).
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_viewer_port() -> u16 {
    PORT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The quarter turns that make the camera image upright, from CoreMotion's accelerometer (g, its own sign) at Start.
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_quarter_turns(x: f64, y: f64, z: f64) -> u8 {
    crate::orientation::quarter_turns_from_gravity(crate::live::specific_force_from_coremotion([x, y, z]))
}

/// Start a live run: `{"arkit": bool, "start_ns": <system uptime, ns>, "quarter_turns": 0-3}`. The run is a dataforge segment in
/// `Documents/runs/<sequence>/` (one `.rrd` per layer, `log.txt`). Returns `{"ok": "<sequence>"}` or `{"error": ...}`.
/// Free with `slam_ios_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_live_start(request_json: *const c_char) -> *mut c_char {
    let text = if request_json.is_null() { String::new() } else { unsafe { CStr::from_ptr(request_json) }.to_string_lossy().into_owned() };
    let outcome = (|| -> Result<String, String> {
        let options: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("request: {e}"))?;
        let arkit = options["arkit"].as_bool().unwrap_or(false);
        let start_ns = options["start_ns"].as_i64().ok_or("request: start_ns (system uptime, ns) is required")?;
        let sequence = format!("live-{}-{}", if arkit { "arkit" } else { "slam" }, stamp());
        let run_dir = documents()?.join("runs").join(&sequence);
        std::fs::create_dir_all(&run_dir).map_err(|e| e.to_string())?;
        crate::logtee::set_run_log(Some(&run_dir.join("log.txt")));
        eprintln!("SLAMIOS live start run_dir={sequence} recording_id={}", crate::layers::recording_id(&sequence));
        let request = LiveRequest {
            config: config_path()?,
            run_dir,
            arkit,
            backend: options["backend"].as_str().unwrap_or("gpu").to_owned(),
            proxy_url: Some(proxy_url()),
            start_ns,
            quarter_turns: options["quarter_turns"].as_u64().unwrap_or(0) as u8 % 4,
        };
        let run = LiveRun::start(request)?;
        let mut live = LIVE.write().unwrap_or_else(|p| p.into_inner());
        if let Some(previous) = live.take() {
            previous.stop();
        }
        *live = Some(Arc::new(run));
        Ok(sequence)
    })();
    match outcome {
        Ok(sequence) => c_json(&serde_json::json!({ "ok": sequence })),
        Err(error) => {
            eprintln!("SLAMIOS error {error}");
            crate::logtee::set_run_log(None);
            c_json(&serde_json::json!({ "error": error }))
        }
    }
}

/// One encoded access unit of the camera (Annex B, H.264, parameter sets on keyframes) at its frame's uptime, ns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn slam_live_push_video(t_ns: i64, sample: *const u8, len: usize) {
    if sample.is_null() {
        return;
    }
    if let Some(run) = live() {
        run.push_video(t_ns, unsafe { std::slice::from_raw_parts(sample, len) });
    }
}

fn live() -> Option<Arc<LiveRun>> {
    LIVE.read().unwrap_or_else(|p| p.into_inner()).clone()
}

#[unsafe(no_mangle)]
pub extern "C" fn slam_live_push_gyro(t_ns: i64, x: f64, y: f64, z: f64) {
    if let Some(run) = live() {
        run.push_gyro(t_ns, [x, y, z]);
    }
}

/// CoreMotion's accelerometer in g, its own sign.
#[unsafe(no_mangle)]
pub extern "C" fn slam_live_push_accel(t_ns: i64, x: f64, y: f64, z: f64) {
    if let Some(run) = live() {
        run.push_accel(t_ns, [x, y, z]);
    }
}

/// One frame's luma plane (`stride * height` bytes) with its intrinsics at that resolution and, with ARKit, ARKit's
/// world_from_camera (16 column-major floats; null without ARKit). Returns whether the frame went to the tracker.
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
    let Some(run) = live() else { return false };
    if plane.is_null() || k.is_null() {
        return false;
    }
    let plane = unsafe { std::slice::from_raw_parts(plane, stride * height) };
    let k = unsafe { std::slice::from_raw_parts(k, 4) };
    let arkit = (!arkit_world_from_camera.is_null())
        .then(|| unsafe { std::ptr::read_unaligned(arkit_world_from_camera.cast::<[f32; 16]>()) });
    let k = Intrinsics { fx: k[0], fy: k[1], cx: k[2], cy: k[3] };
    match run.push_frame(t_ns, plane, (width, height, stride), k, arkit) {
        Ok(accepted) => accepted,
        Err(error) => {
            log::warn!("slam-rs live: {error}");
            false
        }
    }
}

/// The live run's status as JSON (`{}` without a run). Free with `slam_ios_free`.
#[unsafe(no_mangle)]
pub extern "C" fn slam_live_status() -> *mut c_char {
    let value = live().map_or(serde_json::json!({}), |run| serde_json::to_value(run.status()).unwrap_or_default());
    c_json(&value)
}

/// Stop the live run; its summary as JSON. Free with `slam_ios_free`.
#[unsafe(no_mangle)]
pub extern "C" fn slam_live_stop() -> *mut c_char {
    let run = LIVE.write().unwrap_or_else(|p| p.into_inner()).take();
    let summary = run.map_or(serde_json::json!({"error": "no live run"}), |run| run.stop());
    eprintln!("SLAMIOS live stop {summary}");
    crate::logtee::set_run_log(None);
    c_json(&summary)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn viewer_flags_are_skipped_and_slam_flags_read() {
        let args = ViewerArgs::parse(&strings(&[
            "--url",
            "rerun+http://127.0.0.1:9877/proxy",
            "-clip",
            "euroc",
            "-stream",
            "http://h:8790",
            "-backend",
            "cpu",
            "-pace",
            "max",
            "--hide-panels",
        ]))
        .unwrap();
        assert_eq!(args.clip, "euroc");
        assert_eq!(args.stream.as_deref(), Some("http://h:8790"));
        assert_eq!(args.backend, "cpu");
        assert_eq!(args.pace_fps, None);
        assert_eq!(args.port, 9877);
        let bare = ViewerArgs::parse(&strings(&["-stream", "h:8790"])).unwrap();
        assert_eq!(bare.stream.as_deref(), Some("http://h:8790"));
    }

    #[test]
    fn defaults_are_the_realtime_gpu_demo() {
        let args = ViewerArgs::parse(&[]).unwrap();
        assert_eq!((args.backend.as_str(), args.pace_fps), ("gpu", Some(60.0)));
        assert!(ViewerArgs::parse(&strings(&["-pace", "fast"])).is_err());
        assert!(ViewerArgs::parse(&strings(&["-clip"])).is_err());
    }

    #[test]
    fn a_streamed_request_names_the_segment_not_a_folder() {
        let args =
            ViewerArgs::parse(&strings(&["-stream", "http://h:1", "-clip", "41126458"])).unwrap();
        let request = args.request(
            Path::new("/docs"),
            PathBuf::from("/c.json"),
            Path::new("/run"),
        );
        assert!(request.clip_dir.is_none());
        assert_eq!(request.segment.as_deref(), Some("41126458"));
        let local = ViewerArgs::parse(&strings(&["-clip", "x"]))
            .unwrap()
            .request(Path::new("/docs"), PathBuf::from("/c"), Path::new("/r"));
        assert_eq!(local.clip_dir.as_deref(), Some(Path::new("/docs/clips/x")));
    }
}
