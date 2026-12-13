//! SlamViewer: the replay inside the native Rerun viewer app. `main.m` calls [`slam_ios_start_viewer`] before it hands
//! the main thread to the viewer (`rerun_ios_main`), which opens `--url rerun+http://127.0.0.1:<port>/proxy`.

use crate::replay::{self, ReplayRequest};
use crate::viz::{CameraModel, Viz};
use crate::{PROGRESS, clip, stream};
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

fn run(args: &ViewerArgs, viz: &mut Viz) -> Result<serde_json::Value, String> {
    let documents = PathBuf::from(std::env::var_os("HOME").ok_or("no HOME")?).join("Documents");
    let bundle = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .parent()
        .map(Path::to_path_buf)
        .ok_or("no bundle")?;
    let config = [
        documents.join("mono_phone_config.json"),
        bundle.join("mono_phone_config.json"),
    ]
    .into_iter()
    .find(|p| p.exists())
    .ok_or("mono_phone_config.json is neither in Documents nor in the app bundle")?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let source = if args.stream.is_some() { "-stream" } else { "" };
    let run_dir = documents.join("runs").join(format!(
        "{}-{}{source}-viewer-{stamp}",
        args.clip, args.backend
    ));
    std::fs::create_dir_all(&run_dir).map_err(|e| e.to_string())?;
    eprintln!(
        "SLAMIOS viewer run_dir={}",
        run_dir.file_name().and_then(|n| n.to_str()).unwrap_or("?")
    );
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

/// Parse the process's arguments, start serving on `127.0.0.1:<port>` and run the replay on a thread. Returns the
/// port, or 0 when the arguments or the server failed (the viewer then starts empty).
#[unsafe(no_mangle)]
pub extern "C" fn slam_ios_start_viewer() -> u16 {
    crate::init_logger();
    let all: Vec<String> = std::env::args().skip(1).collect();
    let args = match ViewerArgs::parse(&all) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("SLAMIOS error {error}");
            return 0;
        }
    };
    let viz = match Viz::serve(
        args.port,
        &format!("slam-rs {} {}", args.clip, args.backend),
    ) {
        Ok(viz) => viz,
        Err(error) => {
            eprintln!("SLAMIOS error {error}");
            return 0;
        }
    };
    let port = args.port;
    std::thread::spawn(move || {
        let mut viz = viz;
        match run(&args, &mut viz) {
            Ok(summary) => {
                let line = replay::summary_line(&summary);
                eprintln!("{line}");
                viz.summary(&line);
            }
            Err(error) => {
                eprintln!("SLAMIOS error {error}");
                viz.summary(&format!("error: {error}"));
            }
        }
    });
    port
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
