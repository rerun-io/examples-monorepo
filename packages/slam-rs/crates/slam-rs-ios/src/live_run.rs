//! One live run on the device's sensors: IMU and frames come in from the sensor threads, a worker thread tracks and
//! logs to the in-app viewer, and the UI polls [`LiveRun::status`].

use crate::live::{Drift, DriftReport, ImuFeed, ImuPairer, Intrinsics, arkit_position, calibration_json, specific_force_from_coremotion};
use crate::replay::FrameEvent;
use crate::viz::{CameraModel, Viz};
use nalgebra::{UnitQuaternion, Vector3};
use slam_rs::calib::Calibration;
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::live::SampleWindow;
use slam_rs::{BackendRequest, ImageView, Vio, VioStatus, select_backend};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long the worker waits for the IMU to cover a frame before it drops the frame (CoreMotion delivers in batches).
const IMU_WAIT: Duration = Duration::from_millis(200);
/// Drift and the readout are recomputed every this many frames (the alignment is O(frames so far)).
const READOUT_EVERY: u64 = 15;
/// Frames waiting for the worker.
const FRAME_QUEUE: usize = 3;
/// CoreMotion's raw sensors run at the 100 Hz the app asks for.
const IMU_RATE_HZ: f64 = 100.0;

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveRequest {
    pub config: PathBuf,
    pub run_dir: PathBuf,
    /// ARKit supplies the frames and its pose for each, compared with slam-rs's.
    pub arkit: bool,
    #[serde(default = "gpu")]
    pub backend: String,
    pub proxy_url: String,
}

fn gpu() -> String {
    "gpu".to_owned()
}

/// What the UI and the summary show.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LiveStatus {
    pub mode: &'static str,
    pub state: String,
    pub adapter: String,
    pub frames_in: u64,
    pub processed: u64,
    pub tracked: u64,
    pub dropped_busy: u64,
    pub dropped_imu: u64,
    pub resets: u64,
    pub fps: f64,
    pub track_ms_p50: f64,
    pub track_ms_p95: f64,
    pub seconds: f64,
    pub drift: Option<DriftReport>,
    pub error: Option<String>,
}

struct Frame {
    t_ns: i64,
    gray: Vec<u8>,
    width: usize,
    height: usize,
    k: Intrinsics,
    arkit: Option<[f32; 16]>,
}

/// Shared by the sensor threads (push_*), the UI (status) and the stop call, so every method takes `&self`.
pub struct LiveRun {
    imu: Arc<ImuFeed>,
    pairer: Mutex<ImuPairer>,
    frames: Mutex<Option<SyncSender<Frame>>>,
    status: Arc<Mutex<LiveStatus>>,
    frames_in: AtomicU64,
    dropped_busy: Arc<AtomicU64>,
    worker: Mutex<Option<std::thread::JoinHandle<serde_json::Value>>>,
}

impl LiveRun {
    pub fn start(request: LiveRequest) -> Result<Self, String> {
        let config_text = std::fs::read_to_string(&request.config).map_err(|e| format!("{}: {e}", request.config.display()))?;
        let config = VioConfig::from_json_str(&config_text).map_err(|e| format!("config: {e:?}"))?;
        std::fs::create_dir_all(&request.run_dir).map_err(|e| e.to_string())?;
        let name = request.run_dir.file_name().and_then(|n| n.to_str()).unwrap_or("live").to_owned();
        let viz = Viz::for_run(&request.proxy_url, &name, &request.run_dir.join("run.rrd"))?;
        let imu = Arc::new(ImuFeed::default());
        let status = Arc::new(Mutex::new(LiveStatus {
            mode: if request.arkit { "slam-rs + ARKit" } else { "slam-rs only" },
            state: "waiting for frames".to_owned(),
            ..LiveStatus::default()
        }));
        let dropped_busy = Arc::new(AtomicU64::new(0));
        // A short queue absorbs the tracker's occasional slow frame (bootstrap, keyframes); a frame that finds it full is
        // dropped, so latency stays under three frame periods.
        let (frames, rx) = sync_channel(FRAME_QUEUE);
        let worker = {
            let (imu, status, dropped_busy) = (imu.clone(), status.clone(), dropped_busy.clone());
            std::thread::Builder::new()
                .name("slam-live".to_owned())
                .spawn(move || {
                    let mut worker = Worker::new(config, request, viz, imu, status.clone(), dropped_busy);
                    let summary = worker.run(rx);
                    if let Err(error) = &summary {
                        lock(&status).error = Some(error.clone());
                        log::warn!("slam-rs live: {error}");
                    }
                    worker.finish()
                })
                .map_err(|e| e.to_string())?
        };
        Ok(Self {
            imu,
            pairer: Mutex::new(ImuPairer::default()),
            frames: Mutex::new(Some(frames)),
            status,
            frames_in: AtomicU64::new(0),
            dropped_busy,
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn push_gyro(&self, t_ns: i64, gyro: [f64; 3]) {
        let rows = lock(&self.pairer).push_gyro(t_ns, gyro);
        rows.into_iter().for_each(|row| self.imu.push(row));
    }

    /// `accel_g` as CoreMotion reports it.
    pub fn push_accel(&self, t_ns: i64, accel_g: [f64; 3]) {
        let rows = lock(&self.pairer).push_accel(t_ns, specific_force_from_coremotion(accel_g));
        rows.into_iter().for_each(|row| self.imu.push(row));
    }

    /// A sensor-resolution luma plane with its intrinsics; downscaled here, on the sensor thread, so the worker only
    /// tracks. Returns `false` when the worker was busy and the frame was dropped.
    pub fn push_frame(
        &self,
        t_ns: i64,
        plane: &[u8],
        (width, height, stride): (usize, usize, usize),
        k: Intrinsics,
        arkit: Option<[f32; 16]>,
    ) -> Result<bool, String> {
        self.frames_in.fetch_add(1, Ordering::Relaxed);
        let Some(sender) = lock(&self.frames).clone() else {
            return Ok(false);
        };
        let factor = crate::live::downscale_factor(width);
        let gray = crate::live::downscale_area(plane, width, height, stride, factor)?;
        let frame = Frame {
            t_ns,
            gray,
            width: width / factor,
            height: height / factor,
            k: k.downscaled(factor),
            arkit,
        };
        match sender.try_send(frame) {
            Ok(()) => Ok(true),
            Err(TrySendError::Full(_)) => {
                self.dropped_busy.fetch_add(1, Ordering::Relaxed);
                Ok(false)
            }
            Err(TrySendError::Disconnected(_)) => Ok(false),
        }
    }

    pub fn status(&self) -> LiveStatus {
        let mut status = lock(&self.status).clone();
        status.frames_in = self.frames_in.load(Ordering::Relaxed);
        status
    }

    /// Stop the run, wait for the worker and return its summary.
    pub fn stop(&self) -> serde_json::Value {
        lock(&self.frames).take();
        let worker = lock(&self.worker).take();
        let mut summary = worker
            .and_then(|worker| worker.join().ok())
            .unwrap_or_else(|| serde_json::json!({"error": "the live worker panicked"}));
        summary["frames_in"] = self.frames_in.load(Ordering::Relaxed).into();
        summary
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Worker {
    config: VioConfig,
    request: LiveRequest,
    viz: Viz,
    imu: Arc<ImuFeed>,
    status: Arc<Mutex<LiveStatus>>,
    dropped_busy: Arc<AtomicU64>,
    vio: Option<(Vio<f32>, Option<slam_rs::MonoRecovery>)>,
    drift: Drift,
    /// `(t_ns, slam-rs camera position, ARKit camera position)` for the files at stop.
    rows: Vec<(i64, Vector3<f64>, Option<Vector3<f64>>)>,
    track_ms: SampleWindow,
    started: Option<Instant>,
    counters: [u64; 4],
    /// The estimator has reported a pose since its last start or reset.
    tracked_in_world: bool,
}

impl Worker {
    fn new(
        config: VioConfig,
        request: LiveRequest,
        viz: Viz,
        imu: Arc<ImuFeed>,
        status: Arc<Mutex<LiveStatus>>,
        dropped_busy: Arc<AtomicU64>,
    ) -> Self {
        Self {
            config,
            request,
            viz,
            imu,
            status,
            dropped_busy,
            vio: None,
            drift: Drift::default(),
            rows: Vec::new(),
            track_ms: SampleWindow::new(600),
            started: None,
            counters: [0; 4],
            tracked_in_world: false,
        }
    }

    /// The estimator is built on the first frame: its intrinsics come with the frames.
    fn build(&mut self, frame: &Frame) -> Result<(), String> {
        let calib_text = calibration_json(frame.k, frame.width, frame.height, IMU_RATE_HZ);
        let _ = std::fs::write(self.request.run_dir.join("calib.json"), &calib_text);
        let calibration: Calibration<f64> = Calibration::from_json_str(&calib_text).map_err(|e| format!("calib: {e:?}"))?;
        let backend = select_backend(self.request.backend.parse::<BackendRequest>()?).map_err(|e| format!("backend: {e}"))?;
        let recovery = (self.config.vio_bootstrap == slam_rs::config::VioBootstrap::Inertial)
            .then(|| slam_rs::MonoRecovery::for_config(&self.config));
        let options = FrontendOptions {
            threads: 1,
            ..FrontendOptions::default()
        };
        let vio = Vio::with_backend(self.config.clone(), calibration, options, backend).map_err(|e| format!("Vio: {e}"))?;
        let t_i_c = vio.calibration().t_i_c[0];
        let q = t_i_c.rotation.quaternion();
        let t = t_i_c.translation;
        self.viz.camera(&CameraModel {
            focal: [frame.k.fx as f32, frame.k.fy as f32],
            center: [frame.k.cx as f32, frame.k.cy as f32],
            resolution: [frame.width as f32, frame.height as f32],
            imu_from_camera: ([t.x as f32, t.y as f32, t.z as f32], [q.i as f32, q.j as f32, q.k as f32, q.w as f32]),
        })?;
        lock(&self.status).adapter = crate::adapter_name(backend);
        self.vio = Some((vio, recovery));
        Ok(())
    }

    fn run(&mut self, frames: Receiver<Frame>) -> Result<(), String> {
        let mut index: u64 = 0;
        while let Ok(frame) = frames.recv() {
            if self.vio.is_none() {
                self.build(&frame)?;
                self.started = Some(Instant::now());
            }
            let worker_started = Instant::now();
            let Some((vio, recovery)) = self.vio.as_mut() else { break };
            let viz = &mut self.viz;
            let covered = self.imu.feed_through(frame.t_ns, IMU_WAIT, |row| {
                if let Some(r) = recovery.as_mut() {
                    r.push_imu(row.t_ns, row.gyro, row.accel);
                }
                if let Err(error) = vio.push_imu(row.t_ns, row.gyro, row.accel) {
                    log::warn!("slam-rs live: imu: {error}");
                }
                viz.set_time(row.t_ns);
                viz.imu(row.gyro, row.accel);
            });
            if !covered {
                self.counters[1] += 1;
                continue;
            }
            let view = ImageView {
                width: frame.width,
                height: frame.height,
                stride: frame.width,
                data: &frame.gray,
            };
            let call = Instant::now();
            let mut result = vio.track(frame.t_ns, &[view]).map_err(|e| format!("track: {e}"))?;
            let reset = recovery.as_mut().and_then(|r| r.inspect(&mut result)).is_some();
            if reset {
                vio.reset().map_err(|e| e.to_string())?;
            }
            let track_ms = call.elapsed().as_secs_f64() * 1e3;
            self.track_ms.push(track_ms);
            let camera_pose = result.pose.as_ref().map(|pose| {
                let p = pose.world_from_rig;
                let world_from_rig = nalgebra::Isometry3::from_parts(
                    nalgebra::Translation3::new(p[0], p[1], p[2]),
                    UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(p[6], p[3], p[4], p[5])),
                );
                let t_i_c = vio.calibration().t_i_c[0];
                (world_from_rig * nalgebra::Point3::from(Vector3::from(t_i_c.translation).cast::<f64>())).coords
            });
            let arkit = frame.arkit.as_ref().map(arkit_position);
            if reset {
                self.tracked_in_world = false;
                self.counters[2] += 1;
                self.drift.clear();
                self.viz.clear_trajectory();
            }
            if result.status == VioStatus::Tracking
                && let Some(camera) = camera_pose
            {
                self.tracked_in_world = true;
                self.counters[0] += 1;
                if let Some(a) = arkit {
                    self.drift.push(camera, a);
                }
                self.rows.push((result.t_ns, camera, arkit));
            }
            let event = FrameEvent {
                index: index as usize,
                t_ns: frame.t_ns,
                gray: &frame.gray,
                resolution: (frame.width, frame.height),
                world_from_rig: result.pose.as_ref().map(|pose| (result.t_ns, pose.world_from_rig)),
                track_ms,
                vio,
            };
            self.viz.frame(&event)?;
            self.counters[3] += 1;
            self.viz.scalar(&crate::viz::paths::stat("tracking"), if result.status == VioStatus::Tracking { 1.0 } else { 0.0 });
            // IMU wait + track + logging: above the frame period, frames start to drop.
            self.viz.scalar(&crate::viz::paths::stat("worker_ms"), worker_started.elapsed().as_secs_f64() * 1e3);
            index += 1;
            if index.is_multiple_of(READOUT_EVERY) {
                self.publish(Some(status_name(result.status, self.tracked_in_world)));
            }
        }
        Ok(())
    }

    fn publish(&mut self, state: Option<&str>) -> Option<DriftReport> {
        let report = self.drift.report();
        if let Some((drift, se3)) = &report {
            // ARKit's camera path in the slam-rs world: invert the slam-rs -> ARKit alignment.
            let inverse = se3.rotation.transpose();
            let points: Vec<[f32; 3]> = self
                .drift
                .arkit
                .iter()
                .map(|a| {
                    let p = inverse * (a - se3.translation);
                    [p.x as f32, p.y as f32, p.z as f32]
                })
                .collect();
            self.viz.arkit_trajectory(&points);
            self.viz.scalar(&crate::viz::paths::stat("drift_se3_rmse_m"), drift.se3_rmse_m);
            self.viz.scalar(&crate::viz::paths::stat("drift_now_m"), drift.se3_last_m);
        }
        let seconds = self.started.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let q = self.track_ms.percentiles([0.5, 0.95]);
        let mut status = lock(&self.status);
        if let Some(state) = state {
            state.clone_into(&mut status.state);
        }
        status.processed = self.counters[3];
        status.tracked = self.counters[0];
        status.dropped_imu = self.counters[1];
        status.resets = self.counters[2];
        status.dropped_busy = self.dropped_busy.load(Ordering::Relaxed);
        status.seconds = seconds;
        status.fps = if seconds > 0.0 { self.counters[3] as f64 / seconds } else { 0.0 };
        status.track_ms_p50 = q[0];
        status.track_ms_p95 = q[1];
        status.drift = report.map(|(drift, _)| drift);
        self.viz.scalar(&crate::viz::paths::stat("fps"), status.fps);
        self.viz.readout(&readout(&status));
        status.drift
    }

    fn finish(mut self) -> serde_json::Value {
        let drift = self.publish(Some("stopped"));
        let status = lock(&self.status).clone();
        let mut csv = String::from("#t_ns,slam_x,slam_y,slam_z,arkit_x,arkit_y,arkit_z\n");
        for (t, s, a) in &self.rows {
            let a = a.map_or("nan,nan,nan".to_owned(), |a| format!("{},{},{}", a.x, a.y, a.z));
            csv.push_str(&format!("{t},{},{},{},{a}\n", s.x, s.y, s.z));
        }
        let _ = std::fs::write(self.request.run_dir.join("camera_positions.csv"), csv);
        let summary = serde_json::json!({"status": status, "drift": drift});
        let _ = std::fs::write(self.request.run_dir.join("summary.json"), summary.to_string());
        self.viz.summary(&format!("SLAMIOS live {}", serde_json::to_string(&status).unwrap_or_default()));
        summary
    }
}

/// Until the first pose of a world, the one-camera inertial start only buffers (and reports `NoVisualFeatures`): it
/// needs motion to see the scale, so a still device waits there by design.
fn status_name(status: VioStatus, tracked_in_world: bool) -> &'static str {
    match status {
        VioStatus::Tracking => "tracking",
        VioStatus::NeedMoreImu => "waiting for IMU",
        VioStatus::Buffered | VioStatus::NoVisualFeatures if !tracked_in_world => "initializing - move the iPad",
        VioStatus::Buffered => "initializing",
        VioStatus::NoVisualFeatures => "no features",
    }
}

/// Before the first tracked frame the percentiles are NaN.
fn ms(value: f64) -> String {
    if value.is_finite() { format!("{value:.2}") } else { "-".to_owned() }
}

/// The markdown of the viewer's readout panel.
pub fn readout(status: &LiveStatus) -> String {
    let mut text = format!(
        "| {} | {} |\n|---|---|\n| adapter | {} |\n| frames | {} processed, {} tracked ({:.0} %), {} dropped busy, {} waiting for IMU |\n| speed | {:.1} fps, track {} / {} ms (p50 / p95) |\n| resets | {} |\n",
        status.mode,
        status.state,
        status.adapter,
        status.processed,
        status.tracked,
        100.0 * status.tracked as f64 / status.processed.max(1) as f64,
        status.dropped_busy,
        status.dropped_imu,
        status.fps,
        ms(status.track_ms_p50),
        ms(status.track_ms_p95),
        status.resets,
    );
    if let Some(d) = &status.drift {
        text.push_str(&format!(
            "| drift vs ARKit | SE(3) RMSE {:.3} m, now {:.3} m; Sim(3) RMSE {:.3} m, scale {:.3} |\n| ARKit path | {:.2} m over {} frames |\n",
            d.se3_rmse_m, d.se3_last_m, d.sim3_rmse_m, d.sim3_scale, d.arkit_path_m, d.pairs
        ));
    }
    text
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_readout_names_the_mode_and_shows_drift_only_with_arkit() {
        let mut status = LiveStatus {
            track_ms_p50: f64::NAN,
            track_ms_p95: f64::NAN,
            mode: "slam-rs only",
            state: "tracking".into(),
            processed: 10,
            tracked: 5,
            ..LiveStatus::default()
        };
        let text = readout(&status);
        assert!(text.starts_with("| slam-rs only | tracking |") && text.contains("(50 %)"), "{text}");
        assert!(!text.contains("drift vs ARKit"));
        assert!(text.contains("track - / - ms"), "{text}");
        status.drift = Some(DriftReport {
            pairs: 3,
            se3_rmse_m: 0.012,
            ..DriftReport::default()
        });
        assert!(readout(&status).contains("SE(3) RMSE 0.012 m"));
    }

    #[test]
    fn a_still_start_asks_for_motion_and_later_losses_say_no_features() {
        assert_eq!(status_name(VioStatus::NoVisualFeatures, false), "initializing - move the iPad");
        assert_eq!(status_name(VioStatus::Buffered, false), "initializing - move the iPad");
        assert_eq!(status_name(VioStatus::NoVisualFeatures, true), "no features");
        assert_eq!(status_name(VioStatus::Tracking, true), "tracking");
    }

    #[test]
    fn a_request_needs_the_mode_and_the_paths() {
        let request: LiveRequest = serde_json::from_str(
            r#"{"config": "/c.json", "run_dir": "/r", "arkit": true, "proxy_url": "rerun+http://127.0.0.1:9877/proxy"}"#,
        )
        .unwrap();
        assert!(request.arkit);
        assert_eq!(request.backend, "gpu");
        assert!(serde_json::from_str::<LiveRequest>(r#"{"config": "/c", "run_dir": "/r"}"#).is_err());
    }
}
