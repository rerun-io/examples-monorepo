//! One live run on the device's sensors: IMU, frames and the hardware encoder's video come in from the sensor threads
//! and go to the run's dataforge layers (`layers`); a worker thread tracks and writes the `slam_rs` result layer; the UI
//! polls [`LiveRun::status`].

use crate::layers::{ImuNoise, Layers, integer, number, text};
use crate::live::{Drift, DriftReport, ImuFeed, ImuPairer, Intrinsics, calibration_json, specific_force_from_coremotion};
use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion, Vector3};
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
/// Drift, the status and the static path are refreshed every this many frames (the alignment is O(frames so far)).
const PUBLISH_EVERY: u64 = 15;
/// Frames waiting for the worker.
const FRAME_QUEUE: usize = 3;
/// CoreMotion's raw sensors run at the 100 Hz the app asks for.
const IMU_RATE_HZ: f64 = 100.0;

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveRequest {
    pub config: PathBuf,
    /// The segment's folder; its name is the sequence of the recording id.
    pub run_dir: PathBuf,
    /// ARKit supplies the frames and its pose for each, compared with slam-rs's.
    pub arkit: bool,
    #[serde(default = "gpu")]
    pub backend: String,
    /// The in-app server the viewer shows; None writes the layer files only.
    #[serde(default)]
    pub proxy_url: Option<String>,
    /// System uptime at the start, ns: `video_time` 0.
    pub start_ns: i64,
    /// Quarter turns counter-clockwise that make the image upright (`orientation::quarter_turns_from_gravity` at Start):
    /// the recording is turned by it, live tracking is not.
    #[serde(default)]
    pub quarter_turns: u8,
}

fn gpu() -> String {
    "gpu".to_owned()
}

/// What the UI shows.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LiveStatus {
    pub mode: &'static str,
    /// How the run is held and recorded (`orientation::describe`).
    pub orientation: &'static str,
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
    /// ARKit's camera position in the base's z-up world.
    arkit: Option<Vector3<f64>>,
}

/// Shared by the sensor threads (push_*), the UI (status) and the stop call, so every method takes `&self`.
pub struct LiveRun {
    layers: Arc<Layers>,
    imu: Arc<ImuFeed>,
    pairer: Mutex<ImuPairer>,
    frames: Mutex<Option<SyncSender<Frame>>>,
    status: Arc<Mutex<LiveStatus>>,
    frames_in: AtomicU64,
    dropped_busy: Arc<AtomicU64>,
    arkit_last: Mutex<Option<Vector3<f64>>>,
    /// The first frame's K and the largest change from it so far, percent (`live::k_spread_pct`).
    k_spread: Arc<Mutex<(Option<[f64; 4]>, f64)>>,
    worker: Mutex<Option<std::thread::JoinHandle<serde_json::Value>>>,
}

fn noise() -> ImuNoise {
    ImuNoise {
        rate_hz: IMU_RATE_HZ,
        gyro: crate::live::GYRO_NOISE,
        accel: crate::live::ACCEL_NOISE,
        gyro_bias: crate::live::GYRO_BIAS,
        accel_bias: crate::live::ACCEL_BIAS,
    }
}

impl LiveRun {
    pub fn start(request: LiveRequest) -> Result<Self, String> {
        let config_text = std::fs::read_to_string(&request.config).map_err(|e| format!("{}: {e}", request.config.display()))?;
        let config = VioConfig::from_json_str(&config_text).map_err(|e| format!("config: {e:?}"))?;
        let sequence = request.run_dir.file_name().and_then(|n| n.to_str()).unwrap_or("live").to_owned();
        let mode = if request.arkit { "slam-rs + ARKit" } else { "slam-rs only" };
        let layers = Arc::new(Layers::open(request.proxy_url.as_deref(), &request.run_dir, &sequence, request.start_ns, request.quarter_turns)?);
        layers.statics(&noise(), mode)?;
        let imu = Arc::new(ImuFeed::default());
        let status = Arc::new(Mutex::new(LiveStatus {
            mode,
            orientation: crate::orientation::describe(request.quarter_turns),
            state: "waiting for frames".to_owned(),
            ..LiveStatus::default()
        }));
        let dropped_busy = Arc::new(AtomicU64::new(0));
        let k_spread = Arc::new(Mutex::new((None, 0.0)));
        // A short queue absorbs the tracker's occasional slow frame (bootstrap, keyframes); a frame that finds it full is
        // dropped, so latency stays under three frame periods.
        let (frames, rx) = sync_channel(FRAME_QUEUE);
        let worker = {
            let (imu, status, dropped_busy, layers, k_spread) =
                (imu.clone(), status.clone(), dropped_busy.clone(), layers.clone(), k_spread.clone());
            std::thread::Builder::new()
                .name("slam-live".to_owned())
                .spawn(move || {
                    let mut worker = Worker::new(config, request, layers, imu, status.clone(), dropped_busy, k_spread);
                    if let Err(error) = worker.run(rx) {
                        lock(&status).error = Some(error.clone());
                        log::warn!("slam-rs live: {error}");
                    }
                    worker.finish()
                })
                .map_err(|e| e.to_string())?
        };
        Ok(Self {
            layers,
            imu,
            pairer: Mutex::new(ImuPairer::default()),
            frames: Mutex::new(Some(frames)),
            status,
            frames_in: AtomicU64::new(0),
            dropped_busy,
            arkit_last: Mutex::new(None),
            k_spread,
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn push_gyro(&self, t_ns: i64, gyro: [f64; 3]) {
        self.layers.imu(false, t_ns, gyro);
        let rows = lock(&self.pairer).push_gyro(t_ns, gyro);
        rows.into_iter().for_each(|row| self.imu.push(row));
    }

    /// `accel_g` as CoreMotion reports it.
    pub fn push_accel(&self, t_ns: i64, accel_g: [f64; 3]) {
        let accel = specific_force_from_coremotion(accel_g);
        self.layers.imu(true, t_ns, accel);
        let rows = lock(&self.pairer).push_accel(t_ns, accel);
        rows.into_iter().for_each(|row| self.imu.push(row));
    }

    /// One encoded access unit of the camera (Annex B), in frame order.
    pub fn push_video(&self, t_ns: i64, sample: &[u8]) {
        self.layers.video_sample(t_ns, sample);
    }

    /// A sensor-resolution luma plane with its intrinsics. Every frame goes to the base layer (K, ARKit's pose); the
    /// downscaled copy goes to the worker unless it is busy. Returns whether the worker took the frame.
    pub fn push_frame(
        &self,
        t_ns: i64,
        plane: &[u8],
        (width, height, stride): (usize, usize, usize),
        k: Intrinsics,
        arkit: Option<[f32; 16]>,
    ) -> Result<bool, String> {
        self.frames_in.fetch_add(1, Ordering::Relaxed);
        {
            let mut spread = lock(&self.k_spread);
            let first = *spread.0.get_or_insert([k.fx, k.fy, k.cx, k.cy]);
            spread.1 = spread.1.max(crate::live::k_spread_pct(&first, &[k.fx, k.fy, k.cx, k.cy]));
        }
        let pose = self.layers.frame(t_ns, [k.fx, k.fy, k.cx, k.cy], [width, height], arkit.as_ref());
        let arkit_position = pose.map(|(t, _)| t);
        if let Some(position) = arkit_position {
            let mut last = lock(&self.arkit_last);
            if let Some(previous) = *last {
                self.layers.rig_trail(t_ns, previous, position);
            }
            *last = Some(position);
        }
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
            arkit: arkit_position,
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

    /// Stop the run, wait for the worker (which writes the result layer) and flush every layer.
    pub fn stop(&self) -> serde_json::Value {
        lock(&self.frames).take();
        let worker = lock(&self.worker).take();
        let mut summary = worker
            .and_then(|worker| worker.join().ok())
            .unwrap_or_else(|| serde_json::json!({"error": "the live worker panicked"}));
        summary["frames_in"] = self.frames_in.load(Ordering::Relaxed).into();
        self.layers.flush();
        summary
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One tracked pose: its time and the sensor camera's pose (`world_T_imu * imu_T_cam`).
struct Pose {
    t_ns: i64,
    world_from_camera: Isometry3<f64>,
}

struct Worker {
    config: VioConfig,
    request: LiveRequest,
    layers: Arc<Layers>,
    imu: Arc<ImuFeed>,
    status: Arc<Mutex<LiveStatus>>,
    dropped_busy: Arc<AtomicU64>,
    vio: Option<(Vio<f32>, Option<slam_rs::MonoRecovery>)>,
    /// imu_T_cam of the estimator (with the configured lever arm).
    imu_t_cam: Isometry3<f64>,
    drift: Drift,
    /// Poses of the current slam-rs world (since the last reset).
    poses: Vec<Pose>,
    track_ms: SampleWindow,
    started: Option<Instant>,
    counters: [u64; 4],
    /// The estimator has reported a pose since its last start or reset.
    tracked_in_world: bool,
    k_spread: Arc<Mutex<(Option<[f64; 4]>, f64)>>,
}

impl Worker {
    fn new(
        config: VioConfig,
        request: LiveRequest,
        layers: Arc<Layers>,
        imu: Arc<ImuFeed>,
        status: Arc<Mutex<LiveStatus>>,
        dropped_busy: Arc<AtomicU64>,
        k_spread: Arc<Mutex<(Option<[f64; 4]>, f64)>>,
    ) -> Self {
        Self {
            config,
            request,
            layers,
            imu,
            status,
            dropped_busy,
            vio: None,
            imu_t_cam: Isometry3::identity(),
            drift: Drift::default(),
            poses: Vec::new(),
            track_ms: SampleWindow::new(600),
            started: None,
            counters: [0; 4],
            tracked_in_world: false,
            k_spread,
        }
    }

    /// The estimator is built on the first frame: its intrinsics come with the frames.
    fn build(&mut self, frame: &Frame) -> Result<(), String> {
        let calib_text = calibration_json(frame.k, frame.width, frame.height, IMU_RATE_HZ);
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
        let t = Vector3::from(t_i_c.translation).cast::<f64>();
        self.imu_t_cam = Isometry3::from_parts(
            Translation3::from(t),
            UnitQuaternion::from_quaternion(Quaternion::new(f64::from(q.w), f64::from(q.i), f64::from(q.j), f64::from(q.k))),
        );
        lock(&self.status).adapter = crate::adapter_name(backend);
        self.vio = Some((vio, recovery));
        Ok(())
    }

    fn run(&mut self, frames: Receiver<Frame>) -> Result<(), String> {
        while let Ok(frame) = frames.recv() {
            if self.vio.is_none() {
                self.build(&frame)?;
                self.started = Some(Instant::now());
            }
            let Some((vio, recovery)) = self.vio.as_mut() else { break };
            let covered = self.imu.feed_through(frame.t_ns, IMU_WAIT, |row| {
                if let Some(r) = recovery.as_mut() {
                    r.push_imu(row.t_ns, row.gyro, row.accel);
                }
                if let Err(error) = vio.push_imu(row.t_ns, row.gyro, row.accel) {
                    log::warn!("slam-rs live: imu: {error}");
                }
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
            self.track_ms.push(call.elapsed().as_secs_f64() * 1e3);
            self.counters[3] += 1;
            if reset {
                self.tracked_in_world = false;
                self.counters[2] += 1;
                self.drift.clear();
                self.poses.clear();
            }
            if result.status == VioStatus::Tracking
                && let Some(pose) = &result.pose
            {
                let p = pose.world_from_rig;
                let world_from_imu = Isometry3::from_parts(
                    Translation3::new(p[0], p[1], p[2]),
                    UnitQuaternion::from_quaternion(Quaternion::new(p[6], p[3], p[4], p[5])),
                );
                let world_from_camera = crate::orientation::world_from_camera(&world_from_imu, &self.imu_t_cam);
                let camera = world_from_camera.translation.vector;
                self.tracked_in_world = true;
                self.counters[0] += 1;
                if let Some(a) = frame.arkit {
                    self.drift.push(camera, a);
                }
                let previous = self.poses.last().map(|pose| pose.world_from_camera);
                self.poses.push(Pose { t_ns: result.t_ns, world_from_camera });
                // In the ARKit mode the run is drawn in ARKit's world (the base's), aligned as the comparison stands now;
                // the finished layer re-sends every pose with the final alignment. Without ARKit, slam-rs moves the rig.
                let shown = self.shown();
                let from = previous.map(|w| shown(&w).translation.vector);
                self.layers.slam_pose(result.t_ns, &shown(&world_from_camera), from, !self.request.arkit);
            }
            if self.counters[3].is_multiple_of(PUBLISH_EVERY) {
                let state = status_name(result.status, self.tracked_in_world);
                self.publish(state);
            }
        }
        Ok(())
    }

    /// Maps the estimator's world into the world the layer draws in: ARKit's (base) when an alignment exists.
    fn shown(&self) -> impl Fn(&Isometry3<f64>) -> Isometry3<f64> + use<> {
        let alignment = self.drift.report().map(|(_, a)| a);
        move |world_from_camera: &Isometry3<f64>| match &alignment {
            Some(a) => {
                let rotation = UnitQuaternion::from_matrix(&a.rotation);
                Isometry3::from_parts(
                    Translation3::from(a.rotation * world_from_camera.translation.vector + a.translation),
                    rotation * world_from_camera.rotation,
                )
            }
            None => *world_from_camera,
        }
    }

    fn landmarks(&self) -> Vec<[f32; 3]> {
        let Some((vio, _)) = &self.vio else { return Vec::new() };
        let alignment = self.drift.report().map(|(_, a)| a);
        vio.estimator()
            .snapshot()
            .landmarks
            .iter()
            .map(|l| {
                let p = Vector3::new(f64::from(l.position_w.x), f64::from(l.position_w.y), f64::from(l.position_w.z));
                let p = alignment.as_ref().map_or(p, |a| a.rotation * p + a.translation);
                [p.x as f32, p.y as f32, p.z as f32]
            })
            .collect()
    }

    fn publish(&mut self, state: &str) -> Option<DriftReport> {
        let report = self.drift.report().map(|(drift, _)| drift);
        let shown = self.shown();
        let path: Vec<Vector3<f64>> = self.poses.iter().map(|p| shown(&p.world_from_camera).translation.vector).collect();
        self.layers.slam_path(&path, &self.landmarks());
        let seconds = self.started.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let q = self.track_ms.percentiles([0.5, 0.95]);
        let mut status = lock(&self.status);
        state.clone_into(&mut status.state);
        status.processed = self.counters[3];
        status.tracked = self.counters[0];
        status.dropped_imu = self.counters[1];
        status.resets = self.counters[2];
        status.dropped_busy = self.dropped_busy.load(Ordering::Relaxed);
        status.seconds = seconds;
        status.fps = if seconds > 0.0 { self.counters[3] as f64 / seconds } else { 0.0 };
        status.track_ms_p50 = q[0];
        status.track_ms_p95 = q[1];
        status.drift = report;
        report
    }

    /// The finished `slam_rs` layer: every pose of the last world re-sent in the final world, the path, the run node's
    /// metadata and the run's numbers as the `slam_rs` recording property.
    fn finish(mut self) -> serde_json::Value {
        let drift = self.publish("stopped");
        let shown = self.shown();
        let mut previous = None;
        for pose in &self.poses {
            let world_from_camera = shown(&pose.world_from_camera);
            self.layers.slam_pose(pose.t_ns, &world_from_camera, previous, !self.request.arkit);
            previous = Some(world_from_camera.translation.vector);
        }
        let status = lock(&self.status).clone();
        let world = if drift.is_some() { "ARKit's (base) world, SE(3)-aligned over the run" } else { "the estimator's own gravity-aligned world" };
        let mut numbers = rerun::AnyValues::default()
            .with_component_from_data("frames_in", integer(status.frames_in as i64))
            .with_component_from_data("processed", integer(status.processed as i64))
            .with_component_from_data("tracked", integer(status.tracked as i64))
            .with_component_from_data("dropped_busy", integer(status.dropped_busy as i64))
            .with_component_from_data("dropped_imu", integer(status.dropped_imu as i64))
            .with_component_from_data("resets", integer(status.resets as i64))
            .with_component_from_data("fps", number(status.fps))
            .with_component_from_data("track_ms_p50", number(status.track_ms_p50))
            .with_component_from_data("track_ms_p95", number(status.track_ms_p95))
            .with_component_from_data("seconds", number(status.seconds))
            .with_component_from_data("k_spread_pct", number(lock(&self.k_spread).1));
        if let Some(d) = &drift {
            numbers = numbers
                .with_component_from_data("arkit_pairs", integer(d.pairs as i64))
                .with_component_from_data("arkit_path_m", number(d.arkit_path_m))
                .with_component_from_data("ate_se3_m", number(d.se3_rmse_m))
                .with_component_from_data("end_error_se3_m", number(d.se3_last_m))
                .with_component_from_data("ate_sim3_m", number(d.sim3_rmse_m))
                .with_component_from_data("sim3_scale", number(d.sim3_scale));
        }
        self.layers.slam_summary(
            &rerun::AnyValues::default()
                .with_component_from_data("source", text("slam-rs live on the iPad"))
                .with_component_from_data("backend", text(&status.adapter))
                .with_component_from_data("mode", text(status.mode))
                .with_component_from_data("world", text(world)),
            &numbers,
        );
        serde_json::json!({"status": status, "drift": drift})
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_still_start_asks_for_motion_and_later_losses_say_no_features() {
        assert_eq!(status_name(VioStatus::NoVisualFeatures, false), "initializing - move the iPad");
        assert_eq!(status_name(VioStatus::Buffered, false), "initializing - move the iPad");
        assert_eq!(status_name(VioStatus::NoVisualFeatures, true), "no features");
        assert_eq!(status_name(VioStatus::Tracking, true), "tracking");
    }

    #[test]
    fn a_request_needs_the_mode_the_paths_and_the_start() {
        let request: LiveRequest =
            serde_json::from_str(r#"{"config": "/c.json", "run_dir": "/r", "arkit": true, "start_ns": 5}"#).unwrap();
        assert!(request.arkit && request.proxy_url.is_none() && request.quarter_turns == 0);
        assert_eq!(request.backend, "gpu");
        assert!(serde_json::from_str::<LiveRequest>(r#"{"config": "/c", "run_dir": "/r", "arkit": false}"#).is_err());
    }
}
