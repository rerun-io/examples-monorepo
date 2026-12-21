//! Live tracking run on the iPad's own rear wide camera + CoreMotion 100 Hz IMU,
//! alone (`AVFoundation`) or side by side with `ARKit`.

use crate::layers::{ImuNoise, Layers, integer, number, text, vec3_f32};
use crate::live::{
    Alignment, Drift, DriftReport, Intrinsics, calibration, specific_force_from_coremotion,
};
use kornia_staging_sensors::imu::{GapPolicy, ImuCombiner, ImuCombinerConfig};
use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion, Vector3};
use slam_rs::catalog::ImuRow;
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::live::{GuardedVio, ImuQueue, SampleWindow, Step};
use slam_rs::viz_colors::{ColorImage, ObservationColors, downscale_nv12_to_rgb};
use slam_rs::{BackendRequest, ImageView, Vio, VioStatus, select_backend};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const IMU_WAIT: Duration = Duration::from_millis(200);
const PUBLISH_EVERY: u64 = 15;
const TRACKS_EVERY: u64 = 3;
const FRAME_QUEUE: usize = 3;
const IMU_RATE_HZ: f64 = 100.0;
const IMU_QUEUE_CAPACITY: usize = 4096;
const MAX_ACCEL_GAP_NS: i64 = 200_000_000;

#[derive(Debug, Clone)]
pub struct LiveRequest {
    pub config: PathBuf,
    pub run_dir: PathBuf,
    pub arkit: bool,
    pub backend: String,
    pub threads: usize,
    pub proxy_url: Option<String>,
    /// Optional external Rerun viewer URI (e.g. `rerun+http://<host>:9876/proxy`).
    pub external_viewer_url: Option<String>,
    pub start_ns: i64,
    pub quarter_turns: u8,
    /// Hardware device identifier (e.g. `iPad16,1` from Swift `utsname.machine`).
    pub device: Option<String>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LiveStatus {
    pub mode: &'static str,
    pub orientation: &'static str,
    pub state: String,
    pub adapter: String,
    pub frames_in: u64,
    pub processed: u64,
    pub tracked: u64,
    pub dropped_busy: u64,
    pub dropped_imu: u64,
    pub resets: u64,
    pub log_errors: u64,
    pub video_encode_failures: u64,
    pub fps: f64,
    pub track_ms_p50: f64,
    pub track_ms_p95: f64,
    pub latency_ms_p50: f64,
    pub latency_ms_p95: f64,
    pub seconds: f64,
    pub drift: Option<DriftReport>,
    pub error: Option<String>,
}

struct Frame {
    t_ns: i64,
    enqueued_at: Instant,
    sensor_res: [usize; 2],
    downscale: usize,
    gray: Vec<u8>,
    rgb: Option<(Vec<u8>, usize, usize)>,
    width: usize,
    height: usize,
    k: Intrinsics,
    arkit: Option<Vector3<f64>>,
}

impl Frame {
    fn color_image(&self) -> (ColorImage<'_>, [f32; 2]) {
        if let Some((data, w, h)) = &self.rgb {
            (
                ColorImage::Rgb8 {
                    data,
                    stride: *w * 3,
                    width: *w,
                    height: *h,
                },
                [*w as f32 / self.width as f32, *h as f32 / self.height as f32],
            )
        } else {
            (
                ColorImage::Gray8 {
                    data: &self.gray,
                    stride: self.width,
                    width: self.width,
                    height: self.height,
                },
                [1.0, 1.0],
            )
        }
    }
}

struct Pose {
    t_ns: i64,
    world_from_camera: Isometry3<f64>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

pub(crate) fn noise() -> ImuNoise {
    ImuNoise {
        rate_hz: IMU_RATE_HZ,
        gyro: crate::live::GYRO_NOISE,
        accel: crate::live::ACCEL_NOISE,
        gyro_bias: crate::live::GYRO_BIAS,
        accel_bias: crate::live::ACCEL_BIAS,
    }
}

#[derive(Default)]
struct KSpread {
    first: Option<[f64; 4]>,
    max_pct: f64,
}

impl KSpread {
    fn observe(&mut self, k: [f64; 4]) {
        let first = *self.first.get_or_insert(k);
        self.max_pct = self.max_pct.max(crate::live::k_spread_pct(&first, &k));
    }
}

struct Shared {
    status: Mutex<LiveStatus>,
    frames_in: AtomicU64,
    dropped_busy: AtomicU64,
    k_spread: Mutex<KSpread>,
}

pub struct LiveRun {
    layers: Arc<Layers>,
    imu: Arc<ImuQueue<ImuRow>>,
    combiner: Mutex<ImuCombiner>,
    frames: Mutex<Option<SyncSender<Frame>>>,
    shared: Arc<Shared>,
    arkit_last: Mutex<Option<Vector3<f64>>>,
    worker: Mutex<Option<std::thread::JoinHandle<serde_json::Value>>>,
}

impl LiveRun {
    pub fn start(request: LiveRequest) -> Result<Self, String> {
        let config_text = std::fs::read_to_string(&request.config)
            .map_err(|e| format!("{}: {e}", request.config.display()))?;
        let config =
            VioConfig::from_json_str(&config_text).map_err(|e| format!("config: {e:?}"))?;
        let sequence = request
            .run_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("live")
            .to_owned();
        let mode = if request.arkit {
            "slam-rs + ARKit"
        } else {
            "slam-rs only"
        };
        let layers = Arc::new(Layers::open(
            request.proxy_url.as_deref(),
            request.external_viewer_url.as_deref(),
            &request.run_dir,
            &sequence,
            request.start_ns,
            request.quarter_turns,
        )?);
        let device = request
            .device
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Apple iOS device");
        layers.statics(&noise(), mode, request.arkit, device)?;
        let imu = Arc::new(ImuQueue::new(IMU_QUEUE_CAPACITY));
        let shared = Arc::new(Shared {
            status: Mutex::new(LiveStatus {
                mode,
                orientation: crate::orientation::describe(request.quarter_turns),
                state: "waiting for frames".to_owned(),
                ..LiveStatus::default()
            }),
            frames_in: AtomicU64::new(0),
            dropped_busy: AtomicU64::new(0),
            k_spread: Mutex::new(KSpread::default()),
        });
        let (frames, rx) = sync_channel(FRAME_QUEUE);
        let worker = {
            let (imu, shared, layers) = (imu.clone(), shared.clone(), layers.clone());
            std::thread::Builder::new()
                .name("slam-live".to_owned())
                .spawn(move || {
                    let mut worker = Worker::new(config, request, layers, imu, shared.clone());
                    if let Err(error) = worker.run(rx) {
                        lock(&shared.status).error = Some(error.clone());
                        log::warn!("slam-rs live: {error}");
                    }
                    worker.finish()
                })
                .map_err(|e| e.to_string())?
        };
        let combiner = ImuCombiner::new(ImuCombinerConfig {
            max_accel_gap_ns: MAX_ACCEL_GAP_NS,
            max_queue_len: IMU_QUEUE_CAPACITY,
            gap_policy: GapPolicy::DropAndCount,
        })
        .map_err(|e| format!("imu combiner: {e}"))?;
        Ok(Self {
            layers,
            imu,
            combiner: Mutex::new(combiner),
            frames: Mutex::new(Some(frames)),
            shared,
            arkit_last: Mutex::new(None),
            worker: Mutex::new(Some(worker)),
        })
    }

    fn drain_combiner(&self, combiner: &mut ImuCombiner) {
        while let Ok(Some(sample)) = combiner.pop() {
            self.imu.push(ImuRow {
                t_ns: sample.timestamp_ns,
                gyro: sample.gyro.to_array(),
                accel: sample.accel.to_array(),
            });
        }
    }

    pub fn push_gyro(&self, t_ns: i64, gyro: [f64; 3]) {
        self.layers.imu(false, t_ns, gyro);
        let mut combiner = lock(&self.combiner);
        let _ = combiner.push_gyro(t_ns, gyro.into());
        self.drain_combiner(&mut combiner);
    }

    pub fn push_accel(&self, t_ns: i64, accel_g: [f64; 3]) {
        let accel = specific_force_from_coremotion(accel_g);
        self.layers.imu(true, t_ns, accel);
        let mut combiner = lock(&self.combiner);
        let _ = combiner.push_accel(t_ns, accel.into());
        self.drain_combiner(&mut combiner);
    }

    pub fn push_video(&self, t_ns: i64, sample: &[u8], is_keyframe: bool) {
        self.layers.video_sample(t_ns, sample, is_keyframe);
    }

    pub fn record_video_encode_failure(&self) {
        self.layers.record_video_encode_failure();
    }

    pub fn push_frame(
        &self,
        t_ns: i64,
        plane: &[u8],
        dims: (usize, usize, usize),
        k: Intrinsics,
        arkit: Option<[f32; 16]>,
    ) -> Result<bool, String> {
        self.push_frame_nv12(t_ns, plane, dims, None, k, arkit)
    }

    pub fn push_frame_nv12(
        &self,
        t_ns: i64,
        plane: &[u8],
        (width, height, stride): (usize, usize, usize),
        uv: Option<(&[u8], usize)>,
        k: Intrinsics,
        arkit: Option<[f32; 16]>,
    ) -> Result<bool, String> {
        let enqueued_at = Instant::now();
        self.shared.frames_in.fetch_add(1, Ordering::Relaxed);
        lock(&self.shared.k_spread).observe([k.fx, k.fy, k.cx, k.cy]);
        let pose = self.layers.frame(
            t_ns,
            [k.fx, k.fy, k.cx, k.cy],
            [width, height],
            arkit.as_ref(),
        );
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
        let rgb = uv.and_then(|(uv_plane, uv_stride)| {
            downscale_nv12_to_rgb(
                plane,
                stride,
                uv_plane,
                uv_stride,
                width,
                height,
                factor * 2,
                true,
            )
        });
        let frame = Frame {
            t_ns,
            enqueued_at,
            sensor_res: [width, height],
            downscale: factor,
            gray,
            rgb,
            width: width / factor,
            height: height / factor,
            k: k.downscaled(factor),
            arkit: arkit_position,
        };
        match sender.try_send(frame) {
            Ok(()) => Ok(true),
            Err(TrySendError::Full(_)) => {
                self.shared.dropped_busy.fetch_add(1, Ordering::Relaxed);
                Ok(false)
            }
            Err(TrySendError::Disconnected(_)) => Ok(false),
        }
    }

    pub fn status(&self) -> LiveStatus {
        let mut s = lock(&self.shared.status).clone();
        s.frames_in = self.shared.frames_in.load(Ordering::Relaxed);
        s.dropped_busy = self.shared.dropped_busy.load(Ordering::Relaxed);
        s.log_errors = self.layers.log_errors();
        s.video_encode_failures = self.layers.video_encode_failures();
        s
    }

    pub fn stop(&self) -> serde_json::Value {
        lock(&self.frames).take();
        let summary = match lock(&self.worker).take() {
            Some(handle) => handle
                .join()
                .unwrap_or_else(|_| serde_json::json!({"error": "live worker panicked"})),
            None => serde_json::json!({"status": self.status()}),
        };
        self.layers.flush();
        summary
    }
}

#[derive(Default)]
struct Counters {
    tracked: u64,
    dropped_imu: u64,
    imu_push_errors: u64,
    resets: u64,
    processed: u64,
}

fn align_pose(world_from_camera: &Isometry3<f64>, alignment: Option<&Alignment>) -> Isometry3<f64> {
    match alignment {
        Some(a) => {
            let rotation = UnitQuaternion::from_matrix(&a.rotation);
            Isometry3::from_parts(
                Translation3::from(
                    a.rotation * world_from_camera.translation.vector + a.translation,
                ),
                rotation * world_from_camera.rotation,
            )
        }
        None => *world_from_camera,
    }
}

struct Worker {
    config: VioConfig,
    request: LiveRequest,
    layers: Arc<Layers>,
    imu: Arc<ImuQueue<ImuRow>>,
    shared: Arc<Shared>,
    vio: Option<GuardedVio<f32>>,
    imu_t_cam: Isometry3<f64>,
    drift: Drift,
    poses: Vec<Pose>,
    map_landmarks: std::collections::HashMap<u64, Vector3<f64>>,
    obs_colors: ObservationColors,
    latency_ms: SampleWindow,
    started: Option<Instant>,
    counters: Counters,
    tracked_in_world: bool,
}

impl Worker {
    fn new(
        config: VioConfig,
        request: LiveRequest,
        layers: Arc<Layers>,
        imu: Arc<ImuQueue<ImuRow>>,
        shared: Arc<Shared>,
    ) -> Self {
        Self {
            config,
            request,
            layers,
            imu,
            shared,
            vio: None,
            imu_t_cam: Isometry3::identity(),
            drift: Drift::default(),
            poses: Vec::new(),
            map_landmarks: std::collections::HashMap::new(),
            obs_colors: ObservationColors::default(),
            latency_ms: SampleWindow::new(600),
            started: None,
            counters: Counters::default(),
            tracked_in_world: false,
        }
    }

    fn build(&mut self, frame: &Frame) -> Result<(), String> {
        let calibration = calibration(frame.k, frame.width, frame.height, IMU_RATE_HZ)?;
        let backend = select_backend(self.request.backend.parse::<BackendRequest>()?)
            .map_err(|e| format!("backend: {e}"))?;
        let options = FrontendOptions {
            threads: self.request.threads.max(1),
            ..FrontendOptions::default()
        };
        let vio = Vio::<f32>::with_backend(self.config.clone(), calibration, options, backend)
            .map_err(|e| format!("Vio: {e}"))?;
        let t_i_c = vio.calibration().t_i_c[0];
        let q = t_i_c.rotation.quaternion();
        let t = Vector3::from(t_i_c.translation).cast::<f64>();
        self.imu_t_cam = Isometry3::from_parts(
            Translation3::from(t),
            UnitQuaternion::from_quaternion(Quaternion::new(
                f64::from(q.w),
                f64::from(q.i),
                f64::from(q.j),
                f64::from(q.k),
            )),
        );
        lock(&self.shared.status).adapter = crate::adapter_name(backend).to_owned();
        self.vio = Some(GuardedVio::for_rig(vio));
        Ok(())
    }

    fn handle_step(&mut self, step: Step, arkit: Option<Vector3<f64>>) -> VioStatus {
        match step {
            Step::Reset { .. } => {
                self.tracked_in_world = false;
                self.counters.resets += 1;
                self.drift.clear();
                self.poses.clear();
                self.map_landmarks.clear();
                self.obs_colors.clear();
                VioStatus::NoVisualFeatures
            }
            Step::Tracked(tracked) => {
                let status = tracked.status.unwrap_or(VioStatus::NoVisualFeatures);
                if status == VioStatus::Tracking
                    && let Some(pose) = &tracked.pose
                {
                    let p = pose.world_from_rig;
                    let world_from_imu = Isometry3::from_parts(
                        Translation3::new(p[0], p[1], p[2]),
                        UnitQuaternion::from_quaternion(Quaternion::new(p[6], p[3], p[4], p[5])),
                    );
                    let world_from_camera =
                        crate::orientation::world_from_camera(&world_from_imu, &self.imu_t_cam);
                    let camera = world_from_camera.translation.vector;
                    self.tracked_in_world = true;
                    self.counters.tracked += 1;
                    if let Some(a) = arkit {
                        self.drift.push(camera, a);
                    }
                    let previous = self.poses.last().map(|pose| pose.world_from_camera);
                    self.poses.push(Pose {
                        t_ns: tracked.t_ns,
                        world_from_camera,
                    });
                    let alignment = self.drift.se3();
                    let from =
                        previous.map(|w| align_pose(&w, alignment.as_ref()).translation.vector);
                    self.layers.slam_pose(
                        tracked.t_ns,
                        &align_pose(&world_from_camera, alignment.as_ref()),
                        from,
                        !self.request.arkit,
                    );
                }
                status
            }
        }
    }

    fn run(&mut self, frames: Receiver<Frame>) -> Result<(), String> {
        while let Ok(frame) = frames.recv() {
            if self.vio.is_none() {
                self.build(&frame)?;
                self.started = Some(Instant::now());
            }
            let Some(guarded) = self.vio.as_mut() else {
                break;
            };
            let imu_errors = &mut self.counters.imu_push_errors;
            let covered =
                self.imu
                    .feed_guarded_until_covers(guarded, frame.t_ns, IMU_WAIT, |v, row| {
                        if let Err(error) = v.push_imu(row.t_ns, row.gyro, row.accel) {
                            if *imu_errors == 0 {
                                log::warn!("slam-rs live: imu (counting subsequent): {error}");
                            }
                            *imu_errors += 1;
                        }
                    });
            if !covered {
                self.counters.dropped_imu += 1;
                continue;
            }
            let view = ImageView {
                width: frame.width,
                height: frame.height,
                stride: frame.width,
                data: &frame.gray,
            };
            let step = guarded
                .track(frame.t_ns, &[view])
                .map_err(|e| format!("track: {e}"))?;
            self.latency_ms
                .push(frame.enqueued_at.elapsed().as_secs_f64() * 1e3);
            self.counters.processed += 1;

            if let Some(kpts) = guarded.vio().frontend().frame().cameras.first() {
                let (color_img, coord_scale) = frame.color_image();
                let colors = self
                    .obs_colors
                    .observe_flow_camera(kpts, &color_img, coord_scale);
                if self.counters.processed.is_multiple_of(TRACKS_EVERY) {
                    let scale = frame.downscale as f32;
                    let pts: Vec<[f32; 2]> = (0..kpts.ids.len())
                        .map(|slot| {
                            let w: [f32; 6] = kpts.transforms.coefficients(slot);
                            let sensor_uv =
                                [(w[4] + 0.5) * scale - 0.5, (w[5] + 0.5) * scale - 0.5];
                            crate::orientation::upright_pixel(
                                sensor_uv,
                                frame.sensor_res,
                                self.request.quarter_turns,
                            )
                        })
                        .collect();
                    self.layers.slam_tracks(frame.t_ns, pts, colors);
                }
            }

            let status = self.handle_step(step, frame.arkit);
            if self.counters.processed.is_multiple_of(PUBLISH_EVERY) {
                let state = status_name(status, self.tracked_in_world);
                self.publish(state);
            }
        }
        if let Some(guarded) = self.vio.as_mut()
            && let Some(step) = guarded.flush().map_err(|e| format!("flush: {e}"))?
        {
            self.handle_step(step, None);
        }
        Ok(())
    }

    fn landmarks(&mut self, alignment: Option<&Alignment>) -> (Vec<[f32; 3]>, Vec<[u8; 3]>) {
        if let Some(guarded) = &self.vio {
            for l in &guarded.vio().estimator().snapshot().landmarks {
                if self.map_landmarks.len() < 8_000 || self.map_landmarks.contains_key(&l.id.0) {
                    self.map_landmarks.insert(
                        l.id.0,
                        Vector3::new(
                            f64::from(l.position_w.x),
                            f64::from(l.position_w.y),
                            f64::from(l.position_w.z),
                        ),
                    );
                }
            }
        }
        let mut positions = Vec::with_capacity(self.map_landmarks.len());
        let mut colors = Vec::with_capacity(self.map_landmarks.len());
        for (&id, &p) in &self.map_landmarks {
            let p = alignment.map_or(p, |a| a.rotation * p + a.translation);
            positions.push(vec3_f32(p));
            colors.push(self.obs_colors.color_of(id));
        }
        (positions, colors)
    }

    fn publish(&mut self, state: &str) -> Option<(DriftReport, Alignment)> {
        let drift_and_align = self.drift.report();
        let alignment = drift_and_align.as_ref().map(|(_, a)| a);
        let path: Vec<Vector3<f64>> = self
            .poses
            .iter()
            .map(|p| {
                align_pose(&p.world_from_camera, alignment)
                    .translation
                    .vector
            })
            .collect();
        let (landmarks, landmark_colors) = self.landmarks(alignment);
        self.layers.slam_path(&path, &landmarks, &landmark_colors);
        let seconds = self.started.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let track_q = self.vio.as_ref().and_then(|v| v.stats.summary().track_ms);
        let lq = self.latency_ms.percentiles([0.5, 0.95]);
        let mut status = lock(&self.shared.status);
        state.clone_into(&mut status.state);
        status.frames_in = self.shared.frames_in.load(Ordering::Relaxed);
        status.processed = self.counters.processed;
        status.tracked = self.counters.tracked;
        status.dropped_imu = self.counters.dropped_imu;
        status.resets = self.counters.resets;
        status.dropped_busy = self.shared.dropped_busy.load(Ordering::Relaxed);
        status.log_errors = self.layers.log_errors();
        status.video_encode_failures = self.layers.video_encode_failures();
        status.seconds = seconds;
        status.fps = if seconds > 0.0 {
            self.counters.processed as f64 / seconds
        } else {
            0.0
        };
        status.track_ms_p50 = track_q.map_or(f64::NAN, |q| q.p50);
        status.track_ms_p95 = track_q.map_or(f64::NAN, |q| q.p95);
        status.latency_ms_p50 = lq[0];
        status.latency_ms_p95 = lq[1];
        status.drift = drift_and_align.map(|(report, _)| report);
        drift_and_align
    }

    fn finish(mut self) -> serde_json::Value {
        let drift_and_align = self.publish("stopped");
        let alignment = drift_and_align.as_ref().map(|(_, a)| a);
        let drift = drift_and_align.map(|(report, _)| report);
        let mut previous = None;
        for pose in &self.poses {
            let world_from_camera = align_pose(&pose.world_from_camera, alignment);
            self.layers
                .slam_pose(pose.t_ns, &world_from_camera, previous, !self.request.arkit);
            previous = Some(world_from_camera.translation.vector);
        }
        let status = lock(&self.shared.status).clone();
        let world = if drift.is_some() {
            "ARKit's (base) world, SE(3)-aligned over the run"
        } else {
            "the estimator's own gravity-aligned world"
        };
        let mut numbers = rerun::AnyValues::default()
            .with_component_from_data("frames_in", integer(status.frames_in as i64))
            .with_component_from_data("processed", integer(status.processed as i64))
            .with_component_from_data("tracked", integer(status.tracked as i64))
            .with_component_from_data("dropped_busy", integer(status.dropped_busy as i64))
            .with_component_from_data("dropped_imu", integer(status.dropped_imu as i64))
            .with_component_from_data("resets", integer(status.resets as i64))
            .with_component_from_data("log_errors", integer(status.log_errors as i64))
            .with_component_from_data(
                "video_encode_failures",
                integer(status.video_encode_failures as i64),
            )
            .with_component_from_data("fps", number(status.fps))
            .with_component_from_data("track_ms_p50", number(status.track_ms_p50))
            .with_component_from_data("track_ms_p95", number(status.track_ms_p95))
            .with_component_from_data("latency_ms_p50", number(status.latency_ms_p50))
            .with_component_from_data("latency_ms_p95", number(status.latency_ms_p95))
            .with_component_from_data("seconds", number(status.seconds))
            .with_component_from_data("k_spread_pct", number(lock(&self.shared.k_spread).max_pct));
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

fn status_name(status: VioStatus, tracked_in_world: bool) -> &'static str {
    match status {
        VioStatus::Tracking => "tracking",
        VioStatus::NeedMoreImu => "waiting for IMU",
        VioStatus::Buffered | VioStatus::NoVisualFeatures if !tracked_in_world => {
            "initializing - move the iPad"
        }
        VioStatus::Buffered => "initializing",
        VioStatus::NoVisualFeatures => "no features",
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn still_start_asks_for_motion() {
        assert_eq!(
            status_name(VioStatus::NoVisualFeatures, false),
            "initializing - move the iPad"
        );
        assert_eq!(
            status_name(VioStatus::NoVisualFeatures, true),
            "no features"
        );
        assert_eq!(status_name(VioStatus::Tracking, true), "tracking");
    }
}
