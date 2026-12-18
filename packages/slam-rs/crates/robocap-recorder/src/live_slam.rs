//! Bounded live input adapter for the existing four-camera CPU estimator.
use anyhow::{Context, Result, ensure};
use kornia_staging_sensors::imu::{GapPolicy, ImuCombiner, ImuCombinerConfig};
use serde::{Deserialize, Serialize};
use slam_rs::{
    ImageView, Vio, VioStatus,
    calib::Calibration,
    config::{BackendMode, VioConfig},
    frontend::flow::FrontendOptions,
    live::{GuardedVio, Step, Tracked},
    sched,
};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImuChannel {
    Gyro,
    Accel,
}

/// Front-left, front-right, left, right in estimator order.
pub const SLAM_CAMERAS: [u8; 4] = [0, 1, 4, 5];

#[derive(Debug, PartialEq)]
pub enum SlamInput {
    /// Camera index in estimator order: left-front, right-front, left, right.
    Frame {
        camera: usize,
        timestamp_ns: i64,
        pixels: Vec<u8>,
    },
    /// Gyro or accelerometer from IMU 0.
    Imu {
        channel: ImuChannel,
        timestamp_ns: i64,
        xyz: [f64; 3],
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlamStatus {
    WaitingForImu,
    NoVisualFeatures,
    TrackingProvisional,
    Failed(String),
}

impl std::fmt::Display for SlamStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WaitingForImu => f.write_str("waiting_for_imu"),
            Self::NoVisualFeatures => f.write_str("no_visual_features"),
            Self::TrackingProvisional => f.write_str("tracking_provisional"),
            Self::Failed(reason) => write!(f, "failed: {reason}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlamReport {
    pub timestamp_ns: i64,
    pub pose: Option<[f64; 7]>,
    pub status: SlamStatus,
    pub processing_ms: f64,
    pub latency_ms: f64,
    pub landmarks: usize,
    pub tracked_observations: usize,
    pub optimization_started: bool,
    pub updates: u64,
}

struct Frame {
    timestamp_ns: i64,
    pixels: Vec<u8>,
}

#[derive(Default)]
pub struct LiveSlamOptions {
    pub profile: bool,
    pub joint: bool,
}

pub struct LiveSlam {
    vio: GuardedVio<f32>,
    resolution: [[u32; 2]; 4],
    frames: [VecDeque<Frame>; 4],
    imu: ImuCombiner,
    last_frame: Option<i64>,
    updates: u64,
    profile: bool,
    /// Added to every IMU timestamp to put it on the camera clock.
    imu_time_offset_ns: i64,
}

impl LiveSlam {
    /// The fast profile on a cap's calibration `document` (the recorder passes
    /// the device's own, which it also persists in every part), with the back
    /// end on its own thread as robocap-live's live profile runs it: inline
    /// (Offline) it would make tracking wait for the map.
    pub fn fast_profile(document: &str, options: LiveSlamOptions) -> Result<Self> {
        let calibration = Calibration::<f64>::from_json_str(document)?;
        let config = VioConfig::with_overlay(
            include_str!("../../../configs/msdmo_config.json"),
            include_str!("../../../configs/profiles/fast.json"),
        )?
        .with_backend(Some(BackendMode::Realtime));
        Self::with_configuration(calibration, config, options)
    }

    /// The same live adapter can be checked against an independently calibrated
    /// four-camera rig. Device capture still supplies Cap B's fixed geometry.
    /// IMU timestamps move by the calibration's own shift
    /// ([`slam_rs::robocap::imu_time_offset_ns`]).
    pub fn with_configuration(
        calibration: Calibration<f64>,
        mut config: VioConfig,
        options: LiveSlamOptions,
    ) -> Result<Self> {
        // Diagnostic comparison with the existing joint optimizer changes only
        // this estimator's schedule, never camera/sensor capture.
        if options.joint {
            config.port_frame_update_max_iterations = 0;
        }
        let imu_time_offset_ns = slam_rs::robocap::imu_time_offset_ns(&calibration);
        let resolution: [[u32; 2]; 4] = calibration
            .resolution
            .clone()
            .try_into()
            .map_err(|_| anyhow::anyhow!("live adapter requires four cameras"))?;
        let vio = Vio::with_backend(
            config,
            calibration,
            FrontendOptions {
                threads: sched::default_estimator_threads(),
                ..Default::default()
            },
            slam_rs::Backend::Cpu,
        )?;
        Ok(Self {
            vio: GuardedVio::for_rig(vio),
            resolution,
            frames: std::array::from_fn(|_| VecDeque::new()),
            imu: ImuCombiner::new(ImuCombinerConfig {
                max_accel_gap_ns: 50_000_000,
                max_queue_len: 512,
                gap_policy: GapPolicy::Error,
            })?,
            last_frame: None,
            updates: 0,
            profile: options.profile,
            imu_time_offset_ns,
        })
    }

    pub fn push(&mut self, input: SlamInput, now_ns: i64) -> Result<Option<SlamReport>> {
        match input {
            SlamInput::Frame {
                camera,
                timestamp_ns,
                pixels,
            } => {
                ensure!(
                    camera < 4
                        && pixels.len()
                            == self.resolution[camera][0] as usize
                                * self.resolution[camera][1] as usize,
                    "invalid SLAM image"
                );
                let queue = &mut self.frames[camera];
                ensure!(
                    queue
                        .back()
                        .is_none_or(|last| timestamp_ns > last.timestamp_ns),
                    "unordered SLAM camera"
                );
                if queue.len() == 8 {
                    queue.pop_front();
                }
                queue.push_back(Frame {
                    timestamp_ns,
                    pixels,
                });
            }
            SlamInput::Imu {
                channel,
                timestamp_ns,
                xyz,
            } => {
                let timestamp_ns = timestamp_ns + self.imu_time_offset_ns;
                // Failure is contained in the SLAM child. Raw recording continues.
                match channel {
                    ImuChannel::Gyro => self.imu.push_gyro(timestamp_ns, xyz.into()),
                    ImuChannel::Accel => self.imu.push_accel(timestamp_ns, xyz.into()),
                }?;
            }
        }
        loop {
            let Some(t) = self.frames.iter().try_fold(i64::MIN, |latest, queue| {
                Some(latest.max(queue.front()?.timestamp_ns))
            }) else {
                return Ok(None);
            };
            let mut dropped = false;
            for queue in &mut self.frames {
                while queue.front().is_some_and(|f| {
                    f.timestamp_ns < t - 3_000_000
                        || now_ns - f.timestamp_ns > 250_000_000
                        || self
                            .last_frame
                            .is_some_and(|last| f.timestamp_ns - last < 60_000_000)
                }) {
                    queue.pop_front();
                    dropped = true;
                }
            }
            if dropped {
                continue;
            }
            // Interpolate accelerometer samples onto each gyro timestamp and feed
            // strictly in order until the estimator covers frame timestamp `t`.
            while !self.vio.vio().imu_covers_frame(t) {
                let Some(sample) = self.imu.pop()? else {
                    return Ok(None);
                };
                self.vio.push_imu(
                    sample.timestamp_ns,
                    sample.gyro.to_array(),
                    sample.accel.to_array(),
                )?;
            }
            let frames = self
                .frames
                .iter_mut()
                .map(|q| q.pop_front().context("matched frame disappeared"))
                .collect::<Result<Vec<_>>>()?;
            let views = frames
                .iter()
                .enumerate()
                .map(|(camera, f)| ImageView {
                    width: self.resolution[camera][0] as usize,
                    height: self.resolution[camera][1] as usize,
                    stride: self.resolution[camera][0] as usize,
                    data: &f.pixels,
                })
                .collect::<Vec<_>>();
            let step = self.vio.track(t, &views)?;
            self.last_frame = Some(t);
            return Ok(Some(self.report_from_step(step, now_ns)));
        }
    }

    /// Flush any pending lagged pose on stream shutdown.
    pub fn flush(&mut self, now_ns: i64) -> Result<Option<SlamReport>> {
        Ok(self
            .vio
            .flush()?
            .map(|step| self.report_from_step(step, now_ns)))
    }

    fn report_from_step(&mut self, step: Step, now_ns: i64) -> SlamReport {
        self.updates += 1;
        match step {
            Step::Reset { t_ns, reason } => SlamReport {
                timestamp_ns: t_ns,
                pose: None,
                status: SlamStatus::Failed(format!("divergence reset: {reason}")),
                processing_ms: 0.0,
                latency_ms: (now_ns - t_ns) as f64 / 1e6,
                landmarks: 0,
                tracked_observations: 0,
                optimization_started: false,
                updates: self.updates,
            },
            Step::Tracked(Tracked {
                t_ns,
                status,
                pose,
                track_ms: processing_ms,
                num_landmarks: landmarks,
                visually_supported,
                opt_started: optimization_started,
                connected_obs: tracked_observations,
                ..
            }) => {
                if self.profile {
                    let frontend = self.vio.vio().frontend_timings();
                    let stages = self.vio.vio().last_stats().map(|stats| &stats.timings);
                    eprintln!(
                        "slam_profile={}",
                        serde_json::json!({
                            "timestamp_ns": t_ns,
                            "input_age_ms": (now_ns - t_ns) as f64 / 1e6,
                            "processing_ms": processing_ms,
                            "took_keyframe": self.vio.vio().last_stats().map(|s| s.took_keyframe),
                            "pyramid_ns": frontend.flow.pyramid_ns,
                            "detect_ns": frontend.flow.detect_ns,
                            "track_ns": frontend.flow.track_ns,
                            "stereo_ns": frontend.flow.stereo_ns,
                            "imu_ns": frontend.imu_ns,
                            "predict_ns": stages.map(|s| s.predict_ns),
                            "keyframe_ns": stages.map(|s| s.keyframe_ns),
                            "optimize_ns": stages.map(|s| s.optimize_ns),
                            "linearize_ns": stages.map(|s| s.linearize_ns),
                            "solver_ns": stages.map(|s| s.solver_ns),
                            "back_substitution_ns": stages.map(|s| s.back_substitution_ns),
                            "error_ns": stages.map(|s| s.error_ns),
                            "marginalize_ns": stages.map(|s| s.marginalize_ns),
                            "measure_ns": stages.map(|s| s.measure_ns),
                        })
                    );
                }
                let supported = status == Some(VioStatus::Tracking) && visually_supported;
                SlamReport {
                    timestamp_ns: t_ns,
                    pose: pose.filter(|_| supported).map(|p| p.world_from_rig),
                    status: if status == Some(VioStatus::NeedMoreImu) {
                        SlamStatus::WaitingForImu
                    } else if !supported {
                        SlamStatus::NoVisualFeatures
                    } else {
                        SlamStatus::TrackingProvisional
                    },
                    processing_ms,
                    latency_ms: (now_ns - t_ns) as f64 / 1e6 + processing_ms,
                    landmarks,
                    tracked_observations,
                    optimization_started,
                    updates: self.updates,
                }
            }
        }
    }
}
