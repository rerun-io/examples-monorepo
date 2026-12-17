//! Live capture pacing, stream publication, loop-closure reporting, and latency statistics.

use crate::{
    frame::{DepthProvider, PosedFrame, RgbFrameRef},
    incremental::{Admission, IncrementalTrainer, StageProfile},
    ppisp::PpispModel,
};
use anyhow::{Context, Result, ensure};
use brush_render::gaussian_splats::Splats;
use burn::tensor::TensorData;
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Serialize, clap::ValueEnum, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum LoopClosureMode {
    None,
    PosesOnly,
    Reanchor,
}

#[derive(Clone, Copy, Debug)]
pub struct SyntheticDrift {
    pub(crate) trans_m: f32,
    pub(crate) yaw_deg: f32,
    pub(crate) loop_frame: usize,
}

impl std::str::FromStr for SyntheticDrift {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let mut fields = s.split(',');
        let trans_m: f32 = fields.next().context("missing translation")?.parse()?;
        let yaw_deg: f32 = fields.next().context("missing yaw")?.parse()?;
        let loop_frame = fields.next().context("missing loop frame")?.parse()?;
        ensure!(
            fields.next().is_none()
                && trans_m.is_finite()
                && yaw_deg.is_finite()
                && loop_frame >= 2,
            "expected finite TRANS_M,YAW_DEG,LOOP_FRAME with LOOP_FRAME >= 2"
        );
        Ok(Self {
            trans_m,
            yaw_deg,
            loop_frame,
        })
    }
}

impl SyntheticDrift {
    pub(crate) fn fraction(self, index: usize) -> f32 {
        (index as f32 / (self.loop_frame - 1) as f32).min(1.)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct FramePoseRevision {
    pub frame_id: u32,
    #[serde(rename = "world_T_cam")]
    pub world_t_cam: [f64; 16],
}

#[derive(Clone, Debug, Deserialize)]
pub struct ScheduledPoseRevision {
    pub at_frame_id: u32,
    pub revisions: Vec<FramePoseRevision>,
}

#[derive(Serialize)]
pub(crate) struct PoseRevisionScheduleSummary {
    pub(crate) events_applied: usize,
    pub(crate) total_frames_revised: usize,
    pub(crate) total_gaussians_reanchored: usize,
    pub(crate) total_apply_ms: f64,
}

pub struct LiveConfig {
    pub synthetic_drift: Option<SyntheticDrift>,
    pub loop_closure_mode: LoopClosureMode,
    pub pose_revisions_path: Option<PathBuf>,
    pub rate_hz: Option<f64>,
    pub use_timestamps: bool,
    /// Playback speed multiplier applied to capture timestamps / rate_hz (1.0 = 1x real time, 10.0 = 10x).
    pub rate_scale: f64,
    pub min_batch_frames: usize,
    pub max_wait_ms: u64,
    pub checkpoint_every_secs: f64,
    pub extra_train_secs: f64,
    pub out_ply: Option<PathBuf>,
    pub out_rrd: Option<PathBuf>,
    pub connect_rrd: Option<String>,
    pub save_renders: Option<PathBuf>,
    pub sog_rrd: bool,
    pub log_depth: bool,
    pub snapshot_every_secs: f64,
    pub z_up: bool,
}

impl LiveConfig {
    /// Canonical live-mode streaming options shared by desktop and edge CLIs.
    pub fn for_live(rate_scale: f64, out_rrd: Option<PathBuf>) -> Self {
        Self {
            synthetic_drift: None,
            loop_closure_mode: LoopClosureMode::Reanchor,
            pose_revisions_path: None,
            rate_hz: None,
            use_timestamps: true,
            rate_scale,
            min_batch_frames: 1,
            max_wait_ms: 80,
            checkpoint_every_secs: 600.0,
            extra_train_secs: 0.0,
            out_ply: None,
            out_rrd,
            connect_rrd: None,
            save_renders: None,
            sog_rrd: true,
            log_depth: false,
            snapshot_every_secs: 0.5,
            z_up: false,
        }
    }
}

pub(crate) struct Arrival {
    pub(crate) arrival_instant: Instant,
    pub(crate) eval_at_arrival: Duration,
    pub(crate) frame: PosedFrame,
    pub(crate) packed: TensorData,
}

#[derive(Default)]
pub(crate) struct WaitingPool {
    pub(crate) pending: Vec<Arrival>,
    pub(crate) end: Option<Instant>,
    pub(crate) error: Option<anyhow::Error>,
    pub(crate) paused: bool,
    pub(crate) at_loop: bool,
    pub(crate) eval: Duration,
    pub(crate) cancel: bool,
}
impl WaitingPool {
    // Updates and the last arrival are serialized by the same mutex.
    pub(crate) fn publish<T>(&self, snapshot: &mut Option<T>, value: T) {
        if self.end.is_none() {
            *snapshot = Some(value);
        }
    }
}
pub(crate) type Shared = Arc<(Mutex<WaitingPool>, Condvar)>;

pub(crate) fn ready(
    n: usize,
    min: usize,
    since_batch: Duration,
    max_wait: Duration,
    finished: bool,
) -> bool {
    n > 0 && (finished || n >= min || since_batch >= max_wait)
}

pub(crate) fn wait_for_capture(
    shared: &Shared,
    start: Instant,
    offset: Duration,
) -> MutexGuard<'_, WaitingPool> {
    let (mutex, wake) = &**shared;
    let mut pool = mutex.lock().unwrap();
    while !pool.cancel {
        if pool.paused {
            pool = wake.wait(pool).unwrap();
        } else {
            let remaining = (offset + pool.eval).saturating_sub(start.elapsed());
            if remaining.is_zero() {
                break;
            }
            pool = wake.wait_timeout(pool, remaining).unwrap().0;
        }
    }
    pool
}

#[derive(Default)]
pub(crate) struct CaptureFlags {
    pub(crate) ready: AtomicBool,
    pub(crate) ended: AtomicBool,
}

pub(crate) fn produce(
    shared: Shared,
    frames: impl Iterator<Item = (Duration, Result<PosedFrame>)>,
    count: usize,
    start: Instant,
    loop_frame: Option<usize>,
    mask: Option<Vec<u8>>,
    mut depth_provider: Option<Box<dyn DepthProvider>>,
    need_every_frame_depth: bool,
    flags: Arc<CaptureFlags>,
) {
    let mut last_depth_offset: Option<Duration> = None;
    const SEED_ONLY_DEPTH_MIN_INTERVAL: Duration = Duration::from_millis(65);
    for (i, (offset, frame)) in frames.enumerate() {
        let frame = frame.and_then(|mut frame| {
            if let Some(provider) = &mut depth_provider {
                let run_depth = need_every_frame_depth
                    || last_depth_offset.is_none_or(|prev| {
                        offset.saturating_sub(prev) >= SEED_ONLY_DEPTH_MIN_INTERVAL
                    });
                if run_depth {
                    frame.depth = provider.depth_for(&RgbFrameRef {
                        frame_id: frame.frame_id,
                        timestamp_ns: frame.timestamp_ns,
                        rgb: &frame.rgb,
                        camera: &frame.camera,
                    })?;
                    last_depth_offset = Some(offset);
                }
            }
            Ok(frame)
        });
        let frame = match frame {
            Ok(f) => f,
            Err(error) => {
                let mut pool = shared.0.lock().unwrap();
                pool.error = Some(error);
                pool.end = Some(Instant::now());
                flags.ended.store(true, Ordering::Release);
                shared.1.notify_all();
                return;
            }
        };
        let packed = crate::incremental::pack_pixels(
            &frame.rgb,
            frame.width(),
            frame.height(),
            mask.as_deref()
                .filter(|m| m.len() == (frame.width() * frame.height()) as usize),
        );
        let mut pool = wait_for_capture(&shared, start, offset);
        // Fence the first post-loop arrival until all earlier batches are
        // admitted and both holdout evaluations have completed.
        if Some(i) == loop_frame {
            pool.at_loop = true;
            shared.1.notify_all();
            while pool.at_loop && !pool.cancel {
                pool = shared.1.wait(pool).unwrap();
            }
        }
        if pool.cancel {
            return;
        }
        let arrival_instant = Instant::now();
        let eval_at_arrival = pool.eval;
        pool.pending.push(Arrival {
            arrival_instant,
            eval_at_arrival,
            frame,
            packed,
        });
        flags.ready.store(true, Ordering::Release);
        if i + 1 == count {
            pool.end = Some(arrival_instant);
            flags.ended.store(true, Ordering::Release);
        }
        shared.1.notify_all();
    }
}

#[derive(Serialize)]
pub(crate) struct Checkpoint {
    pub(crate) elapsed_s: f64,
    pub(crate) keyframes_admitted: usize,
    pub(crate) steps: usize,
    pub(crate) gaussians: u32,
    pub(crate) holdout_psnr: f64,
    pub(crate) holdout_ssim: f64,
}

pub(crate) struct Snapshot {
    pub(crate) splats: Splats,
    pub(crate) ppisp: Option<PpispModel>,
    pub(crate) admitted: usize,
    pub(crate) steps: usize,
}

pub(crate) struct Stream {
    pub(crate) budget: usize,
    pub(crate) save_renders: Option<PathBuf>,
    pub(crate) published: Option<Snapshot>,
    pub(crate) shared: Shared,
    pub(crate) producer: Option<JoinHandle<()>>,
    pub(crate) next: Duration,
    pub(crate) interval: Duration,
    pub(crate) checkpoints: Vec<Checkpoint>,
    pub(crate) admitted: usize,
    pub(crate) inserting: bool,
    pub(crate) flags: Arc<CaptureFlags>,
    pub(crate) pending: Option<Snapshot>,
    pub(crate) visible: Vec<Duration>,
    pub(crate) start: Instant,
}

impl Stream {
    pub fn publish(&mut self, trainer: &IncrementalTrainer) -> Result<()> {
        let splats = trainer.splats()?;
        if self.finished() || self.inserting {
            return Ok(());
        }
        // Extra candidates are private until the batch passes its budget prune.
        if splats.num_splats() as usize > self.budget {
            return Ok(());
        }

        self.pending = Some(Snapshot {
            splats: splats.clone(),
            ppisp: trainer.ppisp().map(PpispModel::clone_detached),
            admitted: self.admitted,
            steps: trainer.steps,
        });
        Ok(())
    }

    // Brush resolves all three parameter tensors and reads the GPU intersection
    // count during the next render. Only that fence (or an explicit checkpoint
    // or revision sync) can promote a staged snapshot before the last arrival.
    pub fn complete_pending(&mut self) {
        if let Some(snapshot) = self.pending.take() {
            let pool = self.shared.0.lock().unwrap();
            let elapsed = self.start.elapsed() - pool.eval;
            self.visible.resize(snapshot.admitted, elapsed);
            pool.publish(&mut self.published, snapshot);
        }
    }

    pub fn capture_ready(&self) -> bool {
        self.flags.ready.load(Ordering::Acquire)
    }

    pub fn finished(&self) -> bool {
        self.flags.ended.load(Ordering::Acquire)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.shared.0.lock().unwrap().cancel = true;
        self.shared.1.notify_all();
        if let Some(handle) = self.producer.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Serialize)]
pub(crate) struct FinalHoldout {
    pub(crate) psnr: f64,
    pub(crate) ssim: f64,
    pub(crate) lpips: Option<f32>,
    pub(crate) holdout_frames: usize,
    pub(crate) gaussians: u32,
}

#[derive(Serialize)]
pub(crate) struct LoopClosureReport {
    pub(crate) mode: LoopClosureMode,
    pub(crate) trans_m: f32,
    pub(crate) yaw_deg: f32,
    pub(crate) loop_frame: usize,
    pub(crate) frames_revised: usize,
    pub(crate) gaussians_reanchored: usize,
    pub(crate) apply_ms: f64,
    pub(crate) holdout_psnr_before: f64,
    pub(crate) holdout_ssim_before: f64,
    pub(crate) holdout_psnr_after_reanchor: f64,
    pub(crate) holdout_ssim_after_reanchor: f64,
}

#[derive(Serialize)]
pub(crate) struct LatencyBreakdown {
    pub(crate) pool_wait_ms: LatencyStats,
    pub(crate) upload_ms: LatencyStats,
    pub(crate) prep_ms: LatencyStats,
    pub(crate) seed_ms: LatencyStats,
    pub(crate) post_seed_ms: LatencyStats,
    pub(crate) prune_ms: LatencyStats,
    pub(crate) publish_sync_ms: LatencyStats,
    pub(crate) total_insert_to_visible_ms: LatencyStats,
}

impl LatencyBreakdown {
    pub(crate) fn summarize(samples: &[(Duration, Admission)]) -> Self {
        let stats = |stage: fn(Duration, Admission) -> Duration| {
            latency_stats(
                samples
                    .iter()
                    .map(|&(arrival, t)| stage(arrival, t).as_secs_f64() * 1000.)
                    .collect(),
            )
        };
        Self {
            pool_wait_ms: stats(|a, t| t.start - a),
            upload_ms: stats(|_, t| t.uploaded - t.start),
            prep_ms: stats(|_, t| t.prepared - t.uploaded),
            seed_ms: stats(|_, t| t.seeded - t.prepared),
            post_seed_ms: stats(|_, t| t.trained - t.seeded),
            prune_ms: stats(|_, t| t.pruned - t.trained),
            publish_sync_ms: stats(|_, t| t.visible - t.pruned),
            total_insert_to_visible_ms: stats(|a, t| t.visible - a),
        }
    }
}

#[derive(Serialize)]
pub struct LiveSummary {
    pub(crate) mode: &'static str,
    pub(crate) rate_hz: f64,
    pub(crate) use_timestamps: bool,
    pub(crate) rate_scale: f64,
    pub(crate) recording_duration_s: f64,
    pub(crate) stream_duration_s: f64,
    pub(crate) effective_rtf: f64,
    pub(crate) warmup_secs: f64,
    pub(crate) train_wall_secs: f64,
    pub(crate) drain_secs: f64,
    pub(crate) eval_secs: f64,
    pub(crate) total_train_steps: usize,
    pub(crate) sustained_steps_per_sec: f64,
    pub(crate) mean_step_ms: f64,
    pub(crate) stage_profile: Option<StageProfile>,
    pub(crate) keyframe_latency_ms: LatencyStats,
    pub(crate) latency_breakdown_ms: LatencyBreakdown,
    pub(crate) loop_closure: Option<LoopClosureReport>,
    pub(crate) pose_revision_schedule: Option<PoseRevisionScheduleSummary>,
    pub(crate) checkpoints: Vec<Checkpoint>,
    pub(crate) final_holdout: FinalHoldout,
    pub(crate) extra_train_secs: f64,
    pub(crate) extra_train_steps: usize,
    pub(crate) extra_train_holdout: Option<FinalHoldout>,
}

#[derive(Serialize, Clone, Copy)]
pub struct LatencyStats {
    pub(crate) count: usize,
    pub(crate) mean: f64,
    pub(crate) median: f64,
    pub(crate) p95: f64,
    pub(crate) max: f64,
}

pub(crate) fn latency_stats(mut values: Vec<f64>) -> LatencyStats {
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    LatencyStats {
        count: n,
        mean: values.iter().sum::<f64>() / n as f64,
        median: (values[(n - 1) / 2] + values[n / 2]) / 2.,
        p95: values[(95 * n).div_ceil(100) - 1],
        max: values[n - 1],
    }
}
