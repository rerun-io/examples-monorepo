//! Camera-paced ingestion. Eval pauses both the producer and the latency clock.
use crate::{
    dataset::{
        DatasetManifest, FrameRecord, FrameSplit, LoadedFrame, load_frame, mat4_from_row_major,
    },
    incremental::{
        Admission, IncrementalConfig, IncrementalTrainer, PoseRevisionStats, Run, StageProfile,
        save_map,
    },
    metrics::{EvalSensor, Evaluation},
    photometric::PhotometricModel,
    ppisp::PpispModel,
};
use anyhow::{Context, Result, ensure};
use brush_render::gaussian_splats::Splats;
use burn::tensor::{Device, TensorData};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// Older captures omit timestamps. Fall back to fixed cadence for the whole sequence.
pub fn load_manifest(root: &Path) -> Result<DatasetManifest> {
    let path = if root.join("dataset.json").is_file() {
        root.join("dataset.json")
    } else {
        root.join("manifest.json")
    };
    let mut doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).with_context(|| path.display().to_string())?)?;
    let frames = doc["frames"].as_array_mut().context("missing frames")?;
    if frames.iter().any(|f| f["timestamp_ns"].is_null()) {
        for f in frames {
            f.as_object_mut()
                .context("invalid frame")?
                .insert("timestamp_ns".into(), 0.into());
        }
    }
    Ok(serde_json::from_value(doc)?)
}

fn check_split(split: FrameSplit) -> Result<()> {
    ensure!(
        split == FrameSplit::Holdout,
        "checkpoint requires holdout frames"
    );
    Ok(())
}

pub(crate) fn validate_holdout(m: &DatasetManifest) -> Result<()> {
    let train = m.train_records();
    let paths: HashSet<_> = train.iter().map(|f| &f.image_path).collect();
    let ids: HashSet<_> = train.iter().map(|f| f.frame_id).collect();
    let holdout = m.holdout_records();
    ensure!(
        !holdout.is_empty() && holdout.len() == m.num_holdout,
        "invalid holdout count"
    );
    for f in holdout {
        check_split(f.split)?;
        ensure!(
            !paths.contains(&f.image_path) && !ids.contains(&f.frame_id),
            "training frame {} in holdout",
            f.frame_id
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Serialize, clap::ValueEnum, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum LoopClosureMode {
    None,
    PosesOnly,
    Reanchor,
}

#[derive(Clone, Copy, Debug)]
pub struct SyntheticDrift {
    trans_m: f32,
    yaw_deg: f32,
    loop_frame: usize,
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
    fn fraction(self, index: usize) -> f32 {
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
struct PoseRevisionScheduleSummary {
    events_applied: usize,
    total_frames_revised: usize,
    total_gaussians_reanchored: usize,
    total_apply_ms: f64,
}

pub struct LiveConfig {
    pub synthetic_drift: Option<SyntheticDrift>,
    pub loop_closure_mode: LoopClosureMode,
    pub pose_revisions_path: Option<PathBuf>,
    pub eval_vignette: bool,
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

struct Arrival {
    arrival_instant: Instant,
    eval_at_arrival: Duration,
    frame: LoadedFrame,
    packed: TensorData,
}

#[derive(Default)]
struct WaitingPool {
    pending: Vec<Arrival>,
    end: Option<Instant>,
    error: Option<anyhow::Error>,
    paused: bool,
    at_loop: bool,
    eval: Duration,
    cancel: bool,
}
impl WaitingPool {
    // Updates and the last arrival are serialized by the same mutex.
    fn publish<T>(&self, snapshot: &mut Option<T>, value: T) {
        if self.end.is_none() {
            *snapshot = Some(value);
        }
    }
}
type Shared = Arc<(Mutex<WaitingPool>, Condvar)>;

fn ready(n: usize, min: usize, since_batch: Duration, max_wait: Duration, finished: bool) -> bool {
    n > 0 && (finished || n >= min || since_batch >= max_wait)
}

fn wait_for_capture(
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
struct CaptureFlags {
    ready: AtomicBool,
    ended: AtomicBool,
}

fn produce(
    shared: Shared,
    root: PathBuf,
    records: Vec<(Duration, FrameRecord)>,
    start: Instant,
    loop_frame: Option<usize>,
    mask: Option<Vec<u8>>,
    flags: Arc<CaptureFlags>,
) {
    let n = records.len();
    for (i, (offset, record)) in records.into_iter().enumerate() {
        // Decode one frame ahead. Only the capture deadline makes it available.
        let frame = match load_frame(&root, &record, false) {
            Ok(f) => f,
            Err(error) => {
                let mut pool = shared.0.lock().unwrap();
                pool.error = Some(error);
                pool.end = Some(Instant::now());
                shared.1.notify_all();
                return;
            }
        };
        let packed = crate::incremental::pack_pixels(
            &frame.rgb,
            frame.width,
            frame.height,
            mask.as_deref()
                .filter(|m| m.len() == (frame.width * frame.height) as usize),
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
        if i + 1 == n {
            pool.end = Some(arrival_instant);
            flags.ended.store(true, Ordering::Release);
        }
        shared.1.notify_all();
    }
}

#[derive(Serialize)]
struct Checkpoint {
    elapsed_s: f64,
    keyframes_admitted: usize,
    steps: usize,
    gaussians: u32,
    holdout_psnr: f64,
    holdout_ssim: f64,
}

struct Snapshot {
    splats: Splats,
    photometric: Option<PhotometricModel>,
    ppisp: Option<PpispModel>,
    admitted: usize,
    steps: usize,
}

pub(crate) struct Stream {
    budget: usize,
    eval_vignette: bool,
    save_renders: Option<PathBuf>,
    published: Option<Snapshot>,
    shared: Shared,
    producer: Option<JoinHandle<()>>,
    next: Duration,
    interval: Duration,
    checkpoints: Vec<Checkpoint>,
    pub(crate) admitted: usize,
    pub(crate) inserting: bool,
    flags: Arc<CaptureFlags>,
    pending: Option<Snapshot>,
    visible: Vec<Duration>,
    start: Instant,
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
            photometric: trainer.photometric().map(PhotometricModel::clone_detached),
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

async fn checkpoint(run: &mut Run<'_>, terminal: bool) -> Result<Option<Evaluation>> {
    let stream = run.stream.as_mut().unwrap();
    let snapshot = stream
        .published
        .as_ref()
        .context("stream ended before the first synchronized map")?;
    let splats = &snapshot.splats;
    splats.device().sync()?;
    let (before, elapsed) = {
        let mut pool = stream.shared.0.lock().unwrap();
        if !terminal && pool.end.is_some() {
            return Ok(None);
        }
        pool.paused = true;
        let before = Instant::now();
        (before, pool.end.unwrap_or(before) - run.start - run.eval)
    };
    let eval_sensor = if let Some(p) = snapshot.ppisp.as_ref() {
        Some(EvalSensor::Ppisp(p))
    } else {
        snapshot
            .photometric
            .as_ref()
            .filter(|_| stream.eval_vignette)
            .map(EvalSensor::Legacy)
    };
    let save_dir = terminal.then_some(stream.save_renders.as_deref()).flatten();
    let score = crate::metrics::evaluate_with_sensor(
        run.manifest,
        run.root,
        splats,
        eval_sensor,
        save_dir,
        None,
        terminal,
    )
    .await?;
    splats.device().sync()?;
    stream.checkpoints.push(Checkpoint {
        elapsed_s: elapsed.as_secs_f64(),
        keyframes_admitted: snapshot.admitted,
        steps: snapshot.steps,
        gaussians: splats.num_splats(),
        holdout_psnr: score.mean_psnr_db,
        holdout_ssim: score.mean_ssim,
    });
    let mut pool = stream.shared.0.lock().unwrap();
    run.eval += before.elapsed();
    pool.eval = run.eval;
    pool.paused = false;
    stream.shared.1.notify_all();
    stream.next += stream.interval;
    if stream.next <= elapsed {
        stream.next = elapsed + stream.interval;
    }
    Ok(Some(score))
}

async fn checkpoint_if_due(run: &mut Run<'_>, trainer: &IncrementalTrainer) -> Result<()> {
    let elapsed = run.elapsed();
    let stream = run.stream.as_mut().unwrap();
    if elapsed >= stream.next && trainer.splats().is_ok() && !stream.finished() {
        stream.publish(trainer)?;
        trainer.splats()?.device().sync()?;
        stream.complete_pending();
        checkpoint(run, false).await?;
    }
    Ok(())
}

#[derive(Serialize)]
struct FinalHoldout {
    psnr: f64,
    ssim: f64,
    lpips: Option<f32>,
    holdout_frames: usize,
    gaussians: u32,
}

#[derive(Serialize)]
struct LoopClosureReport {
    mode: LoopClosureMode,
    trans_m: f32,
    yaw_deg: f32,
    loop_frame: usize,
    frames_revised: usize,
    gaussians_reanchored: usize,
    apply_ms: f64,
    holdout_psnr_before: f64,
    holdout_ssim_before: f64,
    holdout_psnr_after_reanchor: f64,
    holdout_ssim_after_reanchor: f64,
}

async fn close_loop(
    trainer: &mut IncrementalTrainer,
    run: &mut Run<'_>,
    drift: SyntheticDrift,
    mode: LoopClosureMode,
    revisions: &[(u32, Vec3, Quat)],
) -> Result<LoopClosureReport> {
    let m = run.manifest;
    trainer.splats()?.device().sync()?;
    let start = Instant::now();
    let before = trainer.evaluate(m, run.root).await?;
    let stats = if mode == LoopClosureMode::None {
        PoseRevisionStats {
            frames_revised: 0,
            gaussians_reanchored: 0,
            apply_ms: 0.,
        }
    } else {
        trainer
            .apply_pose_revisions(m, revisions, mode == LoopClosureMode::Reanchor, 0, run)
            .await?
    };
    let stream = run.stream.as_mut().unwrap();
    stream.publish(trainer)?;
    stream.complete_pending();
    let after = trainer.evaluate(m, run.root).await?;
    let mut pool = stream.shared.0.lock().unwrap();
    run.eval += start.elapsed();
    pool.eval = run.eval;
    pool.at_loop = false;
    stream.shared.1.notify_all();
    Ok(LoopClosureReport {
        mode,
        trans_m: drift.trans_m,
        yaw_deg: drift.yaw_deg,
        loop_frame: drift.loop_frame,
        frames_revised: stats.frames_revised,
        gaussians_reanchored: stats.gaussians_reanchored,
        apply_ms: stats.apply_ms,
        holdout_psnr_before: before.mean_psnr_db,
        holdout_ssim_before: before.mean_ssim,
        holdout_psnr_after_reanchor: after.mean_psnr_db,
        holdout_ssim_after_reanchor: after.mean_ssim,
    })
}

#[derive(Serialize)]
struct LatencyBreakdown {
    pool_wait_ms: LatencyStats,
    upload_ms: LatencyStats,
    prep_ms: LatencyStats,
    seed_ms: LatencyStats,
    post_seed_ms: LatencyStats,
    prune_ms: LatencyStats,
    publish_sync_ms: LatencyStats,
    total_insert_to_visible_ms: LatencyStats,
}

impl LatencyBreakdown {
    fn summarize(samples: &[(Duration, Admission)]) -> Self {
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
    mode: &'static str,
    rate_hz: f64,
    use_timestamps: bool,
    rate_scale: f64,
    recording_duration_s: f64,
    stream_duration_s: f64,
    effective_rtf: f64,
    warmup_secs: f64,
    train_wall_secs: f64,
    drain_secs: f64,
    eval_secs: f64,
    total_train_steps: usize,
    sustained_steps_per_sec: f64,
    mean_step_ms: f64,
    stage_profile: Option<StageProfile>,
    keyframe_latency_ms: LatencyStats,
    latency_breakdown_ms: LatencyBreakdown,
    loop_closure: Option<LoopClosureReport>,
    pose_revision_schedule: Option<PoseRevisionScheduleSummary>,
    checkpoints: Vec<Checkpoint>,
    final_holdout: FinalHoldout,
    extra_train_secs: f64,
    extra_train_steps: usize,
    extra_train_holdout: Option<FinalHoldout>,
}

pub async fn live(
    m: &DatasetManifest,
    root: &Path,
    device: Device,
    cfg: IncrementalConfig,
    opts: LiveConfig,
) -> Result<LiveSummary> {
    ensure!(
        opts.min_batch_frames > 0 && cfg.max_steps.is_none() && cfg.eval_every_steps == 0,
        "invalid live configuration"
    );
    let scheduled_revisions: Vec<ScheduledPoseRevision> = match &opts.pose_revisions_path {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read {}", path.display()))?;
            let mut events: Vec<ScheduledPoseRevision> = serde_json::from_str(&text)
                .with_context(|| format!("failed to parse {}", path.display()))?;
            events.sort_by_key(|e| e.at_frame_id);
            events
        }
        None => Vec::new(),
    };
    let mut next_revision_idx = 0usize;
    let mut rev_events_applied = 0usize;
    let mut rev_frames_total = 0usize;
    let mut rev_gaussians_total = 0usize;
    let mut rev_apply_ms_total = 0.0f64;
    let interval = Duration::try_from_secs_f64(opts.checkpoint_every_secs)?;
    ensure!(!interval.is_zero(), "positive checkpoint interval required");
    let max_wait = Duration::from_millis(opts.max_wait_ms);
    let budget = cfg.max_gaussians;
    let mut trainer = IncrementalTrainer::new(cfg, device)?;
    trainer.init(m)?;
    let records = m.train_records();
    let loop_frame = opts.synthetic_drift.map(|d| d.loop_frame);
    ensure!(
        loop_frame.is_none_or(|i| i < records.len()),
        "loop frame must be a training index within the stream"
    );
    let first = records[0].timestamp_ns;
    let use_timestamps = opts.use_timestamps
        && opts.rate_hz.is_none()
        && records
            .windows(2)
            .all(|p| p[1].timestamp_ns > p[0].timestamp_ns)
        && records.len() > 1;
    let rate_hz = if use_timestamps {
        (records.len() - 1) as f64 * 1e9
            / records.last().unwrap().timestamp_ns.abs_diff(first) as f64
    } else {
        opts.rate_hz.unwrap_or(15.)
    };
    ensure!(
        rate_hz.is_finite() && rate_hz > 0.,
        "positive finite rate required"
    );
    ensure!(
        opts.rate_scale.is_finite() && opts.rate_scale > 0.,
        "positive finite rate_scale required"
    );
    let recording_duration_s = if use_timestamps {
        records.last().unwrap().timestamp_ns.abs_diff(first) as f64 / 1e9
    } else {
        (records.len().saturating_sub(1)) as f64 / rate_hz
    };
    let schedule = records
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let raw_s = if use_timestamps {
                f.timestamp_ns.abs_diff(first) as f64 / 1e9
            } else {
                i as f64 / rate_hz
            };
            let offset = Duration::try_from_secs_f64(raw_s / opts.rate_scale)?;
            Ok((offset, (*f).clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    let warmup_secs = trainer.warmup(m).await?;
    let shared = Shared::default();
    let tx = shared.clone();
    let dir = root.to_owned();
    let flags = Arc::new(CaptureFlags::default());
    let capture_flags = flags.clone();
    let mask = trainer.lens_mask.clone();
    let start = Instant::now();
    let producer = thread::Builder::new()
        .name("capture".into())
        .spawn(move || produce(tx, dir, schedule, start, loop_frame, mask, capture_flags))?;
    let mut run = Run {
        manifest: m,
        root,
        start,
        eval: Duration::ZERO,
        progress: Default::default(),
        stream: Some(Stream {
            budget,
            eval_vignette: opts.eval_vignette,
            save_renders: opts.save_renders.clone(),
            published: None,
            shared: shared.clone(),
            producer: Some(producer),
            next: interval,
            interval,
            checkpoints: vec![],
            admitted: 0,
            inserting: false,
            flags,
            pending: None,
            visible: vec![],
            start,
        }),
    };
    let rec = crate::rerun_log::start_sinks(
        opts.out_rrd.as_deref(),
        opts.connect_rrd.as_deref(),
        opts.z_up,
    )?;
    let encoder = if let Some(rec) = rec.clone() {
        let (tx, mut rx) =
            tokio::sync::mpsc::channel::<(crate::rerun_log::SnapshotData, i64, i64, f64, usize)>(1);
        let sog = opts.sog_rrd;
        let worker =
            thread::Builder::new()
                .name("splat-encoder".into())
                .spawn(move || -> Result<()> {
                    while let Some((data, ns, frame, ms, steps)) = rx.blocking_recv() {
                        // Rerun timelines are thread-local.
                        rec.set_time("video_time", rerun::TimeCell::from_duration_nanos(ns));
                        rec.set_time_sequence("frame", frame);
                        data.log(&rec, ms, steps, sog)?;
                    }
                    Ok(())
                })?;
        Some((tx, worker))
    } else {
        None
    };
    let mut trail: Vec<[f32; 3]> = Vec::new();
    let mut last_sog_at: Option<Duration> = None;
    let first_ts_ns = m.train_records().first().map_or(0, |r| r.timestamp_ns);
    let mut last_batch = Duration::ZERO;
    let mut latencies = Vec::new();
    let mut revisions = Vec::new();
    let mut loop_closure = None;
    let stream_duration_s = loop {
        checkpoint_if_due(&mut run, &trainer).await?;
        let batch = {
            let mut pool = shared.0.lock().unwrap();
            if let Some(error) = pool.error.take() {
                return Err(error);
            }
            if pool.pending.is_empty()
                && let Some(end) = pool.end
            {
                break (end - start - run.eval).as_secs_f64();
            }
            if pool.at_loop && pool.pending.is_empty() {
                drop(pool);
                loop_closure = Some(
                    close_loop(
                        &mut trainer,
                        &mut run,
                        opts.synthetic_drift.unwrap(),
                        opts.loop_closure_mode,
                        &revisions,
                    )
                    .await?,
                );
                continue;
            }
            run.stream
                .as_ref()
                .unwrap()
                .flags
                .ready
                .store(false, Ordering::Release);
            let age = run.elapsed() - last_batch;
            if ready(
                pool.pending.len(),
                opts.min_batch_frames,
                age,
                max_wait,
                pool.end.is_some() || pool.at_loop,
            ) {
                last_batch = run.elapsed();
                // Apply each causal revision before admitting any later frames.
                let n = scheduled_revisions
                    .get(next_revision_idx)
                    .and_then(|ev| {
                        pool.pending
                            .iter()
                            .position(|a| a.frame.record.frame_id >= ev.at_frame_id)
                    })
                    .map_or(pool.pending.len(), |i| i + 1);
                pool.pending.drain(..n).collect::<Vec<_>>()
            } else if trainer.splats().is_err() {
                let wait = if pool.pending.is_empty() {
                    Duration::from_secs(1)
                } else {
                    max_wait.saturating_sub(age)
                };
                drop(shared.1.wait_timeout(pool, wait).unwrap());
                continue;
            } else {
                vec![]
            }
        };
        if batch.is_empty() {
            trainer.refine(&mut run, 8).await?;
            continue;
        }
        let mut packed = Vec::with_capacity(batch.len());
        let (arrivals, mut frames): (Vec<_>, Vec<_>) = batch
            .into_iter()
            .map(|a| {
                packed.push(a.packed);
                (a.arrival_instant - start - a.eval_at_arrival, a.frame)
            })
            .unzip();
        if let Some(d) = opts.synthetic_drift {
            for (j, f) in frames.iter_mut().enumerate() {
                let i = latencies.len() + j;
                if i < d.loop_frame {
                    revisions.push((f.record.frame_id, f.position, f.rotation));
                }
                if i < d.loop_frame || opts.loop_closure_mode == LoopClosureMode::None {
                    let ramp = d.fraction(i);
                    f.position += (Vec3::X + Vec3::Z).normalize() * (d.trans_m * ramp);
                    f.rotation = (Quat::from_rotation_y(d.yaw_deg.to_radians() * ramp)
                        * f.rotation)
                        .normalize();
                }
            }
        }
        let timing = trainer.admit(&mut run, &frames, packed.into_iter()).await?;
        latencies.extend(arrivals.into_iter().map(|arrival| (arrival, timing)));
        if let Some(last_id) = frames.last().map(|f| f.record.frame_id) {
            while next_revision_idx < scheduled_revisions.len()
                && scheduled_revisions[next_revision_idx].at_frame_id <= last_id
            {
                let ev = &scheduled_revisions[next_revision_idx];
                next_revision_idx += 1;
                if opts.loop_closure_mode != LoopClosureMode::None {
                    let parsed: Vec<(u32, Vec3, Quat)> = ev
                        .revisions
                        .iter()
                        .map(|r| {
                            let (_, q, p) =
                                mat4_from_row_major(&r.world_t_cam).to_scale_rotation_translation();
                            (r.frame_id, p, q.normalize())
                        })
                        .collect();
                    let stats = trainer
                        .apply_pose_revisions(
                            m,
                            &parsed,
                            opts.loop_closure_mode == LoopClosureMode::Reanchor,
                            0,
                            &mut run,
                        )
                        .await?;
                    rev_events_applied += 1;
                    rev_frames_total += stats.frames_revised;
                    rev_gaussians_total += stats.gaussians_reanchored;
                    rev_apply_ms_total += stats.apply_ms;
                    if let Some(stream) = &mut run.stream {
                        stream.publish(&trainer)?;
                        stream.complete_pending();
                    }
                }
            }
        }
        if let (Some(stream_rec), Some(last_frame), Ok(splats)) =
            (rec.as_ref(), frames.last(), trainer.splats())
        {
            for f in &frames {
                trail.push(f.position.to_array());
            }
            let elapsed_ns = if last_frame.record.timestamp_ns > first_ts_ns {
                last_frame.record.timestamp_ns - first_ts_ns
            } else {
                run.elapsed().as_nanos() as i64
            };
            let now_elapsed = run.elapsed();
            let do_splat = opts.snapshot_every_secs <= 0.0
                || last_sog_at.is_none_or(|prev| {
                    now_elapsed.saturating_sub(prev).as_secs_f64() >= opts.snapshot_every_secs
                });
            crate::rerun_log::log_frame_stream(
                stream_rec,
                m,
                last_frame,
                elapsed_ns,
                &trail,
                opts.log_depth,
            )?;
            if do_splat
                && let Some((tx, _)) = &encoder
                && let Ok(slot) = tx.try_reserve()
            {
                let data = crate::rerun_log::read_snapshot(splats).await?;
                let step_ms = run.elapsed().as_secs_f64() * 1000. / trainer.steps.max(1) as f64;
                slot.send((
                    data,
                    elapsed_ns,
                    last_frame.record.seq_index as i64,
                    step_ms,
                    trainer.steps,
                ));
                last_sog_at = Some(now_elapsed);
            }
        }
    };
    // Pending insertions contribute latency only. Final scoring and PLY use
    // the immutable map published at the last capture, even if a step straddled it.
    trainer.splats()?.device().sync()?;
    let stream = run.stream.as_mut().unwrap();
    stream.complete_pending();
    stream
        .visible
        .resize(latencies.len(), start.elapsed() - run.eval);
    for ((_, timing), &visible) in latencies.iter_mut().zip(&stream.visible) {
        timing.visible = visible.max(timing.visible);
    }
    let drain_secs = run.elapsed().as_secs_f64() - stream_duration_s;
    let score = checkpoint(&mut run, true).await?.unwrap();
    let stream = run.stream.as_mut().unwrap();
    let snapshot = stream.published.take().unwrap();
    let gaussians = snapshot.splats.num_splats();
    if let Some((tx, worker)) = encoder {
        drop(tx);
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("snapshot encoder panicked"))??;
    }
    if let Some(stream_rec) = rec {
        let step_ms = stream_duration_s * 1000. / snapshot.steps.max(1) as f64;
        crate::rerun_log::log_splat_snapshot(
            &stream_rec,
            &snapshot.splats,
            step_ms,
            snapshot.steps,
            opts.sog_rrd,
        )
        .await?;
        stream_rec.flush_blocking()?;
    }
    if let Some(path) = opts.out_ply {
        save_map(&path, snapshot.splats).await?;
    }
    let mut extra_train_steps = 0usize;
    let mut extra_train_holdout = None;
    let mut extra_elapsed_s = 0.0f64;
    if opts.extra_train_secs > 0.0 {
        let saved_stream = run.stream.take();
        let steps_before = trainer.steps;
        let extra_start = Instant::now();
        while extra_start.elapsed().as_secs_f64() < opts.extra_train_secs {
            trainer.refine(&mut run, 1).await?;
        }

        extra_train_steps = trainer.steps - steps_before;
        let extra_splats = trainer.splats()?;
        extra_splats.device().sync()?;
        extra_elapsed_s = extra_start.elapsed().as_secs_f64();
        let extra_sensor = if let Some(p) = trainer.ppisp() {
            Some(EvalSensor::Ppisp(p))
        } else {
            trainer
                .photometric()
                .filter(|_| opts.eval_vignette)
                .map(EvalSensor::Legacy)
        };
        let extra_score = crate::metrics::evaluate_with_sensor(
            m,
            root,
            extra_splats,
            extra_sensor,
            None,
            None,
            true,
        )
        .await?;
        extra_train_holdout = Some(FinalHoldout {
            psnr: extra_score.mean_psnr_db,
            ssim: extra_score.mean_ssim,
            lpips: extra_score.mean_lpips,
            holdout_frames: extra_score.frames.len(),
            gaussians: extra_splats.num_splats(),
        });
        run.stream = saved_stream;
    }
    let stream = run.stream.as_mut().unwrap();
    let latency_breakdown_ms = LatencyBreakdown::summarize(&latencies);
    Ok(LiveSummary {
        mode: "live_stream",
        rate_hz,
        use_timestamps,
        rate_scale: opts.rate_scale,
        recording_duration_s,
        stream_duration_s,
        effective_rtf: if stream_duration_s > 0.0 {
            recording_duration_s / stream_duration_s
        } else {
            0.0
        },
        train_wall_secs: stream_duration_s,
        warmup_secs,
        drain_secs,
        eval_secs: run.eval.as_secs_f64(),
        total_train_steps: snapshot.steps,
        sustained_steps_per_sec: snapshot.steps as f64 / stream_duration_s,
        mean_step_ms: stream_duration_s * 1000. / snapshot.steps.max(1) as f64,
        stage_profile: trainer.stage_profile(),
        keyframe_latency_ms: latency_breakdown_ms.total_insert_to_visible_ms,
        latency_breakdown_ms,
        loop_closure,
        pose_revision_schedule: (rev_events_applied > 0).then_some(PoseRevisionScheduleSummary {
            events_applied: rev_events_applied,
            total_frames_revised: rev_frames_total,
            total_gaussians_reanchored: rev_gaussians_total,
            total_apply_ms: rev_apply_ms_total,
        }),
        checkpoints: std::mem::take(&mut stream.checkpoints),
        final_holdout: FinalHoldout {
            psnr: score.mean_psnr_db,
            ssim: score.mean_ssim,
            lpips: score.mean_lpips,
            holdout_frames: score.frames.len(),
            gaussians,
        },
        extra_train_secs: extra_elapsed_s,
        extra_train_steps,
        extra_train_holdout,
    })
}

#[derive(Serialize, Clone, Copy)]
pub struct LatencyStats {
    count: usize,
    mean: f64,
    median: f64,
    p95: f64,
    max: f64,
}

fn latency_stats(mut values: Vec<f64>) -> LatencyStats {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_uses_nearest_rank_and_midpoint() {
        let stats = latency_stats((1..=20).rev().map(f64::from).collect());
        assert_eq!(
            (stats.count, stats.mean, stats.median, stats.p95, stats.max),
            (20, 10.5, 10.5, 19., 20.)
        );
    }
    #[test]
    fn batch_triggers() {
        let timeout = Duration::from_millis(500);
        assert!(!ready(0, 4, timeout, timeout, true));
        assert!(!ready(3, 4, Duration::ZERO, timeout, false));
        assert!(ready(4, 4, Duration::ZERO, timeout, false));
        assert!(ready(1, 4, timeout, timeout, false));
        assert!(ready(1, 4, Duration::ZERO, timeout, true));
    }

    #[test]
    fn checkpoint_rejects_training_frame() {
        assert!(check_split(FrameSplit::Train).is_err());
        assert!(check_split(FrameSplit::Holdout).is_ok());
    }

    #[test]
    fn producer_waits_for_capture_deadline() {
        let shared = Shared::default();
        let start = Instant::now();
        let deadline = Duration::from_millis(20);
        let guard = wait_for_capture(&shared, start, deadline);
        assert!(start.elapsed() >= deadline);
        assert!(!guard.cancel);
    }

    #[test]
    fn last_capture_locks_the_score() {
        let mut pool = WaitingPool::default();
        let mut snapshot = None;
        pool.publish(&mut snapshot, 42);
        pool.end = Some(Instant::now());
        pool.publish(&mut snapshot, 43);
        assert_eq!(snapshot, Some(42));
    }

    #[test]
    fn batch_latency_weights_each_arrival_and_uses_shared_stages() {
        let ms = Duration::from_millis;
        let t = Admission {
            start: ms(30),
            uploaded: ms(31),
            prepared: ms(33),
            seeded: ms(36),
            trained: ms(40),
            pruned: ms(40),
            visible: ms(45),
        };
        let b = LatencyBreakdown::summarize(&[(ms(0), t), (ms(20), t)]);
        assert_eq!(b.pool_wait_ms.mean, 20.);
        assert_eq!(b.upload_ms.count, 2);
        assert_eq!(b.upload_ms.mean, 1.);
        assert_eq!(b.prep_ms.mean, 2.);
        assert_eq!(b.seed_ms.mean, 3.);
        assert_eq!(b.post_seed_ms.mean, 4.);
        assert_eq!(b.prune_ms.mean, 0.);
        assert_eq!(b.publish_sync_ms.mean, 5.);
        assert_eq!(b.total_insert_to_visible_ms.median, 35.);
        assert_eq!(b.total_insert_to_visible_ms.max, 45.);
    }
    #[test]
    fn drift_ramps_and_clamps() {
        use clap::ValueEnum;
        let drift = "0.15,4.0,3".parse::<SyntheticDrift>().unwrap();
        assert_eq!(drift.fraction(0), 0.);
        assert_eq!(drift.fraction(1), 0.5);
        assert_eq!(drift.fraction(2), 1.);
        assert_eq!(drift.fraction(3), 1.);
        for s in ["none", "poses-only", "reanchor"] {
            assert!(LoopClosureMode::from_str(s, false).is_ok());
        }
        assert!(LoopClosureMode::from_str("poses", false).is_err());
        for s in ["0,4", "NaN,3,4", "1,2,1", "1,2,3,4"] {
            assert!(s.parse::<SyntheticDrift>().is_err());
        }
    }
}
