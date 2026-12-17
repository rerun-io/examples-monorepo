//! Camera-rate live mapping with bounded capture latency and causal loop-closure re-anchoring.

pub(crate) use crate::live_stream::Stream;
use crate::live_stream::{
    Arrival, CaptureFlags, Checkpoint, FinalHoldout, LatencyBreakdown, LoopClosureReport,
    PoseRevisionScheduleSummary, Shared, produce, ready,
};
pub use crate::live_stream::{
    FramePoseRevision, LatencyStats, LiveConfig, LiveSummary, LoopClosureMode,
    ScheduledPoseRevision, SyntheticDrift,
};
#[cfg(test)]
use crate::live_stream::{WaitingPool, latency_stats, wait_for_capture};
use crate::{
    frame::{DepthProvider, FrameSource, PosedFrame, RgbFrameRef, mat4_from_row_major},
    incremental::{
        IncrementalConfig, IncrementalTrainer, PoseRevisionStats, Run, StepPacer, save_map,
    },
    metrics::Evaluation,
};
use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use glam::{Mat4, Quat, Vec3};
use std::{
    sync::{Arc, atomic::Ordering},
    thread,
    time::{Duration, Instant},
};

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
    let save_dir = terminal.then_some(stream.save_renders.as_deref()).flatten();
    let score = crate::metrics::evaluate_frames(
        run.holdout,
        splats,
        snapshot.ppisp.as_ref(),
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

async fn close_loop(
    trainer: &mut IncrementalTrainer,
    run: &mut Run<'_>,
    drift: SyntheticDrift,
    mode: LoopClosureMode,
    revisions: &[(u32, Mat4)],
) -> Result<LoopClosureReport> {
    trainer.splats()?.device().sync()?;
    let start = Instant::now();
    let before = trainer.evaluate(run.holdout).await?;
    let stats = if mode == LoopClosureMode::None {
        PoseRevisionStats {
            frames_revised: 0,
            gaussians_reanchored: 0,
            apply_ms: 0.,
        }
    } else {
        trainer
            .apply_pose_revisions(revisions, mode == LoopClosureMode::Reanchor)
            .await?
    };
    let stream = run.stream.as_mut().unwrap();
    stream.publish(trainer)?;
    stream.complete_pending();
    let after = trainer.evaluate(run.holdout).await?;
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

/// Train on `source` at capture pace and score the map published at the last capture on `holdout`.
/// `depth_provider`, when present, replaces each training frame's depth on the capture thread.
pub async fn live(
    source: FrameSource,
    holdout: &[PosedFrame],
    device: Device,
    cfg: IncrementalConfig,
    opts: LiveConfig,
    mut depth_provider: Option<Box<dyn DepthProvider>>,
    pacer: Option<Box<dyn StepPacer>>,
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
    if let Some(p) = pacer {
        trainer = trainer.with_pacer(p);
    }
    let times = &source.timestamps_ns;
    trainer.init(source.camera, source.depth_camera, times.len())?;
    let loop_frame = opts.synthetic_drift.map(|d| d.loop_frame);
    ensure!(
        loop_frame.is_none_or(|i| i < times.len()),
        "loop frame must be a training index within the stream"
    );
    let (first_ts_ns, last_ts_ns) = (times[0], times[times.len() - 1]);
    let use_timestamps = opts.use_timestamps
        && opts.rate_hz.is_none()
        && times.windows(2).all(|p| p[1] > p[0])
        && times.len() > 1;
    let rate_hz = if use_timestamps {
        (times.len() - 1) as f64 * 1e9 / last_ts_ns.abs_diff(first_ts_ns) as f64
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
        last_ts_ns.abs_diff(first_ts_ns) as f64 / 1e9
    } else {
        (times.len() - 1) as f64 / rate_hz
    };
    let offsets = times
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let raw_s = if use_timestamps {
                t.abs_diff(first_ts_ns) as f64 / 1e9
            } else {
                i as f64 / rate_hz
            };
            Ok(Duration::try_from_secs_f64(raw_s / opts.rate_scale)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let warmup_secs = trainer.warmup(source.camera).await?;
    let mut frames = source.frames.peekable();
    if let Some(provider) = &mut depth_provider
        && let Some(Ok(first)) = frames.peek()
    {
        provider.warmup(&RgbFrameRef {
            frame_id: first.frame_id,
            timestamp_ns: first.timestamp_ns,
            rgb: &first.rgb,
            camera: &first.camera,
        })?;
    }
    let shared = Shared::default();
    let tx = shared.clone();
    let flags = Arc::new(CaptureFlags::default());
    let capture_flags = flags.clone();
    let mask = trainer.lens_mask.clone();
    let start = Instant::now();
    let count = offsets.len();
    let need_every_frame_depth = trainer.config.depth_loss_weight > 0.0;
    let producer = thread::Builder::new()
        .name("capture".into())
        .spawn(move || {
            produce(
                tx,
                offsets.into_iter().zip(frames),
                count,
                start,
                loop_frame,
                mask,
                depth_provider,
                need_every_frame_depth,
                capture_flags,
            )
        })?;
    let mut run = Run {
        holdout,
        start,
        eval: Duration::ZERO,
        progress: Default::default(),
        stream: Some(Stream {
            budget,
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
    let rec = crate::rerun_log::open_live_stream(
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
                        rec.set_time_sequence("frame_index", frame);
                        data.log(&rec, ms, steps, sog)?;
                    }
                    Ok(())
                })?;
        Some((tx, worker))
    } else {
        None
    };
    let mut last_pos: Option<[f32; 3]> = None;
    let mut last_sog_at: Option<Duration> = None;
    let mut last_batch = Duration::ZERO;
    let mut latencies = Vec::new();
    let mut revisions = Vec::new();
    let mut loop_closure = None;
    let stream_duration_s = loop {
        checkpoint_if_due(&mut run, &trainer).await?;
        enum Poll {
            Batch(Vec<Arrival>),
            CloseLoop,
            Done(f64),
            Retry,
        }
        let poll = {
            let mut pool = shared.0.lock().unwrap();
            if let Some(error) = pool.error.take() {
                return Err(error);
            }
            if pool.pending.is_empty()
                && let Some(end) = pool.end
            {
                Poll::Done((end - start - run.eval).as_secs_f64())
            } else if pool.at_loop && pool.pending.is_empty() {
                Poll::CloseLoop
            } else {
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
                                .position(|a| a.frame.frame_id >= ev.at_frame_id)
                        })
                        .map_or(pool.pending.len(), |i| i + 1);
                    Poll::Batch(pool.pending.drain(..n).collect::<Vec<_>>())
                } else if trainer.splats().is_err() {
                    let wait = if pool.pending.is_empty() {
                        Duration::from_secs(1)
                    } else {
                        max_wait.saturating_sub(age)
                    };
                    drop(shared.1.wait_timeout(pool, wait).unwrap());
                    Poll::Retry
                } else {
                    Poll::Batch(vec![])
                }
            }
        };
        let batch = match poll {
            Poll::Done(secs) => break secs,
            Poll::CloseLoop => {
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
            Poll::Retry => continue,
            Poll::Batch(b) => b,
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
                    revisions.push((
                        f.frame_id,
                        Mat4::from_rotation_translation(f.rotation, f.position),
                    ));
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
        if let Some(last_id) = frames.last().map(|f| f.frame_id) {
            while next_revision_idx < scheduled_revisions.len()
                && scheduled_revisions[next_revision_idx].at_frame_id <= last_id
            {
                let ev = &scheduled_revisions[next_revision_idx];
                next_revision_idx += 1;
                if opts.loop_closure_mode != LoopClosureMode::None {
                    let parsed: Vec<(u32, Mat4)> = ev
                        .revisions
                        .iter()
                        .map(|r| (r.frame_id, mat4_from_row_major(&r.world_t_cam)))
                        .collect();
                    let stats = trainer
                        .apply_pose_revisions(
                            &parsed,
                            opts.loop_closure_mode == LoopClosureMode::Reanchor,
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
            let mut last_elapsed_ns = run.elapsed().as_nanos() as i64;
            for f in &frames {
                let elapsed_ns = if f.timestamp_ns > first_ts_ns {
                    f.timestamp_ns - first_ts_ns
                } else {
                    run.elapsed().as_nanos() as i64
                };
                crate::rerun_log::log_frame_stream(
                    stream_rec,
                    f,
                    elapsed_ns,
                    last_pos,
                    opts.log_depth,
                )?;
                last_pos = Some(f.position.to_array());
                last_elapsed_ns = elapsed_ns;
            }
            let elapsed_ns = last_elapsed_ns;
            let now_elapsed = run.elapsed();
            let do_splat = opts.snapshot_every_secs <= 0.0
                || last_sog_at.is_none_or(|prev| {
                    now_elapsed.saturating_sub(prev).as_secs_f64() >= opts.snapshot_every_secs
                });
            if do_splat
                && let Some((tx, _)) = &encoder
                && let Ok(slot) = tx.try_reserve()
            {
                let data = crate::rerun_log::read_snapshot(splats).await?;
                let step_ms = run.elapsed().as_secs_f64() * 1000. / trainer.steps.max(1) as f64;
                slot.send((
                    data,
                    elapsed_ns,
                    last_frame.seq_index as i64,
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
        let extra_score = crate::metrics::evaluate_frames(
            run.holdout,
            extra_splats,
            trainer.ppisp(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::incremental::Admission;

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
