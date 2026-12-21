//! Synchronous lookahead overlap for CPU pyramid prebuild and GPU KLT presubmission.
//!
//! Overlap mode is decided once during `prepare` ([`Vio::classify_overlap`]) and dispatched
//! once during `finish`. Speculative GPU KLT hints run between the two estimator phases
//! (`optimize_frame` -> hint -> `finish_marginalization`) so GPU execution overlaps
//! square-root marginalization.

use kornia_staging_algebra::Scalar;

#[cfg(feature = "gpu-wgpu")]
use super::calibrated;
use super::{Backend, ImageView, Vio};
#[cfg(feature = "gpu-wgpu")]
use super::{FrontendLane, VioError, VioResult};
#[cfg(feature = "gpu-wgpu")]
use crate::{calib, config, duration_ns, estimator, frontend, imu, types};
#[cfg(feature = "gpu-wgpu")]
use nalgebra::Vector3;

/// Borrowed multi-camera frameset with optional per-frame camera-to-IMU extrinsics.
#[derive(Clone, Copy)]
pub struct Frameset<'a, 'b> {
    pub(crate) t_ns: i64,
    pub(crate) views: &'a [ImageView<'b>],
    pub(crate) owner: Option<&'a bytes::Bytes>,
    /// Optional per-frame camera-to-IMU extrinsics (`T_i_c`, one per camera).
    /// When the persistent map backend is enabled, map/GBA/loop closure still use static `calib.t_i_c`.
    pub(crate) t_i_c: Option<&'a [crate::lie::Se3<f64>]>,
}

impl<'a, 'b> Frameset<'a, 'b> {
    /// Build a frameset at timestamp `t_ns` (nanoseconds) from borrowed camera image views.
    pub fn new(t_ns: i64, views: &'a [ImageView<'b>]) -> Self {
        Self {
            t_ns,
            views,
            owner: None,
            t_i_c: None,
        }
    }

    /// Attach per-frame camera-to-IMU extrinsics (`T_i_c`, one per camera) for articulated rigs.
    pub fn with_extrinsics(mut self, t_i_c: &'a [crate::lie::Se3<f64>]) -> Self {
        self.t_i_c = Some(t_i_c);
        self
    }

    /// Timestamp of this frameset in nanoseconds.
    pub fn t_ns(&self) -> i64 {
        self.t_ns
    }

    /// Borrowed camera image views for this frameset.
    pub fn views(&self) -> &'a [ImageView<'b>] {
        self.views
    }

    /// Optional per-frame camera-to-IMU extrinsics (`T_i_c`, one per camera).
    pub fn extrinsics(&self) -> Option<&'a [crate::lie::Se3<f64>]> {
        self.t_i_c
    }

    pub(crate) fn with_owner(
        t_ns: i64,
        views: &'a [ImageView<'b>],
        owner: Option<&'a bytes::Bytes>,
    ) -> Self {
        Self {
            t_ns,
            views,
            owner,
            t_i_c: None,
        }
    }

    pub(crate) fn with_optional_extrinsics(
        mut self,
        t_i_c: Option<&'a [crate::lie::Se3<f64>]>,
    ) -> Self {
        self.t_i_c = t_i_c;
        self
    }
}

/// Lookahead overlap strategy decided once during `prepare` and matched once in `finish`.
pub(super) enum Overlap<'a, 'b> {
    None,
    CpuPrebuild(Frameset<'a, 'b>),
    GpuPixels,
    #[cfg(feature = "gpu-wgpu")]
    GpuKltHint(i64),
}

impl<S: Scalar> Vio<S> {
    /// Decide once what lookahead work may overlap the current frame.
    pub(super) fn classify_overlap<'a, 'b>(
        &self,
        current_has_extrinsics: bool,
        lookahead: Option<Frameset<'a, 'b>>,
    ) -> Overlap<'a, 'b> {
        let Some(next) = lookahead else {
            return Overlap::None;
        };
        // Until lookahead hints carry per-frame extrinsics, run articulated frames
        // synchronously rather than predicting the next frame with the static rig.
        if current_has_extrinsics || next.t_i_c.is_some() {
            return Overlap::None;
        }
        match self.frontend.backend() {
            #[cfg(feature = "gpu-wgpu")]
            Backend::Gpu => {
                if self.latest_state.is_some()
                    && !self.frontend.config().port_frontend_lag
                    && self.lag_worker.is_some()
                    && self.camera_count > 1
                    && !self.bootstrap.is_running()
                    && self.masks.iter().all(|m| m.masks.is_empty())
                    && self.imu_covers_frame(next.t_ns)
                {
                    Overlap::GpuKltHint(next.t_ns)
                } else {
                    Overlap::GpuPixels
                }
            }
            #[cfg(not(feature = "gpu-wgpu"))]
            Backend::Gpu => Overlap::GpuPixels,
            Backend::Cpu => {
                if !self.frontend.config().port_frontend_lag
                    && !self.bootstrap.is_running()
                    && self
                        .estimator_pool
                        .as_ref()
                        .and_then(|p| p.thread_pool())
                        .is_some()
                {
                    Overlap::CpuPrebuild(next)
                } else {
                    Overlap::None
                }
            }
        }
    }

    #[cfg(feature = "gpu-wgpu")]
    pub(super) fn finish_track_gpu_overlap(
        &mut self,
        t_ns: i64,
        next: i64,
        observations: std::sync::Arc<estimator::FlowObservations>,
    ) -> Result<VioResult, VioError> {
        enum HintStatus {
            NotRun,
            Submitted,
            ImuFailed,
        }

        let gravity = self.gravity();
        let (FrontendLane::Gpu(flow), Some(pool)) = (&mut self.frontend, self.lag_worker.as_ref())
        else {
            let outcome = self
                .estimator
                .process_frame(observations, self.estimator_pool.as_ref())?;
            return self.accept_outcome(t_ns, outcome);
        };
        // The pyramid and FAST cells depend only on pixels. Once phase 1 (`optimize_frame`)
        // finalizes the newest state and marginalization schedule, submit GPU KLT inline on
        // `lag_worker` so GPU execution overlaps phase 2 (`finish_marginalization`).
        flow.queue_lookahead(next, &mut self.next_frames)?;
        let use_reproj_depth = flow.config().optical_flow_matching_guess_type
            == config::MatchingGuessType::ReprojAvgDepth;
        let default_depth = flow.config().optical_flow_matching_default_depth;
        let frontend_imu = &self.frontend_imu;
        let frontend_pending = self.frontend_pending;
        let calib_f32 = &self.calib_f32;
        let estimator = &mut self.estimator;
        let estimator_pool = self.estimator_pool.as_ref();
        let depth_scratch = &mut self.depth_scratch;
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<(frontend::flow::PosePrediction, Option<f32>)>(1);
        let mut hint_status = HintStatus::NotRun;
        let (outcome, done) = pool.in_place_scope(|scope| {
            scope.spawn(move |_| {
                flow.prepare_lookahead();
                if let Ok((pred, depth_opt)) = rx.recv() {
                    if let Some(depth) = depth_opt {
                        flow.set_depth_guess(depth);
                    }
                    flow.presubmit(&pred, pool);
                }
            });
            let phase = {
                // Scope `tx` so the worker never blocks waiting for a hint while marginalization runs.
                let tx = tx;
                match estimator.optimize_frame(observations, estimator_pool) {
                    Ok(estimator::FramePhase::PendingMarg(pending)) => {
                        if let Some(state) = estimator.state() {
                            let latest = state.to_f64();
                            match peek_pose_prediction(
                                frontend_imu,
                                frontend_pending,
                                calib_f32,
                                &latest,
                                t_ns,
                                next,
                                &gravity,
                            ) {
                                Some(prediction) => {
                                    let hint_depth = if use_reproj_depth {
                                        estimator
                                            .ba
                                            .avg_depth_guess(
                                                estimator.last_state_t_ns(),
                                                pending.prune(),
                                                default_depth,
                                                depth_scratch,
                                            )
                                            .inspect_err(|error| {
                                                log::warn!(
                                                    "skipping pre-marg GPU KLT hint (depth error): {error}"
                                                );
                                            })
                                            .ok()
                                            .map(Some)
                                    } else {
                                        Some(None)
                                    };
                                    if let Some(depth_opt) = hint_depth
                                        && tx.send((prediction, depth_opt)).is_ok()
                                    {
                                        hint_status = HintStatus::Submitted;
                                    }
                                }
                                None => hint_status = HintStatus::ImuFailed,
                            }
                        }
                        Ok(estimator::FramePhase::PendingMarg(pending))
                    }
                    other => other,
                }
            };
            let outcome = match phase {
                Ok(estimator::FramePhase::Done(outcome)) => Ok(outcome),
                Ok(estimator::FramePhase::PendingMarg(pending)) => {
                    estimator.finish_marginalization(pending, estimator_pool)
                }
                Err(error) => Err(error),
            };
            (outcome, std::time::Instant::now())
        });
        // Only the tail past measurement adds to the frame's wall time.
        self.frontend_timings.flow.track_ns += duration_ns(done);
        let result = self.accept_outcome(t_ns, outcome?)?;
        if matches!(hint_status, HintStatus::NotRun) {
            let mark = std::time::Instant::now();
            self.presubmit_next(t_ns, next);
            self.frontend_timings.flow.track_ns += duration_ns(mark);
        }
        Ok(result)
    }

    #[cfg(feature = "gpu-wgpu")]
    fn presubmit_next(&mut self, t_ns: i64, next: i64) {
        let Some(latest) = self.latest_state else {
            return;
        };
        let gravity = self.gravity();
        let Some(prediction) = peek_pose_prediction(
            &self.frontend_imu,
            self.frontend_pending,
            &self.calib_f32,
            &latest,
            t_ns,
            next,
            &gravity,
        ) else {
            return;
        };
        if let (FrontendLane::Gpu(flow), Some(worker)) =
            (&mut self.frontend, self.lag_worker.as_ref())
        {
            flow.presubmit(&prediction, worker);
        }
    }
}

/// Peek from the closing IMU sample to `next` without advancing either IMU queue.
#[cfg(feature = "gpu-wgpu")]
fn peek_pose_prediction(
    frontend_imu: &std::collections::VecDeque<kornia_staging_sensors::imu::CombinedImuSample>,
    frontend_pending: Option<imu::Popped<f64>>,
    calib_f32: &calib::Calibration<f32>,
    latest: &types::PoseVelBiasState<f64>,
    t_ns: i64,
    next: i64,
    gravity: &Vector3<f64>,
) -> Option<frontend::flow::PosePrediction> {
    let mut peek = kornia_staging_sensors::imu::IntegratedImuMeasurement::new(
        t_ns,
        &latest.bias_gyro,
        &latest.bias_accel,
    );
    let mut samples = frontend_imu.iter();
    imu::accumulate_state_to(
        &mut peek,
        frontend_pending,
        || samples.next().map(|s| calibrated(calib_f32, s)),
        t_ns,
        next,
    )
    .ok()?;
    let dest = peek.predict_state(&latest.pose_vel_state(), gravity).t_w_i;
    Some(frontend::flow::PosePrediction {
        t_w_i_previous: latest.t_w_i.cast(),
        t_w_i_current: dest.cast(),
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::{calib, config, frontend};

    fn msdmi_config_and_calib() -> (config::VioConfig, calib::Calibration<f64>) {
        (
            config::VioConfig::from_json_str(include_str!("../../../../configs/msdmi_config.json"))
                .unwrap(),
            calib::Calibration::from_json_str(include_str!(
                "../../tests/fixtures/msdmi_calib.json"
            ))
            .unwrap(),
        )
    }

    fn make_vio(backend: Backend, threads: usize) -> Vio<f32> {
        let (cfg, calib) = msdmi_config_and_calib();
        Vio::<f32>::with_backend(
            cfg,
            calib,
            frontend::flow::FrontendOptions {
                threads,
                ..Default::default()
            },
            backend,
        )
        .unwrap()
    }

    fn push_imu_pair(
        plain: &mut Vio<f32>,
        hinted: &mut Vio<f32>,
        ticks: &mut [i64; 2],
        until_plain: i64,
        until_hinted: i64,
    ) {
        for ((vio, tick), until) in [plain, hinted]
            .into_iter()
            .zip(ticks.iter_mut())
            .zip([until_plain, until_hinted])
        {
            while *tick <= until + 5_000_000 {
                vio.push_imu(*tick, [0.0; 3], [0.0, 0.0, 9.81]).unwrap();
                *tick += 5_000_000;
            }
        }
    }

    fn load_stereo_pgms() -> [kornia_staging_imgproc::test_fixtures::Pgm; 2] {
        [0, 1].map(|camera| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
                "../../../kornia-staging/fixtures/frames/frame_000_cam{camera}.pgm"
            ));
            kornia_staging_imgproc::test_fixtures::read_pgm(&path)
        })
    }

    fn views_of(images: &[kornia_staging_imgproc::test_fixtures::Pgm; 2]) -> [ImageView<'_>; 2] {
        images.each_ref().map(|image| ImageView {
            width: image.width,
            height: image.height,
            stride: image.width,
            data: &image.pixels,
        })
    }

    #[derive(Clone, Copy)]
    enum HintAction {
        Normal,
        SwappedNextPixels,
        ShortNextDt,
        Unhinted,
        #[cfg(feature = "gpu-wgpu")]
        AddMask,
        #[cfg(feature = "gpu-wgpu")]
        DepthDrift(f32),
        #[cfg(feature = "gpu-wgpu")]
        FlushAfter,
        #[cfg(feature = "gpu-wgpu")]
        ResetAfter,
    }

    #[test]
    fn cpu_synchronous_hint_cancellation() {
        // Table of scenarios exercising CPU prebuild cache reuse and every invalidation rule.
        const SCENARIO: [(i64, HintAction); 8] = [
            (1, HintAction::Normal),
            (2, HintAction::SwappedNextPixels), // stale prebuild pixels -> rejected on frame 3
            (3, HintAction::Normal),
            (4, HintAction::ShortNextDt), // mismatched timestamp -> rejected on frame 5
            (5, HintAction::Normal),
            (6, HintAction::Unhinted), // unhinted track discards prebuild
            (7, HintAction::Normal),
            (8, HintAction::Normal),
        ];

        let mut plain = make_vio(Backend::Cpu, 1);
        let mut hinted = make_vio(Backend::Cpu, 4);
        let images = load_stereo_pgms();
        let views = views_of(&images);
        let changed = [views[1], views[0]];
        let mut ticks = [0, 0];
        for (frame, action) in SCENARIO {
            let t = frame * 33_000_000;
            push_imu_pair(&mut plain, &mut hinted, &mut ticks, t, t + 33_000_000);
            let expected = plain.track(t, &views).unwrap();
            let result = match action {
                HintAction::Unhinted => hinted.track(t, &views),
                HintAction::SwappedNextPixels => {
                    hinted.track_with_lookahead(t, &views, Some((t + 33_000_000, &changed)))
                }
                HintAction::ShortNextDt => {
                    hinted.track_with_lookahead(t, &views, Some((t + 30_000_000, &views)))
                }
                _ => hinted.track_with_lookahead(t, &views, Some((t + 33_000_000, &views))),
            }
            .unwrap();
            assert!(result.pose.is_some());
            assert_eq!(result, expected);
            assert_eq!(plain.frontend().frame(), hinted.frontend().frame());
        }
    }

    #[cfg(feature = "gpu-wgpu")]
    #[test]
    fn gpu_synchronous_hint_cancellation() {
        #[derive(Clone, Copy)]
        struct Step {
            frame: i64,
            action: HintAction,
            expect_presubmitted: bool,
            expect_lookahead: Option<bool>,
            expect_one_wait: Option<bool>,
        }

        // Each row names the exact cancellation or acceptance rule tested on that frame.
        const SCENARIO: [Step; 13] = [
            Step {
                frame: 1,
                action: HintAction::Normal,
                expect_presubmitted: false,
                expect_lookahead: None,
                expect_one_wait: None,
            },
            Step {
                frame: 2,
                action: HintAction::FlushAfter, // flush discards queued lookahead
                expect_presubmitted: false,
                expect_lookahead: None,
                expect_one_wait: None,
            },
            Step {
                frame: 3,
                action: HintAction::SwappedNextPixels, // frame 3 had lookahead flushed; swaps frame 4's hint
                expect_presubmitted: false,
                expect_lookahead: Some(false),
                expect_one_wait: None,
            },
            Step {
                frame: 4,
                action: HintAction::ShortNextDt, // frame 4 rejects swapped pixels; mis-timestamps frame 5's hint
                expect_presubmitted: false,
                expect_lookahead: Some(false),
                expect_one_wait: None,
            },
            Step {
                frame: 5,
                action: HintAction::Normal, // rejects frame 4's mismatched timestamp
                expect_presubmitted: false,
                expect_lookahead: Some(false),
                expect_one_wait: None,
            },
            Step {
                frame: 6,
                action: HintAction::AddMask, // static mask disables one-wait
                expect_presubmitted: false,
                expect_lookahead: None,
                expect_one_wait: Some(false),
            },
            Step {
                frame: 7,
                action: HintAction::Normal,
                expect_presubmitted: false,
                expect_lookahead: None,
                expect_one_wait: None,
            },
            Step {
                frame: 8,
                action: HintAction::Unhinted, // unhinted track discards lookahead
                expect_presubmitted: false,
                expect_lookahead: Some(false),
                expect_one_wait: None,
            },
            Step {
                frame: 9,
                action: HintAction::Normal, // queues fresh lookahead + presubmits frame 10
                expect_presubmitted: false,
                expect_lookahead: None,
                expect_one_wait: None,
            },
            Step {
                frame: 10,
                action: HintAction::Normal, // steady-state hit: presubmitted + one-wait + lookahead
                expect_presubmitted: true,
                expect_lookahead: Some(true),
                expect_one_wait: Some(true),
            },
            Step {
                frame: 11,
                action: HintAction::DepthDrift(1e-4), // small depth change cancels KLT, keeps pixels
                expect_presubmitted: false,
                expect_lookahead: Some(true),
                expect_one_wait: Some(true),
            },
            Step {
                frame: 12,
                action: HintAction::DepthDrift(-1e-4), // negative depth change cancels KLT, keeps pixels
                expect_presubmitted: false,
                expect_lookahead: Some(true),
                expect_one_wait: Some(true),
            },
            Step {
                frame: 13,
                action: HintAction::ResetAfter, // steady-state hit restored, then reset clears state
                expect_presubmitted: true,
                expect_lookahead: Some(true),
                expect_one_wait: Some(true),
            },
        ];

        let mut plain = make_vio(Backend::Gpu, 1);
        let mut hinted = make_vio(Backend::Gpu, 1);
        let images = load_stereo_pgms();
        let views = views_of(&images);
        let changed = [views[1], views[0]];
        let mut ticks = [0, 0];
        for step in SCENARIO {
            let t = step.frame * 33_000_000;
            push_imu_pair(&mut plain, &mut hinted, &mut ticks, t, t + 33_000_000);
            for vio in [&mut plain, &mut hinted] {
                vio.masks[0].masks.clear();
                match step.action {
                    HintAction::DepthDrift(delta) => {
                        if let FrontendLane::Gpu(flow) = &mut vio.frontend {
                            flow.set_depth_guess(flow.depth_guess() + delta);
                        }
                    }
                    HintAction::AddMask => {
                        vio.masks[0]
                            .masks
                            .push(kornia_staging_imgproc::features::MaskRect {
                                x: 100.0,
                                y: 100.0,
                                w: 200.0,
                                h: 200.0,
                            });
                    }
                    _ => {}
                }
            }
            let expected = plain.track(t, &views).unwrap();
            let result = match step.action {
                HintAction::Unhinted => hinted.track(t, &views),
                HintAction::SwappedNextPixels => {
                    hinted.track_with_lookahead(t, &views, Some((t + 33_000_000, &changed)))
                }
                HintAction::ShortNextDt => {
                    hinted.track_with_lookahead(t, &views, Some((t + 30_000_000, &views)))
                }
                _ => hinted.track_with_lookahead(t, &views, Some((t + 33_000_000, &views))),
            }
            .unwrap();
            assert_eq!(result.t_ns, t, "frame {}", step.frame);
            assert!(result.pose.is_some(), "frame {}", step.frame);
            assert_eq!(result, expected, "frame {}", step.frame);
            assert_eq!(
                plain.frontend().frame(),
                hinted.frontend().frame(),
                "frame {}",
                step.frame
            );
            let flow = hinted.frontend_timings().flow;
            assert_eq!(
                flow.gpu_presubmitted, step.expect_presubmitted,
                "presubmitted mismatch on frame {}",
                step.frame
            );
            if let Some(want) = step.expect_lookahead {
                assert_eq!(
                    flow.gpu_lookahead, want,
                    "lookahead mismatch on frame {}",
                    step.frame
                );
            }
            if let Some(want) = step.expect_one_wait {
                assert_eq!(
                    flow.gpu_one_wait, want,
                    "one_wait mismatch on frame {}",
                    step.frame
                );
            }
            match step.action {
                HintAction::FlushAfter => assert!(hinted.flush().unwrap().is_none()),
                HintAction::ResetAfter => {
                    hinted.reset().unwrap();
                    assert_eq!(hinted.frontend().frame_counter(), 0);
                }
                _ => {}
            }
        }
    }

    /// Assert that pre-marginalization depth prediction stays bit-exact with post-marginalization
    /// depth so presubmitted GPU KLT hints are actually accepted across keyframe marginalization.
    #[cfg(feature = "gpu-wgpu")]
    #[test]
    fn gpu_hints_are_accepted_across_marginalization() {
        use kornia_staging_imgproc::test_fixtures::Pgm;

        let (mut cfg, calib) = msdmi_config_and_calib();
        // Compact window so marginalization runs frequently inside a short synthetic sequence.
        cfg.vio_max_states = 3;
        cfg.vio_max_kfs = 3;
        cfg.vio_min_frames_after_kf = 1;
        let opts = frontend::flow::FrontendOptions {
            threads: 1,
            ..Default::default()
        };
        let mut plain =
            Vio::<f32>::with_backend(cfg.clone(), calib.clone(), opts, Backend::Gpu).unwrap();
        let mut hinted = Vio::<f32>::with_backend(cfg, calib, opts, Backend::Gpu).unwrap();

        let base = load_stereo_pgms();
        // Shift images horizontally by 2 px per frame so tracks move and trigger keyframes + marg.
        let shift_image = |src: &Pgm, dx: usize| -> Pgm {
            let (w, h) = (src.width, src.height);
            let mut pixels = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    pixels[y * w + x] = src.pixels[y * w + (x + dx) % w];
                }
            }
            Pgm {
                width: w,
                height: h,
                pixels,
            }
        };
        let frames: Vec<[Pgm; 2]> = (0..18)
            .map(|i| [shift_image(&base[0], i * 2), shift_image(&base[1], i * 2)])
            .collect();

        let mut ticks = [0i64, 0];
        let mut marg_frames = 0usize;
        let mut accepted_after_marg = 0usize;
        let mut prev_had_marg = false;
        for i in 0..frames.len() - 1 {
            let t = (i as i64 + 1) * 33_000_000;
            let next_t = (i as i64 + 2) * 33_000_000;
            push_imu_pair(&mut plain, &mut hinted, &mut ticks, t, next_t);
            let cur_views = views_of(&frames[i]);
            let next_views = views_of(&frames[i + 1]);
            let expected = plain.track(t, &cur_views).unwrap();
            let result = hinted
                .track_with_lookahead(t, &cur_views, Some((next_t, &next_views)))
                .unwrap();
            assert_eq!(result, expected, "frame {i}");
            let flow = hinted.frontend_timings().flow;
            if prev_had_marg && flow.gpu_presubmitted {
                accepted_after_marg += 1;
            }
            prev_had_marg = hinted
                .last_stats
                .as_ref()
                .is_some_and(|s| s.marginalization.is_some());
            if prev_had_marg {
                marg_frames += 1;
            }
        }
        assert!(
            marg_frames >= 5,
            "expected >= 5 marginalization frames, got {marg_frames}"
        );
        assert!(
            accepted_after_marg >= 3,
            "expected >= 3 presubmitted GPU hints accepted across marginalization, got {accepted_after_marg}"
        );
    }
}
