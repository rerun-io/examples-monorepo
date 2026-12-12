//! One-frame-lag frontend/estimator scheduling (M7).

use super::{Vio, VioError, VioResult};
use crate::{duration_ns, estimator, frontend, types};
use kornia_staging_algebra::Scalar;

/// Wall times for the estimator running beside the frontend, in nanoseconds.
/// These overlap the frontend timers and must not be added to them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverlapTimings {
    /// Full estimator call, including any preceding D84 solve.
    pub estimator_ns: u64,
    /// Time waiting for the estimator after the frontend completed.
    pub wait_ns: u64,
}

impl<S: Scalar> Vio<S> {
    /// Timings for the last estimator work beside the frontend; zero at startup.
    pub fn overlap_timings(&self) -> OverlapTimings {
        self.overlap_timings
    }

    /// Drain the last queued frameset, returning its pose exactly once.
    ///
    /// Call at the end of a lagged stream. With lag disabled, or after a drain,
    /// returns `None`. Also finishes any D84 solve before exposing the window.
    /// The returned pose keeps D84's pre-solve publication rule. Tracking may
    /// resume after a drain; the next accepted frame starts a new queue.
    ///
    /// # Errors
    /// The estimator's measurement, joint-solve or marginalization errors.
    pub fn flush(&mut self) -> Result<Option<VioResult>, VioError> {
        self.last_deferred = None;
        self.overlap_timings = OverlapTimings::default();
        let result = if let Some(observations) = self.pending_observations.take() {
            let mark = std::time::Instant::now();
            let t_ns = observations.t_ns;
            self.last_deferred = self
                .estimator
                .finish_deferred_keyframe(self.estimator_pool.as_ref())?
                .map(Box::new);
            let outcome = self
                .estimator
                .process_frame(observations, self.estimator_pool.as_ref())?;
            self.overlap_timings.estimator_ns = duration_ns(mark);
            Some(self.accept_outcome(t_ns, outcome)?)
        } else {
            None
        };
        self.finish_deferred_keyframe()?;
        self.flush_backend();
        Ok(result)
    }

    pub(super) fn process_frame_beside_estimator(
        &mut self,
        t_ns: i64,
        prediction: &frontend::flow::PosePrediction,
    ) -> Result<Option<(i64, estimator::FrameOutcome<S>)>, VioError> {
        self.overlap_timings = OverlapTimings::default();
        let observations = self.pending_observations.as_ref().cloned();
        if observations.is_none() && !self.estimator.has_deferred_keyframe() {
            self.frontend
                .process_frame_input(t_ns, self.frames.view(), prediction, &self.masks)?;
            return Ok(None);
        }
        // On the CPU lane the frontend owns `estimator_pool` while the estimator runs beside it;
        // on the GPU lane the CPU pool is free and accelerates estimator linearization/QR.
        let Self {
            frontend,
            estimator,
            frames,
            masks,
            estimator_pool,
            lag_worker,
            ..
        } = self;
        let est_pool = if frontend.backend() == crate::Backend::Gpu {
            estimator_pool.as_ref()
        } else {
            None
        };
        let (flow, estimated, wait_ns) = if let Some(worker_pool) = lag_worker.as_ref() {
            type LagEstResult<S> = Result<
                (
                    Option<(i64, estimator::FrameOutcome<S>)>,
                    Option<estimator::DeferredKeyframeStats<S>>,
                    u64,
                ),
                estimator::EstimatorError,
            >;
            let mut estimated: Option<LagEstResult<S>> = None;
            let mut flow = Ok(());
            let mut wait_mark: Option<std::time::Instant> = None;
            let estimated_slot = &mut estimated;
            worker_pool.in_place_scope(|scope| {
                scope.spawn(|_| {
                    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mark = std::time::Instant::now();
                        let deferred = estimator.finish_deferred_keyframe(est_pool)?;
                        let outcome = observations
                            .map(|frame| {
                                let t_ns = frame.t_ns;
                                estimator
                                    .process_frame(frame, est_pool)
                                    .map(|result| (t_ns, result))
                            })
                            .transpose()?;
                        Ok((outcome, deferred, duration_ns(mark)))
                    }));
                    if let Ok(run) = caught {
                        *estimated_slot = Some(run);
                    }
                });
                flow = frontend
                    .process_frame_input(t_ns, frames.view(), prediction, masks)
                    .map(|_| ());
                wait_mark = Some(std::time::Instant::now());
            });
            let wait_ns = wait_mark.map_or(0, duration_ns);
            let estimated = estimated.ok_or(VioError::EstimatorPanicked);
            (flow, estimated, wait_ns)
        } else {
            std::thread::scope(|scope| -> Result<_, VioError> {
                let worker = std::thread::Builder::new()
                    .name("slam-rs-estimator".to_owned())
                    .spawn_scoped(scope, || {
                        let mark = std::time::Instant::now();
                        let deferred = estimator.finish_deferred_keyframe(est_pool)?;
                        let outcome = observations
                            .map(|frame| {
                                let t_ns = frame.t_ns;
                                estimator
                                    .process_frame(frame, est_pool)
                                    .map(|result| (t_ns, result))
                            })
                            .transpose()?;
                        Ok::<_, estimator::EstimatorError>((outcome, deferred, duration_ns(mark)))
                    })
                    .map_err(|error| VioError::EstimatorThread(error.to_string()))?;
                let flow = frontend
                    .process_frame_input(t_ns, frames.view(), prediction, masks)
                    .map(|_| ());
                let mark = std::time::Instant::now();
                let estimated = worker.join().map_err(|_| VioError::EstimatorPanicked);
                Ok((flow, estimated, duration_ns(mark)))
            })?
        };
        let (outcome, deferred, estimator_ns) = estimated??;
        self.pending_observations = None;
        self.last_deferred = deferred.map(Box::new);
        self.overlap_timings = OverlapTimings {
            estimator_ns,
            wait_ns,
        };
        flow?;
        Ok(outcome)
    }

    /// Retain the extra IMU interval and predict both image poses from the
    /// same published state. Using the old state's pose directly as "previous"
    /// would incorrectly give KLT a two-frame displacement for one-frame images.
    pub(super) fn lagged_prediction(
        &mut self,
        t_ns: i64,
        latest: &types::PoseVelBiasState<f64>,
    ) -> Result<frontend::flow::PosePrediction, VioError> {
        self.drop_frontend_imu_through(latest.t_ns);
        let previous_t_ns = self.last_frame_t_ns.unwrap_or(latest.t_ns);
        let nav0 = latest.pose_vel_state();
        let g = self.gravity();
        let mut samples = self.frontend_imu.iter();
        let mut pop = || {
            samples
                .next()
                .map(|sample| super::calibrated(&self.calib_f32, sample))
        };
        let mut pim = kornia_staging_sensors::imu::IntegratedImuMeasurement::new(
            latest.t_ns,
            &latest.bias_gyro,
            &latest.bias_accel,
        );
        let mut pending: Option<crate::imu::Popped<f64>> = pop();
        while let Some((s_t, _, _)) = pending {
            if s_t > latest.t_ns {
                break;
            }
            pending = pop();
        }
        // Single-pass kinematic integration from `latest.t_ns` -> `previous_t_ns` -> `t_ns`.
        // Closing `previous_t_ns` on a clone keeps the common prefix bit-exact with two passes.
        let t_w_i_previous = if previous_t_ns == latest.t_ns {
            latest.t_w_i
        } else if previous_t_ns < latest.t_ns {
            return Err(crate::imu::AccumulateError::NonMonotonicFrames {
                t0_ns: latest.t_ns,
                t1_ns: previous_t_ns,
            }
            .into());
        } else {
            while let Some((s_t, gyro, accel)) = pending {
                if s_t > previous_t_ns {
                    break;
                }
                pim.integrate_calibrated_state_only(s_t, &accel, &gyro)
                    .map_err(crate::imu::AccumulateError::from)?;
                pending = pop();
            }
            if pim.start_timestamp_ns() + pim.dt_ns() < previous_t_ns {
                let Some((_, gyro, accel)) = pending else {
                    return Err(crate::imu::AccumulateError::MissingSampleAfterFrame {
                        t1_ns: previous_t_ns,
                    }
                    .into());
                };
                let mut prev_pim = pim;
                prev_pim
                    .integrate_calibrated_state_only(previous_t_ns, &accel, &gyro)
                    .map_err(crate::imu::AccumulateError::from)?;
                prev_pim.predict_state(&nav0, &g).t_w_i
            } else {
                pim.predict_state(&nav0, &g).t_w_i
            }
        };
        let t_w_i_current = if t_ns == latest.t_ns {
            latest.t_w_i
        } else if t_ns < latest.t_ns {
            return Err(crate::imu::AccumulateError::NonMonotonicFrames {
                t0_ns: latest.t_ns,
                t1_ns: t_ns,
            }
            .into());
        } else {
            while let Some((s_t, gyro, accel)) = pending {
                if s_t > t_ns {
                    break;
                }
                pim.integrate_calibrated_state_only(s_t, &accel, &gyro)
                    .map_err(crate::imu::AccumulateError::from)?;
                pending = pop();
            }
            if pim.start_timestamp_ns() + pim.dt_ns() < t_ns {
                let Some((_, gyro, accel)) = pending else {
                    return Err(crate::imu::AccumulateError::MissingSampleAfterFrame { t1_ns: t_ns }
                        .into());
                };
                pim.integrate_calibrated_state_only(t_ns, &accel, &gyro)
                    .map_err(crate::imu::AccumulateError::from)?;
            }
            pim.predict_state(&nav0, &g).t_w_i
        };
        Ok(frontend::flow::PosePrediction {
            t_w_i_previous: t_w_i_previous.cast(),
            t_w_i_current: t_w_i_current.cast(),
        })
    }
}
