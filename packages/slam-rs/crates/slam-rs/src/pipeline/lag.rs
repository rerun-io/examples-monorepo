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
        let run_est = || -> Result<_, estimator::EstimatorError> {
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
        };
        let (flow, estimated, wait_ns) = if let Some(worker_pool) = lag_worker.as_ref() {
            let mut estimated = None;
            let mut flow = Ok(());
            let mut wait_mark = None;
            worker_pool.in_place_scope(|scope| {
                scope.spawn(|_| {
                    if let Ok(run) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_est))
                    {
                        estimated = Some(run);
                    }
                });
                flow = frontend
                    .process_frame_input(t_ns, frames.view(), prediction, masks)
                    .map(|_| ());
                wait_mark = Some(std::time::Instant::now());
            });
            (
                flow,
                estimated.ok_or(VioError::EstimatorPanicked),
                wait_mark.map_or(0, duration_ns),
            )
        } else {
            std::thread::scope(|scope| -> Result<_, VioError> {
                let worker = std::thread::Builder::new()
                    .name("slam-rs-estimator".to_owned())
                    .spawn_scoped(scope, run_est)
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
        let (nav0, g) = (latest.pose_vel_state(), self.gravity());
        let predict_at = |target: i64| -> Result<crate::lie::Se3<f64>, VioError> {
            if target == latest.t_ns {
                return Ok(latest.t_w_i);
            }
            let mut pim = kornia_staging_sensors::imu::IntegratedImuMeasurement::new(
                latest.t_ns,
                &latest.bias_gyro,
                &latest.bias_accel,
            );
            let mut samples = self.frontend_imu.iter();
            crate::imu::accumulate_state_to(
                &mut pim,
                None,
                || {
                    samples
                        .next()
                        .map(|s| super::calibrated(&self.calib_f32, s))
                },
                latest.t_ns,
                target,
            )?;
            Ok(pim.predict_state(&nav0, &g).t_w_i)
        };
        Ok(frontend::flow::PosePrediction {
            t_w_i_previous: predict_at(previous_t_ns)?.cast(),
            t_w_i_current: predict_at(t_ns)?.cast(),
        })
    }
}
