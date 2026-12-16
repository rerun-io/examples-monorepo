//! Shared replay timing and map-finishing summaries for native CLI and iOS runners.

use serde::Serialize;
#[cfg(feature = "backend")]
use std::time::Instant;

use super::ReplayRun;
use crate::Backend;

/// Frame counts broken down by GPU submission/readback path.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct GpuPathFrames {
    pub total: usize,
    pub lookahead: usize,
    pub one_wait: usize,
}

/// Per-frame mean frontend stage timings in milliseconds.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct FrontendMsMean {
    pub pyramid: f64,
    pub detect: f64,
    pub track: f64,
    pub stereo: f64,
    pub imu: f64,
}

/// Per-frame mean estimator stage timings (ms) and optimization totals.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct EstimatorMsMean {
    pub predict: f64,
    pub keyframe: f64,
    pub optimize: f64,
    pub linearize: f64,
    pub solver: f64,
    pub back_substitution: f64,
    pub error: f64,
    pub marginalize: f64,
    pub measure: f64,
    pub overlap_estimator: f64,
    pub overlap_wait: f64,
    pub keyframes: usize,
    pub lm_iters: usize,
}

/// Shared replay timing breakdown emitted identically by CLI and iOS runners.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ReplayTimingSummary {
    pub gpu_path_frames: GpuPathFrames,
    pub frontend_ms_mean: FrontendMsMean,
    pub estimator_ms_mean: EstimatorMsMean,
}

/// Global BA report section serialized into replay summary JSON (`null`, `{"failed": ...}`, or timings).
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum GbaSummary {
    Failed {
        failed: String,
    },
    Succeeded {
        keyframes: usize,
        attempts: usize,
        build_s: f64,
        solve_s: f64,
        apply_s: f64,
    },
}

impl GbaSummary {
    #[cfg(feature = "backend")]
    pub fn from_map(map: Option<&crate::backend::MapResult>) -> (Option<Self>, Option<String>) {
        let gba_failure = map
            .and_then(|m| m.gba_failure.as_ref())
            .map(|error| format!("global BA: {error}"));
        let summary = match (map.and_then(|m| m.gba.as_ref()), &gba_failure) {
            (_, Some(reason)) => Some(Self::Failed {
                failed: reason.clone(),
            }),
            (Some(gba), None) => Some(Self::Succeeded {
                keyframes: gba.counts.keyframes,
                attempts: gba.report.iterations.len(),
                build_s: gba.build_s,
                solve_s: gba.solve_s,
                apply_s: gba.apply_s,
            }),
            (None, None) => None,
        };
        (summary, gba_failure)
    }
}

/// Result of finishing the map backend and re-anchoring a completed replay.
#[derive(Debug, Clone)]
pub struct FinishedReplay {
    pub finish_map_s: f64,
    pub gba: Option<GbaSummary>,
    pub gba_failure: Option<String>,
    pub final_poses: Vec<[f64; 7]>,
}

impl ReplayRun {
    /// Compute the shared GPU-path, frontend, and estimator mean-timing summary.
    pub fn timing_summary(&self, backend: Backend) -> ReplayTimingSummary {
        let denom = self.processed_frames.max(1) as f64;
        let per_frame = |ns: u64| ns as f64 / 1e6 / denom;
        ReplayTimingSummary {
            gpu_path_frames: GpuPathFrames {
                total: if backend == Backend::Gpu {
                    self.processed_frames
                } else {
                    0
                },
                lookahead: self.gpu_lookahead_frames,
                one_wait: self.gpu_one_wait_frames,
            },
            frontend_ms_mean: FrontendMsMean {
                pyramid: per_frame(self.pyramid_ns),
                detect: per_frame(self.detect_ns),
                track: per_frame(self.track_ns),
                stereo: per_frame(self.stereo_ns),
                imu: per_frame(self.imu_ns),
            },
            estimator_ms_mean: EstimatorMsMean {
                predict: per_frame(self.estimator_timings.predict_ns),
                keyframe: per_frame(self.estimator_timings.keyframe_ns),
                optimize: per_frame(self.estimator_timings.optimize_ns),
                linearize: per_frame(self.estimator_timings.linearize_ns),
                solver: per_frame(self.estimator_timings.solver_ns),
                back_substitution: per_frame(self.estimator_timings.back_substitution_ns),
                error: per_frame(self.estimator_timings.error_ns),
                marginalize: per_frame(self.estimator_timings.marginalize_ns),
                measure: per_frame(self.estimator_timings.measure_ns),
                overlap_estimator: per_frame(self.overlap_estimator_ns),
                overlap_wait: per_frame(self.overlap_wait_ns),
                keyframes: self.keyframes,
                lm_iters: self.lm_iters,
            },
        }
    }

    /// Finish the map backend (when compiled with `backend`) and re-anchor published poses.
    ///
    /// Without `backend`, returns the published poses unchanged with zero `finish_map_s`.
    ///
    /// # Errors
    ///
    /// Returns a formatted error if re-anchoring onto the finished map fails.
    pub fn finish(&mut self, run_gba: bool) -> Result<FinishedReplay, String> {
        #[cfg(feature = "backend")]
        {
            let finish_started = Instant::now();
            let map = self.vio.finish_map(run_gba);
            let finish_map_s = finish_started.elapsed().as_secs_f64();
            let (gba, gba_failure) = GbaSummary::from_map(map.as_ref());
            let final_poses = match &map {
                Some(map) => self
                    .reanchor(map)
                    .map_err(|error| format!("re-anchoring: {error}"))?,
                None => self.published.iter().map(|&(_, pose)| pose).collect(),
            };
            Ok(FinishedReplay {
                finish_map_s,
                gba,
                gba_failure,
                final_poses,
            })
        }
        #[cfg(not(feature = "backend"))]
        {
            let _ = run_gba;
            Ok(FinishedReplay {
                finish_map_s: 0.0,
                gba: None,
                gba_failure: None,
                final_poses: self.published.iter().map(|&(_, pose)| pose).collect(),
            })
        }
    }
}
