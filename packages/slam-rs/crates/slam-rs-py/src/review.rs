//! Named Python objects for the optional diagnostic stream.

use pyo3::prelude::*;
use slam_rs::backend::{self, review};
use slam_rs::estimator::{self, EvictionReason};

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct ReviewPixel {
    pub camera: usize,
    pub xy: [f32; 2],
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct CandidateReview {
    pub frame: i64,
    pub gate: &'static str,
    pub initial_matches: usize,
    pub island_matches: usize,
    pub pnp_inliers: usize,
    pub reprojection_matches: usize,
    pub reprojection_inliers: usize,
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct VerifiedLoop {
    pub query_pose: [f64; 7],
    pub candidate_pose: [f64; 7],
    pub query_pixels: Vec<ReviewPixel>,
    pub candidate_pixels: Vec<ReviewPixel>,
    pub drift_m: f64,
    pub drift_deg: f64,
    pub outcome: &'static str,
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct LoopReview {
    pub current: i64,
    pub retrieved: usize,
    pub candidate: Option<CandidateReview>,
    pub verified: Option<VerifiedLoop>,
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct PgoReview {
    pub current: i64,
    pub candidate: i64,
    pub moved: usize,
    pub dropped_edges: usize,
    pub iterations: usize,
    pub before: Vec<[f64; 3]>,
    pub after: Vec<[f64; 3]>,
    pub edges: Vec<[usize; 2]>,
    pub fixed: Vec<bool>,
    pub total_nodes: usize,
    pub total_edges: usize,
    pub solve_ns: u64,
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
pub struct ReviewBatch {
    pub loops: Vec<LoopReview>,
    pub pgo: Vec<PgoReview>,
    pub pgo_solves: u64,
    pub dropped: u64,
}

#[pymethods]
impl ReviewBatch {
    #[getter]
    fn has_events(&self) -> bool {
        !(self.loops.is_empty() && self.pgo.is_empty())
    }
}

impl From<review::ReviewBatch> for ReviewBatch {
    fn from(batch: review::ReviewBatch) -> Self {
        let convert = |pixels: Vec<review::ReviewPixel>| {
            pixels
                .into_iter()
                .map(|p| ReviewPixel {
                    camera: p.camera,
                    xy: p.xy,
                })
                .collect()
        };
        let loops = batch
            .loops
            .into_iter()
            .map(|event| LoopReview {
                current: event.current,
                retrieved: event.retrieved,
                candidate: event.candidate.map(|candidate| CandidateReview {
                    frame: candidate.frame,
                    gate: candidate.gate.label(),
                    initial_matches: candidate.stages.initial_matches,
                    island_matches: candidate.stages.island_matches,
                    pnp_inliers: candidate.stages.inliers,
                    reprojection_matches: candidate.stages.reprojection_matches,
                    reprojection_inliers: candidate.stages.reprojection_inliers,
                }),
                verified: event.verified.map(|verified| VerifiedLoop {
                    query_pose: slam_rs::pose_to_xyzw(&verified.images.query_pose),
                    candidate_pose: slam_rs::pose_to_xyzw(&verified.images.candidate_pose),
                    query_pixels: convert(verified.images.query_pixels),
                    candidate_pixels: convert(verified.images.candidate_pixels),
                    drift_m: verified.drift_m,
                    drift_deg: verified.drift_deg,
                    outcome: match verified.outcome {
                        backend::LoopOutcome::Fused { .. } => "fused",
                        backend::LoopOutcome::Optimized { .. } => "optimized",
                        backend::LoopOutcome::NeedsPgo => "needs_pgo",
                    },
                }),
            })
            .collect();
        let pgo = batch
            .pgo
            .into_iter()
            .map(|event| PgoReview {
                current: event.run.current,
                candidate: event.run.candidate,
                moved: event.run.moved,
                dropped_edges: event.run.dropped_edges,
                iterations: event.run.iterations,
                before: event.before,
                after: event.after,
                edges: event.edges,
                fixed: event.fixed,
                total_nodes: event.nodes,
                total_edges: event.graph_edges,
                solve_ns: event.solve_ns,
            })
            .collect();
        Self {
            loops,
            pgo,
            pgo_solves: batch.pgo_solves,
            dropped: batch.dropped,
        }
    }
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct ImuReview {
    pub dt_ns: i64,
    pub delta_rotation: [f32; 3],
    pub delta_position: [f32; 3],
    pub delta_velocity: [f32; 3],
    pub variance: [f32; 9],
    pub predicted_translation: [f32; 3],
    pub predicted_quaternion: [f32; 4],
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct WindowEviction {
    pub frame: i64,
    pub reason: &'static str,
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct NavigationReview {
    pub velocity: [f32; 3],
    pub gyro_bias: [f32; 3],
    pub accel_bias: [f32; 3],
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct LmCosts {
    pub visual: f32,
    pub imu: f32,
    pub prior: f32,
}

#[pyclass(module = "slam_rs._core", frozen, get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct EstimatorReview {
    pub lm_accepted_reduction: f64,
    pub lm_costs: Option<LmCosts>,
    pub navigation: Option<NavigationReview>,
    pub imu: Option<ImuReview>,
    pub connected: usize,
    pub total: usize,
    pub evictions: Vec<WindowEviction>,
    pub state_count: usize,
    pub pose_only_count: usize,
    pub frames_since_keyframe: i32,
}

impl EstimatorReview {
    pub fn capture(
        window: &estimator::WindowSnapshot<f32>,
        stats: &estimator::FrameStats<f32>,
    ) -> Self {
        Self {
            lm_accepted_reduction: stats
                .lm
                .iter()
                .filter(|step| step.accepted)
                .fold(0.0, |total, step| total + f64::from(step.f_diff)),
            lm_costs: stats
                .lm
                .iter()
                .rev()
                .find(|step| step.accepted)
                .map(|step| LmCosts {
                    visual: step.vision_error,
                    imu: step.imu_error,
                    prior: step.marg_prior_error,
                }),
            navigation: window
                .states
                .last()
                .and_then(|state| state.vel_bias)
                .map(|value| NavigationReview {
                    velocity: value.vel_w_i.into(),
                    gyro_bias: value.bias_gyro.into(),
                    accel_bias: value.bias_accel.into(),
                }),
            imu: stats.imu_span.map(|span| ImuReview {
                dt_ns: span.dt_ns,
                delta_rotation: span.delta_rotation.into(),
                delta_position: span.delta_position.into(),
                delta_velocity: span.delta_velocity.into(),
                variance: span.variance,
                predicted_translation: span.predicted_pose.translation.into(),
                predicted_quaternion: span.predicted_pose.rotation.quaternion_xyzw(),
            }),
            connected: stats.connected[0],
            total: stats.connected[0] + stats.unconnected[0],
            evictions: stats
                .marginalization
                .as_ref()
                .map_or_else(Vec::new, |value| {
                    value
                        .evictions
                        .iter()
                        .map(|eviction| WindowEviction {
                            frame: eviction.frame_id,
                            reason: match eviction.reason {
                                EvictionReason::FeatureRatio => "low feature support",
                                EvictionReason::DistanceScore => "distance score",
                                EvictionReason::ForwardVector => "viewing direction",
                            },
                        })
                        .collect()
                }),
            state_count: window.states.len(),
            pose_only_count: window.poses.len(),
            frames_since_keyframe: stats.frames_after_kf,
        }
    }
}
