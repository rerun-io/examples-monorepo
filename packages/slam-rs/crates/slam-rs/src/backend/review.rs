//! Owned, bounded copies of stage evidence. Reviews never hold the backend's map lock.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use super::loop_closing::{LoopDetection, LoopOutcome, LoopStages};
use super::{KeyframeMap, PgoRun};
use crate::lie::Se3;
use crate::types::{CamId, FrameId, TimeCamId};

const MAX_PENDING: usize = 256;
pub(super) const MAX_GRAPH_NODES: usize = 256;
pub(super) const MAX_GRAPH_EDGES: usize = 768;
const MAX_PIXELS: usize = 128;

#[derive(Debug, Clone, Copy)]
pub struct ReviewPixel {
    pub camera: CamId,
    pub xy: [f32; 2],
}

#[derive(Debug)]
pub struct LoopImages {
    pub query_pose: Se3<f64>,
    pub candidate_pose: Se3<f64>,
    pub query_pixels: Vec<ReviewPixel>,
    pub candidate_pixels: Vec<ReviewPixel>,
}

impl LoopImages {
    pub(super) fn capture(map: &KeyframeMap, hit: &LoopDetection) -> Option<Self> {
        let query_pose = map.keyframe(hit.current)?.pose;
        let candidate_pose = map.keyframe(hit.candidate)?.pose;
        let query_pixels = hit
            .matches
            .iter()
            .take(MAX_PIXELS)
            .map(|m| ReviewPixel {
                camera: m.cam,
                xy: m.pixel.into(),
            })
            .collect();
        let candidate_pixels = hit
            .matches
            .iter()
            .take(MAX_PIXELS)
            .filter_map(|m| {
                let (image, pixel) = map
                    .landmark(m.landmark)?
                    .obs
                    .range(
                        TimeCamId::new(hit.candidate, 0)
                            ..=TimeCamId::new(hit.candidate, usize::MAX),
                    )
                    .next()?;
                Some(ReviewPixel {
                    camera: image.cam_id,
                    xy: (*pixel).into(),
                })
            })
            .collect();
        Some(Self {
            query_pose,
            candidate_pose,
            query_pixels,
            candidate_pixels,
        })
    }
}

#[derive(Debug)]
pub struct VerifiedLoop {
    pub images: LoopImages,
    pub drift_m: f64,
    pub drift_deg: f64,
    pub outcome: LoopOutcome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VerificationGate {
    SharedTrackOrMissingDescriptors,
    InitialMatches,
    IslandMatches,
    Pnp,
    ReprojectionPnp,
    Verified,
}

impl VerificationGate {
    pub fn label(self) -> &'static str {
        match self {
            Self::SharedTrackOrMissingDescriptors => "shared track or missing descriptors",
            Self::InitialMatches => "initial matches",
            Self::IslandMatches => "island matches",
            Self::Pnp => "PnP",
            Self::ReprojectionPnp => "reprojection PnP",
            Self::Verified => "verified",
        }
    }
}

#[derive(Debug)]
pub struct CandidateReview {
    pub frame: FrameId,
    pub stages: LoopStages,
    pub gate: VerificationGate,
}

#[derive(Debug, Default)]
pub struct LoopReview {
    pub current: FrameId,
    pub retrieved: usize,
    pub candidate: Option<CandidateReview>,
    pub verified: Option<VerifiedLoop>,
}

impl LoopReview {
    /// Furthest gate first; within one gate take the strongest support, then keep retrieval order.
    pub(super) fn consider(&mut self, frame: FrameId, stages: LoopStages, gate: VerificationGate) {
        let score = |gate, stages: LoopStages| {
            (
                gate,
                stages.reprojection_inliers,
                stages.inliers,
                stages.island_matches,
                stages.initial_matches,
            )
        };
        if self
            .candidate
            .as_ref()
            .is_none_or(|old| score(gate, stages) > score(old.gate, old.stages))
        {
            self.candidate = Some(CandidateReview {
                frame,
                stages,
                gate,
            });
        }
    }
}

#[derive(Debug)]
pub struct PgoReview {
    pub run: PgoRun,
    pub before: Vec<[f64; 3]>,
    pub after: Vec<[f64; 3]>,
    pub edges: Vec<[usize; 2]>,
    pub fixed: Vec<bool>,
    pub nodes: usize,
    pub graph_edges: usize,
    pub solve_ns: u64,
}

#[derive(Debug)]
enum Review {
    Loop(LoopReview),
    Pgo(PgoReview),
}

#[derive(Debug, Default)]
struct PendingReviews {
    events: VecDeque<Review>,
    pgo_solves: u64,
    dropped: u64,
}

#[derive(Debug, Default)]
pub struct ReviewBatch {
    pub loops: Vec<LoopReview>,
    pub pgo: Vec<PgoReview>,
    pub pgo_solves: u64,
    pub dropped: u64,
}

#[derive(Debug, Clone, Default)]
pub struct StageReviews(Arc<Mutex<PendingReviews>>);

impl StageReviews {
    pub(super) fn push_loop(&self, review: LoopReview) {
        self.push(Review::Loop(review));
    }

    pub(super) fn push_pgo(&self, review: PgoReview) {
        self.push(Review::Pgo(review));
    }

    fn push(&self, event: Review) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.pgo_solves += u64::from(matches!(event, Review::Pgo(_)));
        if state.events.len() == MAX_PENDING {
            state.dropped += 1;
        } else {
            state.events.push_back(event);
        }
    }

    /// Transfer a small batch to the observer. A concurrent backend publisher can always win the slot.
    pub fn take(&self, limit: usize) -> Option<ReviewBatch> {
        let mut state = self.0.try_lock().ok()?;
        let mut batch = ReviewBatch {
            pgo_solves: state.pgo_solves,
            dropped: state.dropped,
            ..ReviewBatch::default()
        };
        for _ in 0..limit {
            match state.events.pop_front() {
                Some(Review::Loop(event)) => batch.loops.push(event),
                Some(Review::Pgo(event)) => batch.pgo.push(event),
                None => break,
            }
        }
        Some(batch)
    }
}
