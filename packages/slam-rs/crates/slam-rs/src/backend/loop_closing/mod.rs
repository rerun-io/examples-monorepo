//! Loop closing (RootSLAM §III-B; `loop_closing.cpp:120-694`,
//! `map_database.cpp:164-336`; DESIGN §3 rows 7-11, PR b2).
//!
//! At each new keyframe:
//!
//! 1. **Index.** Describe the keyframe's tracked keypoints (rotated BRIEF on its
//!    own images, the only images loop closing reads, dropped after its query:
//!    DESIGN §2.2), and add one bag of words per camera to the HashBoW database.
//! 2. **Retrieve.** Query with every camera's bag (B5; camera 0 under
//!    `rootslam-parity`), score each keyframe by its best (query camera, entry
//!    camera) pair before keeping the best N (B4), sort by score then id and
//!    accept the first that passes in that order (B3). Candidates are at least
//!    `frame_time_margin_s` older.
//! 3. **Validate** each candidate until one passes: reject it if it shares a
//!    tracked keypoint with the current keyframe (covisible, not a loop);
//!    match keyframe to keyframe (mutual, Hamming < 70, strict ratio 1.2: B6,
//!    B17; ids without a descriptor are skipped: B7); read the island (the
//!    candidate and its strongest covisibility neighbours) and match against
//!    its landmarks; GP3P RANSAC on the rig (#614) with its minimum inlier
//!    count; then the reprojection pass: unmatched landmarks of the candidate
//!    are projected with the PnP pose and searched for in a 16 px window of
//!    the current images, on a local copy of the matches (B8), and PnP runs
//!    again. The final PnP alone has the ratio gate `inliers >= 0.5 x` the
//!    matches it was fed (B1, DESIGN §4; B2), also RANSAC's acceptance bound.
//!
//! Then, in the same query (no stamp or cull runs in between, so the island
//! needs no protection: B10), apply measures the drift the loop would
//! correct; a small one fuses at once (landmark fusion, [`LoopFusion`], B9, and
//! a loop edge in the covisibility graph); a large one first runs the
//! pose-graph optimization ([`super::pgo`], PR c2), then fuses the same way.

mod window;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

use kornia_bow::BoW;
use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::{OrbDetector, OrbFeatures, OrbScratch, PreparedOrbU8};
use kornia_staging_3d::pose::gp3p::GeneralizedCorrespondence;
use kornia_staging_3d::pose::gp3p::ransac::{Gp3pRansacConfig, IterationSchedule, gp3p_ransac};
use kornia_staging_bow::hash_bow::{FrameCamId, HashBow};
use kornia_staging_imgproc::features::{Descriptor256, MatchConfig, match_mutual};
use nalgebra::{Vector2, Vector3, Vector4};
use rayon::prelude::*;

use super::pgo::PgoState;
use super::{MapBackend, MapEvent};
use crate::calib::BasaltCamera;
use crate::camera::SlamCamera;
use crate::config::{LoopClosingConfig, LoopQueryCameras};
use crate::estimator::{ImageSlot, KeyframeImageRef, KeyframeImages};
use crate::lie::Se3;
use crate::types::{CamId, FrameId, KeypointId, LandmarkId, TimeCamId};

/// Minimum landmark inverse distance (1 / 500 m) accepted for loop-closing PnP
/// and reprojection: distant skybox/horizon points have negligible parallax and
/// let pure-rotation matches hallucinate arbitrary translations.
const MIN_LOOP_INV_DIST: f64 = 2e-3;

/// One camera's descriptors in ID order, contiguous for Hamming matching.
#[derive(Debug, Clone, Default)]
struct DescriptorSet {
    ids: Vec<u64>,
    values: Vec<Descriptor256>,
}

impl DescriptorSet {
    fn from_ordered(descriptors: impl IntoIterator<Item = (u64, Descriptor256)>) -> Self {
        let (ids, values): (Vec<_>, Vec<_>) = descriptors.into_iter().unzip();
        debug_assert!(
            ids.is_sorted_by(|a, b| a < b),
            "ids must be unique and ascending"
        );
        Self { ids, values }
    }

    fn get(&self, id: u64) -> Option<&Descriptor256> {
        self.ids.binary_search(&id).ok().map(|i| &self.values[i])
    }
}

type KeyframeDescriptors = Vec<DescriptorSet>;
type CameraMatch = (CamId, KeypointId, u64);

/// Per-camera reusable image and ORB blur scratch so indexing and reprojection
/// share one 7x7 Gaussian blur per keyframe image without allocating once warm.
#[derive(Default)]
struct CamOrbScratch {
    orb: OrbScratch,
    image: Option<Image<u8, 1>>,
}

impl std::fmt::Debug for CamOrbScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CamOrbScratch(..)")
    }
}

impl CamOrbScratch {
    fn prepare(&mut self, raw: KeyframeImageRef<'_>) -> Option<PreparedOrbU8<'_>> {
        let size = ImageSize {
            width: raw.width,
            height: raw.height,
        };
        let needs_alloc = self.image.as_ref().is_none_or(|img| img.size() != size);
        if needs_alloc {
            self.image = Image::from_size_slice(size, raw.pixels).ok();
        } else if let Some(img) = self.image.as_mut() {
            img.as_slice_mut().copy_from_slice(raw.pixels);
        }
        let img = self.image.as_ref()?;
        OrbDetector::default()
            .prepare_describe_u8(img, &mut self.orb)
            .ok()
    }
}

fn descriptor_from_bytes(b: &[u8; 32]) -> Descriptor256 {
    Descriptor256(std::array::from_fn(|i| {
        let o = i * 8;
        u64::from_le_bytes([
            b[o],
            b[o + 1],
            b[o + 2],
            b[o + 3],
            b[o + 4],
            b[o + 5],
            b[o + 6],
            b[o + 7],
        ])
    }))
}

struct LoopQuery<'a> {
    current: FrameId,
    current_ids: BTreeSet<u64>,
    keypoints: &'a crate::estimator::Keypoints,
    images: &'a KeyframeImages,
    prepared: &'a [Option<PreparedOrbU8<'a>>],
    // The map does not change during verification. Candidates can share
    // island members, so compute each member's matches once per query.
    island_matches: BTreeMap<FrameId, Vec<CameraMatch>>,
}

impl<'a> LoopQuery<'a> {
    fn new(
        current: FrameId,
        ours: &[DescriptorSet],
        keypoints: &'a crate::estimator::Keypoints,
        images: &'a KeyframeImages,
        prepared: &'a [Option<PreparedOrbU8<'a>>],
    ) -> Self {
        Self {
            current,
            current_ids: ours
                .iter()
                .flat_map(|cam| cam.ids.iter().copied())
                .collect(),
            keypoints,
            images,
            prepared,
            island_matches: BTreeMap::new(),
        }
    }
}

/// One correspondence between the current keyframe and a map landmark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopMatch {
    /// Camera of the current keyframe.
    pub cam: CamId,
    /// The current keyframe's tracked keypoint, or `None` for a corner the
    /// reprojection pass found.
    pub keypoint: Option<KeypointId>,
    /// Where the current keyframe sees it.
    pub pixel: Vector2<f32>,
    /// The island landmark.
    pub landmark: LandmarkId,
}

/// What fusion does with one verified match (B9: RootSLAM decides by
/// comparing the two ids, so a redetected match fuses only by id coincidence).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopFusion {
    /// The current keypoint is a map landmark: fold the island landmark into
    /// it (it keeps its own host-relative coordinates).
    Fuse {
        /// The island landmark, removed.
        from: LandmarkId,
        /// The current keyframe's landmark, kept.
        into: LandmarkId,
    },
    /// Otherwise: the current keyframe observes the island landmark.
    AddObs {
        /// The island landmark.
        landmark: LandmarkId,
        /// The current keyframe's image.
        image: TimeCamId,
        /// Where it sees it.
        pixel: Vector2<f32>,
    },
}

/// A loop that passed verification.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopDetection {
    /// The new keyframe.
    pub current: FrameId,
    /// The keyframe it closes a loop with.
    pub candidate: FrameId,
    /// The candidate and its covisibility neighbours.
    pub island: Vec<FrameId>,
    /// `T_w_i` of the current keyframe from PnP against the island.
    pub corrected_pose: Se3<f64>,
    /// The final inlier matches, which the fusion reads.
    pub matches: Vec<LoopMatch>,
    /// How many matches survived each stage.
    pub stages: LoopStages,
}

/// Match counts of one verification, RootSLAM's `[LC]` debug line.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopStages {
    /// Keyframe-to-keyframe matches.
    pub initial_matches: usize,
    /// Matches against the island.
    pub island_matches: usize,
    /// PnP inliers among them.
    pub inliers: usize,
    /// Matches after the reprojection pass (0 when it is off).
    pub reprojection_matches: usize,
    /// PnP inliers among those.
    pub reprojection_inliers: usize,
}

/// What applying a verified loop did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopOutcome {
    /// Small drift: landmarks fused and a loop edge added.
    Fused {
        /// Island landmarks folded into current ones.
        landmarks_fused: usize,
        /// Observations of island landmarks added to the current keyframe.
        observations_added: usize,
    },
    /// Drift at or above the gate, but the pose-graph optimization is off or
    /// refused the graph: nothing changed.
    NeedsPgo,
    /// Drift at or above the gate: the pose-graph optimization moved the map,
    /// then landmarks were fused and a loop edge added (c2).
    Optimized {
        /// Island landmarks folded into current ones.
        landmarks_fused: usize,
        /// Observations of island landmarks added to the current keyframe.
        observations_added: usize,
    },
}

/// One verified loop and what became of it.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopEvent {
    /// The loop as verified; its matches are not kept once applied (empty).
    pub detection: LoopDetection,
    /// Translation of `T_map^-1 T_pnp`, metres.
    pub drift_m: f64,
    /// Rotation angle of `T_map^-1 T_pnp`, degrees.
    pub drift_deg: f64,
    /// What applying it did.
    pub outcome: LoopOutcome,
}

/// What loop closing has done so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopCounts {
    /// Keyframes described and added to the database.
    pub indexed: u64,
    /// Queries that found no images for their keyframe (dropped, culled, or a
    /// lagged pipeline that no longer held them).
    pub without_images: u64,
    /// Keyframe stamps whose images the pipeline dropped before the back end
    /// took them (Realtime, more stamps queued than the query cap).
    pub images_stripped: u64,
    /// Queries that retrieved at least one candidate.
    pub with_candidates: u64,
    /// Candidates validated.
    pub candidates: u64,
    /// GP3P RANSAC calls that refused their input (non-finite or non-unit
    /// rays, a bad ratio): a bug upstream of it, logged and counted, never a
    /// silent "no loop".
    pub pnp_errors: u64,
    /// Loops that passed verification.
    pub verified: u64,
    /// Loops fused at once.
    pub fused: u64,
    /// Loops at or above the drift gate: the pose-graph optimization's triggers.
    pub needs_pgo: u64,
    /// Of those, closed by an applied pose-graph optimization.
    pub optimized: u64,
}

/// Loop-closing state beside the map: the HashBoW database, the descriptors of
/// every indexed keyframe, the images of keyframes whose query has not run,
/// and the verified loops.
#[derive(Debug)]
pub struct LoopClosing {
    config: LoopClosingConfig,
    cameras: Vec<SlamCamera<f64>>,
    bow: HashBow,
    descriptors: BTreeMap<FrameId, KeyframeDescriptors>,
    images: BTreeMap<FrameId, KeyframeImages>,
    events: Vec<LoopEvent>,
    counts: LoopCounts,
    /// What the pose-graph optimization has done (PR c2).
    pub(super) pgo: PgoState,
    /// Reusable per-camera ORB scratch across keyframe queries.
    orb_scratch: Vec<CamOrbScratch>,
    /// The configured workers; `None` runs on Rayon's global pool.
    pool: Option<Arc<rayon::ThreadPool>>,
}

impl Clone for LoopClosing {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            cameras: self.cameras.clone(),
            bow: self.bow.clone(),
            descriptors: self.descriptors.clone(),
            images: self.images.clone(),
            events: self.events.clone(),
            counts: self.counts,
            pgo: self.pgo.clone(),
            // Ephemeral query scratch is re-allocated on demand, not retained per-keyframe state.
            orb_scratch: Vec::new(),
            pool: self.pool.clone(),
        }
    }
}

impl LoopClosing {
    /// Loop closing for a rig with these cameras; `None` when the config turns
    /// it off.
    ///
    /// # Errors
    ///
    /// A camera model the projection code does not support, a word size
    /// outside HashBoW's range, or workers the OS cannot start.
    pub fn new(
        config: &LoopClosingConfig,
        intrinsics: &[BasaltCamera<f64>],
    ) -> Result<Option<Self>, String> {
        if !config.enabled {
            return Ok(None);
        }
        let cameras = intrinsics
            .iter()
            .map(SlamCamera::from_model)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        Ok(Some(Self {
            config: config.clone(),
            cameras,
            bow: HashBow::new(config.bow_num_bits).map_err(|error| error.to_string())?,
            descriptors: BTreeMap::new(),
            images: BTreeMap::new(),
            events: Vec::new(),
            counts: LoopCounts::default(),
            pgo: PgoState::default(),
            orb_scratch: Vec::new(),
            pool: {
                // Always isolate async loop closing from Rayon's global pool so it never
                // steals VIO/P-core threads on homogeneous x86_64 or Apple Silicon hosts.
                let threads = config
                    .threads
                    .map(std::num::NonZeroUsize::get)
                    .or_else(crate::sched::little_core_count)
                    .unwrap_or_else(|| {
                        std::thread::available_parallelism()
                            .map_or(2, |n| (n.get() / 4).clamp(2, 4))
                    });
                Some(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .thread_name(|i| format!("slam-rs-loop-{i}"))
                        .start_handler(|_| crate::sched::tune_little_worker_thread())
                        .build()
                        .map(Arc::new)
                        .map_err(|error| error.to_string())?,
                )
            },
        }))
    }

    /// Run `f` on the configured workers, or on Rayon's global pool.
    fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }

    /// Every verified loop, oldest first.
    pub fn events(&self) -> &[LoopEvent] {
        &self.events
    }

    /// The counters; the verified-loop ones are counted from the events.
    pub fn counts(&self) -> LoopCounts {
        let mut counts: LoopCounts = self.counts;
        for event in &self.events {
            counts.verified += 1;
            match event.outcome {
                LoopOutcome::Fused { .. } => counts.fused += 1,
                LoopOutcome::NeedsPgo => counts.needs_pgo += 1,
                LoopOutcome::Optimized { .. } => {
                    counts.needs_pgo += 1;
                    counts.optimized += 1;
                }
            }
        }
        counts
    }

    /// What the pose-graph optimization has done.
    pub fn pgo(&self) -> &PgoState {
        &self.pgo
    }

    /// The section this loop closing runs with.
    pub fn config(&self) -> &LoopClosingConfig {
        &self.config
    }

    /// Keyframes whose images wait for their query.
    pub fn held_images(&self) -> usize {
        self.images.len()
    }

    /// Hold a new keyframe's images until its query; count a slot the
    /// pipeline emptied first.
    pub(super) fn hold_images(&mut self, keyframe: FrameId, slot: &ImageSlot) {
        match slot.take() {
            Some(images) => _ = self.images.insert(keyframe, images),
            None => self.counts.images_stripped += 1,
        }
    }

    /// A culled keyframe leaves the database; a dropped query frees its images.
    pub(super) fn forget(&mut self, keyframe: FrameId) {
        self.bow.remove_frame(keyframe);
        self.descriptors.remove(&keyframe);
        self.images.remove(&keyframe);
        self.pgo.raw.remove(&keyframe);
    }

    /// Release the images of a query that will not run.
    pub(super) fn drop_images(&mut self, keyframe: FrameId) {
        self.images.remove(&keyframe);
    }

    /// `validateCandidate`'s covisibility check and keyframe matching: the
    /// initial match count, if the candidate passes both.
    fn initial_matches(&self, query: &LoopQuery<'_>, candidate: FrameId) -> Option<usize> {
        let ours = self.descriptors.get(&query.current)?;
        let theirs = self.descriptors.get(&candidate)?;
        if share_a_track(&query.current_ids, theirs) {
            return None;
        }
        let initial = consolidate(match_cameras(ours, theirs, self.matching())).len();
        (initial >= self.config.min_initial_matches).then_some(initial)
    }

    fn matching(&self) -> MatchConfig {
        MatchConfig {
            max_distance: self.config.max_hamming_distance,
            second_best_ratio: self.config.second_best_test_ratio,
        }
    }

    /// Describe the keyframe's keypoints and add its bags (`indexKeyframe`).
    /// Returns the bag of each camera that has one.
    fn index(
        &mut self,
        keyframe: FrameId,
        keypoints: &crate::estimator::Keypoints,
        num_images: usize,
        prepared: &[Option<PreparedOrbU8<'_>>],
    ) -> Vec<(CamId, BoW)> {
        let described: KeyframeDescriptors = self.install(|| {
            keypoints
                .par_iter()
                .zip(prepared.par_iter())
                .map(|(camera_keypoints, cam_prepared)| {
                    let Some(cam_prepared) = cam_prepared else {
                        return DescriptorSet::default();
                    };
                    let pixels: Vec<[f32; 2]> =
                        camera_keypoints.iter().map(|(_, p)| [p.x, p.y]).collect();
                    let (mut features, mut mask) = (OrbFeatures::default(), Vec::new());
                    cam_prepared.describe_into(&pixels, &mut features, &mut mask);
                    let mut descs = features.descriptors.iter();
                    // Keyframe keypoints are in id order, so the described subset is too.
                    DescriptorSet::from_ordered(
                        camera_keypoints
                            .iter()
                            .zip(mask.iter())
                            .filter_map(|((id, _), &kept)| {
                                if kept {
                                    descs.next().map(|d| (id.0, descriptor_from_bytes(d)))
                                } else {
                                    None
                                }
                            }),
                    )
                })
                .collect()
        });

        // Bags enter the database in camera order, so insert them serially.
        let mut bags: Vec<(CamId, BoW)> = Vec::new();
        for (cam, descriptors) in described.iter().take(num_images).enumerate() {
            let words: Vec<[u64; 4]> = descriptors.values.iter().map(|d| d.0).collect();
            let bag: BoW = self.bow.bag(&words);
            self.bow.insert(
                FrameCamId {
                    frame: keyframe,
                    cam: cam as u32,
                },
                &bag,
            );
            bags.push((cam, bag));
        }
        self.descriptors.insert(keyframe, described);
        self.counts.indexed += 1;
        bags
    }
}

/// Candidate keyframes for a query, best first (`retrieveCandidates` with B3,
/// B4, B5 fixed): every query bag is scored against every entry older than
/// `keyframe - frame_time_margin_s`; a keyframe keeps its best score over all
/// (query camera, entry camera) pairs; keyframes are sorted by score, then id;
/// the best `num_frames_to_match` at or above `frames_to_match_threshold` are
/// returned.
pub(crate) fn retrieve(
    bow: &HashBow,
    bags: &[(CamId, BoW)],
    keyframe: FrameId,
    config: &LoopClosingConfig,
) -> Vec<FrameId> {
    let before: i64 = keyframe.saturating_sub((config.frame_time_margin_s * 1e9) as i64);
    let mut best: BTreeMap<FrameId, f32> = BTreeMap::new();
    for (cam, bag) in bags {
        if config.query_cameras == LoopQueryCameras::Cam0 && *cam != 0 {
            continue;
        }
        for hit in bow.query_frames(bag, 0, Some(before)) {
            let score = best.entry(hit.frame).or_insert(hit.score);
            *score = score.max(hit.score);
        }
    }
    let mut ranked: Vec<(FrameId, f32)> = best
        .into_iter()
        .filter(|&(frame, _)| frame != keyframe)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(config.num_frames_to_match)
        .filter(|&(_, score)| f64::from(score) >= config.frames_to_match_threshold)
        .map(|(frame, _)| frame)
        .collect()
}

/// Whether any camera shares a described track with the current keyframe
/// (`checkCovisibility`): then they are covisible, not a loop.
fn share_a_track(current_ids: &BTreeSet<u64>, candidate: &[DescriptorSet]) -> bool {
    candidate
        .iter()
        .flat_map(|cam| &cam.ids)
        .any(|id| current_ids.contains(id))
}

/// Mutual matches for every camera pair, in camera and descriptor id order,
/// as `(current camera, current keypoint, candidate id)` (`matchKeyframes`).
/// Only described ids take part (B7).
fn match_cameras(
    current: &[DescriptorSet],
    candidates: &[DescriptorSet],
    config: MatchConfig,
) -> Vec<CameraMatch> {
    let mut matches = Vec::new();
    for (cam, described) in current.iter().enumerate() {
        for candidate in candidates {
            for (i, j) in match_mutual(&described.values, &candidate.values, config) {
                matches.push((cam, KeypointId(described.ids[i]), candidate.ids[j]));
            }
        }
    }
    matches
}

/// Keep the first match of each (camera, current keypoint) (`consolidateMatches`).
fn consolidate(matches: Vec<CameraMatch>) -> Vec<CameraMatch> {
    let mut seen: BTreeSet<(CamId, KeypointId)> = BTreeSet::new();
    matches
        .into_iter()
        .filter(|&(cam, id, _)| seen.insert((cam, id)))
        .collect()
}

/// The PnP gate: at least `min_inliers` inliers and at least `ratio` of the
/// `fed` matches that PnP saw (B1: RootSLAM's integer cast makes the ratio 0;
/// B2: its second gate divides by the matches before the reprojection pass).
pub(crate) fn passes_pnp_gate(inliers: usize, fed: usize, min_inliers: usize, ratio: f64) -> bool {
    inliers >= min_inliers && inliers as f64 >= ratio * fed as f64
}

/// The translation (metres) and angle (degrees) of `T_map^-1 T_pnp`. In the
/// body frame by construction; RootSLAM's world-frame difference
/// `|t_pnp - t_map|` has the same norm (`R^T` keeps lengths), so B18 changes
/// no number and needs no knob.
pub(crate) fn drift(map: &Se3<f64>, pnp: &Se3<f64>) -> (f64, f64) {
    let relative: Se3<f64> = map.inverse() * *pnp;
    (
        relative.translation.norm(),
        relative.rotation.log().norm().to_degrees(),
    )
}

/// The fusions of a verified loop's matches, in match order (`merge_loop_landmarks`
/// with B9 fixed): a match whose current keypoint is a map landmark other than
/// the island one fuses; every other match adds an observation. Matches whose
/// island landmark left the map are skipped, as is a second fusion of either
/// landmark.
pub(crate) fn fusion_plan(
    map: &super::KeyframeMap,
    current: FrameId,
    matches: &[LoopMatch],
) -> Vec<LoopFusion> {
    let mut used: BTreeSet<LandmarkId> = BTreeSet::new();
    let mut plan: Vec<LoopFusion> = Vec::new();
    for m in matches {
        if map.landmark(m.landmark).is_none() {
            continue;
        }
        let into: Option<LandmarkId> = m
            .keypoint
            .map(LandmarkId::from)
            .filter(|&id| id != m.landmark && map.landmark(id).is_some());
        match into {
            Some(into) => {
                if !used.contains(&m.landmark) && !used.contains(&into) {
                    used.extend([m.landmark, into]);
                    plan.push(LoopFusion::Fuse {
                        from: m.landmark,
                        into,
                    });
                }
            }
            None => plan.push(LoopFusion::AddObs {
                landmark: m.landmark,
                image: TimeCamId::new(current, m.cam),
                pixel: m.pixel,
            }),
        }
    }
    plan
}

/// A RANSAC seed from the two keyframes and the pass: the same loop draws the
/// same samples in every run and in any order of queries.
fn seed(current: FrameId, candidate: FrameId, pass: u64) -> u64 {
    let mut z: u64 = (current as u64)
        ^ (candidate as u64).rotate_left(29)
        ^ pass.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl MapBackend {
    /// The loop-closing state; `None` when it is off.
    pub fn loop_closing(&self) -> Option<&LoopClosing> {
        self.loops.as_ref()
    }

    /// The query of one new keyframe: detect, then apply at once. The
    /// keyframe's images are dropped here, with
    /// those of any older keyframe whose query never ran.
    pub(super) fn close_loops(&mut self, keyframe: FrameId) -> Vec<MapEvent> {
        let Some(detection) = self.detect_loop(keyframe) else {
            return Vec::new();
        };
        let started = std::time::Instant::now();
        let Some(&LoopEvent {
            ref detection,
            outcome,
            ..
        }) = self.apply_loop(detection)
        else {
            return Vec::new();
        };
        let pgo_ns =
            matches!(outcome, LoopOutcome::Optimized { .. }).then(|| crate::duration_ns(started));
        vec![MapEvent::LoopVerified {
            current: detection.current,
            candidate: detection.candidate,
            outcome,
            pgo_ns,
        }]
    }

    /// Index `keyframe` and look for a loop at it.
    fn detect_loop(&mut self, keyframe: FrameId) -> Option<LoopDetection> {
        let loops = self.loops.as_mut()?;
        let images: Option<KeyframeImages> = loops.images.remove(&keyframe);
        loops.images.retain(|&id, _| id > keyframe);
        let Some(images) = images else {
            loops.counts.without_images += 1;
            return None;
        };
        let keypoints = self.map.keyframe(keyframe)?.keypoints.clone();
        let mut orb_scratch = std::mem::take(&mut loops.orb_scratch);
        orb_scratch.resize_with(keypoints.len(), CamOrbScratch::default);
        let outcome = {
            // Blur each camera image once per keyframe and share the prepared views across indexing and reprojection.
            let prepared: Vec<Option<PreparedOrbU8<'_>>> = loops.install(|| {
                orb_scratch
                    .par_iter_mut()
                    .enumerate()
                    .map(|(cam, s)| images.get(cam).and_then(|img| s.prepare(img)))
                    .collect()
            });
            let bags = loops.index(keyframe, &keypoints, images.len(), &prepared);
            self.detect_loop_indexed(keyframe, &keypoints, &images, &bags, &prepared)
        };
        if let Some(l) = self.loops.as_mut() {
            l.orb_scratch = orb_scratch;
        }
        outcome
    }

    fn detect_loop_indexed(
        &mut self,
        keyframe: FrameId,
        keypoints: &crate::estimator::Keypoints,
        images: &KeyframeImages,
        bags: &[(CamId, BoW)],
        prepared: &[Option<PreparedOrbU8<'_>>],
    ) -> Option<LoopDetection> {
        let loops = self.loops.as_mut()?;
        let candidates: Vec<FrameId> = retrieve(&loops.bow, bags, keyframe, &loops.config);
        if candidates.is_empty() {
            return None;
        }
        loops.counts.with_candidates += 1;

        let mut query = LoopQuery::new(
            keyframe,
            loops.descriptors.get(&keyframe)?,
            keypoints,
            images,
            prepared,
        );
        // The first matching stage reads descriptors only. Run it across
        // candidates, then keep the original score order for geometry and PnP.
        let initial_matches: Vec<_> = loops.install(|| {
            candidates
                .par_iter()
                .map(|&candidate| loops.initial_matches(&query, candidate))
                .collect()
        });
        // Batch-validate candidates in parallel (chunks of 4) so rejected keyframes scale across
        // worker cores while preserving exact score-order first-match semantics.
        let total_candidates = candidates.len();
        let passed: Vec<(usize, FrameId, usize)> = candidates
            .into_iter()
            .zip(initial_matches)
            .enumerate()
            .filter_map(|(idx, (candidate, initial))| Some((idx, candidate, initial?)))
            .collect();
        if passed.is_empty() {
            self.loops.as_mut()?.counts.candidates += total_candidates as u64;
            return None;
        }
        let mut pnp_errors_total = 0u64;
        for chunk in passed.chunks(4) {
            let mut missing_set: BTreeSet<FrameId> = BTreeSet::new();
            let island_size = self.loops.as_ref().map_or(0, |l| l.config.island_size);
            let chunk_islands: Vec<Vec<FrameId>> = chunk
                .iter()
                .map(|&(_, candidate, _)| {
                    let island: Vec<FrameId> = std::iter::once(candidate)
                        .chain(self.graph.top_covisible(candidate, island_size))
                        .collect();
                    for &kf in &island {
                        if !query.island_matches.contains_key(&kf) {
                            missing_set.insert(kf);
                        }
                    }
                    island
                })
                .collect();
            if !missing_set.is_empty() {
                let loops = self.loops.as_ref()?;
                let ours = loops.descriptors.get(&keyframe)?;
                let matching = loops.matching();
                let missing: Vec<FrameId> = missing_set.into_iter().collect();
                let computed: Vec<(FrameId, Vec<CameraMatch>)> = loops.install(|| {
                    missing
                        .par_iter()
                        .map(|&kf| {
                            let Some(described) = loops.descriptors.get(&kf) else {
                                return (kf, Vec::new());
                            };
                            let sets: Vec<DescriptorSet> = described
                                .iter()
                                .enumerate()
                                .map(|(cam, by_id)| {
                                    let ids = self.map.landmarks_in_image(TimeCamId::new(kf, cam));
                                    DescriptorSet::from_ordered(
                                        ids.filter_map(|lm| Some((lm.0, *by_id.get(lm.0)?))),
                                    )
                                })
                                .collect();
                            (kf, match_cameras(ours, &sets, matching))
                        })
                        .collect()
                });
                for (kf, matches) in computed {
                    query.island_matches.insert(kf, matches);
                }
            }
            let loops = self.loops.as_ref()?;
            let results: Vec<(Option<LoopDetection>, u64)> = loops.install(|| {
                chunk
                    .par_iter()
                    .zip(chunk_islands.par_iter())
                    .map(|(&(_, candidate, initial), island)| {
                        self.validate_readonly(&query, candidate, initial, island)
                    })
                    .collect()
            });
            for (&(orig_idx, _, _), (det, errs)) in chunk.iter().zip(results) {
                pnp_errors_total += errs;
                if let Some(detection) = det {
                    if let Some(l) = self.loops.as_mut() {
                        l.counts.candidates += (orig_idx + 1) as u64;
                        l.counts.pnp_errors += pnp_errors_total;
                    }
                    return Some(detection);
                }
            }
        }
        if let Some(l) = self.loops.as_mut() {
            l.counts.candidates += total_candidates as u64;
            l.counts.pnp_errors += pnp_errors_total;
        }
        None
    }

    /// `validateCandidate` after the covisibility check and keyframe matching,
    /// which `detect_loop` runs across candidates: island matching, PnP, the
    /// reprojection pass and PnP again.
    fn validate_readonly(
        &self,
        query: &LoopQuery<'_>,
        candidate: FrameId,
        initial: usize,
        island: &[FrameId],
    ) -> (Option<LoopDetection>, u64) {
        let current = query.current;
        let Some(loops) = self.loops.as_ref() else {
            return (None, 0);
        };
        let config: &LoopClosingConfig = &loops.config;

        let mut island_matches: Vec<CameraMatch> = Vec::new();
        for &kf in island {
            if let Some(matches) = query.island_matches.get(&kf) {
                island_matches.extend_from_slice(matches);
            }
        }
        let island_matches = consolidate(island_matches);
        let mut stages = LoopStages {
            initial_matches: initial,
            island_matches: island_matches.len(),
            ..LoopStages::default()
        };
        if island_matches.len() < config.min_island_matches {
            return (None, 0);
        }
        let pixel_of = |cam: CamId, id: KeypointId| -> Option<Vector2<f32>> {
            let list = query.keypoints.get(cam)?;
            let index = list.binary_search_by_key(&id, |(k, _)| *k).ok()?;
            Some(list[index].1)
        };
        let matches: Vec<LoopMatch> = island_matches
            .iter()
            .filter_map(|&(cam, id, lm)| {
                Some(LoopMatch {
                    cam,
                    keypoint: Some(id),
                    pixel: pixel_of(cam, id)?,
                    landmark: LandmarkId(lm),
                })
            })
            .collect();

        // B1 (DESIGN §4): the ratio gate reads the final PnP only; the first
        // keeps its minimum inlier count.
        let ratio: f64 = config.pnp_inliers_ratio;
        let first_ratio: f64 = if config.reproject_landmarks {
            0.0
        } else {
            ratio
        };
        let (pnp1, mut pnp_errors) = self.solve_pnp(
            &matches,
            seed(current, candidate, 0),
            config.pnp_min_inliers,
            first_ratio,
        );
        let Some((mut pose, mut matches)) = pnp1 else {
            return (None, pnp_errors);
        };
        stages.inliers = matches.len();
        if config.reproject_landmarks {
            matches.extend(self.reproject(
                candidate,
                &matches,
                &pose,
                query.images,
                query.prepared,
            ));
            stages.reprojection_matches = matches.len();
            let (pnp2, e2) = self.solve_pnp(
                &matches,
                seed(current, candidate, 1),
                config.reprojected_pnp_min_inliers,
                ratio,
            );
            pnp_errors += e2;
            let Some((p, m)) = pnp2 else {
                return (None, pnp_errors);
            };
            pose = p;
            matches = m;
            stages.reprojection_inliers = matches.len();
        }
        (
            Some(LoopDetection {
                current,
                candidate,
                island: island.to_vec(),
                corrected_pose: pose,
                matches,
                stages,
            }),
            pnp_errors,
        )
    }

    /// GP3P RANSAC of the rig body pose from the matches; the pose and the
    /// inlier matches when they pass [`passes_pnp_gate`] over the matches fed
    /// to RANSAC (those with a landmark and a bearing, B2), else `None`.
    #[allow(clippy::type_complexity)]
    fn solve_pnp(
        &self,
        matches: &[LoopMatch],
        seed: u64,
        min_inliers: usize,
        ratio: f64,
    ) -> (Option<(Se3<f64>, Vec<LoopMatch>)>, u64) {
        let Some(loops) = self.loops.as_ref() else {
            return (None, 0);
        };
        let config: &LoopClosingConfig = &loops.config;
        let mut used: Vec<LoopMatch> = Vec::with_capacity(matches.len());
        let mut correspondences: Vec<GeneralizedCorrespondence> = Vec::with_capacity(matches.len());
        for m in matches {
            let Some(lm) = self.map.landmark(m.landmark) else {
                continue;
            };
            if lm.inv_dist.is_nan() || lm.inv_dist < MIN_LOOP_INV_DIST {
                continue;
            }
            let (Some(point), Some(camera), Some(t_i_c)) = (
                self.map.landmark_world(m.landmark, &self.rig.t_i_c),
                loops.cameras.get(m.cam),
                self.rig.t_i_c.get(m.cam),
            ) else {
                continue;
            };
            let mut bearing: Vector4<f64> = Vector4::zeros();
            if !camera.unproject(&m.pixel.cast::<f64>(), &mut bearing) {
                continue;
            }
            correspondences.push(GeneralizedCorrespondence::from_camera(
                t_i_c,
                &bearing.xyz(),
                &point,
            ));
            used.push(*m);
        }
        if correspondences.len() < 4 || correspondences.len() < min_inliers {
            return (None, 0);
        }
        // Refine before the PnP gate: rejecting on the unrefined pose drops valid loops.
        let ransac = Gp3pRansacConfig {
            threshold: config.pnp_ransac_threshold,
            schedule: config
                .pnp_ransac_fixed_iterations
                .map_or_else(IterationSchedule::default, |iterations| {
                    IterationSchedule::OpenGv { iterations }
                }),
            seed,
            refine: true,
            min_inlier_ratio: None,
        };
        let result = match gp3p_ransac(&correspondences, &ransac) {
            Ok(Some(result)) => result,
            Ok(None) => return (None, 0),
            Err(error) => {
                log::warn!(
                    "loop closing: GP3P RANSAC refused {} correspondences: {error}",
                    correspondences.len()
                );
                return (None, 1);
            }
        };
        let fed: usize = used.len();
        let inliers: Vec<LoopMatch> = used
            .into_iter()
            .zip(&result.inliers)
            .filter(|(_, is_in)| **is_in)
            .map(|(m, _)| m)
            .collect();
        (
            passes_pnp_gate(inliers.len(), fed, min_inliers, ratio)
                .then_some((result.pose, inliers)),
            0,
        )
    }

    /// The reprojection pass (`reprojectLandmarks` + `searchInWindow`): every
    /// landmark the candidate observes in camera `c` and no match holds yet is
    /// projected into the current camera `c` with `pose`; inside the image, a
    /// corner matching the candidate's descriptor of it near that pixel becomes
    /// a new match. Returns the new matches only; the caller's matches and the
    /// keyframe's keypoints are left as they are (B8).
    fn reproject(
        &self,
        candidate: FrameId,
        matches: &[LoopMatch],
        pose: &Se3<f64>,
        images: &KeyframeImages,
        prepared: &[Option<PreparedOrbU8<'_>>],
    ) -> Vec<LoopMatch> {
        let Some(loops) = self.loops.as_ref() else {
            return Vec::new();
        };
        let Some(described) = loops.descriptors.get(&candidate) else {
            return Vec::new();
        };
        let side = loops.config.fast_grid_size;
        let fast_threshold = loops.config.fast_threshold;
        let matching = MatchConfig {
            max_distance: loops.config.redetect_max_hamming_distance,
            second_best_ratio: loops.config.redetect_second_best_test_ratio,
        };
        let (mut features, mut mask) = (OrbFeatures::default(), Vec::new());
        let mut found: Vec<LoopMatch> = Vec::new();
        for (cam, camera) in loops.cameras.iter().enumerate() {
            let (Some(image), Some(cam_prepared), Some(t_i_c), Some(by_id)) = (
                images.get(cam),
                prepared.get(cam).and_then(|p| p.as_ref()),
                self.rig.t_i_c.get(cam),
                described.get(cam),
            ) else {
                continue;
            };
            let matched: BTreeSet<LandmarkId> = matches
                .iter()
                .filter(|m| m.cam == cam)
                .map(|m| m.landmark)
                .collect();
            let t_c_w: Se3<f64> = (*pose * *t_i_c).inverse();
            let (width, height) = (image.width as f64, image.height as f64);
            let mut all_corners: Vec<[f32; 2]> = Vec::new();
            let mut windows: Vec<(LandmarkId, Descriptor256, Range<usize>)> = Vec::new();
            for landmark in self.map.landmarks_in_image(TimeCamId::new(candidate, cam)) {
                if matched.contains(&landmark) {
                    continue;
                }
                if self
                    .map
                    .landmark(landmark)
                    .is_none_or(|lm| lm.inv_dist.is_nan() || lm.inv_dist < MIN_LOOP_INV_DIST)
                {
                    continue;
                }
                let (Some(point), Some(&target)) = (
                    self.map.landmark_world(landmark, &self.rig.t_i_c),
                    by_id.get(landmark.0),
                ) else {
                    continue;
                };
                let point_c: Vector3<f64> = t_c_w * point;
                let mut uv: Vector2<f64> = Vector2::zeros();
                if point_c.z <= 0.0 || !camera.project_point(&point_c.push(1.0), &mut uv, None) {
                    continue;
                }
                if !(0.0..width).contains(&uv.x) || !(0.0..height).contains(&uv.y) {
                    continue;
                }
                let start = all_corners.len();
                all_corners.extend(window::window_corners(image, uv, side, fast_threshold));
                if all_corners.len() > start {
                    windows.push((landmark, target, start..all_corners.len()));
                }
            }
            if all_corners.is_empty() {
                continue;
            }
            cam_prepared.describe_into(&all_corners, &mut features, &mut mask);
            let mut descs = features.descriptors.iter();
            let per_corner: Vec<Option<Descriptor256>> = mask
                .iter()
                .map(|&kept| {
                    if kept {
                        descs.next().map(descriptor_from_bytes)
                    } else {
                        None
                    }
                })
                .collect();
            for (landmark, target, range) in windows {
                let mut coords: Vec<[f32; 2]> = Vec::new();
                let mut cand_descs: Vec<Descriptor256> = Vec::new();
                for idx in range {
                    if let Some(desc) = per_corner[idx] {
                        coords.push(all_corners[idx]);
                        cand_descs.push(desc);
                    }
                }
                if let Some(&(_, best)) =
                    match_mutual(std::slice::from_ref(&target), &cand_descs, matching).first()
                {
                    let [x, y] = coords[best];
                    found.push(LoopMatch {
                        cam,
                        keypoint: None,
                        pixel: Vector2::new(x, y),
                        landmark,
                    });
                }
            }
        }
        found
    }

    /// Apply a verified loop (`handle_loop_detection`): measure the drift it
    /// would correct; below the gate, fuse its landmarks and add the loop edge;
    /// at or above it, run the pose-graph optimization first
    /// (`handle_loop_closure`), then do the same. Records the event, without
    /// its matches, and returns it.
    fn apply_loop(&mut self, mut detection: LoopDetection) -> Option<&LoopEvent> {
        let config: &LoopClosingConfig = &self.loops.as_ref()?.config;
        let (min_m, min_deg) = (config.min_drift_reduction_m, config.min_rot_reduction_deg);
        let map_pose: Se3<f64> = self.map.keyframe(detection.current)?.pose;
        let (drift_m, drift_deg) = drift(&map_pose, &detection.corrected_pose);
        let outcome: LoopOutcome = if drift_m >= min_m || drift_deg >= min_deg {
            if self.optimize_loop(&detection) {
                self.graph
                    .add_loop_closure(detection.candidate, detection.current);
                match self.fuse(detection.current, &detection.matches) {
                    LoopOutcome::Fused {
                        landmarks_fused,
                        observations_added,
                    } => LoopOutcome::Optimized {
                        landmarks_fused,
                        observations_added,
                    },
                    other => other,
                }
            } else {
                LoopOutcome::NeedsPgo
            }
        } else {
            self.graph
                .add_loop_closure(detection.candidate, detection.current);
            self.fuse(detection.current, &detection.matches)
        };
        detection.matches = Vec::new();
        let loops = self.loops.as_mut()?;
        loops.events.push(LoopEvent {
            detection,
            drift_m,
            drift_deg,
            outcome,
        });
        loops.events.last()
    }

    /// Carry out [`fusion_plan`] ([`MapBackend::fuse_landmarks`]).
    fn fuse(&mut self, current: FrameId, matches: &[LoopMatch]) -> LoopOutcome {
        let plan: Vec<LoopFusion> = fusion_plan(&self.map, current, matches);
        let (landmarks_fused, observations_added) = self.fuse_landmarks(current, plan);
        LoopOutcome::Fused {
            landmarks_fused,
            observations_added,
        }
    }
}

#[cfg(test)]
mod tests;
