//! Stateful template caches and camera-order submission.
use super::*;
use crate::parallel::try_for_each_mut;
use kornia_staging_imgproc::optical_flow::patch_tracker::TrackingSteps;
use kornia_staging_imgproc::optical_flow::{
    patch_se2::AffineCompact2f, patch_tracker::PatchTrackerPlan,
};
use kornia_staging_imgproc::pyramid::{BuildGeneration, PyramidPlanU16};
use rayon::ThreadPool;
use std::sync::Arc;
/// The CPU tracker: `trackPoints` with the same arithmetic and a fixed thread budget.
///
/// Template reuse follows [`PatchTracker::submit_batch`]'s caller rules: carry
/// committed pyramids forward and discard failed or abandoned batches. Cache
/// hits require the id, position bits, and source pyramid build generation.
#[derive(Debug)]
pub struct CpuPatchTracker<P: Pattern> {
    capacity: usize,
    num_levels: usize,
    steps: TrackingSteps,
    pool: Option<Arc<ThreadPool>>,
    /// Stateless matching shares camera zero's templates across destinations.
    matching: Vec<PatchTrackerPlan<P>>,
    detections: Option<Detections<P>>,
    batch: TrackBatch,
    cameras: Vec<Camera<P>>,
}

#[derive(Debug)]
struct Detections<P: Pattern> {
    ids: Vec<u64>,
    generation: BuildGeneration,
    patches: PatchSoA<P>,
}

// Unlike a stateless PatchTrackerPlan, temporal tracking needs the previous
// reverse templates as forward inputs. Alternate two sets of four-point groups
// so each job can build and consume its own reverse templates immediately.
#[derive(Debug)]
struct Camera<P: Pattern> {
    ids: Vec<u64>,
    generation: BuildGeneration,
    previous: Vec<Group<P>>,
    current: Vec<Group<P>>,
}

#[derive(Debug)]
struct Group<P: Pattern> {
    patches: PatchSoA<P>,
    positions: PointsSoA,
    warps: [AffineCompact2f; 4],
    valid: [bool; 4],
    // First candidate in each sorted cache for this four-point job.
    cursors: [usize; 2],
}

impl<P: Pattern> CpuPatchTracker<P> {
    /// A tracker sized for `capacity` keypoints over `num_levels` pyramid levels.
    ///
    /// # Arguments
    /// * `capacity` - Maximum points in a camera pass, at most [`MAX_CAPACITY`].
    /// * `num_levels` - Positive level count, at most [`MAX_LEVELS`].
    /// * `max_iterations` - Positive per-level iteration budget.
    /// * `max_recovered_dist2` - Finite nonnegative squared backward-error limit.
    /// * `pool` - Caller-owned worker policy, shared with patch builds.
    ///
    /// # Errors
    ///
    /// Invalid iteration or recovery settings, or as [`PatchSoA::new`]: the capacity is checked against [`MAX_CAPACITY`] and
    /// every buffer product against the `usize` range before anything is
    /// allocated.
    pub fn new(
        capacity: usize,
        num_levels: usize,
        max_iterations: usize,
        max_recovered_dist2: f32,
        pool: Option<Arc<ThreadPool>>,
    ) -> Result<Self, TrackerError> {
        kornia_staging_imgproc::optical_flow::patch_tracker::limits::checked_patch_shape(
            capacity,
            num_levels,
            P::SIZE,
        )?;
        let steps = TrackingSteps::new(num_levels, max_iterations, max_recovered_dist2)?;
        Ok(Self {
            capacity,
            num_levels,
            steps,
            pool,
            matching: Vec::new(),
            detections: None,
            batch: TrackBatch::default(),
            cameras: Vec::new(),
        })
    }

    /// For small rotations in monocular tracks where subpixel errors bias scale.
    pub fn set_precise_warp(&mut self, enabled: bool) {
        self.matching.clear();
        self.steps.set_precise_warp(enabled);
    }

    /// Workers the tracking passes run on.
    pub fn threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(1, |pool| pool.current_num_threads())
    }

    fn submit_matching(
        &mut self,
        prev: &[PyramidPlanU16],
        next: &[PyramidPlanU16],
        inputs: ValidatedPhase<'_>,
        patches: &mut PatchSoA<P>,
        slots: &mut [usize],
    ) -> Result<(), TrackerError> {
        let first = inputs.lane(0);
        patches.build(&prev[first.source], first.positions, None)?;
        while self.matching.len() < inputs.len() {
            self.matching.push(PatchTrackerPlan::with_steps(
                self.capacity,
                self.steps,
                self.pool.clone(),
            )?);
        }
        for slot in slots {
            *slot = self.batch.submit_slot(self.capacity).0;
        }
        let track =
            |(camera, (plan, result)): (usize, (&mut PatchTrackerPlan<P>, &mut FlowResult))| {
                let input = inputs.lane(camera);
                plan.track(
                    &prev[input.source],
                    &next[input.destination],
                    patches,
                    input.guesses,
                    result,
                )
            };
        let plans = &mut self.matching[..inputs.len()];
        let results = &mut self.batch.slots[..inputs.len()];
        if let Some(pool) = self.pool.as_deref().filter(|_| inputs.len() > 1) {
            use rayon::prelude::*;
            pool.install(|| {
                plans
                    .par_iter_mut()
                    .zip(results)
                    .enumerate()
                    .try_for_each(track)
            })?;
        } else {
            plans
                .iter_mut()
                .zip(results)
                .enumerate()
                .try_for_each(track)?;
        }
        // Retain camera zero's detections for the next temporal pass.
        // Only exchange equal-capacity stores so the caller's capacity
        // contract survives a batch with externally supplied storage.
        if patches.capacity() == self.capacity {
            if self.detections.is_none() {
                self.detections = Some(Detections {
                    ids: Vec::new(),
                    generation: BuildGeneration::NONE,
                    patches: self.make_patches()?,
                });
            }
            if let Some(cache) = &mut self.detections {
                std::mem::swap(patches, &mut cache.patches);
                cache.generation = prev[first.source].generation();
                cache.ids.clear();
                cache.ids.extend_from_slice(first.ids);
            }
        }
        Ok(())
    }

    fn submit_temporal(
        &mut self,
        prev: &[PyramidPlanU16],
        next: &[PyramidPlanU16],
        inputs: ValidatedPhase<'_>,
        slots: &mut [usize],
    ) -> Result<(), TrackerError> {
        while self.cameras.len() < inputs.len() {
            self.cameras.push(Camera {
                ids: Vec::new(),
                generation: BuildGeneration::NONE,
                previous: Vec::new(),
                current: Vec::new(),
            });
        }
        let steps = self.steps;
        let pool = self.pool.as_deref();
        let levels = self.num_levels;
        let detections_cache = self.detections.as_ref();
        try_for_each_mut(
            pool,
            &mut self.cameras[..inputs.len()],
            |camera, buffers| {
                let input = inputs.lane(camera);
                let source = &prev[input.source];
                let destination = &next[input.destination];
                let groups = input.ids.len().div_ceil(4);
                while buffers.current.len() < groups {
                    buffers.current.push(Group {
                        patches: PatchSoA::new(4, levels)?,
                        positions: PointsSoA::with_capacity(4),
                        warps: [AffineCompact2f::identity(); 4],
                        valid: [false; 4],
                        cursors: [0; 2],
                    });
                }
                let reuse = buffers.generation == source.generation();
                let detections = detections_cache
                    .filter(|cache| camera == 0 && cache.generation == source.generation());
                // Merge both sorted id streams before the jobs fan out.
                // Save only the starting offsets, not references across builds.
                let previous_ids = if reuse { buffers.ids.as_slice() } else { &[] };
                let detected_ids = detections.map_or(&[][..], |cache| cache.ids.as_slice());
                let active = &mut buffers.current[..groups];
                let mut cursors = [0; 2];
                for (group, ids) in active.iter_mut().zip(input.ids.chunks(4)) {
                    group.cursors = cursors;
                    for (cursor, cache) in cursors.iter_mut().zip([previous_ids, detected_ids]) {
                        while cache
                            .get(*cursor)
                            .is_some_and(|id| *id <= ids[ids.len() - 1])
                        {
                            *cursor += 1;
                        }
                    }
                }
                let ctx = TemporalCameraCtx {
                    steps,
                    source,
                    destination,
                    input,
                    previous_ids,
                    previous_groups: &buffers.previous,
                    detections,
                };
                if pool.is_some() {
                    // try_for_each_mut already installed the caller's pool.
                    use rayon::prelude::*;
                    active
                        .par_iter_mut()
                        .enumerate()
                        .try_for_each(|(index, group)| ctx.track_group(index, group))?;
                } else {
                    active
                        .iter_mut()
                        .enumerate()
                        .try_for_each(|(index, group)| ctx.track_group(index, group))?;
                }
                buffers.ids.clear();
                buffers.ids.extend_from_slice(input.ids);
                buffers.generation = destination.generation();
                std::mem::swap(&mut buffers.current, &mut buffers.previous);
                Ok::<(), TrackerError>(())
            },
        )?;
        for (slot, camera) in slots.iter_mut().zip(&self.cameras) {
            let (pass, result) = self.batch.submit_slot(self.capacity);
            *slot = pass;
            result.reset(camera.ids.len());
            for index in 0..camera.ids.len() {
                let group = &camera.previous[index / 4];
                result.set_track(index, group.valid[index % 4], &group.warps[index % 4]);
            }
            result.finish();
        }
        Ok(())
    }
}

struct TemporalCameraCtx<'a, P: Pattern> {
    steps: TrackingSteps,
    source: &'a PyramidPlanU16,
    destination: &'a PyramidPlanU16,
    input: TrackLane<'a>,
    previous_ids: &'a [u64],
    previous_groups: &'a [Group<P>],
    detections: Option<&'a Detections<P>>,
}

impl<P: Pattern> TemporalCameraCtx<'_, P> {
    fn track_group(&self, index: usize, group: &mut Group<P>) -> Result<(), TrackerError> {
        let count = self.input.ids.len();
        let start = index * 4;
        let lanes = (count - start).min(4);
        let original = self.steps.borrow_target_unchecked(self.source);
        let target = self.steps.borrow_target_unchecked(self.destination);
        let detected = self
            .detections
            .map_or(&[][..], |cache| cache.ids.as_slice());

        let mut cached = [None; 4];
        let [mut old, mut new] = group.cursors;
        for (lane, slot) in cached[..lanes].iter_mut().enumerate() {
            let point = start + lane;
            let position = self.input.positions.get(point);
            let id = &self.input.ids[point];
            let matches = |patches: &PatchSoA<P>, column: usize| {
                patches.position(column).map(f32::to_bits) == position.map(f32::to_bits)
            };
            while self.previous_ids.get(old).is_some_and(|key| key < id) {
                old += 1;
            }
            if self.previous_ids.get(old) == Some(id) {
                let prior = &self.previous_groups[old / 4];
                let column = old % 4;
                if prior.valid[column] && matches(&prior.patches, column) {
                    *slot = Some((&prior.patches, column));
                    continue;
                }
            }
            while detected.get(new).is_some_and(|key| key < id) {
                new += 1;
            }
            if detected.get(new) == Some(id) {
                *slot = self.detections.and_then(|cache| {
                    matches(&cache.patches, new).then_some((&cache.patches, new))
                });
            }
        }
        let missing = cached.map(|entry| entry.is_none());
        if missing[..lanes].contains(&true) {
            group.positions.clear();
            for point in start..start + lanes {
                group.positions.push(self.input.positions.get(point));
            }
            group
                .patches
                .build(self.source, &group.positions, Some(&missing))?;
        }
        group.positions.clear();
        for (lane, slot) in cached[..lanes].iter().enumerate() {
            let (patch, column) = slot.unwrap_or((&group.patches, lane));
            let (warp, ok) = self.steps.forward_slot_unchecked(
                patch,
                column,
                &target,
                self.input.guesses.get(start + lane),
            );
            group.warps[lane] = AffineCompact2f::from_coefficients(warp);
            group.valid[lane] = ok;
            group.positions.push(group.warps[lane].translation);
        }
        if group.valid[..lanes].contains(&true) {
            group
                .patches
                .build(self.destination, &group.positions, Some(&group.valid))?;
            for lane in 0..lanes {
                if !group.valid[lane] {
                    continue;
                }
                let point = start + lane;
                group.valid[lane] = self
                    .steps
                    .backward_slot_unchecked(
                        &group.patches,
                        lane,
                        &original,
                        self.input.positions.get(point),
                        self.input.guesses.translation(point),
                        (group.warps[lane], group.valid[lane]),
                    )
                    .1;
            }
        }
        Ok(())
    }
}

impl<P: Pattern> PatchTracker for CpuPatchTracker<P> {
    fn set_klt_exit_step_px(&mut self, threshold: Option<f32>) -> Result<(), TrackerError> {
        self.steps.set_exit_step(threshold)?;
        self.matching.clear();
        Ok(())
    }

    fn batch(&self) -> &TrackBatch {
        &self.batch
    }
    fn batch_mut(&mut self) -> &mut TrackBatch {
        &mut self.batch
    }

    type Pattern = P;
    type Error = TrackerError;
    type Pyramid = PyramidPlanU16;
    type Patches = PatchSoA<P>;

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn num_levels(&self) -> usize {
        self.num_levels
    }

    fn make_patches(&self) -> Result<PatchSoA<P>, TrackerError> {
        Ok(PatchSoA::new(self.capacity, self.num_levels)?.with_pool(self.pool.clone()))
    }

    fn discard(&mut self) {
        self.batch.submitted = 0;
        if let Some(cache) = &mut self.detections {
            cache.ids.clear();
        }
        // A refused frame may have replaced some backward stores. Rebuild from
        // the committed pyramids on retry instead of reusing uncommitted data.
        for camera in &mut self.cameras {
            camera.ids.clear();
        }
    }

    fn submit_batch(
        &mut self,
        prev: &[PyramidPlanU16],
        next: &[PyramidPlanU16],
        phase: TrackPhase<'_>,
        patches: &mut PatchSoA<P>,
        slots: &mut [usize],
    ) -> Result<(), TrackerError> {
        if self.batch.submitted != 0 {
            return Err(TrackerError::PendingBatch);
        }
        let inputs = phase.validate(
            self.capacity,
            self.num_levels,
            slots.len(),
            matches!(phase, TrackPhase::Matching { .. }).then_some(patches.num_levels()),
            |i| prev.get(i).map(|p| p.levels().len()),
            |i| next.get(i).map(|p| p.levels().len()),
        )?;
        if inputs.is_empty() {
            return Ok(());
        }
        if inputs.is_temporal() {
            self.submit_temporal(prev, next, inputs, slots)
        } else {
            self.submit_matching(prev, next, inputs, patches, slots)
        }
    }
}
