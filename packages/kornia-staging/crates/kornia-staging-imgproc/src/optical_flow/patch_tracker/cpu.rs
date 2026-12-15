//! Reusable memory for one forward/backward pass.
use super::*;
use crate::interpolation::U16View;
use crate::optical_flow::patch_se2::{
    patch_residual_taps, se2_exp, LevelPatch, Pattern, MAX_PATTERN_SIZE,
};
use crate::pyramid::PyramidPlanU16;
use nalgebra::{Matrix2, Vector3};
use rayon::ThreadPool;
use std::sync::Arc;
/// Reusable storage for a stateless forward/backward tracking pass.
/// No identities or frame history are retained between calls.
#[derive(Debug)]
pub struct PatchTrackerPlan<P: Pattern> {
    capacity: usize,
    steps: TrackingSteps,
    pool: Option<Arc<ThreadPool>>,
    scratch: Vec<GroupScratch<P>>,
    results: Vec<(AffineCompact2f, bool)>,
}

// One four-point SIMD group per work chunk. Each chunk reuses the same
// templates immediately, without a barrier or a frame-sized reverse store.
#[derive(Debug)]
struct GroupScratch<P: Pattern> {
    backward: PatchSoA<P>,
    positions: PointsSoA,
}
impl<P: Pattern> PatchTrackerPlan<P> {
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
        validate_tracking_parameters(max_iterations, max_recovered_dist2)?;
        checked_patch_shape(capacity, num_levels, P::SIZE)?;
        let chunks = pool
            .as_ref()
            .map_or(1, |p| p.current_num_threads() * 8)
            .min(capacity.div_ceil(4).max(1));
        let mut scratch = Vec::with_capacity(chunks);
        for _ in 0..chunks {
            scratch.push(GroupScratch {
                backward: PatchSoA::new(4, num_levels)?,
                positions: PointsSoA::with_capacity(4),
            });
        }
        Ok(Self {
            capacity,
            steps: TrackingSteps::new(num_levels, max_iterations, max_recovered_dist2)?,
            pool,
            scratch,
            results: vec![(AffineCompact2f::identity(), false); capacity],
        })
    }

    /// Allocate a stateless convenience pass with already validated settings.
    /// # Errors
    /// Rejects an invalid patch capacity.
    pub fn with_steps(
        capacity: usize,
        steps: TrackingSteps,
        pool: Option<Arc<ThreadPool>>,
    ) -> Result<Self, TrackerError> {
        let mut plan = Self::new(
            capacity,
            steps.num_levels,
            steps.max_iterations,
            steps.max_recovered_dist2,
            pool,
        )?;
        plan.steps = steps;
        Ok(plan)
    }

    /// Workers the tracking passes run on.
    pub fn threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(1, |pool| pool.current_num_threads())
    }

    /// Validated per-point iteration settings, shared by independent passes.
    pub fn steps(&self) -> TrackingSteps {
        self.steps
    }
}

impl<P: Pattern> PatchTrackerPlan<P> {
    /// Set the optional positive finite convergence threshold.
    /// # Errors
    /// Rejects a nonfinite or nonpositive threshold.
    pub fn set_klt_exit_step_px(&mut self, threshold: Option<f32>) -> Result<(), TrackerError> {
        validate_exit_step(threshold)?;
        self.steps.exit_step_px = threshold;
        Ok(())
    }
    /// Track templates forward and backward, publishing surviving input indices.
    /// # Arguments
    /// * `prev`, `next` - Source and target image pyramids.
    /// * `patches` - Templates sampled in source-point order.
    /// * `transforms_in` - Initial destination warps.
    /// * `out` - Reusable output, overwritten for this pass.
    /// # Errors
    /// Rejects mismatched point counts, capacity, or pyramid depth before writes.
    pub fn track(
        &mut self,
        prev: &PyramidPlanU16,
        next: &PyramidPlanU16,
        patches: &PatchSoA<P>,
        transforms_in: &FlowTransforms,
        out: &mut FlowResult,
    ) -> Result<(), TrackerError> {
        let count: usize = transforms_in.len();
        check_track_inputs(
            count,
            patches.len(),
            patches.num_levels(),
            prev.levels().len(),
            next.levels().len(),
            self.capacity,
            self.steps.num_levels,
        )?;

        let steps = self.steps;
        let target = steps.borrow_target_unchecked(next);
        let original = steps.borrow_target_unchecked(prev);
        let chunk = count
            .div_ceil(self.scratch.len())
            .max(4)
            .next_multiple_of(4);
        let process = |block: usize,
                       slots: &mut [(AffineCompact2f, bool)],
                       scratch: &mut GroupScratch<P>|
         -> Result<(), TrackerError> {
            for (group, lanes) in slots.chunks_mut(4).enumerate() {
                let start = block * chunk + 4 * group;
                scratch.positions.clear();
                let mut selected = [false; 4];
                for (lane, slot) in lanes.iter_mut().enumerate() {
                    let index = start + lane;
                    let (coeffs, ok) = steps.forward_slot_unchecked(
                        patches,
                        index,
                        &target,
                        transforms_in.get(index),
                    );
                    let warp = AffineCompact2f::from_coefficients(coeffs);
                    *slot = (warp, ok);
                    scratch.positions.push(warp.translation);
                    selected[lane] = ok;
                }
                if !selected.iter().any(|&ok| ok) {
                    continue;
                }
                scratch
                    .backward
                    .build(next, &scratch.positions, Some(&selected[..lanes.len()]))?;
                for (lane, slot) in lanes.iter_mut().enumerate() {
                    let index = start + lane;
                    slot.1 = steps
                        .backward_slot_unchecked(
                            &scratch.backward,
                            lane,
                            &original,
                            patches.position(index),
                            transforms_in.translation(index),
                            *slot,
                        )
                        .1;
                }
            }
            Ok(())
        };
        let results = &mut self.results[..count];
        if let Some(pool) = &self.pool {
            use rayon::prelude::*;
            pool.install(|| {
                results
                    .par_chunks_mut(chunk)
                    .zip(self.scratch.par_iter_mut())
                    .enumerate()
                    .try_for_each(|(i, (slots, scratch))| process(i, slots, scratch))
            })?;
        } else {
            results
                .chunks_mut(chunk)
                .zip(&mut self.scratch)
                .enumerate()
                .try_for_each(|(i, (slots, scratch))| process(i, slots, scratch))?;
        }
        out.reset(count);
        for (index, (warp, ok)) in results.iter().enumerate() {
            out.set_track(index, *ok, warp);
        }
        out.finish();
        Ok(())
    }
}

/// Borrowed target levels for one tracking pass or worker chunk.
/// Pixel storage is resolved once when this value is built. Its lifetime keeps
/// the source pyramid immutable until all point operations finish; it allocates
/// no storage and holds no frame identity or cache policy.
#[derive(Clone, Copy)]
pub struct TrackingTarget<'a> {
    levels: [U16View<'a>; MAX_LEVELS],
}

/// Per-point KLT arithmetic shared by single-pass and cached batch tracking.
#[derive(Clone, Copy, Debug)]
pub struct TrackingSteps {
    num_levels: usize,
    max_iterations: usize,
    max_recovered_dist2: f32,
    exit_step_px: Option<f32>,
    precise_warp: bool,
}

impl TrackingSteps {
    /// Construct checked iteration settings without allocating patch storage.
    /// # Errors
    /// Rejects invalid depth, iteration budget or recovery distance.
    pub fn new(
        num_levels: usize,
        max_iterations: usize,
        max_recovered_dist2: f32,
    ) -> Result<Self, TrackerError> {
        limits::checked_patch_shape(0, num_levels, 0)?;
        validate_tracking_parameters(max_iterations, max_recovered_dist2)?;
        Ok(Self {
            num_levels,
            max_iterations,
            max_recovered_dist2,
            exit_step_px: None,
            precise_warp: false,
        })
    }
    /// Set the optional finite, positive convergence threshold.
    /// # Errors
    /// Rejects invalid thresholds without changing the configuration.
    pub fn set_exit_step(&mut self, threshold: Option<f32>) -> Result<(), TrackerError> {
        validate_exit_step(threshold)?;
        self.exit_step_px = threshold;
        Ok(())
    }

    /// Small rotations lose the transverse translation when cos(theta) rounds to one.
    pub fn set_precise_warp(&mut self, enabled: bool) {
        self.precise_warp = enabled;
    }

    fn warp(&self, increment: &[f32; 3]) -> AffineCompact2f {
        if self.precise_warp {
            let update = se2_exp(&increment.map(f64::from));
            AffineCompact2f::from_coefficients(update.coefficients().map(|x| x as f32))
        } else {
            se2_exp(increment)
        }
    }

    /// Borrow configured target levels before processing points.
    ///
    /// # Arguments
    /// * `target` - Pyramid whose depth was checked at the pass boundary.
    /// # Preconditions
    /// The target must carry this configuration's level count. Use the returned
    /// value only with the configuration that created it.
    /// # Panics
    /// If the target has fewer than the configured levels.
    pub fn borrow_target_unchecked<'a>(&self, target: &'a PyramidPlanU16) -> TrackingTarget<'a> {
        let mut levels = [U16View {
            pixels: &[],
            width: 0,
            height: 0,
        }; MAX_LEVELS];
        for (view, image) in levels.iter_mut().zip(&target.levels()[..self.num_levels]) {
            *view = U16View::new(image);
        }
        TrackingTarget { levels }
    }

    /// Track one template toward its initial destination guess.
    /// # Arguments
    /// * `patches`, `index` - Source template store and point index.
    /// * `target` - Target pyramid with the configured levels.
    /// * `guess` - Initial warp in full-resolution pixels.
    /// # Preconditions
    /// The caller must validate the template index and both level counts once before the pass.
    /// # Panics
    /// If a referenced index or level is absent.
    pub fn forward_slot_unchecked<P: Pattern>(
        &self,
        patches: &PatchSoA<P>,
        index: usize,
        target: &TrackingTarget<'_>,
        guess: AffineCompact2f,
    ) -> ([f32; 6], bool) {
        let (width, height) = (
            target.levels[0].width as f32,
            target.levels[0].height as f32,
        );
        let position = guess.translation;
        if !guess.coefficients().iter().all(|v| v.is_finite())
            || position[0] < 0.0
            || position[1] < 0.0
            || position[0] >= width
            || position[1] >= height
        {
            return (AffineCompact2f::identity().coefficients(), false);
        }
        let (tracked, ok) = track_point::<P>(patches, index, target, guess, self);
        (tracked.coefficients(), ok)
    }

    /// Track backward and reject a point whose recovery error exceeds the limit.
    /// # Arguments
    /// * `patches`, `index` - Backward template store and point index.
    /// * `target` - Source pyramid with the configured levels.
    /// * `source`, `guess` - Original source centre and initial destination centre.
    /// * `forward` - Forward warp and validity flag.
    /// # Preconditions
    /// The caller must validate the template index and both level counts once before the pass.
    /// # Panics
    /// If a referenced index or level is absent.
    pub fn backward_slot_unchecked<P: Pattern>(
        &self,
        patches: &PatchSoA<P>,
        index: usize,
        target: &TrackingTarget<'_>,
        source: [f32; 2],
        guess: [f32; 2],
        (forward, valid): (AffineCompact2f, bool),
    ) -> ([f32; 6], bool) {
        let kept = forward.coefficients();
        if !valid {
            return (kept, false);
        }
        // `off = source position - guess`; `t1_recovered += off`.
        let recovered_guess = [
            forward.translation[0] + (source[0] - guess[0]),
            forward.translation[1] + (source[1] - guess[1]),
        ];
        let (recovered, ok) = track_point::<P>(
            patches,
            index,
            target,
            AffineCompact2f {
                linear: forward.linear,
                translation: recovered_guess,
            },
            self,
        );
        if !ok {
            return (kept, false);
        }
        let dx = source[0] - recovered.translation[0];
        let dy = source[1] - recovered.translation[1];
        let dist2 = dx * dx + dy * dy;
        (kept, dist2 < self.max_recovered_dist2)
    }
}

/// `trackPoint`.
///
/// Coarse to fine, with the translation divided by `1 << level` on the way in and
/// multiplied back on the way out — both exact in `f32`, since
/// the scale is a power of two. The linear part starts at the identity
/// and is composed with the source's at the end, so the SE(2) rotation
/// is re-estimated from scratch rather than warm-started.
fn track_point<P: Pattern>(
    patches: &PatchSoA<P>,
    index: usize,
    target: &TrackingTarget<'_>,
    guess: AffineCompact2f,
    steps: &TrackingSteps,
) -> (AffineCompact2f, bool) {
    let mut transform: AffineCompact2f = AffineCompact2f {
        linear: Matrix2::identity().into(),
        translation: guess.translation,
    };
    let mut patch_valid: bool = true;

    for level in (0..steps.num_levels).rev() {
        if !patch_valid {
            // Idle through remaining levels after failure to keep loop bounds fixed.
            continue;
        }
        let scale: f32 = (1u32 << level) as f32;
        transform.translation[0] /= scale;
        transform.translation[1] /= scale;

        patch_valid &= patches.valid(level, index);
        if patch_valid {
            let image = target.levels[level];
            patch_valid &=
                track_point_at_level::<P>(image, patches, level, index, &mut transform, steps);
        }

        transform.translation[0] *= scale;
        transform.translation[1] *= scale;
    }

    transform.linear = (Matrix2::from(guess.linear) * Matrix2::from(transform.linear)).into();
    if !transform.coefficients().iter().all(|v| v.is_finite()) {
        return (AffineCompact2f::identity(), false);
    }
    (transform, patch_valid)
}

/// `trackPointAtLevel`.
///
/// One Gauss-Newton step is: warp the pattern, take the mean-normalised residual,
/// `inc = -H_se2^-1 J_se2^T r`, reject a non-finite or huge increment
/// (because `SE2::exp` crashes on NaN), apply it on the right
/// (`transform *= SE2::exp(inc)`) and require the new centre to stay two
/// pixels inside the image.
fn track_point_at_level<P: Pattern>(
    image: U16View<'_>,
    patches: &PatchSoA<P>,
    level: usize,
    index: usize,
    transform: &mut AffineCompact2f,
    steps: &TrackingSteps,
) -> bool {
    let mut residual: [f32; MAX_PATTERN_SIZE] = [0.0; MAX_PATTERN_SIZE];
    let data_offset: usize = patches.data_offset(level, index);
    let jacobian_offset: usize = patches.jacobian_offset(level, index);
    let patch = LevelPatch::new::<P>(
        &patches.data[data_offset..],
        &patches.h_inv_jt[jacobian_offset..],
    );
    let mut patch_valid: bool = true;

    for _ in 0..steps.max_iterations {
        if !patch_valid {
            // `for (iteration = 0; patch_valid &&...)`, as a no-op.
            continue;
        }

        patch_valid &= patch_residual_taps::<P>(&patch, image, transform, &mut residual);

        if patch_valid {
            let increment: Vector3<f32> = -Vector3::from(patch.increment::<P>(&residual));

            patch_valid &= increment.iter().all(|value| value.is_finite());
            // Fold absolute coefficients from element zero, retaining a left-hand NaN.
            let mut infinity_norm: f32 = increment[0].abs();
            for row in 1..3 {
                let candidate: f32 = increment[row].abs();
                if infinity_norm < candidate {
                    infinity_norm = candidate;
                }
            }
            patch_valid &= infinity_norm < MAX_INCREMENT_INFINITY_NORM;

            if patch_valid {
                *transform = transform.compose(&steps.warp(increment.as_ref()));
                patch_valid &= image.in_bounds(
                    transform.translation[0],
                    transform.translation[1],
                    FILTER_MARGIN,
                );
                // Keep the accepted update and all existing validity checks.
                // SIMD samples taps of this point, so no other point waits for it.
                if steps.exit_step_px.is_some_and(|threshold| {
                    increment[0] * increment[0] + increment[1] * increment[1]
                        < threshold * threshold
                        && increment[2].abs() * 4.0 < threshold
                }) {
                    break;
                }
            }
        }
    }

    patch_valid
}

#[test]
fn small_rotation_preserves_the_transverse_step() -> Result<(), TrackerError> {
    let mut steps = TrackingSteps::new(1, 1, 0.1)?;
    steps.set_precise_warp(true);
    let warp = steps.warp(&[1.0_f32, 0., 0.0001]);
    assert!((warp.translation[1] - 0.00005).abs() < 1e-8);
    Ok(())
}

#[test]
fn fused_tracking_matches_staged_slots() -> Result<(), Box<dyn std::error::Error>> {
    use crate::{optical_flow::patch_se2::Pattern51, test_fixtures::random_image};
    let image = random_image(123, 89, 71);
    let mut prev = PyramidPlanU16::new(image.size(), 2)?;
    prev.run(&image)?;
    let mut next = PyramidPlanU16::new(image.size(), 2)?;
    next.run(&image)?;
    let mut points = PointsSoA::default();
    let mut guesses = FlowTransforms::default();
    for i in 0..73 {
        let xy = [(i * 11 % 118) as f32 + 0.75, (i * 17 % 81) as f32 + 0.5];
        points.push(xy);
        guesses.push(&AffineCompact2f::at(if i % 7 == 0 {
            [-1., 0.]
        } else {
            [xy[0] + 0.15, xy[1] - 0.2]
        }));
    }
    let mut source = PatchSoA::<Pattern51>::new(73, 3)?;
    source.build(&prev, &points, None)?;
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build()?);
    let mut plan = PatchTrackerPlan::new(73, 3, 5, 0.04, Some(pool))?;
    let mut out = FlowResult::default();
    plan.track(&prev, &next, &source, &guesses, &mut out)?;
    assert!(!out.is_empty());
    let steps = plan.steps();
    let target = steps.borrow_target_unchecked(&next);
    let mut positions = PointsSoA::default();
    let mut valid = Vec::new();
    let mut forward = Vec::new();
    for i in 0..73 {
        let (coeffs, ok) = steps.forward_slot_unchecked(&source, i, &target, guesses.get(i));
        let warp = AffineCompact2f::from_coefficients(coeffs);
        positions.push(warp.translation);
        valid.push(ok);
        forward.push(warp);
    }
    let mut backward = PatchSoA::<Pattern51>::new(73, 3)?;
    backward.build(&next, &positions, Some(&valid))?;
    let target = steps.borrow_target_unchecked(&prev);
    for i in 0..73 {
        let (coeffs, ok) = steps.backward_slot_unchecked(
            &backward,
            i,
            &target,
            points.get(i),
            guesses.translation(i),
            (forward[i], valid[i]),
        );
        assert_eq!(out.is_valid(i), ok);
        assert_eq!(
            out.transform(i).coefficients().map(f32::to_bits),
            coeffs.map(f32::to_bits)
        );
    }
    Ok(())
}
