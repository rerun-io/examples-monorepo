//! Source patches in groups of four: `[group][level][lane]`.

use super::{check_patch_inputs, checked_patch_shape, PointsSoA, TrackerError, MAX_LEVELS};
use crate::interpolation::U16View;
use crate::optical_flow::patch_se2::{build_patch_group, LevelPatch, Pattern, MAX_PATTERN_SIZE};
use crate::pyramid::PyramidPlanU16;
use rayon::ThreadPool;
use std::sync::Arc;

/// One camera's source patches for every pyramid level, compacted into `Vec<LevelPatch>`
/// (array-of-structures) after building four adjacent lanes at a time.
///
/// All levels of a four-patch group are contiguous, so builds split over point groups and
/// tracking reuses nearby cache lines. Capacity is fixed; the per-frame path never allocates.
#[derive(Debug, Clone)]
pub struct PatchSoA<P: Pattern> {
    pub(super) capacity: usize,
    num_levels: usize,
    len: usize,
    /// Source position at level 0, one per patch.
    positions: PointsSoA,
    /// Compact once at build time for both backward tracking and the next forward pass.
    patches: Vec<LevelPatch>,
    /// `valid[(group * num_levels + level) * 4 + lane]`.
    valid: Vec<bool>,
    /// Workers [`PatchSoA::build`] spreads the groups over; `None` builds
    /// on the calling thread.
    pool: Option<Arc<ThreadPool>>,
    pattern: std::marker::PhantomData<P>,
}

impl<P: Pattern> PatchSoA<P> {
    /// Build point groups on `pool`'s workers. Every group is
    /// its own contiguous block of each array and every patch a pure function
    /// of its position and level, so the values are those of the sequential
    /// build.
    pub fn with_pool(mut self, pool: Option<Arc<ThreadPool>>) -> Self {
        self.pool = pool;
        self
    }

    /// Storage for `capacity` patches over `num_levels` pyramid levels.
    ///
    /// `num_levels` includes the full-resolution level.
    ///
    /// # Arguments
    /// * `capacity` - Maximum source points, at most [`super::MAX_CAPACITY`].
    /// * `num_levels` - Positive count including level zero, at most [`MAX_LEVELS`].
    ///
    /// # Errors
    ///
    /// Whatever the crate's `checked_patch_shape` refuses. All of it is checked before
    /// anything is allocated: the products below reach `Vec` as a length, and a
    /// `Vec` too long to exist panics rather than returning.
    pub fn new(capacity: usize, num_levels: usize) -> Result<Self, TrackerError> {
        checked_patch_shape(capacity, num_levels, P::SIZE)?;
        let padded_capacity = capacity.div_ceil(4) * 4;
        let (flags, _) = checked_patch_shape(padded_capacity, num_levels, P::SIZE)?;
        std::alloc::Layout::array::<LevelPatch>(flags).map_err(|_| {
            TrackerError::BufferShapeOverflow {
                capacity,
                num_levels,
                taps: P::SIZE,
            }
        })?;
        let mut positions: PointsSoA = PointsSoA::with_capacity(capacity);
        positions.resize(capacity);
        Ok(Self {
            capacity,
            num_levels,
            len: 0,
            positions,
            patches: vec![LevelPatch::EMPTY; flags],
            valid: vec![false; flags],
            pool: None,
            pattern: std::marker::PhantomData,
        })
    }

    /// Patches this set can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Pyramid levels each patch is built at.
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Whether one patch at one level may be tracked.
    ///
    /// # Panics
    ///
    /// If `level` or `patch` is past the end.
    pub fn valid(&self, level: usize, patch: usize) -> bool {
        self.valid[(patch / 4 * self.num_levels + level) * 4 + patch % 4]
    }

    #[inline]
    pub(super) fn patch(&self, level: usize, index: usize) -> &LevelPatch {
        &self.patches[(index / 4 * self.num_levels + level) * 4 + index % 4]
    }
}

impl<P: Pattern> PatchSoA<P> {
    /// Build every patch at every level from `pyramid`.
    ///
    /// One patch per entry of `positions`, at `position / (1 << level)` — the
    /// Source position divided by the pyramid scale.
    /// [`build_patch_group`] fills four lanes before compaction. With a pool,
    /// groups are built in parallel; otherwise the caller builds them.
    pub fn build(
        &mut self,
        pyramid: &PyramidPlanU16,
        positions: &PointsSoA,
        selected: Option<&[bool]>,
    ) -> Result<(), TrackerError> {
        let count: usize = positions.len();
        check_patch_inputs(
            count,
            self.capacity,
            selected,
            pyramid.levels().len(),
            self.num_levels,
        )?;
        self.len = count;

        let mut images: [Option<U16View<'_>>; MAX_LEVELS] = [None; MAX_LEVELS];
        for (slot, image) in images
            .iter_mut()
            .zip(pyramid.levels())
            .take(self.num_levels)
        {
            *slot = Some(U16View::new(image));
        }

        if count == 0 {
            return Ok(());
        }
        let levels: usize = self.num_levels;
        let build_group = |group: usize, patches: &mut [LevelPatch], valid: &mut [bool]| {
            let active: [bool; 4] = std::array::from_fn(|lane| {
                let index = group * 4 + lane;
                index < count && selected.is_none_or(|flags| flags[index])
            });
            let Some(first) = active.iter().position(|&flag| flag) else {
                valid.fill(false);
                return;
            };
            let mut data = [0.; 4 * MAX_PATTERN_SIZE];
            let mut h_inv_jt = [0.; 12 * MAX_PATTERN_SIZE];
            // A dummy border point would force all active lanes off the
            // interior grid. Duplicate a real centre in unused SIMD lanes.
            let centres = std::array::from_fn::<_, 4, _>(|lane| {
                positions.get(group * 4 + if active[lane] { lane } else { first })
            });
            for (level, &image) in images[..levels].iter().enumerate() {
                let Some(image) = image else { continue };
                let scale = (1u32 << level) as f32;
                let points = centres.map(|[x, y]| [x / scale, y / scale]);
                let (_, ok) = build_patch_group::<P>(image, points, &mut data, &mut h_inv_jt);
                for lane in 0..4 {
                    let slot = level * 4 + lane;
                    valid[slot] = active[lane] && ok[lane];
                    if valid[slot] {
                        patches[slot].fill::<P>(&data[lane..], &h_inv_jt[lane..]);
                    }
                }
            }
        };
        let block = levels * 4;
        let len = count.div_ceil(4) * block;
        let patches = &mut self.patches[..len];
        let valid = &mut self.valid[..len];
        if let Some(pool) = &self.pool {
            pool.install(|| {
                use rayon::prelude::*;
                patches
                    .par_chunks_mut(block)
                    .zip(valid.par_chunks_mut(block))
                    .enumerate()
                    .for_each(|(group, (patches, valid))| build_group(group, patches, valid));
            });
        } else {
            for (group, (patches, valid)) in patches
                .chunks_mut(block)
                .zip(valid.chunks_mut(block))
                .enumerate()
            {
                build_group(group, patches, valid);
            }
        }

        for index in 0..count {
            self.positions.set(index, positions.get(index));
        }
        Ok(())
    }

    /// Number of source points in the current build.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of built points.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Source centre at full resolution.
    /// # Panics
    /// If patch is outside the built point count.
    pub fn position(&self, patch: usize) -> [f32; 2] {
        self.positions.get(patch)
    }
}
