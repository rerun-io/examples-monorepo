//! Trainer-owned speculative intersection capacity policy for Brush's
//! explicit [`brush_render::capacity::IntersectionBudget`] handle.

use brush_render::capacity::{BudgetObservation, IntersectionBudget};
use std::collections::HashMap;

const REFRESH_STEPS: u32 = 31;
const SPECULATIVE_FLOOR_CAP: u32 = 512 * 1024;

struct TileBudget {
    handle: IntersectionBudget,
    splats: u32,
    intersections: u32,
    steps: u32,
}

impl TileBudget {
    fn new() -> Self {
        Self {
            handle: IntersectionBudget::new(),
            splats: 0,
            intersections: 0,
            steps: 0,
        }
    }

    fn apply_observation(&mut self, obs: BudgetObservation) {
        let seen = obs.peak_intersections.max(obs.num_intersections);
        let old = self.intersections;
        let capacity = if obs.peak_intersections > old {
            eprintln!(
                "live-splat: clipped intersections (peak {}, capacity {old})",
                obs.peak_intersections
            );
            seen.saturating_mul(2)
        } else {
            seen.saturating_mul(7).div_ceil(5).max(old)
        };
        let floor = obs
            .splats
            .saturating_mul(8)
            .saturating_add(65_536)
            .min(SPECULATIVE_FLOOR_CAP);
        let max_cap = obs.splats.saturating_mul(obs.num_tiles);
        self.intersections = capacity.max(floor).min(max_cap);
        self.splats = obs.splats;
        self.steps = 0;
    }
}

/// Per-trainer capacity cache keyed by tile count (no thread-local state).
pub struct RenderBudgetCache {
    exact_counts: bool,
    entries: HashMap<u32, TileBudget>,
}

impl Default for RenderBudgetCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderBudgetCache {
    pub fn new() -> Self {
        let exact_counts = std::env::var_os("LIVE_SPLAT_EXACT_COUNTS").is_some()
            || std::env::var_os("BRUSH_EXACT_COUNTS").is_some();
        Self::with_exact_counts(exact_counts)
    }

    pub fn with_exact_counts(exact_counts: bool) -> Self {
        Self {
            exact_counts,
            entries: HashMap::new(),
        }
    }

    /// Prepare an explicit budget handle for a render pass, or `None` when
    /// exact counts are requested (or there are no splats).
    pub fn prepare(&mut self, num_tiles: u32, total_splats: u32) -> Option<IntersectionBudget> {
        if self.exact_counts || total_splats == 0 {
            return None;
        }
        let entry = self
            .entries
            .entry(num_tiles)
            .or_insert_with(TileBudget::new);
        if entry.splats == total_splats && entry.intersections > 0 && entry.steps < REFRESH_STEPS {
            entry.handle.set_speculative(entry.intersections);
        } else {
            entry.handle.request_exact_readback();
        }
        Some(entry.handle.clone())
    }

    /// Update the cached sizing policy after a render completes.
    pub fn finish(&mut self, num_tiles: u32, budget: &IntersectionBudget) {
        let Some(entry) = self.entries.get_mut(&num_tiles) else {
            return;
        };
        if let Some(obs) = budget.take_observation() {
            entry.apply_observation(obs);
        } else {
            entry.steps = entry.steps.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_counts_opt_out_returns_none() {
        let mut cache = RenderBudgetCache::with_exact_counts(true);
        assert!(cache.prepare(3600, 50_000).is_none());
    }

    #[test]
    fn policy_grows_on_clip_and_refreshes_after_window() {
        let mut entry = TileBudget::new();
        entry.apply_observation(BudgetObservation {
            num_visible: 10_000,
            num_intersections: 100_000,
            peak_intersections: 0,
            splats: 10_000,
            num_tiles: 3600,
        });
        // Floor is 10_000*8 + 65_536 = 145_536 > 100_000*7/5 = 140_000.
        assert_eq!(entry.intersections, 145_536);
        assert_eq!(entry.steps, 0);

        // Clipping peak doubles from seen peak.
        entry.apply_observation(BudgetObservation {
            num_visible: 10_000,
            num_intersections: 120_000,
            peak_intersections: 200_000,
            splats: 10_000,
            num_tiles: 3600,
        });
        assert_eq!(entry.intersections, 400_000);
        assert_eq!(entry.steps, 0);
    }
}
