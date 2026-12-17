//! Opt-in short-horizon training schedules.

pub fn short_l2_weight(progress: f32) -> f32 {
    let x = ((progress - 0.73) / 0.27).clamp(0., 1.);
    6. + 4.5 * (1. - (std::f32::consts::PI * x).cos())
}

/// Zero-based. The same frequency milestones unlock finer images and SH bands.
pub fn sh_degree_for_step(step: usize, total: usize, max_degree: u32) -> u32 {
    (step.saturating_mul(6) / total.max(1)).min(max_degree as usize) as u32
}

pub fn resolution_divisor(step: usize, total: usize) -> u32 {
    4 >> sh_degree_for_step(step, total, 2)
}

pub(crate) fn paced_capacity(budget: usize, progress: f32) -> usize {
    let start = (budget * 3 / 10).max(1);
    start + ((budget - start) as f64 * f64::from((progress / 0.75).clamp(0., 1.))).round() as usize
}

pub(crate) fn seed_limit(base: usize, rows: usize, budget: usize) -> usize {
    base.max(3000.min((budget * 4 / 5).saturating_sub(rows)))
}

#[derive(Clone, Copy, Default, clap::Args, serde::Serialize)]
pub struct FastSchedule {
    /// Pace live seeds, adapt SSIM to image size, and cool splat updates near the end.
    #[arg(long)]
    pub fast_converge: bool,
    /// Store both Adam moments in one stochastically rounded BF16 pair.
    #[arg(long)]
    pub packed_adam: bool,
    /// Skip invisible splats between flushes (zero keeps dense updates).
    #[arg(long, default_value_t = 0)]
    pub flush_every: u32,
    /// Use SHORT (0.7 L1, 0.3 DSSIM and a cosine L2 ramp).
    #[arg(long)]
    pub short_loss: bool,
    /// Unlock one SH degree per sixth of the training budget.
    #[arg(long)]
    pub progressive_sh: bool,
    /// Raise resolution at the first two SH milestones.
    #[arg(long)]
    pub progressive_resolution: bool,
    /// Reuse low-opacity rows for high-gradient parents every N updates (zero disables).
    #[arg(long, default_value_t = 0)]
    pub relocate_every: usize,
}

impl FastSchedule {
    pub(crate) fn rates(self, progress: f32) -> (f32, f32, f32, f32) {
        let t = progress.clamp(0., 1.);
        let mean = 0.0012 * 0.1_f32.powf(t);
        let gain = 0.25 + 0.75 * (1. + (std::f32::consts::PI * t).cos()) * 0.5;
        if !self.fast_converge {
            return (mean, gain, 0.009 * gain, 0.06 * gain);
        }
        // Fit rotation and scale faster, then reduce all updates as the map settles.
        let cool = 1.0 - 0.8 * ((t - 0.7) / 0.3).clamp(0., 1.);
        (
            mean * cool,
            gain * cool * 3.,
            0.009 * gain * cool,
            0.06 * gain * cool,
        )
    }

    // Stop cycling out trained rows in the last fifth of a live stream. A sparse
    // map can still grow to capacity, including on a one-batch stream.
    pub(crate) fn seed_budget(
        self,
        budget: usize,
        live_progress: Option<f32>,
        prune: bool,
    ) -> usize {
        if self.relocate_every == 0
            && prune
            && !(self.fast_converge && live_progress.is_some_and(|t| t >= 0.8))
        {
            budget + budget / 20
        } else {
            budget
        }
    }

    pub(crate) fn ssim_interval(self, every: usize, pixels: u64, progress: f32) -> usize {
        // On smaller images a dense SSIM step costs little relative to rendering.
        if self.fast_converge && pixels <= 350_000 {
            1
        } else if self.fast_converge && progress >= 0.8 {
            every.min(2)
        } else {
            every
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_and_frequency_schedule_follow_training_progress() {
        assert_eq!(short_l2_weight(0.0), 6.);
        assert_eq!(short_l2_weight(0.73), 6.);
        assert!((short_l2_weight(0.865) - 10.5).abs() < 1e-5);
        assert_eq!(short_l2_weight(1.), 15.);
        for (step, degree, divisor) in [
            (0, 0, 4),
            (499, 0, 4),
            (500, 1, 2),
            (999, 1, 2),
            (1000, 2, 1),
            (1500, 3, 1),
            (3000, 3, 1),
        ] {
            assert_eq!(sh_degree_for_step(step, 3000, 3), degree);
            assert_eq!(sh_degree_for_step(step, 3000, 1), degree.min(1));
            assert_eq!(resolution_divisor(step, 3000), divisor);
        }
    }

    fn preset() -> FastSchedule {
        FastSchedule {
            fast_converge: true,
            ..Default::default()
        }
    }

    #[test]
    fn fast_ssim_respects_pixel_budget_and_manual_cadence() {
        let fast = preset();
        assert_eq!(fast.ssim_interval(4, 350_000, 0.), 1);
        assert_eq!(fast.ssim_interval(4, 350_001, 0.), 4);
        assert_eq!(fast.ssim_interval(4, 921_600, 0.8), 2);
        assert_eq!(fast.ssim_interval(1, 921_600, 1.), 1);
        assert_eq!(FastSchedule::default().ssim_interval(4, 262_144, 1.), 4);
    }

    #[test]
    fn fast_convergence_cools_all_splat_parameters() {
        let fast = preset();
        assert_eq!(FastSchedule::default().rates(0.), (0.0012, 1., 0.009, 0.06));
        assert_eq!(fast.rates(0.), (0.0012, 3., 0.009, 0.06));
        let (mean, shape, sh, opacity) = fast.rates(1.);
        assert!((mean - 0.000024).abs() < 1e-8);
        assert!((shape - 0.15).abs() < 1e-6);
        assert!((sh - 0.00045).abs() < 1e-7);
        assert!((opacity - 0.003).abs() < 1e-7);
        assert_eq!(fast.rates(2.), fast.rates(1.));
    }

    #[test]
    fn late_live_admissions_fill_gaps_without_replacing_trained_rows() {
        let fixed = FastSchedule {
            relocate_every: 10,
            ..Default::default()
        };
        assert_eq!(fixed.seed_budget(1000, None, true), 1000);
        let fast = preset();
        assert_eq!(fast.seed_budget(1000, Some(0.), true), 1050);
        assert_eq!(fast.seed_budget(1000, None, true), 1050);
        assert_eq!(fast.seed_budget(1000, Some(0.75), true), 1050);
        assert_eq!(fast.seed_budget(1000, Some(0.8), true), 1000);
        assert_eq!(fast.seed_budget(1000, Some(0.75), false), 1000);
        assert_eq!(
            FastSchedule::default().seed_budget(1000, Some(1.), true),
            1050
        );
    }

    #[test]
    fn paced_capacity_leaves_space_for_later_rooms() {
        assert_eq!(paced_capacity(1, 0.), 1);
        assert_eq!(paced_capacity(50000, 0.), 15000);
        assert_eq!(paced_capacity(50000, 0.375), 32500);
        assert_eq!(paced_capacity(50000, 0.75), 50000);
        assert_eq!(paced_capacity(50000, 1.), 50000);
    }

    #[test]
    fn dense_seed_reserves_capacity_for_late_views() {
        assert_eq!(seed_limit(500, 0, 50000), 3000);
        assert_eq!(seed_limit(500, 40000, 50000), 500);
    }

    #[test]
    fn decay_tracks_the_budget_and_stops_at_the_end() {
        let start = FastSchedule::default().rates(0.);
        let end = FastSchedule::default().rates(1.);
        assert!(start.0 > 0.0006 && start.2 > 0.003 && start.3 > 0.025);
        assert!(end.0 < 0.0002 && end.2 < start.2 && end.3 < start.3);
        assert_eq!(FastSchedule::default().rates(2.), end);
    }
}
