//! Opt-in short-horizon training schedules.

// Keep half the uniform draws. Alternate the others between a recent window
// and a stratified tournament so a single outlier cannot monopolize replay.
pub(crate) fn replay(step: usize, uniform: usize, losses: &[f32]) -> usize {
    let n = losses.len();
    match step % 4 {
        0 => n - 1 - (step / 4) % n.min(8),
        1 => (0..n.min(16))
            .map(|i| (uniform + i * n / n.min(16)) % n)
            .max_by(|&a, &b| losses[a].total_cmp(&losses[b]))
            .unwrap(),
        _ => uniform,
    }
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
    /// Mix live trajectory replay with recent and high-loss training views.
    #[arg(long)]
    pub weighted_replay: bool,
    /// Train at half resolution for the first half of the horizon.
    #[arg(long)]
    pub coarse_first: bool,
    /// Train only the DC term for the first third of the horizon.
    #[arg(long)]
    pub sh_ramp: bool,
    /// Raise quarter-density STBN to half density for the last 15%.
    #[arg(long)]
    pub stbn_polish: bool,
    /// Limit the map to 70% of the configured Gaussian budget.
    #[arg(long)]
    pub lean_map: bool,
    /// Raise the anchor cap to 3000 until 80% occupancy.
    #[arg(long)]
    pub dense_seed: bool,
    /// Start with wider splats and 70% alpha.
    #[arg(long)]
    pub wide_seed: bool,
    /// Scale splat learning rates to the step budget or live training trajectory.
    #[arg(long)]
    pub fast_lr: bool,
    /// Use Adam betas 0.85 and 0.99 for splat parameters.
    #[arg(long)]
    pub fast_adam: bool,
    /// Shorten only the second moment window (0.9, 0.99).
    #[arg(long, conflicts_with = "fast_adam")]
    pub short_variance: bool,
    /// Grow the live seed budget from 30% to full over the first 75% of views.
    #[arg(long)]
    pub paced_seed: bool,
    /// Use a 20-frame recent window for one in three live draws.
    #[arg(long, conflicts_with = "weighted_replay")]
    pub recent_replay: bool,
    /// Use SSIM on every other step for the last 15%.
    #[arg(long)]
    pub ssim_polish: bool,
    /// Start PPISP at step 16 and fit spatial gains every eight steps after warmup.
    #[arg(long)]
    pub early_sensor: bool,
    /// Reduce Morton sort frequency to every 16 batches.
    #[arg(long)]
    pub sparse_morton: bool,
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
        if prune && !(self.fast_converge && live_progress.is_some_and(|t| t >= 0.8)) {
            budget + budget / 20
        } else {
            budget
        }
    }

    pub(crate) fn ssim_interval(self, every: usize, pixels: u64, progress: f32) -> usize {
        // On smaller images a dense SSIM step costs little relative to rendering.
        let polish_start = if self.fast_converge { 0.8 } else { 0.85 };
        if self.fast_converge && pixels <= 350_000 {
            1
        } else if self.ssim_polish && progress >= polish_start {
            every.min(2)
        } else {
            every
        }
    }

    pub(crate) fn betas(self) -> (f32, f32) {
        if self.fast_adam {
            (0.85, 0.99)
        } else if self.short_variance {
            (0.9, 0.99)
        } else {
            (0.9, 0.999)
        }
    }
    pub fn resolved(mut self) -> Self {
        if self.fast_converge {
            self.fast_lr = true;
            self.dense_seed = true;
            self.early_sensor = true;
            self.sparse_morton = true;
            self.ssim_polish = true;
            self.paced_seed = true;
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preset() -> FastSchedule {
        FastSchedule {
            fast_converge: true,
            ..Default::default()
        }
        .resolved()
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
        let manual = FastSchedule {
            fast_lr: true,
            ..Default::default()
        };
        assert_eq!(manual.rates(0.), (0.0012, 1., 0.009, 0.06));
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
    fn replay_mixes_recent_hard_and_uniform_views() {
        let losses = [0.0, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        assert!(replay(0, 0, &losses) >= 2);
        assert_eq!(replay(1, 0, &losses), 1);
        assert_eq!(replay(2, 3, &losses), 3);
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
