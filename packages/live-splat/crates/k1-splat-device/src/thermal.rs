//! K1 GPU temperature, burst accounting and cross-host latency estimates.

use anyhow::{Context, Result, ensure};
use live_splat_core::incremental::StepPacer;
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const THERMAL_ROOT: &str = "/sys/class/thermal";

/// Read the hottest matching sensor. An empty list selects QCS8550 GPU zones.
pub fn read_gpu_temp_c(zone_types: &[&str]) -> Option<f32> {
    read_gpu_temp_at(Path::new(THERMAL_ROOT), zone_types)
}

pub fn read_gpu_temp_at(root: &Path, zone_types: &[&str]) -> Option<f32> {
    fs::read_dir(root)
        .ok()?
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with("thermal_zone")
        })
        .filter_map(|entry| {
            let path = entry.path();
            let kind = fs::read_to_string(path.join("type")).ok()?;
            let kind = kind.trim();
            let lower = kind.to_ascii_lowercase();
            if !lower.contains("gpu")
                || lower.contains("cpu")
                || (!zone_types.is_empty() && !zone_types.contains(&kind))
            {
                return None;
            }
            let mc = fs::read_to_string(path.join("temp"))
                .ok()?
                .trim()
                .parse::<i32>()
                .ok()?;
            (-40000..=200000)
                .contains(&mc)
                .then_some(mc as f32 / 1000.0)
        })
        .reduce(f32::max)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalBand {
    Normal,
    Throttled,
    Deferred,
}

#[derive(Clone, Copy, Debug)]
pub struct ThermalBudgetConfig {
    pub throttle_start_c: f32,
    pub defer_hard_c: f32,
    pub resume_c: f32,
    pub min_duty: f64,
    pub max_duty_cycle: f64,
    pub max_gaussians: usize,
    pub window_ms: u32,
}

impl Default for ThermalBudgetConfig {
    fn default() -> Self {
        Self {
            throttle_start_c: 86.,
            defer_hard_c: 89.,
            resume_c: 85.,
            min_duty: 0.05,
            max_duty_cycle: 0.15,
            max_gaussians: 25_000,
            window_ms: 1000,
        }
    }
}

/// One contiguous GPU burst followed by idle time. Account for each completed
/// step before scheduling another. The first temperature sample enables work.
pub struct ThermalGovernor {
    config: ThermalBudgetConfig,
    band: Option<ThermalBand>,
    temp_c: f32,
    now: Duration,
    runs: VecDeque<(Duration, Duration)>,
    busy: Duration,
    idle: Duration,
    burst_ppm: u64,
}

impl Default for ThermalGovernor {
    fn default() -> Self {
        Self::new(Default::default())
    }
}

impl ThermalGovernor {
    pub fn new(config: ThermalBudgetConfig) -> Self {
        Self {
            config,
            band: None,
            temp_c: 0.,
            now: Duration::ZERO,
            runs: VecDeque::new(),
            busy: Duration::ZERO,
            idle: Duration::ZERO,
            burst_ppm: 0,
        }
    }

    pub fn update(&mut self, sample: impl Into<Option<f32>>) -> ThermalBand {
        let temp_c = sample.into().unwrap_or(f32::NAN);
        self.temp_c = temp_c;
        let band = if !temp_c.is_finite()
            || temp_c >= self.config.defer_hard_c
            || (self.band == Some(ThermalBand::Deferred) && temp_c > self.config.resume_c)
        {
            ThermalBand::Deferred
        } else if temp_c > self.config.throttle_start_c {
            ThermalBand::Throttled
        } else {
            ThermalBand::Normal
        };
        self.band = Some(band);
        if !self.busy.is_zero() && band == ThermalBand::Throttled {
            self.burst_ppm = self.burst_ppm.min(self.cap_ppm());
        }
        band
    }

    pub fn max_gaussians(&self) -> usize {
        self.config.max_gaussians
    }

    // Integer parts per million permit conservative rounding to whole nanoseconds.
    fn cap_ppm(&self) -> u64 {
        let duty = self.config.max_duty_cycle;
        if !(0.0..=1.0).contains(&duty) {
            return 0;
        }
        let normal = (duty * 1_000_000.0).floor() as u64;
        match self.band {
            Some(ThermalBand::Normal) => normal,
            Some(ThermalBand::Throttled) => {
                let min = normal.min((self.config.min_duty * 1e6) as u64);
                let fraction = ((self.temp_c - self.config.throttle_start_c)
                    / (88. - self.config.throttle_start_c))
                    .clamp(0., 1.);
                normal - ((normal - min) as f64 * f64::from(fraction)).ceil() as u64
            }
            _ => 0,
        }
    }

    pub fn allowed_duty_at_temp(&self) -> f64 {
        self.cap_ppm() as f64 / 1e6
    }

    fn recent_ns(&self, ahead: u128) -> u128 {
        let cutoff =
            (self.now.as_nanos() + ahead).saturating_sub(self.config.window_ms as u128 * 1_000_000);
        self.runs
            .iter()
            .map(|(a, b)| b.as_nanos().saturating_sub(a.as_nanos().max(cutoff)))
            .sum()
    }

    pub fn added_gpu_duty(&self) -> f64 {
        self.recent_ns(0) as f64 / (self.config.window_ms.max(1) as f64 * 1e6)
    }

    pub(crate) fn advance(&mut self, elapsed: Duration) {
        self.now += elapsed;
        let cutoff = self
            .now
            .saturating_sub(Duration::from_millis(self.config.window_ms.into()));
        while self.runs.front().is_some_and(|(_, end)| *end <= cutoff) {
            self.runs.pop_front();
        }
    }

    pub fn allowed_steps_in_burst(&self, last_step_ms: f64) -> usize {
        if !self.idle.is_zero()
            || !last_step_ms.is_finite()
            || last_step_ms <= 0.0
            || self.max_gaussians() == 0
        {
            return 0;
        }
        let cap = if self.busy.is_zero() {
            self.cap_ppm()
        } else {
            self.cap_ppm().min(self.burst_ppm)
        };
        let budget_ns = u128::from(self.config.window_ms) * u128::from(cap);
        let step_ns = (last_step_ms * 1e6).ceil() as u128;
        // A continuous proposed burst has maximal rolling load at its end.
        let mut lo = 0;
        let mut hi = budget_ns.saturating_sub(self.busy.as_nanos()) / step_ns;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let ahead = mid * step_ns;
            if self.recent_ns(ahead) + ahead <= budget_ns {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo as usize
    }

    pub fn record_step(&mut self, elapsed: Duration) {
        self.burst_ppm = if self.busy.is_zero() {
            self.cap_ppm()
        } else {
            self.burst_ppm.min(self.cap_ppm())
        };
        self.runs.push_back((self.now, self.now + elapsed));
        self.advance(elapsed);
        self.busy = self.busy.saturating_add(elapsed);
    }

    /// Extend a window if actual GPU time exceeded the estimate. A later
    /// temperature change must not erase the debt of a throttled burst.
    pub fn cooldown_duration(&self) -> Duration {
        if self.busy.is_zero() {
            return Duration::ZERO;
        }
        let period_ns = (self.busy.as_nanos() * 1_000_000).div_ceil(self.burst_ppm.max(1) as u128);
        let window = Duration::from_millis(self.config.window_ms.into());
        let period = Duration::from_nanos(period_ns.try_into().unwrap_or(u64::MAX));
        window
            .max(period)
            .saturating_sub(self.busy)
            .saturating_sub(self.idle)
    }

    /// Call with actual sleep time, including any partial sleep.
    pub fn record_idle(&mut self, elapsed: Duration) {
        self.advance(elapsed);
        self.idle = self.idle.saturating_add(elapsed);
        if self.cooldown_duration().is_zero() {
            self.busy = Duration::ZERO;
            self.idle = Duration::ZERO;
        }
    }
}

/// Real-time `StepPacer` backed by the QCS8550 GPU-only `ThermalGovernor`.
pub struct ThermalPacer {
    governor: ThermalGovernor,
    thermal_root: PathBuf,
    accounted_until: Instant,
    last_step_ms: f64,
    pauses: usize,
    slept: Duration,
}

impl ThermalPacer {
    pub fn new(config: ThermalBudgetConfig) -> Self {
        Self::with_thermal_root(config, PathBuf::from(THERMAL_ROOT))
    }

    pub fn with_thermal_root(config: ThermalBudgetConfig, thermal_root: PathBuf) -> Self {
        Self {
            governor: ThermalGovernor::new(config),
            thermal_root,
            accounted_until: Instant::now(),
            last_step_ms: 1.0,
            pauses: 0,
            slept: Duration::ZERO,
        }
    }

    fn pause(&mut self, duration: Duration) {
        if duration.is_zero() {
            return;
        }
        let start = Instant::now();
        std::thread::sleep(duration);
        let idle = start.elapsed();
        self.governor.record_idle(idle);
        self.accounted_until = Instant::now();
        self.pauses += 1;
        self.slept += idle;
    }
}

impl StepPacer for ThermalPacer {
    fn ready(&mut self) -> Result<bool> {
        self.governor.advance(self.accounted_until.elapsed());
        self.accounted_until = Instant::now();
        let band = self.governor.update(
            read_gpu_temp_at(&self.thermal_root, &[])
                .context("thermal guard requires a readable GPU zone")?,
        );
        if band == ThermalBand::Deferred {
            self.pause(Duration::from_millis(100));
        } else if self.governor.allowed_steps_in_burst(self.last_step_ms) > 0 {
            return Ok(true);
        } else {
            let cooldown = self.governor.cooldown_duration();
            if cooldown.is_zero() {
                ensure!(
                    self.governor.added_gpu_duty() > 0.
                        || self.last_step_ms <= self.governor.allowed_duty_at_temp() * 1000.,
                    "measured step exceeds GPU duty budget"
                );
                self.pause(Duration::from_millis(10));
            } else {
                self.pause(cooldown.min(Duration::from_millis(100)));
            }
        }
        Ok(false)
    }

    fn record_step(&mut self, elapsed: Duration) {
        self.last_step_ms = (elapsed.as_secs_f64() * 1000.0).max(0.05);
        self.governor.record_step(elapsed);
        self.accounted_until = Instant::now();
    }

    fn pauses(&self) -> usize {
        self.pauses
    }

    fn sleep_ms(&self) -> f64 {
        self.slept.as_secs_f64() * 1000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hottest_readable_gpu_zone_wins() {
        let root = std::env::temp_dir().join(format!("k1-thermal-{}", std::process::id()));
        for (i, (name, temp)) in [
            ("cpu", "94000"),
            ("gpuss-1", "87250\n"),
            ("gpu", "82000"),
            ("cpuss-gpu", "95000"),
            ("gpuss-0", "bad"),
        ]
        .iter()
        .enumerate()
        {
            let zone = root.join(format!("thermal_zone{i}"));
            std::fs::create_dir_all(&zone).unwrap();
            std::fs::write(zone.join("type"), format!("{name}\n")).unwrap();
            std::fs::write(zone.join("temp"), temp).unwrap();
        }
        assert_eq!(read_gpu_temp_at(&root, &[]), Some(87.25));
        assert_eq!(read_gpu_temp_at(&root, &["gpu"]), Some(82.0));
        let mut g = ThermalGovernor::default();
        assert_eq!(
            g.update(read_gpu_temp_at(&root, &["cpu", "cpuss-gpu", "gpu"])),
            ThermalBand::Normal
        );
        assert_eq!(read_gpu_temp_at(&root, &["gpuss-0"]), None);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(read_gpu_temp_at(&root, &[]), None);
    }

    #[test]
    fn hot_latch_requires_a_cool_sample() {
        let mut g = ThermalGovernor::default();
        for (temp, band, steps) in [
            (82.0, ThermalBand::Normal, 15),
            (86.5, ThermalBand::Throttled, 12),
            (88.99, ThermalBand::Throttled, 5),
            (89.2, ThermalBand::Deferred, 0),
            (87.0, ThermalBand::Deferred, 0),
            (85.0, ThermalBand::Normal, 15),
            (f32::NAN, ThermalBand::Deferred, 0),
        ] {
            assert_eq!(g.update(temp), band);
            assert_eq!(g.allowed_steps_in_burst(10.0), steps);
        }
    }

    #[test]
    fn measured_steps_spend_one_shared_window() {
        let mut g = ThermalGovernor::new(ThermalBudgetConfig {
            max_duty_cycle: 0.20,
            ..Default::default()
        });
        g.update(83.0);
        assert_eq!(g.allowed_steps_in_burst(33.0), 6);
        g.record_step(Duration::from_millis(170));
        assert_eq!(g.allowed_steps_in_burst(33.0), 0);
        assert_eq!(g.cooldown_duration(), Duration::from_millis(830));
        g.record_idle(Duration::from_millis(829));
        assert_eq!(g.allowed_steps_in_burst(10.0), 0);
        g.record_idle(Duration::from_millis(1));
        assert_eq!(g.allowed_steps_in_burst(10.0), 20);
        g.record_step(Duration::from_millis(205));
        assert_eq!(g.cooldown_duration(), Duration::from_millis(820));
    }

    #[test]
    fn throttle_halves_smaller_caps_and_preserves_cooldown() {
        let mut g = ThermalGovernor::new(ThermalBudgetConfig {
            max_duty_cycle: 0.10,
            ..Default::default()
        });
        g.update(88.0);
        assert_eq!(g.allowed_steps_in_burst(10.0), 5);
        g.record_step(Duration::from_millis(50));
        g.update(83.0);
        assert_eq!(g.allowed_steps_in_burst(10.0), 0);
        assert_eq!(g.cooldown_duration(), Duration::from_millis(950));
        g.record_idle(Duration::from_millis(950));
        assert_eq!(g.allowed_steps_in_burst(10.0), 10);
    }

    #[test]
    fn rolling_window_spans_bursts() {
        let mut g = ThermalGovernor::default();
        g.update(82.);
        g.record_step(Duration::from_millis(150));
        g.record_idle(Duration::from_millis(850));
        assert_eq!(g.added_gpu_duty(), 0.15);
        g.update(88.);
        assert_eq!(g.allowed_steps_in_burst(10.), 0);
        g.record_idle(Duration::from_millis(100));
        assert_eq!(g.allowed_steps_in_burst(10.), 5);
        g.record_step(Duration::from_millis(50));
        assert!(g.added_gpu_duty() <= g.allowed_duty_at_temp());
    }

    #[test]
    fn no_burst_without_valid_inputs() {
        let mut g = ThermalGovernor::default();
        assert_eq!(g.allowed_steps_in_burst(1.0), 0);
        assert_eq!(g.max_gaussians(), 25_000);
        assert_eq!(g.update(None), ThermalBand::Deferred);
        g.update(83.0);
        for ms in [0.0, -1.0, f64::NAN, f64::INFINITY, 200.001] {
            assert_eq!(g.allowed_steps_in_burst(ms), 0);
        }
    }

    #[test]
    fn throttle_applies_to_an_active_burst() {
        let mut g = ThermalGovernor::default();
        g.update(86.0);
        g.record_step(Duration::from_millis(100));
        g.update(88.0);
        assert_eq!(g.cooldown_duration(), Duration::from_millis(1900));
        g.update(86.0);
        assert_eq!(g.allowed_steps_in_burst(1.0), 0);
        g.record_idle(Duration::from_millis(1900));
        assert_eq!(g.allowed_steps_in_burst(1.0), 150);
    }
}
