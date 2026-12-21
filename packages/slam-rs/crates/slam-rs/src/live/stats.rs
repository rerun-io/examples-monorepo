//! Bounded-memory tracking statistics for long-running tools.

use std::collections::VecDeque;

use serde::Serialize;

use super::Tracked;
use crate::VioStatus;
use crate::replay::{DriftStats, DriftSummary, percentile};

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Quantiles {
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Quantiles {
    pub fn of(samples: &[f64]) -> Option<Self> {
        let mut window = SampleWindow::new(samples.len());
        samples.iter().for_each(|&v| window.push(v));
        window.quantiles()
    }
}

/// Mean and max over the whole run; percentiles over the last `window` samples (constant memory).
#[derive(Debug, Clone)]
pub struct SampleWindow {
    recent: VecDeque<f64>,
    window: usize,
    count: u64,
    sum: f64,
    max: f64,
}

impl SampleWindow {
    pub fn new(window: usize) -> Self {
        Self {
            recent: VecDeque::with_capacity(window.min(4096)),
            window: window.max(1),
            count: 0,
            sum: 0.0,
            max: f64::NEG_INFINITY,
        }
    }

    pub fn push(&mut self, value: f64) {
        if self.recent.len() == self.window {
            self.recent.pop_front();
        }
        self.recent.push_back(value);
        self.count += 1;
        self.sum += value;
        self.max = self.max.max(value);
    }

    pub fn percentiles<const N: usize>(&self, qs: [f64; N]) -> [f64; N] {
        let mut sorted: Vec<f64> = self.recent.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        qs.map(|q| percentile(&sorted, q))
    }

    pub fn quantiles(&self) -> Option<Quantiles> {
        let [p50, p95, p99] = self.percentiles([0.5, 0.95, 0.99]);
        (self.count > 0).then(|| Quantiles {
            mean: self.sum / self.count as f64,
            p50,
            p95,
            p99,
            max: self.max,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TrackStats {
    pub frames_in: u64,
    pub tracked: u64,
    pub buffered: u64,
    pub initializing: u64,
    pub init_deferred: u64,
    pub no_features: u64,
    pub errors: u64,
    pub resets: u64,
    track_ms: SampleWindow,
    warmup_frames: u64,
    kpt_sum: u64,
    landmark_sum: u64,
    max_landmarks: usize,
    pub segment: DriftStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackSummary {
    pub frames_in: u64,
    pub tracked: u64,
    pub buffered: u64,
    pub initializing: u64,
    pub init_deferred: u64,
    pub no_features: u64,
    pub errors: u64,
    pub resets: u64,
    pub track_ms: Option<Quantiles>,
    pub mean_kpts: f64,
    pub mean_landmarks: f64,
    pub max_landmarks: usize,
    pub drift: DriftSummary,
}

impl TrackStats {
    /// `warmup_frames` are excluded from `track_ms` because they include one-time GPU kernel compilation.
    pub fn new(window: usize, warmup_frames: u64) -> Self {
        Self {
            frames_in: 0,
            tracked: 0,
            buffered: 0,
            initializing: 0,
            init_deferred: 0,
            no_features: 0,
            errors: 0,
            resets: 0,
            track_ms: SampleWindow::new(window),
            warmup_frames,
            kpt_sum: 0,
            landmark_sum: 0,
            max_landmarks: 0,
            segment: DriftStats::default(),
        }
    }

    pub fn record(&mut self, step: &Tracked) {
        self.frames_in += 1;
        if self.frames_in > self.warmup_frames {
            self.track_ms.push(step.track_ms);
        }
        match step.status {
            None => self.errors += 1,
            Some(VioStatus::Tracking) => self.tracked += 1,
            Some(VioStatus::Buffered) => self.buffered += 1,
            Some(VioStatus::NeedMoreImu) => self.initializing += 1,
            Some(VioStatus::NoVisualFeatures) => self.no_features += 1,
        }
        if let Some(pose) = &step.pose {
            self.segment.push(step.t_ns, &pose.world_from_rig);
        }
        self.kpt_sum += step.num_kpts as u64;
        self.landmark_sum += step.num_landmarks as u64;
        self.max_landmarks = self.max_landmarks.max(step.num_landmarks);
    }

    pub fn record_init_deferred(&mut self) {
        self.frames_in += 1;
        self.init_deferred += 1;
    }

    pub fn record_reset(&mut self) {
        self.frames_in += 1;
        self.resets += 1;
        self.segment = DriftStats::default();
    }

    pub fn summary(&self) -> TrackSummary {
        let per_frame = |sum: u64| {
            if self.frames_in > 0 {
                sum as f64 / self.frames_in as f64
            } else {
                0.0
            }
        };
        TrackSummary {
            frames_in: self.frames_in,
            tracked: self.tracked,
            buffered: self.buffered,
            initializing: self.initializing,
            init_deferred: self.init_deferred,
            no_features: self.no_features,
            errors: self.errors,
            resets: self.resets,
            track_ms: self.track_ms.quantiles(),
            mean_kpts: per_frame(self.kpt_sum),
            mean_landmarks: per_frame(self.landmark_sum),
            max_landmarks: self.max_landmarks,
            drift: self.segment.summary(),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    use super::*;
    use crate::live::tests::step;

    #[test]
    fn quantiles_and_window_keep_run_mean_max_and_recent_percentiles() {
        let q = Quantiles::of(&[9.0, 2.0, 20.0, 3.0]).expect("non-empty");
        assert_eq!((q.p50, q.p95, q.max), (9.0, 20.0, 20.0));
        assert!((q.mean - 8.5).abs() < 1e-12);
        assert_eq!(Quantiles::of(&[]), None);

        let mut window = SampleWindow::new(4);
        for v in [100.0, 1.0, 2.0, 3.0, 4.0] {
            window.push(v);
        }
        assert_eq!(window.percentiles([0.0, 0.5, 1.0]), [1.0, 3.0, 4.0]);
        let q = window.quantiles().expect("non-empty");
        assert_eq!((q.mean, q.max), (22.0, 100.0));
        assert!(SampleWindow::new(4).percentiles([0.5])[0].is_nan());
    }

    #[test]
    fn stats_count_statuses_skip_warmup_and_reset_drift() {
        let mut stats = TrackStats::new(3, 1);
        stats.record(&step(0, Some(VioStatus::NeedMoreImu), 0.0, 500.0));
        stats.record(&step(1, Some(VioStatus::Tracking), 0.0, 100.0));
        stats.record(&step(2, None, 0.0, 1.0));
        for t in 3..6 {
            stats.record(&step(t, Some(VioStatus::Tracking), 0.0, 2.0));
        }
        let s = stats.summary();
        assert_eq!(
            (s.frames_in, s.tracked, s.initializing, s.errors),
            (6, 4, 1, 1)
        );
        let ms = s.track_ms.expect("timed frames");
        assert_eq!((ms.p50, ms.max), (2.0, 100.0));
        assert!((ms.mean - 107.0 / 5.0).abs() < 1e-12);
        assert!((s.mean_landmarks - 10.0).abs() < 1e-12);

        let mut drift = TrackStats::new(16, 0);
        drift.record(&step(0, Some(VioStatus::Tracking), 0.0, 1.0));
        drift.record(&step(60_000_000_000, Some(VioStatus::Tracking), 0.5, 1.0));
        assert!((drift.summary().drift.endpoint_drift_m - 0.5).abs() < 1e-12);
        drift.record_reset();
        drift.record(&step(61_000_000_000, Some(VioStatus::Tracking), 7.0, 1.0));
        drift.record(&step(62_000_000_000, Some(VioStatus::Tracking), 7.1, 1.0));
        let ds = drift.summary();
        assert_eq!((ds.resets, ds.frames_in), (1, 5));
        assert!((ds.drift.endpoint_drift_m - 0.1).abs() < 1e-9);
        assert!((ds.drift.duration_s - 1.0).abs() < 1e-12);
    }
}
