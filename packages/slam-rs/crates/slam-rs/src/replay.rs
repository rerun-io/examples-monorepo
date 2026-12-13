//! Shared input and timing conventions for native replay tools.

use nalgebra::Vector3;
use serde::Serialize;

/// Nearest-rank percentile of sorted measurements; an empty sample is unscored.
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Feed samples through the first one strictly after the frame, retaining the next cursor.
/// A failed push leaves that sample available for a retry.
pub fn feed_imu_through<T, E>(
    samples: &[T],
    cursor: &mut usize,
    t_ns: i64,
    timestamp: impl Fn(&T) -> i64,
    mut push: impl FnMut(&T) -> Result<(), E>,
) -> Result<(), E> {
    while let Some(sample) = samples.get(*cursor) {
        push(sample)?;
        *cursor += 1;
        if timestamp(sample) > t_ns {
            break;
        }
    }
    Ok(())
}

/// Drift of a trajectory that should stay put (a standing robot, a rig on a table), with no ground truth.
/// Constant memory: a live tracker can keep one for hours.
#[derive(Debug, Clone, Default)]
pub struct DriftStats {
    poses: u64,
    /// `(t_ns, position, yaw in degrees)` of the first and last pose.
    first: Option<(i64, Vector3<f64>, f64)>,
    last: Option<(i64, Vector3<f64>, f64)>,
    /// Welford's running mean and sum of squared distances to it.
    mean: Vector3<f64>,
    m2: f64,
    max_excursion_m: f64,
}

/// [`DriftStats`] over the poses so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct DriftSummary {
    /// From the first to the last pose.
    pub duration_s: f64,
    /// Distance from the first position to the last.
    pub endpoint_drift_m: f64,
    pub drift_m_per_min: f64,
    /// RMS distance of the positions to their mean.
    pub position_std_m: f64,
    /// Largest distance of any position from the first.
    pub max_excursion_m: f64,
    /// Yaw change from the first pose to the last, wrapped to [-180, 180).
    pub yaw_drift_deg: f64,
    pub yaw_deg_per_min: f64,
}

impl DriftStats {
    /// Add a pose `[tx, ty, tz, qx, qy, qz, qw]` (the layout of `VioPose::world_from_rig`).
    pub fn push(&mut self, t_ns: i64, world_from_rig: &[f64; 7]) {
        let [x, y, z, qx, qy, qz, qw] = *world_from_rig;
        let position = Vector3::new(x, y, z);
        let yaw_deg: f64 = (2.0 * (qw * qz + qx * qy))
            .atan2(1.0 - 2.0 * (qy * qy + qz * qz))
            .to_degrees();
        let (_, first, _) = *self.first.get_or_insert((t_ns, position, yaw_deg));
        self.last = Some((t_ns, position, yaw_deg));
        self.poses += 1;
        let delta = position - self.mean;
        self.mean += delta / self.poses as f64;
        self.m2 += delta.dot(&(position - self.mean));
        self.max_excursion_m = self.max_excursion_m.max((position - first).norm());
    }

    pub fn summary(&self) -> DriftSummary {
        let (Some((t0, p0, yaw0)), Some((t1, p1, yaw1))) = (self.first, self.last) else {
            return DriftSummary::default();
        };
        let duration_s: f64 = (t1 - t0) as f64 / 1e9;
        let minutes: f64 = (duration_s / 60.0).max(1e-6);
        let endpoint_drift_m: f64 = (p1 - p0).norm();
        let yaw_drift_deg: f64 = (yaw1 - yaw0 + 180.0).rem_euclid(360.0) - 180.0;
        DriftSummary {
            duration_s,
            endpoint_drift_m,
            drift_m_per_min: endpoint_drift_m / minutes,
            position_std_m: (self.m2 / self.poses as f64).sqrt(),
            max_excursion_m: self.max_excursion_m,
            yaw_drift_deg,
            yaw_deg_per_min: yaw_drift_deg.abs() / minutes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_summary_matches_the_closed_form() {
        // Out to x = 0.3 m and back to 0.1 m over 60 s while the yaw turns 0 -> 90 deg.
        let yaw90 = std::f64::consts::FRAC_1_SQRT_2;
        let mut stats = DriftStats::default();
        for (i, (x, qz, qw)) in [(0.0, 0.0, 1.0), (0.3, yaw90, yaw90), (0.1, yaw90, yaw90)]
            .into_iter()
            .enumerate()
        {
            stats.push(i as i64 * 30_000_000_000, &[x, 0.0, 0.0, 0.0, 0.0, qz, qw]);
        }
        let s = stats.summary();
        assert!((s.duration_s - 60.0).abs() < 1e-12);
        assert!((s.endpoint_drift_m - 0.1).abs() < 1e-12);
        assert!((s.drift_m_per_min - 0.1).abs() < 1e-12);
        assert!((s.max_excursion_m - 0.3).abs() < 1e-12);
        // Population std of {0, 0.3, 0.1} around their mean 0.1333 m.
        assert!(
            (s.position_std_m - 0.124_721_9).abs() < 1e-6,
            "{}",
            s.position_std_m
        );
        assert!((s.yaw_drift_deg - 90.0).abs() < 1e-9);
        assert_eq!(DriftStats::default().summary(), DriftSummary::default());
    }

    #[test]
    fn percentile_uses_the_nearest_rank_and_keeps_empty_reports_unscored() {
        assert_eq!(percentile(&[2.0, 3.0, 9.0, 20.0], 0.5), 9.0);
        assert_eq!(percentile(&[2.0, 3.0, 9.0, 20.0], 0.95), 20.0);
        assert!(percentile(&[], 0.5).is_nan());
    }

    #[test]
    fn imu_feed_includes_one_sample_after_the_frame_without_repeating_it() -> Result<(), ()> {
        let samples = [10, 20, 30, 40];
        let mut cursor = 0;
        let mut fed = Vec::new();
        feed_imu_through(
            &samples,
            &mut cursor,
            20,
            |&t| t,
            |&t| {
                fed.push(t);
                Ok::<(), ()>(())
            },
        )?;
        assert_eq!(fed, [10, 20, 30]);
        feed_imu_through(
            &samples,
            &mut cursor,
            40,
            |&t| t,
            |&t| {
                fed.push(t);
                Ok::<(), ()>(())
            },
        )?;
        assert_eq!(fed, [10, 20, 30, 40]);
        Ok(())
    }
}
