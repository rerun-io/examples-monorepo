//! Gravity-constrained RANSAC on a bounded history of world-space depth returns.
use nalgebra::{Matrix3, Vector3};
use rand::{SeedableRng, rngs::StdRng, seq::IndexedRandom};
use std::collections::VecDeque;

const WINDOW: usize = 7;
const SAMPLES: usize = 512;
const TOLERANCE: f64 = 0.05;
const MIN_INLIERS: usize = 150;
const HYPOTHESES: usize = 768;
const MAX_TILT_DEG: f64 = 15.;

#[derive(Clone, Copy, Debug)]
pub struct Plane {
    normal: Vector3<f64>,
    d: f64,
    pub inliers: usize,
}

impl Plane {
    pub fn horizontal(z: f64) -> Self {
        Self {
            normal: Vector3::z(),
            d: -z,
            inliers: 0,
        }
    }

    pub fn height(&self, p: [f64; 3]) -> f64 {
        self.normal.dot(&Vector3::from(p)) + self.d
    }

    pub fn z(&self, x: f64, y: f64) -> f64 {
        -(self.normal.x * x + self.normal.y * y + self.d) / self.normal.z
    }

    pub fn tilt_deg(&self) -> f64 {
        self.normal.z.min(1.).acos().to_degrees()
    }

    fn through(point: Vector3<f64>, normal: Vector3<f64>) -> Option<Self> {
        let mut n = normal.try_normalize(1e-9)?;
        if n.z < 0. {
            n = -n;
        }
        (n.z >= MAX_TILT_DEG.to_radians().cos()).then(|| Self {
            normal: n,
            d: -n.dot(&point),
            inliers: 0,
        })
    }

    fn score(mut self, points: &[[f64; 3]]) -> Self {
        self.inliers = points
            .iter()
            .filter(|&&p| self.height(p).abs() <= TOLERANCE)
            .count();
        self
    }

    /// Orthogonal least squares. Reject line-like sets with no second tangent direction.
    fn refine(&self, points: &[[f64; 3]]) -> Option<Self> {
        let mut mean = Vector3::zeros();
        let mut scatter = Matrix3::zeros();
        let mut count = 0.;
        for &p in points {
            if self.height(p).abs() > TOLERANCE {
                continue;
            }
            count += 1.;
            let delta = Vector3::from(p) - mean;
            mean += delta / count;
            scatter += delta * (Vector3::from(p) - mean).transpose();
        }
        let eigen = scatter.symmetric_eigen();
        let mut axes = [0, 1, 2];
        axes.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        if eigen.eigenvalues[axes[1]] < count * TOLERANCE.powi(2) {
            return None;
        }
        Self::through(mean, eigen.eigenvectors.column(axes[0]).into_owned())
    }
}

pub struct GroundEstimator {
    history: VecDeque<Vec<[f64; 3]>>,
    previous: Option<Plane>,
    rng: StdRng,
}

impl Default for GroundEstimator {
    fn default() -> Self {
        Self {
            history: VecDeque::new(),
            previous: None,
            rng: StdRng::seed_from_u64(42),
        }
    }
}

impl GroundEstimator {
    pub fn update(&mut self, points: &[[f64; 3]], camera_z: f64) -> Option<Plane> {
        let below: Vec<_> = points.iter().copied().filter(|p| p[2] < camera_z).collect();
        let sample = below
            .choose_multiple(&mut self.rng, SAMPLES)
            .copied()
            .collect();
        if self.history.len() == WINDOW {
            self.history.pop_front();
        }
        self.history.push_back(sample);
        let window: Vec<_> = self.history.iter().flatten().copied().collect();
        let min_support = MIN_INLIERS.max(window.len().div_ceil(10));
        let held = self.previous.map(|p| p.score(&window));
        if window.len() < min_support {
            return held;
        }
        // Fit the dominant surface, then search for another supported surface
        // strictly below it. Compare heights at observed points, never by
        // extrapolating random planes back to the robot outside the sample.
        let mut lower = window;
        let mut fit = None;
        'surfaces: while lower.len() >= min_support {
            // Gravity also supplies a level hypothesis for shallow noisy patches.
            let mean_z = lower.iter().map(|p| p[2]).sum::<f64>() / lower.len() as f64;
            let mut best = held
                .into_iter()
                .chain([Plane::horizontal(mean_z)])
                .map(|plane| plane.score(&lower))
                .filter(|plane| plane.inliers >= min_support)
                .max_by_key(|plane| plane.inliers);
            for _ in 0..HYPOTHESES {
                let [a, b, c] =
                    std::array::from_fn(|_| Vector3::from(*lower.choose(&mut self.rng).unwrap()));
                let Some(plane) = Plane::through(a, (b - a).cross(&(c - a))) else {
                    continue;
                };
                let scored = plane.score(&lower);
                if scored.inliers >= min_support && best.is_none_or(|p| scored.inliers > p.inliers)
                {
                    best = Some(scored);
                }
            }
            let Some(mut plane) = best else { break };
            // Refit on the refined consensus to reduce bias from noisy triplets.
            for _ in 0..3 {
                let Some(refined) = plane.refine(&lower) else {
                    break 'surfaces;
                };
                plane = refined;
            }
            plane = plane.score(&lower);
            if plane.inliers < min_support {
                break;
            }
            fit = Some(plane);
            lower.retain(|&p| plane.height(p) < -0.12);
        }
        self.previous = fit.or(held);
        self.previous
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_distant_noisy_patch_does_not_favor_extrapolated_tilt() {
        let mut estimator = GroundEstimator::default();
        let points: Vec<_> = (0..24)
            .flat_map(|i| {
                (0..20).map(move |j| {
                    let noise = if (i + j) % 2 == 0 { 0.035 } else { -0.035 };
                    [2. + 0.025 * i as f64, 0.05 * j as f64, noise]
                })
            })
            .collect();
        let plane = estimator.update(&points, 1.5).unwrap();
        assert!(plane.tilt_deg() < 2., "{plane:?}");
        assert!(plane.z(0., 0.).abs() < 0.05);
    }

    #[test]
    fn picks_floor_below_a_larger_table_and_retains_it_when_hidden() {
        let mut estimator = GroundEstimator::default();
        assert!(estimator.update(&[], 1.5).is_none());
        let points: Vec<_> = (0..20)
            .flat_map(|i| {
                (0..30).map(move |j| {
                    [
                        i as f64 * 0.05,
                        j as f64 * 0.05,
                        if j < 10 { -0.6 } else { 0.2 },
                    ]
                })
            })
            .collect();
        let plane = estimator.update(&points, 1.5).unwrap();
        assert!((plane.z(0., 0.) + 0.6).abs() < 1e-6);
        for _ in 0..10 {
            let held = estimator.update(&[], 1.5).unwrap();
            assert!((held.z(0., 0.) + 0.6).abs() < 1e-6);
        }
    }
}
