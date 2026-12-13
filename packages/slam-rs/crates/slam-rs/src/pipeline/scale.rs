//! Inertial-only metric refinement with fixed visual keyframe poses.
use crate::imu::{self, Popped};
use crate::types::PoseVelBiasState;
use kornia_staging_sensors::imu::{IntegratedImuMeasurement, NavState};
use nalgebra::{DMatrix, DVector, Vector3};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub(super) struct Window {
    pub samples: VecDeque<Popped<f64>>,
    poses: Vec<NavState<f64>>,
    start: Option<i64>,
    next: usize,
    pub corrections: Vec<(i64, f64, f64)>,
}

impl Window {
    pub fn active(&self, times: &[f64]) -> bool {
        self.next < times.len()
    }

    pub fn observe(
        &mut self,
        state: PoseVelBiasState<f64>,
        kf: bool,
        times: &[f64],
        calib: &crate::calib::Calibration<f64>,
    ) -> Option<f64> {
        let at = *times.get(self.next)?;
        let start = *self.start.get_or_insert(state.t_ns);
        if kf || self.poses.is_empty() {
            self.poses.push(state.pose_vel_state());
        }
        if (state.t_ns - start) as f64 * 1e-9 < at {
            return None;
        }
        self.next += 1;
        let fit = self.fit(calib);
        // Windows on either side of a correction have different length units.
        self.poses.clear();
        self.samples.retain(|s| s.0 >= state.t_ns);
        let (scale, sigma) = fit?;
        if scale.ln().abs() > 0.02 && scale.ln().abs() > 3. * sigma {
            self.corrections.push((state.t_ns, scale, sigma));
            return Some(scale);
        }
        None
    }

    fn fit(&self, calib: &crate::calib::Calibration<f64>) -> Option<(f64, f64)> {
        let noise = imu::noise_from_calibration(calib).ok()?;
        let densities = imu::NoiseDensities {
            accel: calib.accel_noise_std.map(|x| x * x),
            gyro: calib.gyro_noise_std.map(|x| x * x),
        };
        let mut samples = self.samples.iter().copied();
        let mut pending = None;
        let mut edges = Vec::new();
        for pair in self.poses.windows(2) {
            let (t, u) = (pair[0].timestamp_ns, pair[1].timestamp_ns);
            let mut edge = IntegratedImuMeasurement::new(t, &Vector3::zeros(), &Vector3::zeros());
            pending = imu::accumulate_to_with(
                &mut edge,
                pending,
                || samples.next(),
                t,
                u,
                &noise,
                Some(&densities),
            )
            .ok()?;
            edges.push(edge);
        }
        solve(&self.poses, &edges, calib.gravity_ms2)
    }
}

fn solve(
    poses: &[NavState<f64>],
    edges: &[IntegratedImuMeasurement<f64>],
    gravity: f64,
) -> Option<(f64, f64)> {
    if poses.len() < 5 {
        return None;
    }
    // Shared log scale, gravity tangent and biases precede the per-keyframe velocities.
    let mut x = DVector::<f64>::zeros(9 + 3 * poses.len());
    for (i, pose) in poses.iter().enumerate() {
        x.rows_mut(9 + 3 * i, 3).copy_from(&pose.vel_w_i);
    }
    // Fixed visual poses still carry uncertainty. With IMU covariance alone,
    // a few millimetres of jitter dominate the short-baseline position residual.
    let mut weights = Vec::with_capacity(edges.len());
    for edge in edges {
        let mut covariance = *edge.cov();
        for k in 0..3 {
            covariance[(k, k)] += 2. * 0.003_f64.powi(2);
            covariance[(3 + k, 3 + k)] += 2. * 0.002_f64.powi(2);
        }
        weights.push(covariance.cholesky()?.l().try_inverse()?);
    }
    let mut sigma = 0.;
    for _ in 0..6 {
        let mut h = DMatrix::<f64>::zeros(x.len(), x.len());
        let mut b = DVector::<f64>::zeros(x.len());
        for i in 3..9 {
            let std: f64 = if i < 6 { 0.02 } else { 0.2 };
            h[(i, i)] = 1. / std.powi(2);
            b[i] = x[i] * h[(i, i)];
        }
        for (i, edge) in edges.iter().enumerate() {
            let weight = &weights[i];
            let residual = |x: &DVector<f64>| {
                let state = |k: usize| {
                    let mut p = poses[k];
                    p.t_w_i.translation *= x[0].exp();
                    p.vel_w_i = x.fixed_rows::<3>(9 + k * 3).into_owned();
                    p
                };
                let g = Vector3::new(x[1], x[2], -1.).normalize() * gravity;
                let mut whitened = weight
                    * edge.residual(
                        &state(i),
                        &g,
                        &state(i + 1),
                        &x.fixed_rows::<3>(3).into_owned(),
                        &x.fixed_rows::<3>(6).into_owned(),
                    );
                // Position noise is measured in the visual frame. Its metric
                // standard deviation grows with scale, or jitter favours collapse.
                whitened.fixed_rows_mut::<3>(0).scale_mut((-x[0]).exp());
                whitened
            };
            let r = residual(&x);
            // Each edge touches only two velocity blocks.
            let index = |col: usize| if col < 9 { col } else { col + i * 3 };
            let mut j = nalgebra::SMatrix::<f64, 9, 15>::zeros();
            for col in 0..15 {
                let k = index(col);
                let old = x[k];
                x[k] += 1e-6;
                j.set_column(col, &((residual(&x) - r) * 1e6));
                x[k] = old;
            }
            let local = j.transpose() * j;
            let grad = j.transpose() * r;
            for a in 0..15 {
                b[index(a)] += grad[a];
                for d in 0..15 {
                    h[(index(a), index(d))] += local[(a, d)];
                }
            }
        }
        let factor = h.cholesky()?;
        let update = factor.solve(&b);
        x -= &update;
        if !x[0].is_finite() || x[0].abs() > 1. {
            return None;
        }
        if update.norm() < 1e-5 {
            let mut unit = DVector::zeros(x.len());
            unit[0] = 1.;
            sigma = factor.solve(&unit)[0].sqrt();
            break;
        }
    }
    (sigma > 0.).then(|| (x[0].exp(), sigma))
}
#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    use super::*;
    #[test]
    fn recovers_scale_of_an_accelerating_path() {
        let mut states = Vec::new();
        let mut edges = Vec::new();
        let z = Vector3::zeros();
        let noise = kornia_staging_sensors::imu::ImuNoise::new(
            Vector3::repeat(0.01),
            Vector3::repeat(0.001),
        )
        .expect("positive noise");
        let mut truth = NavState::default();
        let g = Vector3::new(0., 0., -9.81);
        for i in 0..24 {
            let mut observed = truth;
            observed.t_w_i.translation /= 1.15;
            observed.vel_w_i /= 1.15;
            states.push(observed);
            if i == 23 {
                break;
            }
            let mut edge = IntegratedImuMeasurement::new(i * 200_000_000, &z, &z);
            for j in 1..=20 {
                edge.integrate_calibrated(
                    i * 200_000_000 + j * 10_000_000,
                    &Vector3::new((i as f64).sin(), 0., 9.81),
                    &z,
                    &noise,
                )
                .expect("ordered");
            }
            truth = edge.predict_state(&truth, &g);
            edges.push(edge);
        }
        let (scale, sigma) = solve(&states, &edges, 9.81).expect("excited motion");
        assert!(
            (scale - 1.15).abs() < 1e-4 && sigma < 0.05,
            "{scale} {sigma}"
        );
        for (i, state) in states.iter_mut().enumerate() {
            state.t_w_i.translation.y += if i % 2 == 0 { 0.004 } else { -0.004 };
        }
        let (noisy, _) = solve(&states, &edges, 9.81).expect("noisy motion");
        assert!((noisy - 1.15).abs() < 0.04, "{noisy}");
    }
}
