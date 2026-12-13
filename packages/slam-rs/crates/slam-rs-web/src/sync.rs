//! Adapted from visloc-rs bindings/wasm/src/sync.rs (9cb956a, MIT OR Apache-2.0).
//! Browser frame and motion timestamps can differ by tens of milliseconds.
//! Fit a rotation at each time shift so mounting error cannot hide the peak.

use std::collections::{HashMap, VecDeque};

use nalgebra::{Matrix3, Rotation3, Vector3};

const WINDOW_S: f64 = 6.0;
const SEARCH_S: f64 = 0.2;
const STEP_S: f64 = 0.002;
const MIN_SPAN_S: f64 = 3.0;
const MIN_INTERVALS: usize = 60;
const MIN_COMMON: usize = 15;

struct Interval {
    t0: f64,
    t1: f64,
    visual: Vector3<f64>,
}

#[derive(Default)]
pub struct TimeSync {
    accepted: usize,
    corrected: bool,
    previous: Option<(f64, HashMap<u64, Vector3<f64>>)>,
    intervals: VecDeque<Interval>,
    gyro: VecDeque<(f64, Vector3<f64>)>,
}

impl TimeSync {
    pub fn push_gyro(&mut self, t_ns: i64, gyro: Vector3<f64>) {
        let t = t_ns as f64 * 1e-9;
        self.gyro.push_back((t, gyro));
        while self
            .gyro
            .front()
            .is_some_and(|&(t0, _)| t - t0 > WINDOW_S + 2.0 * SEARCH_S + 1.0)
        {
            self.gyro.pop_front();
        }
    }

    pub fn push_frame(
        &mut self,
        t_ns: i64,
        bearings: HashMap<u64, Vector3<f64>>,
        tracking: bool,
    ) -> Option<f64> {
        let t = t_ns as f64 * 1e-9;
        if let Some((t0, previous)) = &self.previous
            && let Some(visual) = rotation_between(previous, &bearings)
        {
            self.intervals.push_back(Interval {
                t0: *t0,
                t1: t,
                visual,
            });
        }
        self.previous = Some((t, bearings));
        while self.intervals.front().is_some_and(|i| t - i.t0 > WINDOW_S) {
            self.intervals.pop_front();
        }
        if !tracking {
            return None;
        }
        self.accepted += 1;
        if self.accepted < 15 {
            return None;
        }
        self.accepted = 0;
        let (ms, correlation, rate) = self.estimate()?;
        // Weak rotation and sub-4 ms offsets fall inside the timing jitter.
        if correlation < 0.9 || rate < 0.15 || ms.abs() < 4. {
            return None;
        }
        // Full later corrections oscillate around the clock offset.
        let step = if self.corrected { ms * 0.5 } else { ms };
        self.corrected = true;
        self.previous = None;
        self.intervals.clear();
        Some(step)
    }

    fn gyro_rotation(&self, t0: f64, t1: f64) -> Option<Vector3<f64>> {
        let g = &self.gyro;
        let first = g.partition_point(|s| s.0 < t0);
        if first == 0 || first >= g.len() || g.back()?.0 < t1 {
            return None;
        }
        let at = |t: f64| -> Vector3<f64> {
            let k = g.partition_point(|s| s.0 < t).clamp(1, g.len() - 1);
            let (a, b) = (g[k - 1], g[k]);
            let w = ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
            a.1 * (1.0 - w) + b.1 * w
        };
        let mut sum = Vector3::zeros();
        let (mut t, mut w) = (t0, at(t0));
        for s in g.iter().skip(first) {
            if s.0 >= t1 {
                break;
            }
            sum += (w + s.1) * 0.5 * (s.0 - t);
            t = s.0;
            w = s.1;
        }
        sum += (w + at(t1)) * 0.5 * (t1 - t);
        Some(sum)
    }

    fn moments(&self, d: f64) -> (Matrix3<f64>, f64, f64, usize) {
        let (mut m, mut vv, mut gg, mut n) = (Matrix3::zeros(), 0.0, 0.0, 0usize);
        for i in &self.intervals {
            let Some(g) = self.gyro_rotation(i.t0 + d, i.t1 + d) else {
                continue;
            };
            m += g * i.visual.transpose();
            vv += i.visual.norm_squared();
            gg += g.norm_squared();
            n += 1;
        }
        (m, vv, gg, n)
    }

    fn estimate(&self) -> Option<(f64, f64, f64)> {
        let span = self.intervals.back()?.t1 - self.intervals.front()?.t0;
        if span < MIN_SPAN_S || self.intervals.len() < MIN_INTERVALS {
            return None;
        }
        let steps = (SEARCH_S / STEP_S).round() as i64;
        let mut scores = Vec::with_capacity(2 * steps as usize + 1);
        for k in -steps..=steps {
            let d = k as f64 * STEP_S;
            let (m, vv, gg, n) = self.moments(d);
            let score = match best_rotation(&m) {
                Some((_, fit)) if n * 3 >= MIN_INTERVALS * 2 && vv > 0.0 && gg > 0.0 => {
                    fit / (vv * gg).sqrt()
                }
                _ => f64::NAN,
            };
            scores.push((d, score));
        }
        let (best, &(d, correlation)) = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| s.1.is_finite())
            .max_by(|a, b| a.1.1.total_cmp(&b.1.1))?;
        // A peak on the edge of the search is not a measurement.
        if best == 0 || best + 1 == scores.len() {
            return None;
        }
        // Parabola through the peak and its neighbours.
        let (l, r) = (scores[best - 1].1, scores[best + 1].1);
        let denom = l - 2.0 * correlation + r;
        let refine = if denom < 0.0 {
            0.5 * (l - r) / denom
        } else {
            0.0
        };
        let offset = d + refine.clamp(-1.0, 1.0) * STEP_S;
        let mut energy = 0.0;
        let mut n = 0;
        for i in &self.intervals {
            if let Some(g) = self.gyro_rotation(i.t0 + offset, i.t1 + offset) {
                energy += g.norm_squared() / (i.t1 - i.t0).powi(2);
                n += 1;
            }
        }
        Some((offset * 1e3, correlation, (energy / n.max(1) as f64).sqrt()))
    }
}

fn best_rotation(m: &Matrix3<f64>) -> Option<(Rotation3<f64>, f64)> {
    let svd = m.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    let s = svd.singular_values;
    // Kabsch must exclude reflections even on nearly planar bearings.
    let det = (v_t.transpose() * u.transpose()).determinant().signum();
    let d = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, det));
    let r = Rotation3::from_matrix_unchecked(v_t.transpose() * d * u.transpose());
    Some((r, s[0] + s[1] + det * s[2]))
}

fn rotation_between(
    a: &HashMap<u64, Vector3<f64>>,
    b: &HashMap<u64, Vector3<f64>>,
) -> Option<Vector3<f64>> {
    let mut h = Matrix3::zeros();
    let mut common = 0usize;
    for (id, pa) in a {
        if let Some(pb) = b.get(id) {
            h += pa * pb.transpose();
            common += 1;
        }
    }
    if common < MIN_COMMON {
        return None;
    }
    // Image motion has the opposite sign to camera motion.
    Some(best_rotation(&h)?.0.inverse().scaled_axis())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    #[test]
    fn recovers_offset_despite_unknown_mounting_rotation() {
        let truth = UnitQuaternion::from_euler_angles(0.3, -0.2, 0.1); // camera <- IMU
        let mut sync = TimeSync::default();
        let omega = |t: f64| {
            Vector3::new(
                0.8 * (2.1 * t).sin(),
                0.6 * (1.3 * t + 1.0).sin(),
                0.5 * (0.7 * t + 2.0).sin(),
            )
        };
        for k in 0..8 * 200 {
            let t = f64::from(k) / 200.0;
            sync.push_gyro((t * 1e9) as i64, omega(t));
        }
        // The frame clock runs 30 ms behind the IMU's.
        let (offset, h) = (0.03, 1.0 / 30.0);
        for k in 0..170 {
            let t0 = 1.0 + f64::from(k) * h;
            let r: Vector3<f64> = (0..50)
                .map(|j| omega(t0 + offset + (f64::from(j) + 0.5) / 50.0 * h) * (h / 50.0))
                .sum();
            sync.intervals.push_back(Interval {
                t0,
                t1: t0 + h,
                visual: truth * r,
            });
        }
        let Some((ms, correlation, rate)) = sync.estimate() else {
            panic!("missing estimate")
        };
        assert!((ms - 30.).abs() < 1.0);
        assert!(correlation > 0.999);
        assert!(rate > 0.15);
    }
}
