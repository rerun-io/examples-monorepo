//! Generalized (multi-camera, non-central) absolute pose from three rays.
//!
//! A rig observes world points through several cameras. Each observation is a
//! *generalized ray* in the body frame: the camera centre `origin` (`t_b_c`) and
//! the unit bearing `bearing` rotated into the body frame (`R_b_c f_c`). The
//! solver finds every body pose `T_w_b` such that each world point lies on its
//! ray, `X_w = T_w_b (origin + λ bearing)` with `λ > 0`.
//!
//! This is the problem OpenGV's `gp3p` solves for RootSLAM's loop verification
//! (`loop_closing.cpp:518-618`). The formulation here is different from OpenGV's
//! Gröbner-basis template: three distance constraints on the ray depths
//! `|Y_i - Y_j| = |X_i - X_j|` are reduced to one univariate octic in the first
//! depth (two eliminations and one quadratic resultant), its positive roots come
//! from a Sturm sequence, each root is polished with Newton on the three
//! constraints, and the pose follows from the congruent triangles. A central rig
//! (all origins equal) is the P3P special case of the same equations.
//!
//! The RANSAC estimator around the solver lives in `gp3p::ransac` (feature `ransac`,
//! on top of upstream `kornia_3d::ransac`). [`refine`] is the nonlinear
//! refinement on inliers that RootSLAM runs after RANSAC.

use kornia_staging_algebra::lie::{RigidTransform, Rotation3};
use kornia_staging_algebra::optim::solvers::{
    levenberg_marquardt, marquardt_scaling, predicted_reduction, DampingRule, LmConfig, LmProblem,
    ScalingFloor,
};
use nalgebra::{Matrix2x3, Matrix3, Matrix6, UnitQuaternion, Vector3, Vector6};

#[cfg(feature = "ransac")]
pub mod ransac;

/// Most real solutions the octic can produce.
pub const MAX_SOLUTIONS: usize = 8;

/// Collinearity bound on the world triangle: `|e1 x e2| <= this * max(|e|)^2`.
const COLLINEAR_SINE: f64 = 1e-9;
/// Leading octic coefficients below this fraction of the largest are dropped.
const POLY_TRIM: f64 = 1e-13;
/// Largest constraint residual (squared distance, normalized units) a polished
/// solution may keep.
const CONSTRAINT_TOL: f64 = 1e-7;
/// Two solutions whose depths agree to this (normalized units) are one.
const DUPLICATE_TOL: f64 = 1e-7;
/// Largest first depth searched, in units of the mean world-triangle edge.
const MAX_DEPTH: f64 = 1e6;
/// A bearing is unit when `| |f| - 1 |` is below this.
const UNIT_TOL: f64 = 1e-6;
const NEWTON_ITERATIONS: usize = 4;

/// One 2D-3D correspondence of a (possibly non-central) rig, in the body frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneralizedCorrespondence {
    /// Centre of the observing camera in the body frame (`t_b_c`).
    pub origin: Vector3<f64>,
    /// Unit bearing in the body frame (`R_b_c f_c`).
    pub bearing: Vector3<f64>,
    /// The observed point in the world frame.
    pub point: Vector3<f64>,
}

impl GeneralizedCorrespondence {
    /// A correspondence from a camera-frame bearing and the camera's extrinsics
    /// `T_b_c` (camera to body). The bearing is normalized here; a zero bearing
    /// becomes non-finite and is refused by the solvers.
    pub fn from_camera(
        t_b_c: &RigidTransform<f64>,
        bearing_c: &Vector3<f64>,
        point_w: &Vector3<f64>,
    ) -> Self {
        Self {
            origin: t_b_c.translation,
            bearing: t_b_c.rotation * (bearing_c / bearing_c.norm()),
            point: *point_w,
        }
    }

    /// `1 - cos` of the angle between the bearing and the direction to the
    /// point under `pose` (OpenGV's `AbsolutePoseSacProblem` distance). 0 is a
    /// perfect fit; a point behind the camera scores above 1.
    #[inline]
    pub fn angular_residual(&self, pose: &Gp3pPose) -> f64 {
        let v: Vector3<f64> = pose.point_in_body(&self.point) - self.origin;
        1.0 - v.dot(&self.bearing) / v.norm()
    }
}

/// A body pose `T_w_b` as a rotation matrix and a translation: `X_w = R X_b + t`.
///
/// The solvers and the RANSAC hot loop work on matrices; convert with
/// [`Gp3pPose::to_rigid_transform`] at the boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gp3pPose {
    /// `R_w_b`.
    pub rotation: Matrix3<f64>,
    /// `t_w_b`.
    pub translation: Vector3<f64>,
}

impl Gp3pPose {
    /// The pose from a [`RigidTransform`] `T_w_b`.
    pub fn from_rigid_transform(t_w_b: &RigidTransform<f64>) -> Self {
        Self {
            rotation: t_w_b.rotation.matrix(),
            translation: t_w_b.translation,
        }
    }

    /// The pose as a [`RigidTransform`] `T_w_b`.
    pub fn to_rigid_transform(&self) -> RigidTransform<f64> {
        let rotation = nalgebra::Rotation3::from_matrix_unchecked(self.rotation);
        RigidTransform::new(
            Rotation3::from_unit_quaternion(UnitQuaternion::from_rotation_matrix(&rotation)),
            self.translation,
        )
    }

    /// `T_w_b^-1 X_w`.
    #[inline]
    pub fn point_in_body(&self, point_w: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.tr_mul(&(point_w - self.translation))
    }
}

/// Why a generalized pose could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Gp3pError {
    /// Fewer correspondences than the method needs.
    #[error("{got} correspondences, at least {needed} needed")]
    TooFewCorrespondences {
        /// Correspondences given.
        got: usize,
        /// Correspondences needed.
        needed: usize,
    },
    /// More correspondences than a minimal solver takes.
    #[error("{got} correspondences, the minimal solver takes exactly {expected}")]
    TooManyCorrespondences {
        /// Correspondences given.
        got: usize,
        /// Correspondences the solver takes.
        expected: usize,
    },
    /// A coordinate is NaN or infinite.
    #[error("correspondence {index} is not finite")]
    NonFinite {
        /// Index of the offending correspondence.
        index: usize,
    },
    /// A bearing is not of unit length.
    #[error("correspondence {index} has a bearing that is not unit length")]
    NonUnitBearing {
        /// Index of the offending correspondence.
        index: usize,
    },
    /// The three world points are collinear or coincident: the pose is not determined.
    #[error("the world points are collinear")]
    CollinearPoints,
    /// A RANSAC `min_inlier_ratio` outside `(0, 1]`.
    #[error("min_inlier_ratio must lie in (0, 1]")]
    InvalidMinInlierRatio,
}

/// Check every correspondence: finite coordinates and unit bearings.
pub(crate) fn validate(correspondences: &[GeneralizedCorrespondence]) -> Result<(), Gp3pError> {
    for (index, c) in correspondences.iter().enumerate() {
        let finite = c
            .origin
            .iter()
            .chain(c.bearing.iter())
            .chain(c.point.iter())
            .all(|v| v.is_finite());
        if !finite {
            return Err(Gp3pError::NonFinite { index });
        }
        if (c.bearing.norm() - 1.0).abs() > UNIT_TOL {
            return Err(Gp3pError::NonUnitBearing { index });
        }
    }
    Ok(())
}

fn collinear(p0: &Vector3<f64>, p1: &Vector3<f64>, p2: &Vector3<f64>) -> bool {
    let e1: Vector3<f64> = p1 - p0;
    let e2: Vector3<f64> = p2 - p0;
    let e3: Vector3<f64> = p2 - p1;
    let longest = e1
        .norm_squared()
        .max(e2.norm_squared())
        .max(e3.norm_squared());
    longest == 0.0 || e1.cross(&e2).norm() <= COLLINEAR_SINE * longest
}

/// Every pose `T_w_b` that puts the three world points on their rays in front
/// of the cameras: 0 to [`MAX_SOLUTIONS`] of them.
///
/// # Errors
/// [`Gp3pError::TooFewCorrespondences`] / [`Gp3pError::TooManyCorrespondences`]
/// unless exactly three are given; [`Gp3pError::NonFinite`],
/// [`Gp3pError::NonUnitBearing`] for malformed input;
/// [`Gp3pError::CollinearPoints`] when the world triangle is degenerate.
///
/// ```
/// use kornia_staging_3d::pose::gp3p::{gp3p, GeneralizedCorrespondence};
/// use nalgebra::Vector3;
/// let origins = [Vector3::new(0.1, 0.0, 0.0), Vector3::new(-0.1, 0.0, 0.0), Vector3::zeros()];
/// let points = [Vector3::new(0.3, 0.2, 3.0), Vector3::new(-0.5, 0.1, 4.0), Vector3::new(0.0, -0.4, 2.5)];
/// // The body sits at the world origin: the bearings point straight at the points.
/// let c: Vec<GeneralizedCorrespondence> = (0..3)
///     .map(|i| GeneralizedCorrespondence {
///         origin: origins[i],
///         bearing: (points[i] - origins[i]).normalize(),
///         point: points[i],
///     })
///     .collect();
/// let poses = gp3p(&c).unwrap();
/// assert!(poses.iter().any(|p| p.translation.norm() < 1e-9));
/// ```
pub fn gp3p(correspondences: &[GeneralizedCorrespondence]) -> Result<Vec<Gp3pPose>, Gp3pError> {
    if correspondences.len() < 3 {
        return Err(Gp3pError::TooFewCorrespondences {
            got: correspondences.len(),
            needed: 3,
        });
    }
    if correspondences.len() > 3 {
        return Err(Gp3pError::TooManyCorrespondences {
            got: correspondences.len(),
            expected: 3,
        });
    }
    validate(correspondences)?;
    let triple = [correspondences[0], correspondences[1], correspondences[2]];
    if collinear(&triple[0].point, &triple[1].point, &triple[2].point) {
        return Err(Gp3pError::CollinearPoints);
    }
    let mut solutions = Solutions::default();
    solve(&triple, &mut solutions);
    Ok(solutions.as_slice().to_vec())
}

/// A fixed-capacity solution list, so the RANSAC loop never allocates.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Solutions {
    len: usize,
    poses: [Gp3pPose; MAX_SOLUTIONS],
    depths: [Vector3<f64>; MAX_SOLUTIONS],
}

impl Default for Solutions {
    fn default() -> Self {
        let zero = Gp3pPose {
            rotation: Matrix3::identity(),
            translation: Vector3::zeros(),
        };
        Self {
            len: 0,
            poses: [zero; MAX_SOLUTIONS],
            depths: [Vector3::zeros(); MAX_SOLUTIONS],
        }
    }
}

impl Solutions {
    pub(crate) fn as_slice(&self) -> &[Gp3pPose] {
        &self.poses[..self.len]
    }

    fn push(&mut self, depths: Vector3<f64>, pose: Gp3pPose) {
        let duplicate = self.depths[..self.len]
            .iter()
            .any(|d| (d - depths).amax() <= DUPLICATE_TOL * (1.0 + depths.amax()));
        if !duplicate && self.len < MAX_SOLUTIONS {
            self.depths[self.len] = depths;
            self.poses[self.len] = pose;
            self.len += 1;
        }
    }
}

/// Ascending polynomial coefficients, degree <= 8.
type Poly = [f64; 9];

fn poly(coefficients: &[f64]) -> Poly {
    let mut p = [0.0; 9];
    p[..coefficients.len()].copy_from_slice(coefficients);
    p
}

#[inline]
fn mul(a: &Poly, b: &Poly) -> Poly {
    let mut da = 8usize;
    while da > 0 && a[da] == 0.0 {
        da -= 1;
    }
    let mut db = 8usize;
    while db > 0 && b[db] == 0.0 {
        db -= 1;
    }
    let mut out = [0.0; 9];
    for (i, &ai) in a[..=da].iter().enumerate() {
        let j_end = (db + 1).min(9 - i);
        for (j, &bj) in b[..j_end].iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

fn add(a: &Poly, b: &Poly) -> Poly {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: &Poly, b: &Poly) -> Poly {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(a: &Poly, s: f64) -> Poly {
    a.map(|v| v * s)
}

#[inline]
fn eval_deg(p: &Poly, deg: usize, x: f64) -> f64 {
    let mut acc = p[deg];
    let mut i = deg;
    while i > 0 {
        i -= 1;
        acc = acc * x + p[i];
    }
    acc
}

#[inline]
fn eval_and_deriv_deg(p: &Poly, deg: usize, x: f64) -> (f64, f64) {
    let mut val = p[deg];
    let mut der = 0.0;
    let mut i = deg;
    while i > 0 {
        i -= 1;
        der = der * x + val;
        val = val * x + p[i];
    }
    (val, der)
}

#[inline]
fn eval(p: &Poly, x: f64) -> f64 {
    eval_deg(p, 8, x)
}

/// Degree of `p` after dropping leading coefficients below [`POLY_TRIM`] of the
/// largest; `None` for the zero polynomial.
fn degree(p: &Poly) -> Option<usize> {
    let largest = p.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    if largest == 0.0 || !largest.is_finite() {
        return None;
    }
    (0..9).rev().find(|&d| p[d].abs() > POLY_TRIM * largest)
}

/// `-(a mod b)`, scaled to unit largest coefficient. `b` has degree `db >= 1`.
fn negated_remainder(a: &Poly, b: &Poly, db: usize) -> Poly {
    let mut r = *a;
    let Some(mut dr) = degree(&r) else {
        return [0.0; 9];
    };
    while dr >= db {
        let factor = r[dr] / b[db];
        for i in 0..=db {
            r[dr - db + i] -= factor * b[i];
        }
        r[dr] = 0.0;
        match degree(&r) {
            Some(d) if d < dr => dr = d,
            Some(_) => break,
            None => return [0.0; 9],
        }
    }
    let largest = r.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    if largest == 0.0 {
        return r;
    }
    r.map(|c| -c / largest)
}

/// Sturm sequence of `p`: `p`, `p'`, then negated remainders.
struct Sturm {
    seq: [Poly; 9],
    deg: [usize; 9],
    len: usize,
}

impl Sturm {
    fn new(p: &Poly, dp: usize) -> Self {
        let mut seq = [[0.0; 9]; 9];
        let mut deg = [0usize; 9];
        seq[0] = *p;
        deg[0] = dp;
        seq[1] = std::array::from_fn(|i| {
            if i < dp {
                p[i + 1] * (i + 1) as f64
            } else {
                0.0
            }
        });
        deg[1] = dp - 1;
        let mut len = 2;
        let mut db = dp - 1;
        while len < 9 && db >= 1 {
            let next = negated_remainder(&seq[len - 2], &seq[len - 1], db);
            let Some(dn) = degree(&next) else { break };
            seq[len] = next;
            deg[len] = dn;
            len += 1;
            db = dn;
            if dn == 0 {
                break;
            }
        }
        Self { seq, deg, len }
    }

    /// Sign changes of the sequence at `x`.
    #[inline]
    fn changes(&self, x: f64) -> u32 {
        let mut count = 0;
        let mut last = 0.0f64;
        for i in 0..self.len {
            let v = eval_deg(&self.seq[i], self.deg[i], x);
            if v != 0.0 {
                if last != 0.0 && (v > 0.0) != (last > 0.0) {
                    count += 1;
                }
                last = v;
            }
        }
        count
    }

    /// Sign changes of the sequence at `x = 0` (reads constant terms directly).
    #[inline]
    fn changes_at_zero(&self) -> u32 {
        let mut count = 0;
        let mut last = 0.0f64;
        for i in 0..self.len {
            let v = self.seq[i][0];
            if v != 0.0 {
                if last != 0.0 && (v > 0.0) != (last > 0.0) {
                    count += 1;
                }
                last = v;
            }
        }
        count
    }
}

/// The distinct real roots of `p` in `(0, ∞)`: Sturm isolation, then safeguarded
/// Newton-bisection. Deterministic, and blind to equal-modulus root pairs.
fn positive_roots(p: &Poly, out: &mut [f64; 16]) -> usize {
    let mut n_roots = 0usize;
    let Some(dp) = degree(p) else { return 0 };
    if dp == 0 {
        return 0;
    }
    // Drop the trimmed leading terms so the sequence sees one consistent polynomial.
    let p: Poly = std::array::from_fn(|i| if i <= dp { p[i] } else { 0.0 });
    let p = &p;
    // Cauchy bound on |roots|, capped: a depth beyond `MAX_DEPTH` triangle sizes
    // is no use to a pose and only widens the search.
    let bound = 1.0 + (0..dp).fold(0.0f64, |m, i| m.max((p[i] / p[dp]).abs()));
    let bound = bound.min(MAX_DEPTH);
    let sturm = Sturm::new(p, dp);
    let mut stack: [(f64, f64, u32, u32, u32); 64] = [(0.0, 0.0, 0, 0, 0); 64];
    let mut top = 0;
    let (lo, hi) = (0.0, bound);
    let v_lo = sturm.changes_at_zero();
    let v_hi = sturm.changes(hi);
    if v_lo <= v_hi {
        return 0;
    }
    stack[top] = (lo, hi, v_lo, v_hi, 0);
    top += 1;
    while top > 0 {
        top -= 1;
        let (a, b, va, vb, depth) = stack[top];
        let count = va.saturating_sub(vb);
        if count == 0 {
            continue;
        }
        if count == 1 || depth >= 50 || b - a <= 1e-12 * (1.0 + b.abs()) {
            if n_roots < out.len() {
                out[n_roots] = refine_root(p, dp, a, b);
                n_roots += 1;
            }
            continue;
        }
        // Geometric split collapses large Cauchy bounds (up to 1e6) in ~4 steps instead of ~20.
        let m = if a == 0.0 && b > 16.0 {
            4.0
        } else if a > 0.0 && b > 16.0 * a {
            (a * b).sqrt()
        } else {
            0.5 * (a + b)
        };
        let vm = sturm.changes(m);
        if top + 2 <= stack.len() {
            stack[top] = (m, b, vm, vb, depth + 1);
            stack[top + 1] = (a, m, va, vm, depth + 1);
            top += 2;
        }
    }
    n_roots
}

/// One root of `p` in `[a, b]`: textbook safeguarded Newton-bisection (`rtsafe`).
fn refine_root(p: &Poly, dp: usize, mut a: f64, mut b: f64) -> f64 {
    let mut fa = eval_deg(p, dp, a);
    let fb = eval_deg(p, dp, b);
    let mut x = 0.5 * (a + b);
    if fa * fb < 0.0 {
        let mut dx_old = (b - a).abs();
        let mut dx = dx_old;
        for _ in 0..100 {
            let (fx, dfx) = eval_and_deriv_deg(p, dp, x);
            if fx == 0.0 || b - a <= 1e-15 * (1.0 + x.abs()) {
                break;
            }
            if (fx > 0.0) == (fa > 0.0) {
                a = x;
                fa = fx;
            } else {
                b = x;
            }
            // Bisect if Newton goes out of bracket or does not converge fast enough.
            let out_of_bracket = ((x - b) * dfx - fx) * ((x - a) * dfx - fx) >= 0.0;
            let too_slow = (2.0 * fx).abs() > (dx_old * dfx).abs();
            if out_of_bracket || too_slow || dfx == 0.0 {
                dx_old = dx;
                dx = 0.5 * (b - a);
                x = a + dx;
                if x == a {
                    break;
                }
            } else {
                dx_old = dx;
                dx = fx / dfx;
                let prev = x;
                x -= dx;
                if prev == x {
                    break;
                }
            }
            if dx.abs() <= 1e-15 * (1.0 + x.abs()) {
                break;
            }
        }
    }
    for _ in 0..3 {
        let (fx, dfx) = eval_and_deriv_deg(p, dp, x);
        if dfx == 0.0 {
            break;
        }
        let step = fx / dfx;
        if step.is_finite() {
            x -= step;
        }
    }
    x
}

/// The three depth constraints `|c_ij + λ_i f_i - λ_j f_j|² - d_ij²`, pair order (0,1), (0,2), (1,2).
struct Constraints {
    origin: [Vector3<f64>; 3],
    bearing: [Vector3<f64>; 3],
    distance_sq: [f64; 3],
}

const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

impl Constraints {
    fn residuals_and_jacobian(&self, depth: &Vector3<f64>) -> (Vector3<f64>, Matrix3<f64>) {
        let mut r = Vector3::zeros();
        let mut j = Matrix3::zeros();
        for (row, &(a, b)) in PAIRS.iter().enumerate() {
            let w: Vector3<f64> = self.origin[a] - self.origin[b] + self.bearing[a] * depth[a]
                - self.bearing[b] * depth[b];
            r[row] = w.norm_squared() - self.distance_sq[row];
            j[(row, a)] = 2.0 * w.dot(&self.bearing[a]);
            j[(row, b)] = -2.0 * w.dot(&self.bearing[b]);
        }
        (r, j)
    }

    /// Newton on the three constraints; returns the polished depths and the
    /// largest absolute residual.
    fn polish(&self, depth: Vector3<f64>) -> (Vector3<f64>, f64) {
        let mut best = depth;
        let (mut r, mut j) = self.residuals_and_jacobian(&best);
        let mut best_err = r.amax();
        let mut current = depth;
        for _ in 0..NEWTON_ITERATIONS {
            if best_err <= 1e-13 {
                break;
            }
            let Some(step) = j.lu().solve(&r) else {
                break;
            };
            current -= step;
            let (nr, nj) = self.residuals_and_jacobian(&current);
            let err = nr.amax();
            if err.is_nan() || err >= best_err {
                break;
            }
            best = current;
            best_err = err;
            r = nr;
            j = nj;
        }
        (best, best_err)
    }
}

/// The rotation and translation that map triangle `y` (body) onto triangle `x`
/// (world). Exact for congruent triangles.
fn align_triangles(y: &[Vector3<f64>; 3], x: &[Vector3<f64>; 3]) -> Option<Gp3pPose> {
    fn frame(p: &[Vector3<f64>; 3]) -> Option<Matrix3<f64>> {
        let e1: Vector3<f64> = (p[1] - p[0]).try_normalize(0.0)?;
        let e3: Vector3<f64> = e1.cross(&(p[2] - p[0])).try_normalize(0.0)?;
        let e2: Vector3<f64> = e3.cross(&e1);
        Some(Matrix3::from_columns(&[e1, e2, e3]))
    }
    let rotation: Matrix3<f64> = frame(x)? * frame(y)?.transpose();
    let centroid_y: Vector3<f64> = (y[0] + y[1] + y[2]) / 3.0;
    let centroid_x: Vector3<f64> = (x[0] + x[1] + x[2]) / 3.0;
    Some(Gp3pPose {
        rotation,
        translation: centroid_x - rotation * centroid_y,
    })
}

/// The real roots of `c2 x² + c1 x + c0`, or `None` when they are complex.
fn quadratic_roots(c2: f64, c1: f64, c0: f64) -> Option<[f64; 2]> {
    let disc = c1 * c1 - 4.0 * c2 * c0;
    if c2 == 0.0 || disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    // Numerically stable pair.
    let q = -0.5 * (c1 + c1.signum() * s);
    if q == 0.0 {
        return Some([0.0, 0.0]);
    }
    Some([q / c2, c0 / q])
}

/// The minimal solver on a validated, non-collinear triple. Pushes 0 to 8 poses.
pub(crate) fn solve(triple: &[GeneralizedCorrespondence; 3], out: &mut Solutions) {
    out.len = 0;
    let x = [triple[0].point, triple[1].point, triple[2].point];
    let distance = PAIRS.map(|(a, b)| (x[a] - x[b]).norm());
    let mean = (distance[0] + distance[1] + distance[2]) / 3.0;
    if mean.is_nan() || mean <= 0.0 {
        return;
    }
    // Work in units of the mean triangle edge, so every coefficient is O(1).
    let s = 1.0 / mean;
    let constraints = Constraints {
        origin: [
            triple[0].origin * s,
            triple[1].origin * s,
            triple[2].origin * s,
        ],
        bearing: [triple[0].bearing, triple[1].bearing, triple[2].bearing],
        distance_sq: distance.map(|d| (d * s) * (d * s)),
    };
    let [f1, f2, f3] = constraints.bearing;
    let [o1, o2, o3] = constraints.origin;
    let c12: Vector3<f64> = o1 - o2;
    let c13: Vector3<f64> = o1 - o3;
    let c23: Vector3<f64> = o2 - o3;
    let [d12, d13, d23] = constraints.distance_sq;

    // Q12 as a monic quadratic in λ2 and Q13 in λ3, with coefficients in x = λ1:
    // λ2² + B2 λ2 + C2 = 0, λ3² + B3 λ3 + C3 = 0.
    let b2 = poly(&[-2.0 * f2.dot(&c12), -2.0 * f1.dot(&f2)]);
    let c2 = poly(&[c12.norm_squared() - d12, 2.0 * f1.dot(&c12), 1.0]);
    let b3 = poly(&[-2.0 * f3.dot(&c13), -2.0 * f1.dot(&f3)]);
    let c3 = poly(&[c13.norm_squared() - d13, 2.0 * f1.dot(&c13), 1.0]);
    // Q23 with λ2², λ3² replaced through Q12, Q13: α λ2 λ3 + β λ2 + γ λ3 + δ = 0.
    let alpha = poly(&[-2.0 * f2.dot(&f3)]);
    let beta = sub(&poly(&[2.0 * f2.dot(&c23)]), &b2);
    let gamma = sub(&poly(&[-2.0 * f3.dot(&c23)]), &b3);
    let delta = sub(&sub(&poly(&[c23.norm_squared() - d23]), &c2), &c3);
    // λ3 = -(β λ2 + δ) / (α λ2 + γ) into Q13, times (α λ2 + γ)²: P2 λ2² + P1 λ2 + P0 = 0.
    let p2 = add(
        &sub(&mul(&beta, &beta), &mul(&mul(&b3, &beta), &alpha)),
        &mul(&c3, &mul(&alpha, &alpha)),
    );
    let p1 = add(
        &sub(
            &scale(&mul(&beta, &delta), 2.0),
            &mul(&b3, &add(&mul(&beta, &gamma), &mul(&delta, &alpha))),
        ),
        &scale(&mul(&c3, &mul(&alpha, &gamma)), 2.0),
    );
    let p0 = add(
        &sub(&mul(&delta, &delta), &mul(&mul(&b3, &delta), &gamma)),
        &mul(&c3, &mul(&gamma, &gamma)),
    );
    // Resultant in λ2 of (1, B2, C2) and (P2, P1, P0): an octic in λ1.
    let e = sub(&p0, &mul(&c2, &p2));
    let octic = sub(
        &mul(&e, &e),
        &mul(
            &sub(&p1, &mul(&b2, &p2)),
            &sub(&mul(&b2, &p0), &mul(&c2, &p1)),
        ),
    );

    let mut roots = [0.0f64; 16];
    let n_roots = positive_roots(&octic, &mut roots);
    for &l1 in &roots[..n_roots] {
        if l1.is_nan() || l1 <= 0.0 {
            continue;
        }
        let (vb2, vc2) = (eval(&b2, l1), eval(&c2, l1));
        let (vp2, vp1, vp0) = (eval(&p2, l1), eval(&p1, l1), eval(&p0, l1));
        let den = vp2 * vb2 - vp1;
        let mut l2_list: [Option<f64>; 2] = [None, None];
        if den.abs() > 1e-12 * (vp2.abs() * vb2.abs() + vp1.abs() + 1e-300) {
            l2_list[0] = Some((vp0 - vp2 * vc2) / den);
        } else if let Some(r) = quadratic_roots(1.0, vb2, vc2) {
            l2_list = [Some(r[0]), Some(r[1])];
        }
        for l2 in l2_list.into_iter().flatten() {
            let (va, vb, vg, vd) = (
                alpha[0],
                eval(&beta, l1),
                eval(&gamma, l1),
                eval(&delta, l1),
            );
            let den3 = va * l2 + vg;
            let mut l3_list: [Option<f64>; 2] = [None, None];
            if den3.abs() > 1e-12 {
                l3_list[0] = Some(-(vb * l2 + vd) / den3);
            } else if let Some(r) = quadratic_roots(1.0, eval(&b3, l1), eval(&c3, l1)) {
                l3_list = [Some(r[0]), Some(r[1])];
            }
            for l3 in l3_list.into_iter().flatten() {
                let (depth, err) = constraints.polish(Vector3::new(l1, l2, l3));
                if err.is_nan()
                    || err > CONSTRAINT_TOL
                    || depth.iter().any(|d| d.is_nan() || *d <= 0.0)
                {
                    continue;
                }
                let depth_world = depth / s;
                let y = [0, 1, 2].map(|i| triple[i].origin + triple[i].bearing * depth_world[i]);
                if let Some(pose) = align_triangles(&y, &x) {
                    out.push(depth, pose);
                }
            }
        }
    }
}

/// Limits of [`refine`]: Levenberg damping from 1e-4, ×10 per rejected step,
/// at most 50 candidates (accepted or rejected).
const REFINE_LIMITS: LmConfig<f64> = LmConfig {
    max_iterations: 50,
    relative_tolerance: 1e-15,
    absolute_tolerance: 0.0,
    initial_damping: 1e-4,
    max_damping: 1e10,
};

/// Nonlinear least-squares refinement of `T_w_b` on the given correspondences
/// (RootSLAM refines on the RANSAC inliers, `loop_closing.cpp:601-602`), with
/// the staged Levenberg–Marquardt driver
/// ([`levenberg_marquardt`](kornia_staging_algebra::optim::solvers::levenberg_marquardt)).
///
/// The residual is the bearing error in the tangent plane of each bearing, two
/// rows per correspondence, `sin` of the angle to first order. OpenGV's
/// `optimize_nonlinear` minimises the squared `1 - cos` instead, whose gradient
/// vanishes quadratically at the optimum, so its numeric-difference LM stops on
/// tolerance short of the minimum.
///
/// A correspondence behind its camera (`f · u <= 0`, angle above 90°) is out of
/// the residual's domain: the tangent-plane error vanishes again at the
/// antipode. Such a row costs 1, its value at 90°, and adds nothing to the
/// step, so the cost never rewards a pose that puts points behind the camera.
/// RANSAC inliers (`1 - cos < threshold`) are always in front.
///
/// Returns `initial` unchanged with fewer than three correspondences; never
/// returns a pose with a higher cost than `initial`.
pub fn refine(correspondences: &[GeneralizedCorrespondence], initial: &Gp3pPose) -> Gp3pPose {
    if correspondences.len() < 3 {
        return *initial;
    }
    let mut problem = RefineProblem::new(correspondences, *initial);
    levenberg_marquardt(
        &mut problem,
        &REFINE_LIMITS,
        DampingRule::Levenberg { factor: 10.0 },
    );
    problem.pose
}

/// [`refine`] as an [`LmProblem`]: right perturbation `R' = R exp(ω)`,
/// `t' = t + R ν`, step `(ν, ω)`.
struct RefineProblem<'a> {
    correspondences: &'a [GeneralizedCorrespondence],
    tangent: Vec<Matrix2x3<f64>>,
    pose: Gp3pPose,
    energy: f64,
    candidate: Gp3pPose,
    candidate_energy: f64,
    /// Normal equations at `pose`, kept across rejected steps.
    normal: Option<(Matrix6<f64>, Vector6<f64>)>,
}

impl<'a> RefineProblem<'a> {
    fn new(correspondences: &'a [GeneralizedCorrespondence], pose: Gp3pPose) -> Self {
        let tangent = correspondences
            .iter()
            .map(|c| tangent_basis(&c.bearing))
            .collect();
        let mut problem = Self {
            correspondences,
            tangent,
            pose,
            energy: 0.0,
            candidate: pose,
            candidate_energy: 0.0,
            normal: None,
        };
        problem.energy = problem.cost(&pose);
        problem
    }

    fn cost(&self, pose: &Gp3pPose) -> f64 {
        self.correspondences
            .iter()
            .zip(&self.tangent)
            .map(|(c, b)| {
                let u: Vector3<f64> = (pose.point_in_body(&c.point) - c.origin).normalize();
                if u.dot(&c.bearing) > 0.0 {
                    (b * u).norm_squared()
                } else {
                    1.0
                }
            })
            .sum()
    }
}

impl LmProblem<f64> for RefineProblem<'_> {
    type Normal = (Matrix6<f64>, Vector6<f64>);
    type Step = Vector6<f64>;

    fn energy(&self) -> f64 {
        self.energy
    }

    fn linearize(&mut self) -> Self::Normal {
        if let Some(normal) = self.normal {
            return normal;
        }
        let mut h: Matrix6<f64> = Matrix6::zeros();
        let mut g: Vector6<f64> = Vector6::zeros();
        for (c, b) in self.correspondences.iter().zip(&self.tangent) {
            let pb: Vector3<f64> = self.pose.point_in_body(&c.point);
            let v: Vector3<f64> = pb - c.origin;
            let norm = v.norm();
            let u: Vector3<f64> = v / norm;
            if u.dot(&c.bearing) <= 0.0 {
                continue;
            }
            let r = b * u;
            // dv/d(ν, ω) for R' = R exp(ω), t' = t + R ν: [-I | hat(pb)].
            let du: Matrix3<f64> = (Matrix3::identity() - u * u.transpose()) / norm;
            let bdu: Matrix2x3<f64> = b * du;
            let mut j = nalgebra::Matrix2x6::<f64>::zeros();
            j.fixed_view_mut::<2, 3>(0, 0).copy_from(&(-bdu));
            j.fixed_view_mut::<2, 3>(0, 3)
                .copy_from(&(bdu * Rotation3::hat(&pb)));
            h += j.transpose() * j;
            g += j.transpose() * r;
        }
        self.normal = Some((h, g));
        (h, g)
    }

    fn solve_damped(&self, normal: &Self::Normal, lambda: f64) -> Option<Self::Step> {
        let (h, g) = normal;
        let mut diagonal: Vector6<f64> = h.diagonal();
        marquardt_scaling(&mut diagonal, ScalingFloor::default());
        let damped: Matrix6<f64> = h + Matrix6::from_diagonal(&(diagonal * lambda));
        damped.cholesky().map(|ch| ch.solve(&(-g)))
    }

    fn predicted_reduction(&self, normal: &Self::Normal, step: &Self::Step) -> f64 {
        predicted_reduction(step, &normal.0, &normal.1)
    }

    fn try_step(&mut self, step: Self::Step) -> f64 {
        let omega: Vector3<f64> = step.fixed_rows::<3>(3).into_owned();
        self.candidate = Gp3pPose {
            rotation: self.pose.rotation * nalgebra::Rotation3::new(omega).into_inner(),
            translation: self.pose.translation + self.pose.rotation * step.fixed_rows::<3>(0),
        };
        self.candidate_energy = self.cost(&self.candidate);
        self.candidate_energy
    }

    fn accept(&mut self) {
        self.pose = self.candidate;
        self.energy = self.candidate_energy;
        self.normal = None;
    }
}

/// Two unit vectors orthogonal to unit `f`, as rows.
fn tangent_basis(f: &Vector3<f64>) -> Matrix2x3<f64> {
    let helper = if f.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let a: Vector3<f64> = f.cross(&helper).normalize();
    let b: Vector3<f64> = f.cross(&a);
    Matrix2x3::from_rows(&[a.transpose(), b.transpose()])
}
