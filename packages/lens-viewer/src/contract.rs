//! The simplecv lens contract (exoego:v2 section 4, `packages/simplecv/docs/exoego_schema.md`) as kornia-staging-3d
//! camera models.
//!
//! A camera's `<cam>/pinhole` entity holds a stock `Pinhole` and, when the lens is more than a pinhole,
//! `simplecv.components.DistortionModel` (a name) and `simplecv.components.DistortionCoefficients` (a list):
//!
//! | Name | Coefficients | Focal | Domain |
//! |---|---|---|---|
//! | `kannala_brandt` | `k1 k2 k3 k4 k5 k6 p1 p2` (Fisheye62; KB4 leaves k5..p2 zero) | the `Pinhole`'s | KB4 (k5..p2 all zero): `theta` up to the radial fold, at most pi; Fisheye62: front hemisphere, `theta` below the fold |
//! | `brown_conrady` | `k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tau_x tau_y` (OpenCV order; shorter lists end in zeros) | the `Pinhole`'s | `z > 0`, inside the radial fold and [`BROWN_MAX_RADIUS`] |
//! | `double_sphere` | `xi alpha` (`xi` in `(-1, 1]`) | the `Pinhole`'s | the model's cone `z > -w2 |p|` |
//! | `mei_v6`, `mei_v3` | `xi half_field_rad` + `d0..d12` (v6) or `k1 k2 k3 p1 p2` (v3) | the `Pinhole`'s | `half_field_rad` |
//! | `mei_v6_unified`, `mei_v3_unified` | `gamma_x gamma_y` + as above | `gamma`; the `Pinhole` holds `gamma / (1 + xi)` | as above |
//!
//! The principal point is always the `Pinhole`'s.
//!
//! **Pixel convention.** Every writer of the contract calibrates with pixel centres at integer coordinates (`OpenCV`,
//! ROS `camera_info`, Project Aria, `insta360_io`: the image spans `[-0.5, W - 0.5]`). Rerun draws pixel `(i, j)` over
//! `[i, i + 1] x [j, j + 1]`. [`Lens`] converts once, at this boundary: its pixels are Rerun image coordinates
//! (calibration + 0.5). [`camera_model`] stays in the calibration's own convention, for comparison with the writers.

use kornia_staging_3d::camera::{
    BrownConrady, CameraModelKind, DoubleSphere, Fisheye624, InvalidCalibration, KannalaBrandt4,
    Mei, MeiDistortion,
};

/// Rerun image coordinate minus calibration coordinate of the same point: pixel centres move from `i` to `i + 0.5`.
pub const PIXEL_CENTER_OFFSET: f64 = 0.5;

/// Why a logged lens cannot be read.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ContractError {
    /// A `DistortionModel` this reader does not know.
    #[error("unknown DistortionModel {0:?}")]
    UnknownModel(String),
    /// Fewer coefficients than the model needs, or more than it has.
    #[error("{model} takes {expected} coefficients, got {got}")]
    CoefficientCount {
        model: String,
        expected: &'static str,
        got: usize,
    },
    /// kornia-staging-3d rejects the values (non-finite, non-positive focal, out-of-range parameter).
    #[error("{model}: invalid calibration ({source})")]
    Invalid {
        model: String,
        source: InvalidCalibration,
    },
    /// A field limit (`simplecv.components.MaxHalfFieldAngle`) that is not an angle in `(0, pi]` radians.
    #[error("field limit {0} is not an angle in (0, pi] radians")]
    FieldLimit(String),
}

/// A logged lens, in Rerun image coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lens {
    calibration: CameraModelKind<f64>,
    /// The `Pinhole`'s `fx fy cx cy`. Mei unified lenses take their focal from gamma instead; the GPU still needs the
    /// pinhole, to undo the 2D view's affine copy of the camera frame.
    pinhole: [f64; 4],
    /// The logged field limit (`MaxHalfFieldAngle`): the largest angle off the optical axis that has a pixel, if the
    /// writer states one narrower than the model's own domain.
    max_angle: Option<f64>,
    /// A hash of the calibration inputs (model, pinhole, coefficients), without the field limit.
    base_key: u64,
}

impl Lens {
    /// The lens of a `Pinhole` (`fx fy cx cy`) with the given `DistortionModel` and `DistortionCoefficients`.
    pub fn new(
        focal_and_principal_point: [f64; 4],
        model: &str,
        coefficients: &[f64],
    ) -> Result<Self, ContractError> {
        use std::hash::{Hash as _, Hasher as _};
        let calibration = camera_model(focal_and_principal_point, model, coefficients)?;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        model.hash(&mut hasher);
        for value in focal_and_principal_point.iter().chain(coefficients) {
            value.to_bits().hash(&mut hasher);
        }
        Ok(Self {
            calibration,
            pinhole: focal_and_principal_point,
            max_angle: None,
            base_key: hasher.finish(),
        })
    }

    /// The same lens limited to `max_angle` radians off the optical axis (`simplecv.components.MaxHalfFieldAngle`):
    /// rays further off have no pixel, and pixels whose ray is further off have no ray. The limit only narrows the
    /// model's own domain. `None` keeps that domain.
    ///
    /// # Errors
    /// [`ContractError::FieldLimit`] for a limit outside `(0, pi]` (a value in degrees, a full field angle, zero,
    /// NaN). Setting it again replaces the previous limit; `None` removes it.
    pub fn with_max_angle(mut self, max_angle: Option<f64>) -> Result<Self, ContractError> {
        if let Some(angle) = max_angle
            && !(angle.is_finite() && angle > 0.0 && angle <= std::f64::consts::PI)
        {
            return Err(ContractError::FieldLimit(angle.to_string()));
        }
        self.max_angle = max_angle;
        Ok(self)
    }

    /// Whether a camera-frame direction lies within the logged field limit.
    fn within_field(&self, [x, y, z]: [f64; 3]) -> bool {
        self.max_angle.is_none_or(|max| x.hypot(y).atan2(z) <= max)
    }

    /// The same for the same logged lens (calibration and field limit, bit for bit), for caches keyed by lens. Without
    /// a field limit it is the calibration's own key.
    pub fn key(&self) -> u64 {
        use std::hash::{Hash as _, Hasher as _};
        let Some(angle) = self.max_angle else {
            return self.base_key;
        };
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.base_key.hash(&mut hasher);
        angle.to_bits().hash(&mut hasher);
        hasher.finish()
    }

    /// The Rerun image position of the camera-frame point (x right, y down, z forward); `None` outside the lens's
    /// domain.
    pub fn project(&self, point: [f64; 3]) -> Option<[f64; 2]> {
        if !self.within_field(point) {
            return None;
        }
        let [u, v] = self.calibration.project(point).ok()?;
        Some([u + PIXEL_CENTER_OFFSET, v + PIXEL_CENTER_OFFSET])
    }

    /// The lens packed for the GPU (`re_renderer::GpuLens`, read by `lens_model_project` in `shader/utils/lens.wgsl`):
    /// `[intrinsics, size_model, p0, p1, p2, p3, p4]`, with `intrinsics = fx fy cx cy` (calibration pixels) and
    /// `size_model = width height model domain`. Every domain limit is computed here, so the shader only compares.
    ///
    /// `intrinsics` is the `Pinhole`'s for every model.
    ///
    /// | Model | Id | `domain` | `p0` | `p1` | `p2` | `p3` | `p4` |
    /// |---|---|---|---|---|---|---|---|
    /// | Kannala–Brandt (KB4, Fisheye62/624) | 1 | `theta_max` | `k1 k2 k3 k4` | `k5 k6 p_x p_y` | `s1 s2 s3 s4` | `x` = 1 for Fisheye624 (open at `theta_max`, `z > 0`), 0 for KB4 (closed) | |
    /// | Brown–Conrady (14 terms) | 2 | `r^2` limit: the squared radial fold or [`BROWN_MAX_RADIUS`] squared | `k1 k2 p1 p2` | `k3 k4 k5 k6` | `s1 s2 s3 s4` | `sin tau_x, cos tau_x, sin tau_y, cos tau_y` | |
    /// | Double sphere | 3 | `w2` (domain `z > -w2 |P|`) | `xi alpha` | | | | |
    /// | Mei unified (V6; V3 in V6's slots) | 4 | `cos(half_field)` (domain `z >= |P| cos`) | `xi d0 d1 d2` | `d3 d4 d5 d6` | `d7 d8 d9 d10` | `d11 d12` | `gamma_x gamma_y`: Mei's focal |
    ///
    /// Mei V3 packs as `d0..d2 = k1..k3`, `d5 = p2`, `d6 = p1` (V6's tangential `a` multiplies `r2 + 2 x^2`, V3's
    /// `p2` does). Unused slots are zero, except `p4.w` for every model: the logged field limit (`MaxHalfFieldAngle`)
    /// in radians, or -1 when none is logged. The shader compares the ray's angle off the axis with it (as the CPU
    /// does), so a narrow limit keeps its precision (a float32 cosine rounds every limit under about 3e-4 rad to 1). `None` for a model the shaders do not
    /// have (plain pinhole, EUCM, equirect: the contract does not produce them).
    pub fn gpu(&self, size: [f64; 2]) -> Option<[[f32; 4]; 7]> {
        let f = |v: f64| v as f32;
        let v4 = |v: [f64; 4]| v.map(f);
        let zero = [0.0_f64; 4];
        let (model, domain, p) = match &self.calibration {
            CameraModelKind::Kb4(m) => {
                let q = m.params();
                let p0 = [q[4], q[5], q[6], q[7]];
                (1.0, m.max_angle(), [p0, zero, zero, zero, zero])
            }
            CameraModelKind::Fisheye624(m) => {
                let q = m.params();
                let p = [
                    [q[4], q[5], q[6], q[7]],
                    [q[8], q[9], q[10], q[11]],
                    [q[12], q[13], q[14], q[15]],
                    [1.0, 0.0, 0.0, 0.0],
                    zero,
                ];
                (1.0, m.max_angle(), p)
            }
            CameraModelKind::BrownConrady(m) => {
                let [
                    _,
                    _,
                    _,
                    _,
                    k1,
                    k2,
                    p1,
                    p2,
                    k3,
                    k4,
                    k5,
                    k6,
                    s1,
                    s2,
                    s3,
                    s4,
                    tx,
                    ty,
                ] = m.params();
                let (sx, cx_) = tx.sin_cos();
                let (sy, cy_) = ty.sin_cos();
                let fold = m.valid_radius().unwrap_or(BROWN_MAX_RADIUS).powi(2);
                let p = [
                    [k1, k2, p1, p2],
                    [k3, k4, k5, k6],
                    [s1, s2, s3, s4],
                    [sx, cx_, sy, cy_],
                    zero,
                ];
                (2.0, fold, p)
            }
            CameraModelKind::DoubleSphere(m) => {
                let [.., xi, alpha] = m.params();
                let p0 = [xi, alpha, 0.0, 0.0];
                (3.0, m.domain_bound(), [p0, zero, zero, zero, zero])
            }
            CameraModelKind::Mei(m) => {
                let [gx, gy, _, _, xi] = m.params();
                let d = match m.distortion() {
                    MeiDistortion::V6 { d } => d,
                    MeiDistortion::V3 { k, p: [p1, p2] } => {
                        let mut d = [0.0; 13];
                        d[..3].copy_from_slice(&k);
                        d[5] = p2;
                        d[6] = p1;
                        d
                    }
                };
                let p = [
                    [xi, d[0], d[1], d[2]],
                    [d[3], d[4], d[5], d[6]],
                    [d[7], d[8], d[9], d[10]],
                    [d[11], d[12], 0.0, 0.0],
                    [gx, gy, 0.0, 0.0],
                ];
                (4.0, m.cos_half_field(), p)
            }
            _ => return None,
        };
        Some([
            v4(self.pinhole),
            [f(size[0]), f(size[1]), model, f(domain)],
            v4(p[0]),
            v4(p[1]),
            v4(p[2]),
            v4(p[3]),
            // p4.w: the logged field limit in radians, -1 when there is none.
            [
                f(p[4][0]),
                f(p[4][1]),
                f(p[4][2]),
                f(self.max_angle.unwrap_or(-1.0)),
            ],
        ])
    }

    /// The camera-frame ray through a Rerun image position; `None` outside the lens's domain.
    pub fn unproject(&self, pixel: [f64; 2]) -> Option<[f64; 3]> {
        let ray = self
            .calibration
            .unproject([
                pixel[0] - PIXEL_CENTER_OFFSET,
                pixel[1] - PIXEL_CENTER_OFFSET,
            ])
            .ok()?;
        (ray.iter().all(|c| c.is_finite()) && self.within_field(ray)).then_some(ray)
    }
}

/// The camera model of a logged lens, in the calibration's own pixel convention (pixel centres at integers).
///
/// `focal_and_principal_point` is `fx fy cx cy` of the camera's `Pinhole`; `model` and `coefficients` are its
/// `DistortionModel` and `DistortionCoefficients`.
pub fn camera_model(
    focal_and_principal_point: [f64; 4],
    model: &str,
    coefficients: &[f64],
) -> Result<CameraModelKind<f64>, ContractError> {
    let [fx, fy, cx, cy] = focal_and_principal_point;
    let count = |expected: &'static str| ContractError::CoefficientCount {
        model: model.to_owned(),
        expected,
        got: coefficients.len(),
    };
    let invalid = |source: InvalidCalibration| ContractError::Invalid {
        model: model.to_owned(),
        source,
    };
    match model {
        "kannala_brandt" => {
            if !(4..=8).contains(&coefficients.len()) {
                return Err(count("4 to 8"));
            }
            let mut c = [0.0; 8];
            c[..coefficients.len()].copy_from_slice(coefficients);
            let [k1, k2, k3, k4, k5, k6, p1, p2] = c;
            // Four angular terms only: KB4, whose branch runs to its own end (up to pi), so a lens wider than 180
            // degrees keeps its outer ring (TartanAir 195, TUM-VI). Fisheye62 stops at 90 degrees.
            if [k5, k6, p1, p2] == [0.0; 4] {
                return KannalaBrandt4::new([fx, fy, cx, cy, k1, k2, k3, k4])
                    .map(CameraModelKind::Kb4)
                    .map_err(invalid);
            }
            // Fisheye62's p1 acts on x, as kornia's tangential_x_y.
            Fisheye624::fisheye62([fx, fy, cx, cy], [k1, k2, k3, k4, k5, k6], [p1, p2])
                .map(CameraModelKind::Fisheye624)
                .map_err(invalid)
        }
        "brown_conrady" => {
            if !(4..=14).contains(&coefficients.len()) {
                return Err(count("4 to 14"));
            }
            let mut p = [0.0; 18];
            p[..4].copy_from_slice(&[fx, fy, cx, cy]);
            p[4..4 + coefficients.len()].copy_from_slice(coefficients);
            // The domain ends at the radial fold, and never past r = BROWN_MAX_RADIUS (see there).
            let valid_radius =
                brown_radial_fold(&p).map_or(BROWN_MAX_RADIUS, |fold| fold.min(BROWN_MAX_RADIUS));
            BrownConrady::new(p, Some(valid_radius))
                .map(CameraModelKind::BrownConrady)
                .map_err(invalid)
        }
        "double_sphere" => {
            let [xi, alpha] = coefficients else {
                return Err(count("2"));
            };
            DoubleSphere::new([fx, fy, cx, cy, *xi, *alpha])
                .map(CameraModelKind::DoubleSphere)
                .map_err(invalid)
        }
        "mei_v3" | "mei_v6" | "mei_v3_unified" | "mei_v6_unified" => {
            let v6 = model.starts_with("mei_v6");
            let (gamma, rest) = match (model.ends_with("_unified"), coefficients) {
                (true, [gx, gy, rest @ ..]) => ([*gx, *gy], rest),
                (true, _) => return Err(count("2 + the model's")),
                (false, rest) => ([fx, fy], rest),
            };
            let (xi, half_field, distortion) = match (v6, rest) {
                (true, [xi, half_field, d @ ..]) => {
                    let Ok(d) = <[f64; 13]>::try_from(d) else {
                        return Err(count("xi half_field + 13"));
                    };
                    (*xi, *half_field, MeiDistortion::V6 { d })
                }
                (false, [xi, half_field, k1, k2, k3, p1, p2]) => (
                    *xi,
                    *half_field,
                    MeiDistortion::V3 {
                        k: [*k1, *k2, *k3],
                        p: [*p1, *p2],
                    },
                ),
                (true, _) => return Err(count("xi half_field + 13")),
                (false, _) => return Err(count("xi half_field + 5")),
            };
            Mei::new([gamma[0], gamma[1], cx, cy, xi], half_field, distortion)
                .map(CameraModelKind::Mei)
                .map_err(invalid)
        }
        _ => Err(ContractError::UnknownModel(model.to_owned())),
    }
}

/// The largest normalized radius `r = |(x, y)| / z` a Brown-Conrady lens projects, fold or no fold.
///
/// 1e5 is 1e-5 rad short of 90 degrees. Rays closer to the image plane land 1e5 focal lengths or more from the centre, far off any image; the
/// cap keeps every power of `r` the model takes (up to `r^6`) inside f32, so the GPU shader decides the same rays as
/// this reference instead of overflowing to inf / inf.
pub const BROWN_MAX_RADIUS: f64 = 1e5;

/// Where Brown-Conrady's radial map `rho(r) = r (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6)`
/// stops increasing (or its denominator reaches zero), in the normalized undistorted plane; `None` when it increases
/// everywhere. Past it two rays share a pixel, so the camera's domain ends there. The tangential, prism and tilt terms
/// are left out of this bound.
///
/// With `s = r^2`, `d rho / d r = g(s) / den(s)^2` for the polynomial `g = num den + 2 s (num' den - num den')`
/// (degree at most 6): the fold is the first positive root where `g` or `den` changes sign, or where `den` touches zero,
/// found exactly by real-root isolation (no sampling, no angle cap).
fn brown_radial_fold(p: &[f64; 18]) -> Option<f64> {
    let [k1, k2, k3, k4, k5, k6] = [p[4], p[5], p[8], p[9], p[10], p[11]];
    let (num, den) = ([1.0, k1, k2, k3], [1.0, k4, k5, k6]);
    let (dnum, dden) = ([k1, 2.0 * k2, 3.0 * k3], [k4, 2.0 * k5, 3.0 * k6]);
    let mut g = [0.0; 7];
    for (i, a) in num.iter().enumerate() {
        for (j, b) in den.iter().enumerate() {
            g[i + j] += a * b;
        }
    }
    for (i, a) in dnum.iter().enumerate() {
        for (j, b) in den.iter().enumerate() {
            g[i + j + 1] += 2.0 * a * b;
        }
    }
    for (i, a) in num.iter().enumerate() {
        for (j, b) in dden.iter().enumerate() {
            g[i + j + 1] -= 2.0 * a * b;
        }
    }
    let mut roots = sign_changes(&g);
    roots.extend(sign_changes(&den));
    // A pole of even order (the denominator only touches zero, at a root of its derivative) ends the branch too; the
    // numerator may share it and hide it from `g`. A candidate is a pole when the denominator is zero there within
    // Horner's rounding bound and the radial factor `num / den` blows up toward it from both sides (about 100-fold
    // from 1e-2 s to 1e-4 s away at a pole); a factor that stays bounded there (a tiny positive minimum shared with the
    // numerator) is no pole.
    let horner = |p: &[f64], s: f64| p.iter().rev().fold(0.0, |v, c| v * s + c);
    let factor = |s: f64| (horner(&num, s) / horner(&den, s)).abs();
    roots.extend(sign_changes(&dden).into_iter().filter(|&s| {
        let scale = den.iter().rev().fold(0.0, |m, c| m * s + c.abs());
        horner(&den, s).abs() <= 16.0 * f64::EPSILON * scale
            && [-1.0, 1.0].iter().all(|side| {
                factor(s * (1.0 + side * 1e-4)) > 10.0 * factor(s * (1.0 + side * 1e-2))
            })
    }));
    roots.sort_by(f64::total_cmp);
    roots.into_iter().find(|&s| s > 0.0).map(f64::sqrt)
}

/// The positive real roots where the polynomial `p` (coefficients from the constant up) changes sign, ascending. A
/// root sits between two consecutive roots of the derivative, so the derivative's roots bracket every sign change; each
/// bracket is bisected to the last bit. Roots where `p` only touches zero do not end a branch and are left out.
fn sign_changes(p: &[f64]) -> Vec<f64> {
    let degree = match p.iter().rposition(|c| *c != 0.0) {
        Some(degree) if degree > 0 => degree,
        _ => return Vec::new(),
    };
    let p = &p[..=degree];
    let eval = |x: f64| p.iter().rev().fold(0.0, |v, c| v * x + c);
    if degree == 1 {
        let root = -p[0] / p[1];
        return if root > 0.0 { vec![root] } else { Vec::new() };
    }
    // Cauchy's bound (every root has |x| <= 1 + max |c_i / c_n|), doubled so no root sits on it after rounding.
    let bound = 2.0
        * (1.0
            + p[..degree]
                .iter()
                .map(|c| (c / p[degree]).abs())
                .fold(0.0, f64::max));
    let derivative: Vec<f64> = p
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, c)| i as f64 * c)
        .collect();
    let mut edges = vec![0.0];
    edges.extend(sign_changes(&derivative).into_iter().filter(|x| *x < bound));
    edges.push(bound);
    let mut roots = Vec::new();
    for pair in edges.windows(2) {
        let (mut lo, mut hi) = (pair[0], pair[1]);
        let (f_lo, f_hi) = (eval(lo), eval(hi));
        if f_hi == 0.0 {
            // A root exactly on the bracket's end (a derivative root): `p` changes sign there if it does past it.
            if f_lo != 0.0 && eval(hi * (1.0 + 1e-9)).signum() != f_lo.signum() {
                roots.push(hi);
            }
            continue;
        }
        if f_lo == 0.0 || f_lo.signum() == f_hi.signum() {
            continue;
        }
        for _ in 0..200 {
            let mid = f64::midpoint(lo, hi);
            if eval(mid).signum() == f_lo.signum() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        roots.push(lo);
    }
    roots
}

#[cfg(test)]
#[expect(clippy::unreadable_literal, reason = "calibrations as logged")]
mod tests {
    use glam::DVec3;

    use super::{ContractError, Lens, PIXEL_CENTER_OFFSET, camera_model};

    #[test]
    fn a_field_limit_is_refused_outside_zero_to_pi() {
        let lens = || Lens::new([300.0, 300.0, 639.5, 639.5], "kannala_brandt", &[0.0; 4]).unwrap();
        assert!(lens().with_max_angle(Some(std::f64::consts::PI)).is_ok());
        assert_eq!(
            lens().with_max_angle(None).unwrap().key(),
            lens().key(),
            "no limit keeps the key"
        );
        assert_ne!(
            lens().with_max_angle(Some(1.0)).unwrap().key(),
            lens().key(),
            "a limit changes it"
        );
        // The key depends on the final limit only, not on the order the limits were set in.
        let replaced = lens()
            .with_max_angle(Some(1.0))
            .unwrap()
            .with_max_angle(Some(0.5))
            .unwrap();
        assert_eq!(
            replaced.key(),
            lens().with_max_angle(Some(0.5)).unwrap().key()
        );
        assert_eq!(replaced, lens().with_max_angle(Some(0.5)).unwrap());
        let cleared = lens()
            .with_max_angle(Some(1.0))
            .unwrap()
            .with_max_angle(None)
            .unwrap();
        assert_eq!(
            cleared.key(),
            lens().key(),
            "None restores the calibration's key"
        );
        assert_eq!(cleared, lens());
        for bad in [
            0.0,
            -0.1,
            97.5,
            195_f64.to_radians(),
            f64::NAN,
            f64::INFINITY,
        ] {
            assert!(
                matches!(
                    lens().with_max_angle(Some(bad)),
                    Err(ContractError::FieldLimit(_))
                ),
                "{bad} must be refused"
            );
        }
    }

    /// The four real calibrations of the writer-parity cases (fx fy cx cy, model, coefficients, image size), as logged.
    const GENROBOT: ([f64; 4], &str, &[f64], [f64; 2]) = (
        [
            508.3254130426,
            509.8772917662,
            831.3277462404,
            668.4778376156,
        ],
        "double_sphere",
        &[0.0004869995154, 0.5648301899],
        [1600.0, 1300.0],
    );
    const UMETRACK: ([f64; 4], &str, &[f64], [f64; 2]) = (
        [
            237.3129425049,
            237.5085449219,
            316.810760498,
            239.6474456787,
        ],
        "kannala_brandt",
        &[
            -0.02072750032,
            0.1058211327,
            -0.09265342355,
            0.0331768766,
            -0.006634352729,
            0.0006159384502,
            -0.0007341865567,
            -0.0005631177919,
        ],
        [636.0, 480.0],
    );
    const EUROC: ([f64; 4], &str, &[f64], [f64; 2]) = (
        [458.6539916992, 457.2959899902, 367.2149963379, 248.375],
        "brown_conrady",
        &[
            -0.2834081054,
            0.07395906746,
            0.0001935900073,
            1.761871135e-05,
        ],
        [752.0, 480.0],
    );
    const INSTA360_X5: ([f64; 4], &str, &[f64], [f64; 2]) = (
        [
            1027.9614257812,
            1028.0457763672,
            1920.7650146484,
            1930.7626953125,
        ],
        "mei_v6_unified",
        &[
            3083.884277,
            3084.137451,
            2.0,
            1.745329261,
            0.2425984293,
            1.331837773,
            0.03402104974,
            -4.604480743,
            0.0,
            -0.0007877600146,
            -0.001092090039,
            0.01341256965,
            0.003418140113,
            -0.005050660111,
            0.0007031700225,
            -0.008312949911,
            -0.002884649904,
        ],
        [3840.0, 3840.0],
    );

    fn lens((k, model, coefficients, _): ([f64; 4], &str, &[f64], [f64; 2])) -> Lens {
        Lens::new(k, model, coefficients).unwrap()
    }

    fn ray(theta: f64, phi: f64) -> [f64; 3] {
        [
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        ]
    }

    #[test]
    fn kannala_brandt_without_distortion_is_equidistant() {
        // r = f theta: 0.5 rad off axis along x lands 0.5 f right of the principal point.
        let model =
            camera_model([300.0, 300.0, 640.0, 480.0], "kannala_brandt", &[0.0; 4]).unwrap();
        let [u, v] = model.project(ray(0.5, 0.0)).unwrap();
        assert!(
            (u - 790.0).abs() < 1e-9 && (v - 480.0).abs() < 1e-9,
            "{u} {v}"
        );
    }

    #[test]
    fn brown_conrady_without_distortion_is_the_pinhole() {
        let model = camera_model([400.0, 300.0, 320.0, 240.0], "brown_conrady", &[0.0; 4]).unwrap();
        let [u, v] = model.project([0.3, -0.2, 2.0]).unwrap();
        assert!(
            (u - 380.0).abs() < 1e-9 && (v - 210.0).abs() < 1e-9,
            "{u} {v}"
        );
    }

    #[test]
    fn a_unified_mei_lens_takes_its_focal_from_gamma_not_the_pinhole() {
        // Mei without distortion: u = cx + gamma sin(t) / (cos(t) + xi). The Pinhole holds gamma / (1 + xi) = 250.
        let (gamma, xi, t) = (500.0, 1.0, 0.4_f64);
        let mut coefficients = vec![gamma, gamma, xi, 1.5];
        coefficients.extend([0.0; 5]);
        let model = camera_model(
            [250.0, 250.0, 100.0, 100.0],
            "mei_v3_unified",
            &coefficients,
        )
        .unwrap();
        let [u, _] = model.project(ray(t, 0.0)).unwrap();
        assert!(
            (u - (100.0 + gamma * t.sin() / (t.cos() + xi))).abs() < 1e-9,
            "{u}"
        );
    }

    #[test]
    fn a_wrong_coefficient_count_or_name_is_an_error() {
        let k = [1.0, 1.0, 0.0, 0.0];
        for (model, coefficients, expected) in [
            ("kannala_brandt", &[0.0; 3][..], "4 to 8"),
            ("kannala_brandt", &[0.0; 9][..], "4 to 8"),
            ("brown_conrady", &[0.0; 15][..], "4 to 14"),
            ("double_sphere", &[0.0; 3][..], "2"),
            ("mei_v3", &[1.0, 1.0, 0.0][..], "xi half_field + 5"),
            ("mei_v6", &[1.0, 1.0][..], "xi half_field + 13"),
            ("mei_v6_unified", &[1.0][..], "2 + the model's"),
        ] {
            let Err(ContractError::CoefficientCount { expected: got, .. }) =
                camera_model(k, model, coefficients)
            else {
                panic!("{model} with {} coefficients", coefficients.len());
            };
            assert_eq!(got, expected, "{model}");
        }
        assert_eq!(
            camera_model(k, "eucm", &[0.5, 1.0]),
            Err(ContractError::UnknownModel("eucm".to_owned()))
        );
    }

    #[test]
    fn the_lens_is_in_rerun_image_coordinates() {
        // The optical axis hits the calibration's principal point (10, 20), the centre of pixel (10, 20); Rerun draws
        // that pixel over [10, 11] x [20, 21].
        let lens = Lens::new([100.0, 100.0, 10.0, 20.0], "double_sphere", &[0.1, 0.6]).unwrap();
        assert_eq!(lens.project([0.0, 0.0, 1.0]), Some([10.5, 20.5]));
        let axis = lens.unproject([10.5, 20.5]).unwrap();
        assert!(axis[0].abs() < 1e-12 && axis[1].abs() < 1e-12, "{axis:?}");
        assert!((PIXEL_CENTER_OFFSET - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn every_real_lens_round_trips_across_its_image() {
        for case in [GENROBOT, UMETRACK, EUROC, INSTA360_X5] {
            let lens = lens(case);
            let [w, h] = case.3;
            let (mut inside, mut worst) = (0, 0.0_f64);
            for j in 0..=64 {
                for i in 0..=64 {
                    let pixel = [w * f64::from(i) / 64.0, h * f64::from(j) / 64.0];
                    let Some(ray) = lens.unproject(pixel) else {
                        continue;
                    };
                    let back = lens.project(ray).expect("an unprojected ray projects");
                    worst = worst.max((back[0] - pixel[0]).hypot(back[1] - pixel[1]));
                    inside += 1;
                }
            }
            assert!(inside > 1000, "{}: {inside} pixels unproject", case.1);
            assert!(worst < 1e-6, "{}: pixel round trip {worst} px", case.1);
            // And rays to pixels to rays, across the field (rays outside the domain have no pixel).
            for t in 0..=60 {
                for p in 0..12 {
                    let r = ray(f64::from(t).to_radians() * 1.8, f64::from(p) * 0.5);
                    let Some(pixel) = lens.project(r) else {
                        continue;
                    };
                    let back = lens.unproject(pixel).expect("a projected pixel unprojects");
                    let n = back.iter().map(|c| c * c).sum::<f64>().sqrt();
                    let dot = (back[0] * r[0] + back[1] * r[1] + back[2] * r[2]) / n;
                    assert!(dot > 1.0 - 1e-12, "{}: ray round trip {dot}", case.1);
                }
            }
        }
    }

    #[test]
    fn brown_conrady_ends_at_its_radial_fold() {
        // k1 = -1: rho(r) = r - r^3 turns at r = 1 / sqrt(3), and rho(1) = 0 puts the ray at r = 1 on the principal
        // point. That ray is outside the lens; inside the fold both round trips hold.
        let lens = Lens::new(
            [100.0, 100.0, 0.0, 0.0],
            "brown_conrady",
            &[-1.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        assert_eq!(lens.project([1.0, 0.0, 1.0]), None);
        let fold = 1.0 / 3.0_f64.sqrt();
        assert!(lens.project([fold * 0.999, 0.0, 1.0]).is_some());
        for r in [0.1, 0.3, 0.5, 0.57] {
            let pixel = lens.project([r, 0.0, 1.0]).unwrap();
            let back = lens.unproject(pixel).unwrap();
            assert!((back[0] / back[2] - r).abs() < 1e-9, "r {r}: {back:?}");
        }
        // The pixel of the fold's image radius, 100 (rho_max) = 100 * 2 / (3 sqrt 3) = 38.49, and beyond: no ray.
        assert!(lens.unproject([0.5 + 38.0, 0.5]).is_some());
        assert!(lens.unproject([0.5 + 39.0, 0.5]).is_none());
    }

    #[test]
    fn a_brown_conrady_fold_past_89_degrees_still_ends_the_lens() {
        // k1 = -1e-5: rho = r - 1e-5 r^3 turns at r = 1 / sqrt(3e-5) = 182.6 (89.7 degrees) and comes back to the
        // principal point at r = sqrt(1e5) = 316: that ray must not project onto the centre.
        let lens = Lens::new(
            [100.0, 100.0, 0.0, 0.0],
            "brown_conrady",
            &[-1e-5, 0.0, 0.0, 0.0],
        )
        .unwrap();
        assert_eq!(lens.project([1e5_f64.sqrt(), 0.0, 1.0]), None);
        assert!(lens.project([180.0, 0.0, 1.0]).is_some());
    }

    #[test]
    fn brown_conrady_folds_are_found_between_samples_and_far_out() {
        // A float32 calibration whose map turns down and up again within 0.1 % near r = 1 (Codex's probe), and a fold at
        // r = 57,735 (k1 = -1e-10): neither may wrap a ray back onto an earlier pixel.
        for (coefficients, folded) in [
            ([-0.665_908_75_f32, 0.199_545_49], 1.1),
            ([-1e-10, 0.0], 100_000.0),
            // A root on the search bound itself (Codex's probe): rho = r - 2^-60 r^3 comes back to 0 at r = 2^30.
            ([-(2.0_f32.powi(-60)), 0.0], 2.0_f64.powi(30)),
        ] {
            let lens = Lens::new(
                [100.0, 100.0, 0.0, 0.0],
                "brown_conrady",
                &[
                    f64::from(coefficients[0]),
                    f64::from(coefficients[1]),
                    0.0,
                    0.0,
                ],
            )
            .unwrap();
            assert_eq!(
                lens.project([folded, 0.0, 1.0]),
                None,
                "{coefficients:?} at r = {folded}"
            );
        }
    }

    #[test]
    fn a_brown_conrady_pole_of_even_order_ends_the_lens() {
        // k1 = -1, k4 = -2, k5 = 1 (Codex's probe): rho = r (1 - r^2) / (1 - r^2)^2 = r / (1 - r^2) has a pole at r = 1
        // where neither the denominator nor the derivative's numerator changes sign. Past it, r = 2 lands on the pixel
        // of r = 0.5 mirrored: that ray is outside the lens.
        let lens = Lens::new(
            [100.0, 100.0, 0.0, 0.0],
            "brown_conrady",
            &[-1.0, 0.0, 0.0, 0.0, 0.0, -2.0, 1.0, 0.0],
        )
        .unwrap();
        assert!(lens.project([0.5, 0.0, 1.0]).is_some());
        assert!(lens.project([0.99, 0.0, 1.0]).is_some());
        assert_eq!(lens.project([2.0, 0.0, 1.0]), None);
        assert_eq!(lens.project([-2.0, 0.0, 1.0]), None);
    }

    #[test]
    fn a_brown_conrady_denominator_with_a_tiny_positive_minimum_is_no_pole() {
        // t = 2^-45, k1 k2 k3 = -4 4 t, k4 k5 k6 = -4 4 t (Codex's probe): numerator and denominator are both
        // (1 - 2 s)^2 + t s^3, so the radial factor is one everywhere, though the denominator dips to 2^-48 at s = 1/2.
        let t = 2.0_f64.powi(-45);
        let lens = Lens::new(
            [100.0, 100.0, 50.0, 50.0],
            "brown_conrady",
            &[-4.0, 4.0, 0.0, 0.0, t, -4.0, 4.0, t],
        )
        .unwrap();
        let pixel = lens.project([1.0, 0.0, 1.0]).unwrap();
        assert!(
            (pixel[0] - 150.5).abs() < 1e-9 && (pixel[1] - 50.5).abs() < 1e-9,
            "{pixel:?}"
        );
    }

    #[test]
    fn kannala_brandt_with_four_terms_sees_past_90_degrees() {
        // TartanAir's fisheye: equidistant (r = f theta), a 195-degree image circle on 1000 px, logged as
        // `kannala_brandt` with eight zeros. Four angular terms and nothing else is KB4, whose branch runs past 90
        // degrees: the 95-degree ray lands 487.2 px from the centre, and that pixel unprojects back to it.
        let f = 1000.0 / 195_f64.to_radians();
        let lens = Lens::new([f, f, 499.5, 499.5], "kannala_brandt", &[0.0; 8]).unwrap();
        let pixel = lens.project(ray(95_f64.to_radians(), 0.0)).unwrap();
        assert!(
            (pixel[0] - 500.0 - f * 95_f64.to_radians()).abs() < 1e-9,
            "{pixel:?}"
        );
        assert!((pixel[0] - 500.0 - 487.18).abs() < 0.01, "{pixel:?}");
        let back = DVec3::from(lens.unproject(pixel).unwrap()).normalize();
        assert!(back.angle_between(DVec3::from(ray(95_f64.to_radians(), 0.0))) < 1e-9);
        // With tangential terms it is Fisheye62, as the writers project it (simplecv `project_fisheye62` rejects
        // z <= 0): no pixel at or past 90 degrees.
        let fisheye62 = Lens::new(
            [300.0, 300.0, 639.5, 639.5],
            "kannala_brandt",
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-4, 0.0],
        )
        .unwrap();
        assert!(fisheye62.project(ray(89.9_f64.to_radians(), 0.0)).is_some());
        assert_eq!(fisheye62.project(ray(90.0_f64.to_radians(), 0.0)), None);
        assert_eq!(fisheye62.project(ray(95.0_f64.to_radians(), 0.0)), None);
    }

    /// Expected packings are written out from the inputs: `[fx fy cx cy]`, `[w h model domain]`, then the slots.
    #[test]
    fn every_model_packs_its_parameters_into_the_documented_gpu_slots() {
        let size = [640.0, 480.0];
        let none = -1.0_f32;

        let kb4 = Lens::new(
            [300.0, 310.0, 320.0, 240.0],
            "kannala_brandt",
            &[0.1, 0.2, 0.3, 0.4],
        )
        .unwrap();
        let p = kb4.gpu(size).unwrap();
        assert_eq!(p[0], [300.0, 310.0, 320.0, 240.0]);
        assert_eq!(&p[1][..3], &[640.0, 480.0, 1.0]);
        assert_eq!(p[2], [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(p[5], [0.0; 4], "KB4 is closed at its fold: p3.x = 0");
        assert_eq!(p[6], [0.0, 0.0, 0.0, none]);

        let f62 = Lens::new(
            [300.0, 310.0, 320.0, 240.0],
            "kannala_brandt",
            &[0.1, 0.2, 0.3, 0.4, 0.05, 0.06, 0.001, 0.002],
        )
        .unwrap();
        let p = f62.gpu(size).unwrap();
        assert_eq!(&p[1][..3], &[640.0, 480.0, 1.0]);
        assert_eq!(p[2], [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(p[3], [0.05, 0.06, 0.001, 0.002]);
        assert_eq!(p[4], [0.0; 4], "no thin-prism terms in the contract");
        assert_eq!(
            p[5],
            [1.0, 0.0, 0.0, 0.0],
            "Fisheye624 is open at theta_max: p3.x = 1"
        );

        let tau = [0.01_f64, -0.02];
        let mut brown = vec![
            0.1, -0.05, 0.001, 0.002, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        brown.extend(tau);
        let p = Lens::new([300.0, 310.0, 320.0, 240.0], "brown_conrady", &brown)
            .unwrap()
            .gpu(size)
            .unwrap();
        assert_eq!(&p[1][..3], &[640.0, 480.0, 2.0]);
        assert_eq!(p[2], [0.1, -0.05, 0.001, 0.002], "k1 k2 p1 p2");
        assert_eq!(p[3], [0.01, 0.0, 0.0, 0.0], "k3 k4 k5 k6");
        assert_eq!(
            p[5],
            [
                tau[0].sin() as f32,
                tau[0].cos() as f32,
                tau[1].sin() as f32,
                tau[1].cos() as f32
            ]
        );
        let plain = Lens::new([300.0, 310.0, 320.0, 240.0], "brown_conrady", &[0.0; 4]).unwrap();
        assert_eq!(
            plain.gpu(size).unwrap()[1][3],
            (super::BROWN_MAX_RADIUS * super::BROWN_MAX_RADIUS) as f32,
            "no fold: the squared radius cap"
        );

        let ds = Lens::new([300.0, 310.0, 320.0, 240.0], "double_sphere", &[-0.2, 0.6]).unwrap();
        let p = ds.gpu(size).unwrap();
        assert_eq!(&p[1][..3], &[640.0, 480.0, 3.0]);
        assert_eq!(p[2], [-0.2, 0.6, 0.0, 0.0]);

        let d: Vec<f64> = (0..13).map(|i| f64::from(i) * 0.01).collect();
        let mut v6 = vec![0.9, 1.6];
        v6.extend(&d);
        let p = Lens::new([300.0, 310.0, 320.0, 240.0], "mei_v6", &v6)
            .unwrap()
            .gpu(size)
            .unwrap();
        assert_eq!(&p[1][..3], &[640.0, 480.0, 4.0]);
        assert_eq!(p[1][3], 1.6_f64.cos() as f32, "domain: cos(half_field)");
        assert_eq!(p[2], [0.9, 0.0, 0.01, 0.02]);
        assert_eq!(p[3], [0.03, 0.04, 0.05, 0.06]);
        assert_eq!(p[4], [0.07, 0.08, 0.09, 0.1]);
        assert_eq!(p[5], [0.11, 0.12, 0.0, 0.0]);
        assert_eq!(
            p[6],
            [300.0, 310.0, 0.0, none],
            "non-unified Mei: gamma is the Pinhole's focal"
        );

        // V3 goes into V6's slots: d0..d2 = k1..k3, d5 = p2, d6 = p1.
        let v3 = Lens::new(
            [300.0, 310.0, 320.0, 240.0],
            "mei_v3",
            &[0.9, 1.6, 0.1, 0.2, 0.3, 0.004, 0.005],
        )
        .unwrap()
        .gpu(size)
        .unwrap();
        assert_eq!(v3[2], [0.9, 0.1, 0.2, 0.3]);
        assert_eq!(v3[3], [0.0, 0.0, 0.005, 0.004]);

        // The field limit is packed as the angle itself, so a narrow one keeps its precision on the GPU.
        let narrow = kb4.with_max_angle(Some(1e-5)).unwrap().gpu(size).unwrap();
        assert_eq!(narrow[6][3], 1e-5_f32);
        assert!(
            (narrow[6][3] - 2e-4_f32.atan2(1.0)).abs() > 1e-4,
            "a ray 2e-4 rad off stays outside"
        );
    }
}
