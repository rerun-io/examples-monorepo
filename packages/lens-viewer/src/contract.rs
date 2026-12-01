//! The simplecv lens contract (exoego:v2 section 4, `packages/simplecv/docs/exoego_schema.md`) as kornia-staging-3d
//! camera models.
//!
//! A camera's `<cam>/pinhole` entity holds a stock `Pinhole` and, when the lens is more than a pinhole,
//! `simplecv.components.DistortionModel` (a name) and `simplecv.components.DistortionCoefficients` (a list):
//!
//! | Name | Coefficients | Focal |
//! |---|---|---|
//! | `kannala_brandt` | `k1 k2 k3 k4 k5 k6 p1 p2` (Fisheye62; KB4 leaves k5..p2 zero) | the `Pinhole`'s |
//! | `brown_conrady` | `k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tau_x tau_y` (OpenCV order; shorter lists end in zeros) | the `Pinhole`'s |
//! | `double_sphere` | `xi alpha` | the `Pinhole`'s |
//! | `mei_v6`, `mei_v3` | `xi half_field_rad` + `d0..d12` (v6) or `k1 k2 k3 p1 p2` (v3) | the `Pinhole`'s |
//! | `mei_v6_unified`, `mei_v3_unified` | `gamma_x gamma_y` + as above | `gamma`; the `Pinhole` holds `gamma / (1 + xi)` |
//!
//! The principal point is always the `Pinhole`'s.

use kornia_staging_3d::camera::{
    BrownConrady, CameraModelKind, DoubleSphere, Fisheye624, InvalidCalibration, Mei, MeiDistortion,
};

/// Why a logged lens cannot be read.
#[derive(Debug, PartialEq, Eq)]
pub enum ContractError {
    /// A `DistortionModel` this reader does not know.
    UnknownModel(String),
    /// Fewer coefficients than the model needs, or more than it has.
    CoefficientCount {
        model: String,
        expected: &'static str,
        got: usize,
    },
    /// kornia-staging-3d rejects the values (non-finite, non-positive focal, out-of-range parameter).
    Invalid(String),
}

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownModel(model) => write!(f, "unknown DistortionModel {model:?}"),
            Self::CoefficientCount {
                model,
                expected,
                got,
            } => write!(f, "{model} takes {expected} coefficients, got {got}"),
            Self::Invalid(model) => write!(f, "{model}: invalid calibration"),
        }
    }
}

impl std::error::Error for ContractError {}

/// The camera model of a logged lens.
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
    let invalid = |_: InvalidCalibration| ContractError::Invalid(model.to_owned());
    let padded = |len: usize| -> Vec<f64> {
        let mut values = coefficients.to_vec();
        values.resize(len, 0.0);
        values
    };
    match model {
        "kannala_brandt" => {
            if !(4..=8).contains(&coefficients.len()) {
                return Err(count("4 to 8"));
            }
            let c = padded(8);
            let p = [
                fx, fy, cx, cy, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], 0.0, 0.0, 0.0, 0.0,
            ];
            Fisheye624::new(p)
                .map(CameraModelKind::Fisheye624)
                .map_err(invalid)
        }
        "brown_conrady" => {
            if !(4..=14).contains(&coefficients.len()) {
                return Err(count("4 to 14"));
            }
            let mut p = [0.0; 18];
            p[..4].copy_from_slice(&[fx, fy, cx, cy]);
            p[4..].copy_from_slice(&padded(14));
            BrownConrady::new(p, None)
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
            let (head, gamma) = if model.ends_with("_unified") {
                let [gx, gy, ..] = coefficients else {
                    return Err(count("2 + the model's"));
                };
                (&coefficients[2..], [*gx, *gy])
            } else {
                (coefficients, [fx, fy])
            };
            let distortion = match (model.starts_with("mei_v6"), head) {
                (true, [_, _, d @ ..]) if d.len() == 13 => MeiDistortion::V6 {
                    d: d.try_into().expect("13 values"),
                },
                (false, [_, _, k1, k2, k3, p1, p2]) => MeiDistortion::V3 {
                    k: [*k1, *k2, *k3],
                    p: [*p1, *p2],
                },
                _ => {
                    return Err(count(if model.starts_with("mei_v6") {
                        "xi half_field + 13"
                    } else {
                        "xi half_field + 5"
                    }));
                }
            };
            Mei::new([gamma[0], gamma[1], cx, cy, head[0]], head[1], distortion)
                .map(CameraModelKind::Mei)
                .map_err(invalid)
        }
        _ => Err(ContractError::UnknownModel(model.to_owned())),
    }
}
