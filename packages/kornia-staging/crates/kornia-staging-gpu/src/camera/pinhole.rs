//! Ideal perspective (pinhole) projection, Jacobian and inverse on the portable device.
//!
//! Packed parameters: `fx fy cx cy`. Matches `kornia_staging_3d::camera::Pinhole<f32>`
//! status codes and domain bounds (`z >= Scalar::sophus_epsilon_sqrt()`).
#![allow(missing_docs)]
use super::brown8::{BELOW_DEPTH, NON_FINITE, VALID};
use crate::kernels::finite::is_finite;
use cubecl::prelude::*;
use kornia_staging_algebra::Scalar;

/// Packed f32 count (`fx, fy, cx, cy`).
pub const PARAMETERS: usize = 4;

#[cube]
fn hypot(a: f32, b: f32) -> f32 {
    let scale = f32::max(f32::abs(a), f32::abs(b));
    let mut result = 0.0f32;
    if scale > 0.0f32 {
        let sa = a / scale;
        let sb = b / scale;
        result = scale * f32::sqrt(sa * sa + sb * sb);
    }
    result
}

/// Project one point with the CPU `Pinhole::project_with_status` rules.
///
/// Returns 0 valid, 1 non-finite, or 2 below minimum depth.
/// `out` holds at least two entries (eight when `jacobian` is true), zero on rejection.
#[cube]
pub fn project(
    params: &[f32],
    offset: usize,
    x: f32,
    y: f32,
    z: f32,
    out: &mut Array<f32>,
    #[comptime] jacobian: bool,
) -> u32 {
    let mut status = u32::cast_from(VALID);
    if !is_finite(x) || !is_finite(y) || !is_finite(z) {
        status = NON_FINITE;
    } else if z < comptime!(<f32 as Scalar>::sophus_epsilon_sqrt()) {
        status = BELOW_DEPTH;
    } else {
        let fx = params[offset];
        let fy = params[offset + 1usize];
        let cx = params[offset + 2usize];
        let cy = params[offset + 3usize];
        let u = fx * x / z + cx;
        let v = fy * y / z + cy;
        out[0usize] = u;
        out[1usize] = v;
        if jacobian {
            let z2 = z * z;
            out[2usize] = fx / z;
            out[3usize] = 0.0f32;
            out[4usize] = -fx * x / z2;
            out[5usize] = 0.0f32;
            out[6usize] = fy / z;
            out[7usize] = -fy * y / z2;
        }
        if !is_finite(u) || !is_finite(v) {
            status = NON_FINITE;
        }
    }
    if status != VALID {
        out[0usize] = 0.0f32;
        out[1usize] = 0.0f32;
    }
    status
}

/// Invert one pixel to a unit bearing with the CPU `Pinhole::unproject` rules.
///
/// Returns 0 valid or 1 non-finite.
#[cube]
pub fn unproject(params: &[f32], offset: usize, px: f32, py: f32, out: &mut Array<f32>) -> u32 {
    out[0usize] = 0.0f32;
    out[1usize] = 0.0f32;
    out[2usize] = 0.0f32;
    let mut status = u32::cast_from(NON_FINITE);
    let x = (px - params[offset + 2usize]) / params[offset];
    let y = (py - params[offset + 3usize]) / params[offset + 1usize];
    if is_finite(px) && is_finite(py) && is_finite(x) && is_finite(y) {
        let n = hypot(hypot(x, y), 1.0f32);
        if is_finite(n) {
            let rx = x / n;
            let ry = y / n;
            let rz = 1.0f32 / n;
            if is_finite(rx) && is_finite(ry) && is_finite(rz) {
                status = VALID;
                out[0usize] = rx;
                out[1usize] = ry;
                out[2usize] = rz;
            }
        }
    }
    status
}
