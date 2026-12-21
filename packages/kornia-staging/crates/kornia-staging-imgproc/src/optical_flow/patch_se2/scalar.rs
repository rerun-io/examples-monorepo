//! Portable scalar fallback for patch_se2 vector operations.
use super::simd::F32x4;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
use super::{AffineCompact2f, Pattern};
use crate::interpolation::U16View;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
pub(super) const fn available() -> bool {
    false
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[allow(unsafe_code)]
pub(super) unsafe fn residual<P: Pattern, const INTERIOR: bool>(
    _data: &[f32],
    _image: U16View<'_>,
    _transform: &AffineCompact2f,
    _emit: impl FnMut(usize, [f32; 4]),
) -> bool {
    unreachable!("scalar vector backend is never available")
}

/// Load four consecutive `u16` pixels at each of four `starts` and transpose into 4×`F32x4`.
///
/// # Safety
/// For every `s` in `starts`, `pixels.add(s)..pixels.add(s + 4)` must be valid for reads.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
#[allow(unsafe_code)]
pub(super) unsafe fn template_row(pixels: *const u16, starts: [usize; 4]) -> [F32x4; 4] {
    std::array::from_fn(|k| {
        F32x4(starts.map(|i| {
            // SAFETY: caller guarantees `pixels.add(i + k)` is in bounds.
            f32::from(unsafe { *pixels.add(i + k) })
        }))
    })
}

/// Compute 4-lane bilinear stencil start offsets, fractional weights, and bounds mask.
#[inline]
pub(super) fn stencil(
    image: U16View<'_>,
    x: F32x4,
    y: F32x4,
) -> ([usize; 4], F32x4, F32x4, [bool; 4]) {
    let ix = x.0.map(|v| v as usize);
    let iy = y.0.map(|v| v as usize);
    let valid = std::array::from_fn(|lane| {
        image.in_bounds(x.0[lane], y.0[lane], 2.)
            && ix[lane] < image.width - 2
            && iy[lane] < image.height - 2
    });
    // Point invalid lanes at the top-left stencil once. All twelve
    // gradient loads can then share one address calculation per lane.
    let starts: [usize; 4] = std::array::from_fn(|lane| {
        if valid[lane] {
            (iy[lane] - 1) * image.width + ix[lane] - 1
        } else {
            0
        }
    });
    let dx = x - F32x4(ix.map(|v| v as f32));
    let dy = y - F32x4(iy.map(|v| v as f32));
    (starts, dx, dy, valid)
}
