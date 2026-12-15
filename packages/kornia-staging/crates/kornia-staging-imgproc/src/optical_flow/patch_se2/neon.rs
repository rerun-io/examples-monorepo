//! Four taps per vector. Only the intensity sum depends on tap order.
#![allow(unsafe_code)]
use super::simd::F32x4;
use super::{AffineCompact2f, Pattern};
use crate::interpolation::U16View;
use core::arch::aarch64::*;

#[inline]
pub(super) const fn available() -> bool {
    true
}

// NEON has no gather. One unaligned word covers both adjacent u16s.
#[inline]
unsafe fn pairs(pixels: *const u16, offsets: uint32x4_t) -> [float32x4_t; 2] {
    // SAFETY: each byte offset admits two pixels, possibly only u16-aligned.
    unsafe {
        let word = |offset: u32| {
            pixels
                .byte_add(offset as usize)
                .cast::<u32>()
                .read_unaligned()
        };
        let packed = vdupq_n_u32(word(vgetq_lane_u32::<0>(offsets)));
        let packed = vsetq_lane_u32::<1>(word(vgetq_lane_u32::<1>(offsets)), packed);
        let packed = vsetq_lane_u32::<2>(word(vgetq_lane_u32::<2>(offsets)), packed);
        let packed = vsetq_lane_u32::<3>(word(vgetq_lane_u32::<3>(offsets)), packed);
        let lo = vcvtq_f32_u32(vandq_u32(packed, vdupq_n_u32(65535)));
        let hi = vcvtq_f32_u32(vshrq_n_u32::<16>(packed));
        if cfg!(target_endian = "little") {
            [lo, hi]
        } else {
            [hi, lo]
        }
    }
}

pub(super) unsafe fn residual<P: Pattern, const INTERIOR: bool>(
    data: &[f32],
    image: U16View<'_>,
    transform: &AffineCompact2f,
    mut emit: impl FnMut(usize, [f32; 4]),
) -> bool {
    let axes = &const { super::simd::axes::<P>() };
    let [a, b, c, d, x, y] = transform.coefficients();
    let mut sum = 0.;
    let mut out = [0.; 52];
    // SAFETY: baseline NEON. Each of the 13 blocks has four offsets, template
    // values and output slots. The caller bounds the image and interior box.
    unsafe {
        let one = vdupq_n_f32(1.);
        let zero = vdupq_n_f32(0.);
        let mut counts = vdupq_n_u32(0);
        for block in 0..13 {
            let base = 4 * block;
            let tx = vld1q_f32(axes[0].as_ptr().add(base));
            let ty = vld1q_f32(axes[1].as_ptr().add(base));
            let project = |u, v, t| {
                vaddq_f32(
                    vaddq_f32(vmulq_n_f32(tx, u), vmulq_n_f32(ty, v)),
                    vdupq_n_f32(t),
                )
            };
            let px = project(a, b, x);
            let py = project(c, d, y);
            let mask = if INTERIOR {
                vdupq_n_u32(u32::MAX)
            } else {
                let inside = |p, limit: usize| {
                    vandq_u32(
                        vcgeq_f32(p, vdupq_n_f32(2.)),
                        vcltq_f32(p, vdupq_n_f32(limit as f32 - 3.)),
                    )
                };
                let valid = vandq_u32(inside(px, image.width), inside(py, image.height));
                counts = vsubq_u32(counts, valid);
                valid
            };
            // Truncation equals floor for valid taps. Invalid lanes read the
            // first pair of the first two rows, even for non-finite warps.
            let ix = vcvtq_u32_f32(px);
            let iy = vcvtq_u32_f32(py);
            let index = vaddq_u32(ix, vmulq_n_u32(iy, image.width as u32));
            // Scale all four offsets together. The image has at most i32::MAX pixels.
            let offsets = vshlq_n_u32::<1>(vandq_u32(index, mask));
            let pixels = image.pixels.as_ptr();
            let [p00, p10] = pairs(pixels, offsets);
            let [p01, p11] = pairs(pixels.add(image.width), offsets);
            let dx = vsubq_f32(px, vcvtq_f32_u32(ix));
            let dy = vsubq_f32(py, vcvtq_f32_u32(iy));
            let wx = vsubq_f32(one, dx);
            let wy = vsubq_f32(one, dy);
            let term = |u, v, p| vmulq_f32(vmulq_f32(u, v), p);
            let left = vaddq_f32(term(wx, wy, p00), term(wx, dy, p01));
            let value = vaddq_f32(vaddq_f32(left, term(dx, wy, p10)), term(dx, dy, p11));
            // Negative samples cannot occur, so -1 carries validity into
            // normalization without a second buffer for the masks.
            vst1q_f32(
                out.as_mut_ptr().add(base),
                vbslq_f32(mask, value, vdupq_n_f32(-1.)),
            );
            let raw = vbslq_f32(mask, value, zero);
            sum += vgetq_lane_f32::<0>(raw);
            sum += vgetq_lane_f32::<1>(raw);
            sum += vgetq_lane_f32::<2>(raw);
            sum += vgetq_lane_f32::<3>(raw);
        }
        if sum < f32::EPSILON {
            for i in (0..52).step_by(4) {
                emit(i, [0.; 4]);
            }
            return false;
        }
        let count = if INTERIOR { 52 } else { vaddvq_u32(counts) };
        let mut used = vdupq_n_u32(0);
        for block in 0..13 {
            let dst = out.as_mut_ptr().add(4 * block);
            let stored = vld1q_f32(data.as_ptr().add(4 * block));
            let raw = vld1q_f32(dst);
            let scaled = vmulq_n_f32(raw, count as f32);
            let norm = vsubq_f32(vdivq_f32(scaled, vdupq_n_f32(sum)), stored);
            let residual = if INTERIOR {
                norm
            } else {
                let valid = vandq_u32(vcgeq_f32(raw, zero), vcgeq_f32(stored, zero));
                used = vsubq_u32(used, valid);
                vbslq_f32(valid, norm, zero)
            };
            emit(
                4 * block,
                core::mem::transmute::<float32x4_t, [f32; 4]>(residual),
            );
        }
        INTERIOR || vaddvq_u32(used) > 26
    }
}

// One residual load feeds four columns. Keep the additions in tap order.
pub(super) fn increment(columns: &[F32x4], residual: &[f32]) -> [f32; 3] {
    // SAFETY: each chunk and each aligned column contains four floats.
    unsafe {
        let mut sum = vdupq_n_f32(0.);
        for (block, values) in columns
            .as_chunks::<4>()
            .0
            .iter()
            .zip(residual.as_chunks::<4>().0)
        {
            let r = vld1q_f32(values.as_ptr());
            let col = |i: usize| vld1q_f32(block[i].0.as_ptr());
            sum = vaddq_f32(sum, vmulq_laneq_f32::<0>(col(0), r));
            sum = vaddq_f32(sum, vmulq_laneq_f32::<1>(col(1), r));
            sum = vaddq_f32(sum, vmulq_laneq_f32::<2>(col(2), r));
            sum = vaddq_f32(sum, vmulq_laneq_f32::<3>(col(3), r));
        }
        [
            vgetq_lane_f32::<0>(sum),
            vgetq_lane_f32::<1>(sum),
            vgetq_lane_f32::<2>(sum),
        ]
    }
}

// Four contiguous loads replace sixteen scalar reads. Transpose before
// widening so each SIMD lane stays with the same template.
#[inline]
pub(super) unsafe fn template_row(pixels: *const u16, starts: [usize; 4]) -> [F32x4; 4] {
    // SAFETY: each start admits four adjacent pixels, including masked stencils.
    unsafe {
        let [a, b, c, d] = starts.map(|i| vld1_u16(pixels.add(i)));
        let ab = vzip_u16(a, b);
        let cd = vzip_u16(c, d);
        let columns = |l, r| vzip_u32(vreinterpret_u32_u16(l), vreinterpret_u32_u16(r));
        let left = columns(ab.0, cd.0);
        let right = columns(ab.1, cd.1);
        [left.0, left.1, right.0, right.1].map(|column| {
            let mut result = F32x4::ZERO;
            vst1q_f32(
                result.0.as_mut_ptr(),
                vcvtq_f32_u32(vmovl_u16(vreinterpret_u16_u32(column))),
            );
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_row_preserves_lane_and_column_order() {
        let pixels = std::array::from_fn::<_, 23, _>(|i| (i * 17071) as u16);
        let starts = [19, 0, 5, 5];
        // SAFETY: the final four pixels start at 19.
        let row = unsafe { template_row(pixels.as_ptr(), starts) };
        for (x, column) in row.iter().enumerate() {
            assert_eq!(column.0, starts.map(|i| f32::from(pixels[i + x])));
        }
    }
}
