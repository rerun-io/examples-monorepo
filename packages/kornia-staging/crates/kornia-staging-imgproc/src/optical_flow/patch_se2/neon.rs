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
unsafe fn pairs(pixels: *const u16, offsets: [usize; 4]) -> [float32x4_t; 2] {
    // SAFETY: caller guarantees two readable pixels per offset.
    unsafe {
        let words = offsets.map(|i| pixels.add(i).cast::<u32>().read_unaligned());
        let packed = vld1q_u32(words.as_ptr());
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
    out: &mut [f32],
) -> bool {
    let [a, b, c, d, x, y] = transform.coefficients();
    let mut sum = 0.;
    // SAFETY: baseline NEON. Each of the 13 blocks has four offsets, template
    // values and output slots. The caller bounds the image and interior box.
    unsafe {
        let one = vdupq_n_f32(1.);
        let zero = vdupq_n_f32(0.);
        let mut counts = vdupq_n_u32(0);
        for block in 0..13 {
            let base = 4 * block;
            let taps = vld2q_f32(P::OFFSETS.as_ptr().add(base).cast());
            let project = |u, v, t| {
                vaddq_f32(
                    vaddq_f32(vmulq_n_f32(taps.0, u), vmulq_n_f32(taps.1, v)),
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
            let index = vaddq_u32(
                vcvtq_u32_f32(px),
                vmulq_n_u32(vcvtq_u32_f32(py), image.width as u32),
            );
            let mut offsets = [0; 4];
            vst1q_u32(offsets.as_mut_ptr(), vandq_u32(index, mask));
            let offsets = offsets.map(|i| i as usize);
            let pixels = image.pixels.as_ptr();
            let [p00, p10] = pairs(pixels, offsets);
            let [p01, p11] = pairs(pixels.add(image.width), offsets);
            let dx = vsubq_f32(px, vrndmq_f32(px));
            let dy = vsubq_f32(py, vrndmq_f32(py));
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
            out[..52].fill(0.);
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
            vst1q_f32(dst, residual);
        }
        INTERIOR || vaddvq_u32(used) > 26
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
