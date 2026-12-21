//! Eight warped taps per gather pair. Each 32-bit read holds adjacent u16 pixels.
#![allow(unsafe_code)]
use super::{simd::F32x4, AffineCompact2f, Pattern};
use crate::interpolation::U16View;
use core::arch::x86_64::*;
#[inline]
pub(super) fn available() -> bool {
    matches!(
        kornia_staging_algebra::linalg::simd::simd_tier(),
        kornia_staging_algebra::linalg::simd::SimdTier::Avx2
            | kornia_staging_algebra::linalg::simd::SimdTier::Avx512
    )
}

const TAPS: usize = super::MAX_PATTERN_SIZE;
const TAIL_BASE: usize = TAPS - 8;
const MIN_USED_TAPS: u32 = (TAPS / 2) as u32;

/// Compute normalized patch residuals using AVX2 gathers, emitting 4-tap chunks in tap order.
///
/// All sealed patterns have `MAX_PATTERN_SIZE` (52) taps. The final vector overlaps by four;
/// reductions visit each tap exactly once, in original order.
///
/// # Safety
/// - The CPU must support AVX2.
/// - `data.len() >= MAX_PATTERN_SIZE`.
/// - `image.width >= 2`, `image.height >= 2`, `image.width.max(image.height) <= 1 << 24`, and
///   `image.pixels.len() >= image.width * image.height` with `image.pixels.len() <= i32::MAX as usize`.
/// - When `INTERIOR` is `true`, every warped tap `(px, py)` must satisfy
///   `2.0 <= px < image.width as f32 - 3.0` and `2.0 <= py < image.height as f32 - 3.0`, and
///   every template entry in `data[..MAX_PATTERN_SIZE]` must be `>= 0.0`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn residual<P: Pattern, const INTERIOR: bool>(
    data: &[f32],
    image: U16View<'_>,
    transform: &AffineCompact2f,
    mut emit: impl FnMut(usize, [f32; 4]),
) -> bool {
    const { assert!(P::SIZE == TAPS) };
    debug_assert!(data.len() >= TAPS);
    debug_assert!(image.width >= 2 && image.height >= 2);
    debug_assert!(image.width.max(image.height) <= 1 << 24);
    debug_assert!(image.pixels.len() >= image.width * image.height);
    debug_assert!(image.pixels.len() <= i32::MAX as usize);
    let axes = &const { super::simd::axes::<P>() };
    let warp = transform.coefficients().map(|v| _mm256_set1_ps(v));
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.);
    let two = _mm256_set1_ps(2.);
    let limit_x = _mm256_set1_ps(image.width as f32 - 3.);
    let limit_y = _mm256_set1_ps(image.height as f32 - 3.);
    let pitch = _mm256_set1_epi32(image.width as i32);
    let mut values = [zero; 7];
    let mut masks = [zero; 7];
    let mut count = 0;
    let mut sum = 0.;
    let starts = [0, 8, 16, 24, 32, 40, TAIL_BASE];
    // Keep the overlapping tail out of the six full blocks. Constant
    // offsets let the CPU issue later gathers during the ordered sum.
    let mut sample = |block: usize| {
        let base = starts[block];
        // SAFETY: each eight-tap window ends at or before tap TAPS.
        let (x, y) = unsafe {
            (
                _mm256_loadu_ps(axes[0].as_ptr().add(base)),
                _mm256_loadu_ps(axes[1].as_ptr().add(base)),
            )
        };
        let project =
            |a, b, t| _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a, x), _mm256_mul_ps(b, y)), t);
        let px = project(warp[0], warp[1], warp[4]);
        let py = project(warp[2], warp[3], warp[5]);
        let inside = |p, limit| {
            _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(p, two),
                _mm256_cmp_ps::<_CMP_LT_OQ>(p, limit),
            )
        };
        let valid = if INTERIOR {
            _mm256_castsi256_ps(_mm256_set1_epi32(-1))
        } else {
            _mm256_and_ps(inside(px, limit_x), inside(py, limit_y))
        };
        masks[block] = valid;
        let lanes = if base == TAIL_BASE { 0xf0 } else { 0xff };
        count += (_mm256_movemask_ps(valid) & lanes).count_ones();
        let ix = _mm256_cvttps_epi32(px);
        let iy = _mm256_cvttps_epi32(py);
        let index = _mm256_and_si256(
            _mm256_castps_si256(valid),
            _mm256_add_epi32(ix, _mm256_mullo_epi32(iy, pitch)),
        );
        let dx = _mm256_sub_ps(px, _mm256_cvtepi32_ps(ix));
        let dy = _mm256_sub_ps(py, _mm256_cvtepi32_ps(iy));
        let wx = _mm256_sub_ps(one, dx);
        let wy = _mm256_sub_ps(one, dy);
        let pair = |offset| {
            // SAFETY: exact dimensions (<=2^24), image length <= i32::MAX.
            // Invalid lanes read index 0. Both rows have at least two pixels
            // from every valid index due to the two-pixel border.
            let packed =
                unsafe { _mm256_i32gather_epi32::<2>(image.pixels.as_ptr().cast(), offset) };
            (
                _mm256_cvtepi32_ps(_mm256_and_si256(packed, _mm256_set1_epi32(65535))),
                _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(packed)),
            )
        };
        let (a, c) = pair(index);
        let (b, d) = pair(_mm256_add_epi32(index, pitch));
        let term = |u, v, p| _mm256_mul_ps(_mm256_mul_ps(u, v), p);
        let top = _mm256_add_ps(term(wx, wy, a), term(wx, dy, b));
        let value = _mm256_add_ps(_mm256_add_ps(top, term(dx, wy, c)), term(dx, dy, d));
        let raw = _mm256_and_ps(valid, value);
        values[block] = raw;
        // Start the ordered sum while later gathers are still in flight.
        // SAFETY: the register holds exactly eight f32 lanes.
        let lanes = unsafe { core::mem::transmute::<__m256, [f32; 8]>(raw) };
        if base != TAIL_BASE {
            for &v in &lanes[..4] {
                sum += v;
            }
        }
        for &v in &lanes[4..] {
            sum += v;
        }
    };
    sample(0);
    sample(1);
    sample(2);
    sample(3);
    sample(4);
    sample(5);
    sample(6);
    if sum < f32::EPSILON {
        for i in (0..TAPS).step_by(4) {
            emit(i, [0.; 4]);
        }
        return false;
    }
    let mut used = 0;
    let mut normalize = |block: usize| {
        let base = starts[block];
        // SAFETY: caller checked data.len() >= TAPS, base + 8 <= TAPS.
        let stored = unsafe { _mm256_loadu_ps(data.as_ptr().add(base)) };
        let raw = values[block];
        let norm = _mm256_sub_ps(
            _mm256_div_ps(
                _mm256_mul_ps(_mm256_set1_ps(count as f32), raw),
                _mm256_set1_ps(sum),
            ),
            stored,
        );
        let valid = if INTERIOR {
            masks[block]
        } else {
            _mm256_and_ps(masks[block], _mm256_cmp_ps::<_CMP_GE_OQ>(stored, zero))
        };
        used +=
            (_mm256_movemask_ps(valid) & if base == TAIL_BASE { 0xf0 } else { 0xff }).count_ones();
        // SAFETY: the register holds two blocks of four f32 lanes.
        let [lo, hi] =
            unsafe { core::mem::transmute::<__m256, [[f32; 4]; 2]>(_mm256_and_ps(valid, norm)) };
        if base != TAIL_BASE {
            emit(base, lo);
        }
        emit(base + 4, hi);
    };
    normalize(0);
    normalize(1);
    normalize(2);
    normalize(3);
    normalize(4);
    normalize(5);
    normalize(6);
    used > MIN_USED_TAPS
}

/// Load four consecutive `u16` pixels at each of four `starts` and transpose into 4×`F32x4`.
///
/// # Safety
/// For every `s` in `starts`, `pixels.add(s)..pixels.add(s + 4)` must be valid for reads.
// Four independent points. SSE2 is baseline even without AVX2.
#[inline]
pub(super) unsafe fn template_row(pixels: *const u16, starts: [usize; 4]) -> [F32x4; 4] {
    // SAFETY: each start admits four consecutive u16 pixels. Unpack
    // the 4x4 tile before zero extension to keep point order.
    unsafe {
        let [a, b, c, d] = starts.map(|i| _mm_loadl_epi64(pixels.add(i).cast()));
        let ab = _mm_unpacklo_epi16(a, b);
        let cd = _mm_unpacklo_epi16(c, d);
        let left = _mm_unpacklo_epi32(ab, cd);
        let right = _mm_unpackhi_epi32(ab, cd);
        let zero = _mm_setzero_si128();
        [
            _mm_unpacklo_epi16(left, zero),
            _mm_unpackhi_epi16(left, zero),
            _mm_unpacklo_epi16(right, zero),
            _mm_unpackhi_epi16(right, zero),
        ]
        .map(|column| {
            F32x4(core::mem::transmute::<__m128, [f32; 4]>(_mm_cvtepi32_ps(
                column,
            )))
        })
    }
}

/// Compute 4-lane bilinear stencil start offsets, fractional weights, and bounds mask using SSE2.
#[inline]
pub(super) fn stencil(
    image: U16View<'_>,
    x: F32x4,
    y: F32x4,
) -> ([usize; 4], F32x4, F32x4, [bool; 4]) {
    if image.width.max(image.height) <= 1 << 24 && image.pixels.len() <= i32::MAX as usize {
        // SAFETY: SSE2 is baseline. Every load and store spans four lanes.
        unsafe {
            let axis = |p: F32x4, limit: usize| {
                let v = _mm_loadu_ps(p.0.as_ptr());
                let valid = _mm_and_ps(
                    _mm_cmpge_ps(v, _mm_set1_ps(2.)),
                    _mm_cmplt_ps(v, _mm_set1_ps(limit as f32 - 3.)),
                );
                let i = _mm_cvttps_epi32(v);
                let mut indices = [0i32; 4];
                let mut delta = F32x4::ZERO;
                _mm_storeu_si128(indices.as_mut_ptr().cast(), i);
                _mm_storeu_ps(delta.0.as_mut_ptr(), _mm_sub_ps(v, _mm_cvtepi32_ps(i)));
                (indices, delta, _mm_movemask_ps(valid))
            };
            let (ix, dx, mx) = axis(x, image.width);
            let (iy, dy, my) = axis(y, image.height);
            let valid = std::array::from_fn(|lane| mx & my & (1 << lane) != 0);
            let starts = std::array::from_fn(|lane| {
                if valid[lane] {
                    (iy[lane] as usize - 1) * image.width + ix[lane] as usize - 1
                } else {
                    0
                }
            });
            return (starts, dx, dy, valid);
        }
    }
    super::scalar::stencil(image, x, y)
}
