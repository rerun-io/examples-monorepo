//! Mean-normalized patches and cached inverse-compositional SE(2) factors.
//!
//! Sampling computes raw taps and gradients, then applies the derivative of the
//! normalization factor. Build `H = JᵀJ` in tap order using rank-one updates,
//! invert the 3x3 factor with guarded pivoted LDLT, then apply it to each stored
//! Jacobian column. The product-rule correction is required for the right warp.
//!
//! Builds write into caller-owned structure-of-arrays storage.
//! Dense Pattern51 templates share a small interpolation grid between gradients.

use nalgebra::Matrix3;

use super::ldlt::ldlt_inverse3;
use super::patterns::Pattern;
use super::se2::AffineCompact2;
use crate::interpolation::U16View;

use super::simd::F32x4;

/// Build four independent patches in `[row][tap][lane]` storage.
/// Each lane follows the scalar oracle's operation order. The pivoted
/// factorization remains scalar because each point can choose different pivots.
///
/// # Panics
/// If data has fewer than `4 * P::SIZE` elements or the factor fewer than `12 * P::SIZE`.
pub(crate) fn build_patch_group<P: Pattern>(
    source: U16View<'_>,
    positions: [[f32; 2]; 4],
    data: &mut [f32],
    jacobian: &mut [f32],
) -> ([f32; 4], [bool; 4]) {
    let data = &mut data[..4 * P::SIZE];
    let jacobian = &mut jacobian[..12 * P::SIZE];
    let mut sum = F32x4::ZERO;
    let mut count = F32x4::ZERO;
    let mut grad_sum = [F32x4::ZERO; 3];
    let row_stride = 4 * P::SIZE;
    let pos_x = F32x4(positions.map(|p| p[0]));
    let pos_y = F32x4(positions.map(|p| p[1]));
    let mut accumulate =
        |tap: usize, [x, y]: [f32; 2], raw: F32x4, gx: F32x4, gy: F32x4, valid: [bool; 4]| {
            let rows = [gx, gy, gx * F32x4::splat(-y) + gy * F32x4::splat(x)];
            raw.store(&mut data[4 * tap..]);
            sum = sum + F32x4::select(valid, raw, F32x4::ZERO);
            count = count + F32x4(valid.map(|ok| if ok { 1.0 } else { 0.0 }));
            for row in 0..3 {
                let values = F32x4::select(valid, rows[row], F32x4::ZERO);
                values.store(&mut jacobian[row * row_stride + 4 * tap..]);
                // A masked tap must leave even a negative-zero accumulator unchanged.
                grad_sum[row] = F32x4::select(valid, grad_sum[row] + values, grad_sum[row]);
            }
        };
    // Pattern51 has unit spacing. Each gradient uses the same interpolated
    // values as its neighbours. Sample the 8x8 box plus a one-pixel halo
    // once instead of interpolating five times at each of the 52 taps.
    if let Some((indices, grid)) =
        P::TEMPLATE_GRID.and_then(|indices| template_grid(source, positions).map(|g| (indices, g)))
    {
        for (tap, &[x, y]) in P::OFFSETS.iter().enumerate() {
            let i = indices[tap];
            let gx = F32x4::splat(0.5) * (grid[i + 1] - grid[i - 1]);
            let gy = F32x4::splat(0.5) * (grid[i + 10] - grid[i - 10]);
            accumulate(tap, [x, y], grid[i], gx, gy, [true; 4]);
        }
    } else {
        for (tap, &[x, y]) in P::OFFSETS.iter().take(P::SIZE).enumerate() {
            let (raw, [gx, gy], valid) =
                sample_group::<true>(source, pos_x + F32x4::splat(x), pos_y + F32x4::splat(y));
            accumulate(tap, [x, y], raw, gx, gy, valid);
        }
    }
    let positive = std::array::from_fn(|lane| sum.0[lane] > 0.0 && count.0[lane] > 0.0);
    let safe_count = F32x4::select(positive, count, F32x4::splat(1.0));
    let safe_sum = F32x4::select(positive, sum, F32x4::splat(1.0));
    let mean = F32x4::select(positive, sum / safe_count, F32x4::ZERO);
    let mean_inv = F32x4::select(positive, count / safe_sum, F32x4::ZERO);
    let mut h = [[F32x4::ZERO; 3]; 3];
    for tap in 0..P::SIZE {
        let raw = F32x4::load(&data[4 * tap..]);
        let valid = raw.0.map(|value| value >= 0.0);
        // Rejected taps already have zero gradients. Zero their intensity
        // once for the product rule, keeping the stored -1 sentinel.
        let intensity = F32x4::select(valid, raw, F32x4::ZERO);
        let mut rows = [F32x4::ZERO; 3];
        for row in 0..3 {
            let slot = &mut jacobian[row * row_stride + 4 * tap..];
            rows[row] = (F32x4::load(slot) - grad_sum[row] * intensity / safe_sum) * mean_inv;
            rows[row].store(slot);
        }
        F32x4::select(valid, raw * mean_inv, raw).store(&mut data[4 * tap..]);
        for col in 0..3 {
            // LDLT reads only the lower triangle.
            for row in col..3 {
                h[row][col] = h[row][col] + rows[col] * rows[row];
            }
        }
    }
    let inverses: [Matrix3<f32>; 4] = std::array::from_fn(|lane| {
        ldlt_inverse3(&Matrix3::from_fn(|row, col| h[row][col].0[lane]))
    });
    let inverse: [[F32x4; 3]; 3] = std::array::from_fn(|row| {
        std::array::from_fn(|col| F32x4(inverses.map(|matrix| matrix[(row, col)])))
    });
    let mut finite = [true; 4];
    for tap in 0..P::SIZE {
        let column: [F32x4; 3] =
            std::array::from_fn(|row| F32x4::load(&jacobian[row * row_stride + 4 * tap..]));
        for row in 0..3 {
            let product = inverse[row][0] * column[0]
                + inverse[row][1] * column[1]
                + inverse[row][2] * column[2];
            product.store(&mut jacobian[row * row_stride + 4 * tap..]);
            for (lane, ok) in finite.iter_mut().enumerate() {
                *ok &= product.0[lane].is_finite();
            }
        }
        for lane in 0..4 {
            finite[lane] &= data[4 * tap + lane].is_finite();
        }
    }
    (
        mean.0,
        std::array::from_fn(|lane| mean.0[lane] > f32::EPSILON && finite[lane]),
    )
}

// The largest coordinate has the coarsest f32 spacing. If adding
// 3.5 is exact there, every smaller half-integer offset is exact too.
// This matters near powers of two where a rounded tap can change weights.
#[inline]
fn interior_axis(p: f32, limit: usize) -> bool {
    p >= 5.5
        && limit <= 1 << 23
        && p + 3.5 < limit as f32 - 3.
        && f64::from(p + 3.5) == f64::from(p) + 3.5
}

#[inline]
fn template_grid(image: U16View<'_>, positions: [[f32; 2]; 4]) -> Option<[F32x4; 100]> {
    if !positions
        .iter()
        .all(|&[x, y]| interior_axis(x, image.width) && interior_axis(y, image.height))
    {
        return None;
    }
    let x = F32x4(positions.map(|p| p[0]));
    let y = F32x4(positions.map(|p| p[1]));
    let (starts, dx, dy, _) = stencil(image, x - F32x4::splat(3.5), y - F32x4::splat(3.5));
    let wx = F32x4::splat(1.) - dx;
    let wy = F32x4::splat(1.) - dy;
    let (a, b, c, d) = (wx * wy, wx * dy, dx * wy, dx * dy);
    let row = |r: usize| {
        let load = |col: usize| {
            let offset = r * image.width + col;
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            // SAFETY: interior_axis bounds the 11x11 footprint. The last
            // four-pixel load starts at column seven of row ten.
            #[allow(unsafe_code)]
            unsafe {
                super::vector::template_row(image.pixels.as_ptr().add(offset), starts)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            std::array::from_fn::<_, 4, _>(|k| {
                F32x4(starts.map(|i| f32::from(image.pixels[i + offset + k])))
            })
        };
        let [p0, p1, p2, p3] = load(0);
        let [p4, p5, p6, p7] = load(4);
        let [_, p8, p9, p10] = load(7);
        [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10]
    };
    let mut grid = [F32x4::ZERO; 100];
    let mut top = row(0);
    for (r, out) in grid.as_chunks_mut::<10>().0.iter_mut().enumerate() {
        let bottom = row(r + 1);
        for i in 0..10 {
            out[i] = a * top[i] + b * bottom[i] + c * top[i + 1] + d * bottom[i + 1];
        }
        top = bottom;
    }
    Some(grid)
}

/// Two-pixel patch border, keeping taps and their gradient stencils inside the image.
pub const PATCH_BORDER: f32 = 2.0;

/// Compact one SIMD lane once per pyramid level. Each KLT iteration then
/// reads consecutive template values and one vector per Jacobian column.
#[derive(Debug, Clone)]
pub(crate) struct LevelPatch {
    data: [f32; super::MAX_PATTERN_SIZE],
    complete: bool,
    columns: [F32x4; super::MAX_PATTERN_SIZE],
}

impl LevelPatch {
    pub const EMPTY: Self = Self {
        data: [0.; super::MAX_PATTERN_SIZE],
        complete: true,
        columns: [F32x4::ZERO; super::MAX_PATTERN_SIZE],
    };

    /// Populate this patch slot in place from a 4-lane SoA group.
    pub fn fill<P: Pattern>(&mut self, data: &[f32], factor: &[f32]) {
        let n = P::SIZE;
        let data = &data[..4 * n - 3];
        let factor = &factor[..12 * n - 3];
        self.complete = true;
        for tap in 0..n {
            self.data[tap] = data[4 * tap];
            self.complete &= self.data[tap] >= 0.;
            self.columns[tap] = F32x4([
                factor[4 * tap],
                factor[4 * (n + tap)],
                factor[4 * (2 * n + tap)],
                0.,
            ]);
        }
        if n < super::MAX_PATTERN_SIZE {
            self.data[n..].fill(0.);
            self.columns[n..].fill(F32x4::ZERO);
        }
    }

    /// Feed each normalized vector straight into the three ordered dot products.
    pub fn step<P: Pattern>(
        &self,
        source: U16View<'_>,
        transform: &AffineCompact2<f32>,
    ) -> Option<[f32; 3]> {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if P::SIZE == super::MAX_PATTERN_SIZE
            && source.width >= 2
            && source.height >= 2
            && source.width.max(source.height) <= 1 << 24
            && source.pixels.len() <= i32::MAX as usize
            && super::vector::available()
        {
            // The extrema of each affine coordinate over the pattern box
            // occur at its corners. Bound them in the same f32 operation order
            // as the vector projection, including the final translation.
            let radius = const {
                let mut r = 0f32;
                let mut i = 0;
                while i < P::SIZE {
                    r = r.max(P::OFFSETS[i][0].abs()).max(P::OFFSETS[i][1].abs());
                    i += 1;
                }
                r
            };
            let inside = |a: f32, b: f32, t: f32, limit: usize| {
                let span = a.abs() * radius + b.abs() * radius;
                t - span >= 2. && t + span < limit as f32 - 3.
            };
            let [a, b, c, d, x, y] = transform.coefficients();
            let mut sum = F32x4::ZERO;
            let emit = |base: usize, r: [f32; 4]| {
                for (i, v) in r.into_iter().enumerate() {
                    sum = sum + self.columns[base + i] * F32x4::splat(v);
                }
            };
            #[allow(unsafe_code)]
            // SAFETY: NEON baseline or AVX2 detected, dense image fits signed offsets, dimensions
            // are exact and all 52 taps are present. Only a fully bounded box
            // can omit lane checks. NaN and infinite extrema fail the bounds.
            let ok = unsafe {
                if self.complete && inside(a, b, x, source.width) && inside(c, d, y, source.height)
                {
                    super::vector::residual::<P, true>(&self.data, source, transform, emit)
                } else {
                    super::vector::residual::<P, false>(&self.data, source, transform, emit)
                }
            };
            return ok.then_some([sum.0[0], sum.0[1], sum.0[2]]);
        }

        let mut residual = [0.; super::MAX_PATTERN_SIZE];
        super::patch_residual_taps::<P>(self, source, transform, &mut residual)
            .then(|| self.increment::<P>(&residual))
    }

    /// Use independent lanes for the three rows to preserve tap order.
    #[inline]
    pub fn increment<P: Pattern>(&self, residual: &[f32]) -> [f32; 3] {
        let mut sum = F32x4::ZERO;
        for (&value, &column) in residual[..P::SIZE].iter().zip(&self.columns) {
            sum = sum + column * F32x4::splat(value);
        }
        [sum.0[0], sum.0[1], sum.0[2]]
    }
}

/// Sample a vector of taps of one point at a time. The sum still visits individual
/// taps in ascending order, so this can serve scalar tracking call sites
/// without changing their arithmetic or needing adjacent points' guesses.
///
/// # Panics
/// If data or residual storage is too short for the pattern.
pub(crate) fn patch_residual_taps<P: Pattern>(
    patch: &LevelPatch,
    source: U16View<'_>,
    transform: &AffineCompact2<f32>,
    residual: &mut [f32],
) -> bool {
    let data = &patch.data;
    let warp = transform.coefficients().map(F32x4::splat);
    let mut sum = 0.0;
    let mut count = 0;
    for base in (0..P::SIZE).step_by(4) {
        let lanes = (P::SIZE - base).min(4);
        let taps: [[f32; 2]; 4] = std::array::from_fn(|lane| {
            if lane < lanes {
                P::OFFSETS[base + lane]
            } else {
                [0.0; 2]
            }
        });
        let x = F32x4(taps.map(|tap| tap[0]));
        let y = F32x4(taps.map(|tap| tap[1]));
        let px = warp[0] * x + warp[1] * y + warp[4];
        let py = warp[2] * x + warp[3] * y + warp[5];
        let (values, _, valid) = sample_group::<false>(source, px, py);
        for lane in 0..lanes {
            residual[base + lane] = values.0[lane];
            if valid[lane] {
                sum += values.0[lane];
                count += 1;
            }
        }
    }
    // At most 52 bounded u16 bilinear values contribute, so this sum is finite.
    // The generic-source residual must still check for floating-point overflow.
    if sum < f32::EPSILON {
        residual[..P::SIZE].fill(0.0);
        return false;
    }
    // Establish the template bounds once, without trailing lane padding.
    let data = &data[..P::SIZE];
    let mut num_residuals = 0;
    for base in (0..P::SIZE).step_by(4) {
        let lanes = (P::SIZE - base).min(4);
        let values = F32x4(std::array::from_fn(|lane| {
            if lane < lanes {
                residual[base + lane]
            } else {
                -1.0
            }
        }));
        let stored = F32x4(std::array::from_fn(|lane| {
            if lane < lanes {
                data[base + lane]
            } else {
                -1.0
            }
        }));
        let normalized = F32x4::splat(count as f32) * values / F32x4::splat(sum) - stored;
        for lane in 0..lanes {
            if values.0[lane] >= 0.0 && stored.0[lane] >= 0.0 {
                residual[base + lane] = normalized.0[lane];
                num_residuals += 1;
            } else {
                residual[base + lane] = 0.0;
            }
        }
    }
    num_residuals > P::SIZE / 2
}

/// Four KLT samples with a two-pixel border. Gather pixels once their whole
/// stencil is in bounds, then keep the scalar bilinear operation order in
/// each SIMD lane. Invalid lanes return -1; callers mask their gradients.
#[inline]
#[allow(unsafe_code)] // Bounds cover the whole bilinear stencil before gathering.
pub(crate) fn sample_group<const GRAD: bool>(
    image: U16View<'_>,
    x: F32x4,
    y: F32x4,
) -> (F32x4, [F32x4; 2], [bool; 4]) {
    if image.width < 4 || image.height < 4 {
        return (F32x4::splat(-1.), [F32x4::ZERO; 2], [false; 4]);
    }
    let (starts, dx, dy, valid) = stencil(image, x, y);
    let ddx = F32x4::splat(1.0) - dx;
    let ddy = F32x4::splat(1.0) - dy;
    let weights = [ddx * ddy, ddx * dy, dx * ddy, dx * dy];
    // Borrow dense pixels once for the whole stencil.
    let pixels = image.pixels;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let rows: [_; 4] = std::array::from_fn(|y| {
        // SAFETY: stencil() provides a full 4x4 window even for rejected lanes.
        unsafe { super::vector::template_row(pixels.as_ptr().add(y * image.width), starts) }
    });
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let pixel = |ox: usize, oy: usize| rows[oy][ox];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let pixel = |ox: usize, oy: usize| {
        F32x4(std::array::from_fn(|lane| {
            let offset = starts[lane] + oy * image.width + ox;
            // SAFETY: each start admits a 4x4 stencil in the dense image,
            // including the fallback stencil for rejected lanes.
            f32::from(unsafe { *pixels.get_unchecked(offset) })
        }))
    };
    let interpolate =
        |a, b, c, d| weights[0] * a + weights[1] * b + weights[2] * c + weights[3] * d;
    let p00 = pixel(1, 1);
    let p01 = pixel(1, 2);
    let p10 = pixel(2, 1);
    let p11 = pixel(2, 2);
    let value = F32x4::select(valid, interpolate(p00, p01, p10, p11), F32x4::splat(-1.0));
    let gradients = if GRAD {
        let mx = interpolate(pixel(0, 1), pixel(0, 2), p00, p01);
        let px = interpolate(p10, p11, pixel(3, 1), pixel(3, 2));
        let my = interpolate(pixel(1, 0), p00, pixel(2, 0), p10);
        let py = interpolate(p01, pixel(1, 3), p11, pixel(2, 3));
        [F32x4::splat(0.5) * (px - mx), F32x4::splat(0.5) * (py - my)]
    } else {
        [F32x4::ZERO; 2]
    };
    (value, gradients, valid)
}

#[inline]
#[allow(unsafe_code)]
fn stencil(image: U16View<'_>, x: F32x4, y: F32x4) -> ([usize; 4], F32x4, F32x4, [bool; 4]) {
    // In a normal frame all indices fit in i32 and dimensions are exact
    // f32s. Test the four centres together and convert coordinates once.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if image.width.max(image.height) <= 1 << 24 && image.pixels.len() <= i32::MAX as usize {
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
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
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            // SAFETY: NEON is baseline. Each vector spans exactly four lanes.
            unsafe {
                let axis = |p: F32x4, limit: usize| {
                    let v = vld1q_f32(p.0.as_ptr());
                    let valid = vandq_u32(
                        vcgeq_f32(v, vdupq_n_f32(2.)),
                        vcltq_f32(v, vdupq_n_f32(limit as f32 - 3.)),
                    );
                    let i = vcvtq_u32_f32(v);
                    (i, vsubq_f32(v, vcvtq_f32_u32(i)), valid)
                };
                let (ix, dx, mx) = axis(x, image.width);
                let (iy, dy, my) = axis(y, image.height);
                let mask = vandq_u32(mx, my);
                let indices = vaddq_u32(ix, vmulq_n_u32(iy, image.width as u32));
                let starts = vandq_u32(
                    mask,
                    vsubq_u32(indices, vdupq_n_u32(image.width as u32 + 1)),
                );
                let mut offsets = [0; 4];
                let mut flags = [0; 4];
                let mut delta = [F32x4::ZERO; 2];
                vst1q_u32(offsets.as_mut_ptr(), starts);
                vst1q_u32(flags.as_mut_ptr(), mask);
                vst1q_f32(delta[0].0.as_mut_ptr(), dx);
                vst1q_f32(delta[1].0.as_mut_ptr(), dy);
                return (
                    offsets.map(|v| v as usize),
                    delta[0],
                    delta[1],
                    flags.map(|v| v != 0),
                );
            }
        }
    }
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

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod tests {
    use super::super::{oracle::patch_residual, vector, Pattern51, Pattern52};
    use super::*;

    #[test]
    fn vector_residual_matches_scalar_bits() {
        if !vector::available() {
            return;
        }
        let pixels: Vec<_> = (0..79 * 61).map(|i| (i * 29173) as u16).collect();
        for pixels in [&pixels[..], &[0; 79 * 61][..]] {
            let image = U16View {
                width: 79,
                height: 61,
                pixels,
            };
            compare::<Pattern51>(image);
            compare::<Pattern52>(image);
        }
    }

    #[allow(unsafe_code)]
    fn compare<P: Pattern>(image: U16View<'_>) {
        let data = std::array::from_fn::<_, 52, _>(|i| i as f32 / 25.);
        for translation in [
            [38.71, 29.13],
            [2., 2.],
            [2.0001, 32.],
            [76., 31.],
            [40., 58.],
            [31., -100.],
            [f32::MAX, 32.],
            [32., f32::INFINITY],
            [f32::NAN, 25.],
        ] {
            let warp = AffineCompact2 {
                linear: [[0.93, 0.17], [-0.21, 1.02]],
                translation,
            };
            for missing in [0, 25, 26, 52] {
                let mut template = data;
                template[..missing].fill(-1.);
                let mut expected = [1.; 52];
                let ok = patch_residual::<P, _>(&template, 1, &image, &warp, &mut expected);
                let patch = LevelPatch {
                    data: template,
                    complete: missing == 0,
                    columns: std::array::from_fn(|i| {
                        F32x4([i as f32, 1., (i as f32 - 17.) * 0.25, 0.])
                    }),
                };
                assert_eq!(
                    patch.step::<P>(image, &warp).map(|v| v.map(f32::to_bits)),
                    ok.then(|| patch.increment::<P>(&expected).map(f32::to_bits))
                );
                let mut actual = [f32::NAN; 52];
                // SAFETY: dense 79x61 image, full buffers and baseline NEON or detected AVX2.
                let result = unsafe {
                    vector::residual::<P, false>(&template, image, &warp, |base, r| {
                        actual[base..base + 4].copy_from_slice(&r)
                    })
                };
                assert_eq!(result, ok);
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                if translation == [38.71, 29.13] && missing == 0 {
                    actual.fill(f32::NAN);
                    // SAFETY: same buffers, complete template and all taps within 12 px of centre.
                    let result = unsafe {
                        vector::residual::<P, true>(&template, image, &warp, |base, r| {
                            actual[base..base + 4].copy_from_slice(&r)
                        })
                    };
                    assert_eq!(result, ok);
                    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                }
            }
        }
    }

    /// Sweep translations across all four `inside()` boundaries (just inside, on the edge,
    /// and just outside) and verify the interior unchecked path matches the checked path bit-for-bit.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    #[allow(unsafe_code)]
    fn vector_interior_matches_checked_across_boundary_sweep() {
        use super::super::{vector, Pattern51, Pattern52};
        if !vector::available() {
            return;
        }
        fn check_pattern<P: Pattern>() {
            let (w, h) = (79usize, 61usize);
            let pixels: Vec<u16> = (0..w * h)
                .map(|i| (((i * 197 + 41) % 251) as u16) << 8)
                .collect();
            let img = kornia_image::Image::new([w, h].into(), pixels).unwrap();
            let image = U16View::new(&img);
            let data: [f32; 52] = std::array::from_fn(|i| 0.4 + (i as f32) * 0.03);
            let patch = LevelPatch {
                data,
                complete: true,
                columns: std::array::from_fn(|i| {
                    F32x4([i as f32 * 0.1, 1.0, (i as f32 - 20.0) * 0.25, 0.0])
                }),
            };
            let radius = P::OFFSETS
                .iter()
                .fold(0.0f32, |r, [x, y]| r.max(x.abs()).max(y.abs()));
            for linear in [
                [[1.0f32, 0.0], [0.0, 1.0]],
                [[0.93f32, 0.17], [-0.21, 1.02]],
            ] {
                let span_x = linear[0][0].abs() * radius + linear[0][1].abs() * radius;
                let span_y = linear[1][0].abs() * radius + linear[1][1].abs() * radius;
                let lo_x = 2.0 + span_x;
                let hi_x = w as f32 - 3.0 - span_x;
                let lo_y = 2.0 + span_y;
                let hi_y = h as f32 - 3.0 - span_y;
                let mid_x = 0.5 * (lo_x + hi_x);
                let mid_y = 0.5 * (lo_y + hi_y);
                let eps = [-1e-3f32, -1e-6, 0.0, 1e-6, 1e-3];
                let mut candidates = Vec::new();
                for d in eps {
                    candidates.push([lo_x + d, mid_y]);
                    candidates.push([hi_x + d, mid_y]);
                    candidates.push([mid_x, lo_y + d]);
                    candidates.push([mid_x, hi_y + d]);
                    candidates.push([lo_x + d, lo_y + d]);
                    candidates.push([hi_x + d, hi_y + d]);
                }
                let mut saw_interior = 0usize;
                let mut saw_checked = 0usize;
                for translation in candidates {
                    let warp = AffineCompact2 {
                        linear,
                        translation,
                    };
                    let mut expected = [0.0f32; 52];
                    let ok = patch_residual::<P, _>(&data, 1, &image, &warp, &mut expected);
                    assert_eq!(
                        patch.step::<P>(image, &warp).map(|v| v.map(f32::to_bits)),
                        ok.then(|| patch.increment::<P>(&expected).map(f32::to_bits))
                    );
                    let is_interior = translation[0] - span_x >= 2.0
                        && translation[0] + span_x < w as f32 - 3.0
                        && translation[1] - span_y >= 2.0
                        && translation[1] + span_y < h as f32 - 3.0;
                    if is_interior {
                        saw_interior += 1;
                        let mut actual_int = [f32::NAN; 52];
                        let mut actual_chk = [f32::NAN; 52];
                        // SAFETY: dense 79×61 image, complete template, and `is_interior` verified.
                        let ok_int = unsafe {
                            vector::residual::<P, true>(&data, image, &warp, |base, r| {
                                actual_int[base..base + 4].copy_from_slice(&r)
                            })
                        };
                        // SAFETY: dense 79×61 image and full 52-tap template.
                        let ok_chk = unsafe {
                            vector::residual::<P, false>(&data, image, &warp, |base, r| {
                                actual_chk[base..base + 4].copy_from_slice(&r)
                            })
                        };
                        assert_eq!(ok_int, ok_chk);
                        assert_eq!(ok_int, ok);
                        assert_eq!(actual_int.map(f32::to_bits), actual_chk.map(f32::to_bits));
                    } else {
                        saw_checked += 1;
                    }
                }
                assert!(saw_interior > 0 && saw_checked > 0);
            }
        }
        check_pattern::<Pattern51>();
        check_pattern::<Pattern52>();
    }
}
