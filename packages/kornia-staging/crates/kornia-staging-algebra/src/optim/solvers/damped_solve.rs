//! One scaled dense damped normal-equation solve.
use crate::Scalar;
use nalgebra::{DMatrix, DVector};
use std::cell::RefCell;

#[derive(Default)]
struct DampedSolveScratch {
    lower: Vec<f64>,
    scales: Vec<f64>,
    rhs: Vec<f64>,
}

thread_local! {
    static DAMPED_SCRATCH: RefCell<DampedSolveScratch> = RefCell::new(DampedSolveScratch::default());
}

/// A damped solve refused its inputs or could not produce a finite increment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DampedSolveError {
    /// The normal matrix is empty or its dimensions disagree with the vectors.
    #[error("damped solve needs a nonempty square matrix and matching vectors")]
    ShapeMismatch,
    /// The solved increment is nonfinite or the factorization is singular.
    #[error("damped solve did not produce a finite increment")]
    NonFinite,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn sub_rank4_simd(dst: *mut f64, s4: [*const f64; 4], l4: [f64; 4], rem: usize) -> usize {
    use crate::linalg::simd::{F64x2, F64x4};
    let vl4 = [
        F64x4::splat(l4[0]),
        F64x4::splat(l4[1]),
        F64x4::splat(l4[2]),
        F64x4::splat(l4[3]),
    ];
    let mut i = 0usize;
    while i + 8 <= rem {
        let (mut d0, mut d1) = (F64x4::load(dst.add(i)), F64x4::load(dst.add(i + 4)));
        for t in 0..4 {
            d0 = F64x4::load(s4[t].add(i)).mul_sub(vl4[t], d0);
            d1 = F64x4::load(s4[t].add(i + 4)).mul_sub(vl4[t], d1);
        }
        d0.store(dst.add(i));
        d1.store(dst.add(i + 4));
        i += 8;
    }
    if i + 4 <= rem {
        let mut d = F64x4::load(dst.add(i));
        for t in 0..4 {
            d = F64x4::load(s4[t].add(i)).mul_sub(vl4[t], d);
        }
        d.store(dst.add(i));
        i += 4;
    }
    if i + 2 <= rem {
        let mut d = F64x2::load(dst.add(i));
        for t in 0..4 {
            d = F64x2::load(s4[t].add(i)).mul_sub(F64x2::splat(l4[t]), d);
        }
        d.store(dst.add(i));
        i += 2;
    }
    i
}

/// Apply all prior pivot columns `0..j` to the four-column Cholesky panel `j..j+4`.
/// The first few lanes above the diagonal are scratch; each live entry preserves the
/// k-ordered sequence of separate products and subtractions.
///
/// # Safety
/// - The CPU must support AVX-512F.
/// - `a` must point to a writable column-major `n × n` `f64` matrix with `j + 4 <= n`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f")]
unsafe fn update_panel(a: *mut f64, n: usize, j: usize) {
    debug_assert!(j + 4 <= n);
    // Size the last tile to the live vectors. In the final panels most
    // of the work is in the pivot loop, even for a single live vector.
    let mut row = j;
    while row + 24 <= n {
        update_tile::<3>(a, n, j, row);
        row += 24;
    }
    match n - row {
        0 => {}
        1..=8 => update_tile::<1>(a, n, j, row),
        9..=16 => update_tile::<2>(a, n, j, row),
        _ => update_tile::<3>(a, n, j, row),
    }
}

/// Update `V` AVX-512 row vectors (`8 * V` rows starting at `row`) of panel `j..j+4`.
///
/// # Safety
/// - The CPU must support AVX-512F.
/// - `a` must point to a writable column-major `n × n` `f64` matrix with `j + 4 <= n` and `row <= n`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn update_tile<const V: usize>(a: *mut f64, n: usize, j: usize, row: usize) {
    use std::arch::x86_64::*;
    debug_assert!(j + 4 <= n && row <= n && V > 0);
    let mut acc = [[_mm512_setzero_pd(); V]; 4];
    let masks: [u8; V] =
        std::array::from_fn(|i| ((1u16 << n.saturating_sub(row + i * 8).min(8)) - 1) as u8);
    for (t, col) in acc.iter_mut().enumerate() {
        for (i, v) in col.iter_mut().enumerate() {
            *v = _mm512_maskz_loadu_pd(masks[i], a.add((j + t) * n + row).wrapping_add(i * 8));
        }
    }
    for k in 0..j {
        let src = a.add(k * n);
        let x: [_; V] = std::array::from_fn(|i| {
            _mm512_maskz_loadu_pd(masks[i], src.add(row).wrapping_add(i * 8))
        });
        for (t, col) in acc.iter_mut().enumerate() {
            let c = _mm512_set1_pd(*src.add(j + t));
            for (v, x) in col.iter_mut().zip(x) {
                *v = _mm512_sub_pd(*v, _mm512_mul_pd(c, x));
            }
        }
    }
    for (t, col) in acc.iter().enumerate() {
        for (i, &v) in col.iter().enumerate() {
            _mm512_mask_storeu_pd(a.add((j + t) * n + row).wrapping_add(i * 8), masks[i], v);
        }
    }
}

/// Apply all prior pivot columns `0..j` to the four-column Cholesky panel `j..j+4` using NEON.
///
/// # Safety
/// - The CPU must support NEON.
/// - `a` must point to a writable column-major `n × n` `f64` matrix with `j + 4 <= n`.
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn update_panel(a: *mut f64, n: usize, j: usize) {
    use std::arch::aarch64::*;
    debug_assert!(j + 4 <= n);
    // Share each pivot across four columns. Eight rows keep 16 independent
    // accumulators in registers without changing the subtraction order.
    let cols: [_; 4] = std::array::from_fn(|t| a.add((j + t) * n));
    // Align the last tile with the bottom of the matrix. Lanes above
    // the diagonal are scratch. Only j=4 can lack enough leading space.
    let mut row = j.saturating_sub(j.wrapping_sub(n) & 7);
    while row + 8 <= n {
        let mut acc =
            cols.map(|col| std::array::from_fn::<_, 4, _>(|i| vld1q_f64(col.add(row + 2 * i))));
        for k in 0..j {
            let src = a.add(k * n);
            let x: [_; 4] = std::array::from_fn(|i| vld1q_f64(src.add(row + 2 * i)));
            for (t, col) in acc.iter_mut().enumerate() {
                let c = vdupq_n_f64(*src.add(j + t));
                for (v, x) in col.iter_mut().zip(x) {
                    *v = vsubq_f64(*v, vmulq_f64(c, x));
                }
            }
        }
        for (col, values) in cols.into_iter().zip(acc) {
            for (i, v) in values.into_iter().enumerate() {
                vst1q_f64(col.add(row + 2 * i), v);
            }
        }
        row += 8;
    }
    for k in 0..j {
        let src = a.add(k * n);
        for (t, col) in cols.iter().enumerate() {
            let c = *src.add(j + t);
            for i in row..n {
                *col.add(i) -= c * *src.add(i);
            }
        }
    }
}

#[allow(unsafe_code)]
#[inline(always)]
fn cholesky_solve_body<const USE_SIMD: bool>(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    assert!(a.len() >= n * n && rhs.len() >= n);
    let (ap, rp) = (a.as_mut_ptr(), rhs.as_mut_ptr());
    // SAFETY: bounds `n * n` and `n` are asserted above; all offsets stay in `0..n*n` / `0..n`.
    unsafe {
        #[allow(unused_mut)]
        let mut first_pivot = 0;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let panels = USE_SIMD
            && n >= 32
            && matches!(
                crate::linalg::simd::simd_tier(),
                crate::linalg::simd::SimdTier::Avx512 | crate::linalg::simd::SimdTier::Neon
            );
        for j in 0..n {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if panels && j % 4 == 0 && j > 0 {
                first_pivot = 0;
                if j + 4 <= n {
                    // SAFETY: NEON or detected AVX-512F, n >= 32, j..j+4 in range.
                    update_panel(ap, n, j);
                    first_pivot = j;
                }
            }
            let col_j = j * n;
            let mut diag = *ap.add(col_j + j);
            for k in first_pivot..j {
                let l_jk = *ap.add(k * n + j);
                diag -= l_jk * l_jk;
            }
            if !diag.is_finite() || diag <= 1e-10 {
                return false;
            }
            let l_jj = diag.sqrt();
            *ap.add(col_j + j) = l_jj;
            let inv_l_jj = 1.0 / l_jj;
            let (rem, dst) = (n - (j + 1), ap.add(col_j + j + 1));
            let mut k = first_pivot;
            while k + 4 <= j {
                let l4 = std::array::from_fn::<_, 4, _>(|t| *ap.add((k + t) * n + j));
                let s4 =
                    std::array::from_fn::<_, 4, _>(|t| ap.add((k + t) * n + j + 1).cast_const());
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                let mut i = if USE_SIMD {
                    sub_rank4_simd(dst, s4, l4, rem)
                } else {
                    0
                };
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                let mut i = 0usize;
                while i < rem {
                    let mut d = *dst.add(i);
                    for t in 0..4 {
                        d -= *s4[t].add(i) * l4[t];
                    }
                    *dst.add(i) = d;
                    i += 1;
                }
                k += 4;
            }
            while k < j {
                let (l_jk, sk) = (*ap.add(k * n + j), ap.add(k * n + j + 1));
                for i in 0..rem {
                    *dst.add(i) -= *sk.add(i) * l_jk;
                }
                k += 1;
            }
            for i in 0..rem {
                *dst.add(i) *= inv_l_jj;
            }
        }
        for j in 0..n {
            let yj = *rp.add(j) / *ap.add(j * n + j);
            *rp.add(j) = yj;
            let (col, r_dst) = (ap.add(j * n + j + 1), rp.add(j + 1));
            for i in 0..n - (j + 1) {
                *r_dst.add(i) -= *col.add(i) * yj;
            }
        }
        for j in (0..n).rev() {
            let mut sum = *rp.add(j);
            let (col, r_src) = (ap.add(j * n + j + 1), rp.add(j + 1));
            for i in 0..n - (j + 1) {
                sum -= *col.add(i) * *r_src.add(i);
            }
            *rp.add(j) = sum / *ap.add(j * n + j);
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn cholesky_solve_x86(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    cholesky_solve_body::<true>(a, rhs, n)
}

/// Factor and solve an `n × n` symmetric positive-definite system in place using NEON.
///
/// # Safety
/// - The CPU must support NEON.
/// - `a.len() >= n * n` and `rhs.len() >= n`.
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn cholesky_solve_neon(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    debug_assert!(a.len() >= n * n && rhs.len() >= n);
    cholesky_solve_body::<true>(a, rhs, n)
}

#[inline]
fn cholesky_solve_in_place(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    use crate::linalg::simd::{simd_tier, SimdTier};
    #[allow(unsafe_code)]
    match simd_tier() {
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2 | SimdTier::Avx512 if n > 16 => {
            // SAFETY: active SIMD tier guarantees AVX2 support.
            unsafe { cholesky_solve_x86(a, rhs, n) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => {
            // SAFETY: active SIMD tier guarantees NEON support.
            unsafe { cholesky_solve_neon(a, rhs, n) }
        }
        _ => cholesky_solve_body::<false>(a, rhs, n),
    }
}

#[inline]
fn damped_diag<S: Scalar>(h_ii: S, lambda: S, min_lambda: S) -> f64 {
    let d = h_ii * lambda;
    // Comparison rather than max() retains a NaN on the left.
    h_ii.to_f64() + (if d < min_lambda { min_lambda } else { d }).to_f64()
}

#[inline]
fn inv_scale(diag: f64) -> f64 {
    let s = diag.abs().sqrt();
    if s > 0.0 {
        s
    } else {
        1.0
    }
}

fn with_cholesky_scratch(
    size: usize,
    f: impl FnOnce(&mut [f64], &mut [f64], &mut [f64]) -> bool,
) -> bool {
    let nn = size * size;
    if size <= 16 {
        let (mut lower, mut scales, mut rhs) = ([0.0f64; 256], [1.0f64; 16], [0.0f64; 16]);
        f(&mut lower[..nn], &mut scales[..size], &mut rhs[..size])
    } else {
        DAMPED_SCRATCH.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            sc.lower.resize(sc.lower.len().max(nn), 0.0);
            sc.scales.resize(sc.scales.len().max(size), 1.0);
            sc.rhs.resize(sc.rhs.len().max(size), 0.0);
            f(
                &mut sc.lower[..nn],
                &mut sc.scales[..size],
                &mut sc.rhs[..size],
            )
        })
    }
}

#[inline(always)]
fn scale_lower_tail<S: Scalar>(
    h: &[S],
    n: usize,
    col: usize,
    start_row: usize,
    inv_col: f64,
    scales: &[f64],
    lower: &mut [f64],
) {
    let col_off = col * n;
    for row in start_row..n {
        let sym = 0.5 * (h[col_off + row].to_f64() + h[row * n + col].to_f64());
        lower[col_off + row] = sym * inv_col / scales[row];
    }
}

/// Symmetrize and diagonally scale the strict lower triangle of `h` into `lower` using AVX-512.
/// Reads both triangles because fixed poses can have zeroed rows with nonzero columns,
/// scaling eight rows per divide while preserving scalar rounding order.
///
/// # Safety
/// - The CPU must support AVX2 and AVX-512F.
/// - With `n = scales.len()`, `h.len() >= n * n`, `lower.len() >= n * n`, and `7 * n <= i32::MAX`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn scale_lower_f32(h: &[f32], scales: &[f64], lower: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = scales.len();
    debug_assert!(h.len() >= n * n && lower.len() >= n * n);
    debug_assert!(n <= (i32::MAX as usize) / 7);
    let h_ptr = h.as_ptr();
    let stride = _mm256_mullo_epi32(
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        _mm256_set1_epi32(n as i32),
    );
    for col in 0..n {
        let inv = 1.0 / scales[col];
        let mut row = col + 1;
        while row + 8 <= n {
            let a = _mm512_cvtps_pd(_mm256_loadu_ps(h_ptr.add(col * n + row)));
            let b = _mm512_cvtps_pd(_mm256_i32gather_ps::<4>(h_ptr.add(row * n + col), stride));
            let sym = _mm512_mul_pd(_mm512_add_pd(a, b), _mm512_set1_pd(0.5));
            let x = _mm512_div_pd(
                _mm512_mul_pd(sym, _mm512_set1_pd(inv)),
                _mm512_loadu_pd(scales.as_ptr().add(row)),
            );
            _mm512_storeu_pd(lower.as_mut_ptr().add(col * n + row), x);
            row += 8;
        }
        scale_lower_tail(h, n, col, row, inv, scales, lower);
    }
}

/// Symmetrize and diagonally scale the strict lower triangle of `h` into `lower` using NEON.
///
/// # Safety
/// - The CPU must support NEON.
/// - With `n = scales.len()`, `h.len() >= n * n` and `lower.len() >= n * n`.
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn scale_lower_f32(h: &[f32], scales: &[f64], lower: &mut [f64]) {
    use std::arch::aarch64::*;
    let n = scales.len();
    debug_assert!(h.len() >= n * n && lower.len() >= n * n);
    let h_ptr = h.as_ptr();
    for col in 0..n {
        let inv = 1.0 / scales[col];
        let mut row = col + 1;
        while row + 2 <= n {
            let a = vcvt_f64_f32(vld1_f32(h_ptr.add(col * n + row)));
            let upper = h_ptr.add(row * n + col);
            let b = vcvt_f64_f32(vset_lane_f32::<1>(*upper.add(n), vdup_n_f32(*upper)));
            let sym = vmulq_f64(vaddq_f64(a, b), vdupq_n_f64(0.5));
            let x = vdivq_f64(
                vmulq_f64(sym, vdupq_n_f64(inv)),
                vld1q_f64(scales.as_ptr().add(row)),
            );
            vst1q_f64(lower.as_mut_ptr().add(col * n + row), x);
            row += 2;
        }
        scale_lower_tail(h, n, col, row, inv, scales, lower);
    }
}

fn scaled_cholesky<S: Scalar>(
    h_slice: &[S],
    b_slice: &[S],
    (lambda, min_lambda): (S, S),
    lower: &mut [f64],
    inv_scales: &mut [f64],
    rhs: &mut [f64],
    increment: &mut DVector<S>,
) -> bool {
    let size = b_slice.len();
    for i in 0..size {
        let diag_val = damped_diag(h_slice[i * size + i], lambda, min_lambda);
        let s = inv_scale(diag_val);
        inv_scales[i] = s;
        lower[i * size + i] = diag_val / (s * s);
        rhs[i] = b_slice[i].to_f64() / s;
    }
    let scale = |lower: &mut [f64]| {
        for col in 0..size {
            scale_lower_tail(
                h_slice,
                size,
                col,
                col + 1,
                1.0 / inv_scales[col],
                inv_scales,
                lower,
            );
        }
    };
    use crate::linalg::simd::{as_f32_slice, simd_tier, SimdTier};
    #[allow(unsafe_code)]
    match (as_f32_slice(h_slice), simd_tier()) {
        // AVX-512 gather uses 32-bit offsets (`7 * size`); below 32 scalar avoids gather setup
        // overhead, and above 512 strided column gathers thrash L1/L2 compared to scalar rows.
        #[cfg(target_arch = "x86_64")]
        (Some(h_f32), SimdTier::Avx512) if (32..=512).contains(&size) => {
            // SAFETY: active tier guarantees AVX2 + AVX-512F; square input validated by caller.
            unsafe { scale_lower_f32(h_f32, inv_scales, lower) };
        }
        #[cfg(target_arch = "aarch64")]
        (Some(h_f32), SimdTier::Neon) => {
            // SAFETY: active tier guarantees NEON; square input validated by caller.
            unsafe { scale_lower_f32(h_f32, inv_scales, lower) };
        }
        _ => scale(lower),
    }
    if !cholesky_solve_in_place(lower, rhs, size) {
        return false;
    }
    let mut ok = true;
    for i in 0..size {
        let v = S::from_literal(rhs[i] / inv_scales[i]);
        increment[i] = v;
        ok &= v.is_finite();
    }
    ok
}

/// Solve `(H + diag(max(lambda * diag(H), min_lambda))) x = b` in f64 via scaled Cholesky with
/// FullPivLU fallback for rounded indefinite or rank-deficient systems.
pub fn solve_scaled_damped<S: Scalar>(
    h: &DMatrix<S>,
    b: &DVector<S>,
    lambda: S,
    min_lambda: S,
    increment: &mut DVector<S>,
) -> Result<(), DampedSolveError> {
    let size = b.len();
    if size == 0 || h.shape() != (size, size) || increment.len() != size {
        return Err(DampedSolveError::ShapeMismatch);
    }
    let (h_slice, b_slice) = (h.as_slice(), b.as_slice());
    if size == 1 {
        let v = S::from_literal(b_slice[0].to_f64() / damped_diag(h_slice[0], lambda, min_lambda));
        return if v.is_finite() {
            increment[0] = v;
            Ok(())
        } else {
            Err(DampedSolveError::NonFinite)
        };
    }
    if with_cholesky_scratch(size, |lower, scales, rhs| {
        scaled_cholesky(
            h_slice,
            b_slice,
            (lambda, min_lambda),
            lower,
            scales,
            rhs,
            increment,
        )
    }) {
        return Ok(());
    }
    let mut working = h.map(|value| value.to_f64());
    for i in 0..size {
        working[(i, i)] = damped_diag(h[(i, i)], lambda, min_lambda);
    }
    let scales = DVector::from_iterator(size, (0..size).map(|i| inv_scale(working[(i, i)])));
    for col in 0..size {
        for row in 0..size {
            working[(row, col)] /= scales[row] * scales[col];
        }
    }
    let factor = nalgebra::linalg::FullPivLU::new(working);
    let mut solution = b.map(|value| value.to_f64());
    solution.component_div_assign(&scales);
    if factor.solve_mut(&mut solution) {
        for i in 0..size {
            increment[i] = S::from_literal(solution[i] / scales[i]);
        }
    } else {
        increment.fill(S::from_literal(f64::NAN));
    }
    if increment.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(DampedSolveError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaled_f32_solve_matches_widened_inputs_across_vector_tails() {
        use crate::linalg::simd::{supported_simd_tiers, with_simd_tier_cap};
        for tier in supported_simd_tiers() {
            with_simd_tier_cap(tier, || {
                for n in (15..=19).chain(31..=40).chain(63..=67) {
                    // Unequal triangles exercise symmetrization. A power of two keeps
                    // the damping product identical before and after widening.
                    let h = DMatrix::from_fn(n, n, |i, j| {
                        if i == j {
                            2.0 + i as f32
                        } else {
                            (i + 2 * j) as f32 * 0.0001
                        }
                    });
                    let b = DVector::from_fn(n, |i, _| (i as f32 - 6.0) * 0.5);
                    let mut expected = DVector::zeros(n);
                    let mut actual = DVector::zeros(n);
                    solve_scaled_damped(
                        &h.map(f64::from),
                        &b.map(f64::from),
                        0.125,
                        0.0,
                        &mut expected,
                    )
                    .unwrap();
                    solve_scaled_damped(&h, &b, 0.125, 0.0, &mut actual).unwrap();
                    assert_eq!(actual, expected.map(|v| v as f32), "tier={tier:?} n={n}");
                }
            });
        }
    }

    #[test]
    fn panel_tails_match_scalar_cholesky() {
        use crate::linalg::simd::{supported_simd_tiers, with_simd_tier_cap};
        for tier in supported_simd_tiers() {
            with_simd_tier_cap(tier, || {
                for n in [32, 33, 58, 75, 87, 96] {
                    // Unit diagonal and zero damping make scaling the identity.
                    let h = DMatrix::from_fn(n, n, |i, j| {
                        if i == j {
                            1.0
                        } else {
                            ((i + j) % 17) as f64 * 0.0005
                        }
                    });
                    let b = DVector::from_fn(n, |i, _| i as f64 - 3.0);
                    let mut expected = b.clone();
                    let mut lower = h.clone();
                    assert!(cholesky_solve_body::<false>(
                        lower.as_mut_slice(),
                        expected.as_mut_slice(),
                        n
                    ));
                    let mut actual = DVector::zeros(n);
                    assert_eq!(solve_scaled_damped(&h, &b, 0.0, 0.0, &mut actual), Ok(()));
                    assert_eq!(actual, expected, "tier={tier:?} n={n}");
                }
            });
        }
    }

    #[test]
    fn mismatched_shapes_preserve_the_output() {
        for (rows, cols, rhs, output) in [(0, 0, 0, 0), (2, 3, 2, 2), (2, 2, 3, 3), (2, 2, 2, 3)] {
            let mut step = DVector::repeat(output, 42.0_f64);
            let before = step.clone();
            assert_eq!(
                solve_scaled_damped(
                    &DMatrix::identity(rows, cols),
                    &DVector::zeros(rhs),
                    1.0,
                    0.0,
                    &mut step
                ),
                Err(DampedSolveError::ShapeMismatch)
            );
            assert_eq!(step, before);
        }
    }

    #[test]
    fn singular_solve_returns_a_typed_failure() {
        let mut step = DVector::zeros(1);
        assert_eq!(
            solve_scaled_damped(
                &DMatrix::zeros(1, 1),
                &DVector::repeat(1, 1.0_f64),
                0.0,
                0.0,
                &mut step
            ),
            Err(DampedSolveError::NonFinite)
        );
    }

    #[test]
    fn a_rounded_indefinite_system_still_has_a_finite_solve() {
        // Rounding can leave a tiny negative eigenvalue in a normal matrix.
        // Positive damping below one ulp does not guarantee a positive factor.
        let off = 1.0f32 + f32::EPSILON;
        let h = DMatrix::from_row_slice(2, 2, &[1.0, off, off, 1.0]);
        let b = DVector::from_element(2, 1.0f32);
        let lambda = 1e-9;
        let min_lambda = 1e-9;
        let mut inc = DVector::zeros(b.len());
        let valid = solve_scaled_damped(&h, &b, lambda, min_lambda, &mut inc);
        assert!(valid.is_ok());
        assert!((h * inc - b).norm() < 1e-6);
    }

    #[test]
    fn damping_below_f32_precision_still_regularizes_a_singular_system() {
        let h = DMatrix::from_element(2, 2, 1.0f32);
        let b = DVector::from_vec(vec![1.0f32, -1.0]);
        let lambda = 1e-9;
        let min_lambda = 1e-9;
        let mut inc = DVector::zeros(b.len());
        let valid = solve_scaled_damped(&h, &b, lambda, min_lambda, &mut inc);
        assert!(valid.is_ok());
        // Check in f64: rounding the damped matrix back to f32 removes its rank.
        let mut damped = h.map(f64::from);
        damped[(0, 0)] += f64::from(lambda);
        damped[(1, 1)] += f64::from(lambda);
        assert!((damped * inc.map(f64::from) - b.map(f64::from)).norm() < 1e-6);
    }

    proptest::proptest! {
        #[test]
        fn damped_system_has_a_small_residual(
            values in proptest::collection::vec(-1.0f64..1.0, 36),
            rhs in proptest::collection::vec(-1.0f64..1.0, 6),
            exponent in -10i32..0,
        ) {
            let g = DMatrix::from_row_slice(6, 6, &values);
            let h = g.transpose() * g * 10.0f64.powi(exponent);
            let b = DVector::from_vec(rhs);
            let lambda = 1e-3;
            let min_lambda = 1e-8;
            let mut inc = DVector::zeros(b.len());
            let valid = solve_scaled_damped(&h, &b, lambda, min_lambda, &mut inc);
            proptest::prop_assert!(valid.is_ok());
            let mut damped = h.clone();
            for i in 0..6 {
                damped[(i, i)] += (h[(i, i)] * lambda).max(min_lambda);
            }
            // The caller negates inc to solve H x = -b.
            proptest::prop_assert!((damped * -inc + &b).norm() < 1e-8 * (1.0 + b.norm()));
        }
    }
}
