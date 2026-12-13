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

#[allow(unsafe_code)]
#[inline(always)]
fn cholesky_solve_body<const USE_AVX2: bool>(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    assert!(a.len() >= n * n && rhs.len() >= n);
    let ap = a.as_mut_ptr();
    let rp = rhs.as_mut_ptr();
    for j in 0..n {
        let col_j = j * n;
        let mut diag = unsafe { *ap.add(col_j + j) };
        for k in 0..j {
            let l_jk = unsafe { *ap.add(k * n + j) };
            diag -= l_jk * l_jk;
        }
        if !diag.is_finite() || diag <= 1e-10 {
            return false;
        }
        let l_jj = diag.sqrt();
        unsafe { *ap.add(col_j + j) = l_jj };
        let inv_l_jj = 1.0 / l_jj;
        let rem = n - (j + 1);
        let dst = unsafe { ap.add(col_j + j + 1) };
        // 4-column unrolled left-looking update with explicit bounds-free pointers so LLVM
        // emits 2-wide NEON / 4-wide AVX2 FMA loops without bounds checks.
        let mut k = 0usize;
        while k + 4 <= j {
            let (l0, l1, l2, l3) = unsafe {
                (
                    *ap.add(k * n + j),
                    *ap.add((k + 1) * n + j),
                    *ap.add((k + 2) * n + j),
                    *ap.add((k + 3) * n + j),
                )
            };
            let (s0, s1, s2, s3) = unsafe {
                (
                    ap.add(k * n + j + 1),
                    ap.add((k + 1) * n + j + 1),
                    ap.add((k + 2) * n + j + 1),
                    ap.add((k + 3) * n + j + 1),
                )
            };
            let mut i = 0usize;
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::{vdupq_n_f64, vfmsq_f64, vld1q_f64, vst1q_f64};
                let (vl0, vl1, vl2, vl3) = (
                    vdupq_n_f64(l0),
                    vdupq_n_f64(l1),
                    vdupq_n_f64(l2),
                    vdupq_n_f64(l3),
                );
                while i + 4 <= rem {
                    let mut d0 = vld1q_f64(dst.add(i));
                    let mut d1 = vld1q_f64(dst.add(i + 2));
                    d0 = vfmsq_f64(d0, vld1q_f64(s0.add(i)), vl0);
                    d1 = vfmsq_f64(d1, vld1q_f64(s0.add(i + 2)), vl0);
                    d0 = vfmsq_f64(d0, vld1q_f64(s1.add(i)), vl1);
                    d1 = vfmsq_f64(d1, vld1q_f64(s1.add(i + 2)), vl1);
                    d0 = vfmsq_f64(d0, vld1q_f64(s2.add(i)), vl2);
                    d1 = vfmsq_f64(d1, vld1q_f64(s2.add(i + 2)), vl2);
                    d0 = vfmsq_f64(d0, vld1q_f64(s3.add(i)), vl3);
                    d1 = vfmsq_f64(d1, vld1q_f64(s3.add(i + 2)), vl3);
                    vst1q_f64(dst.add(i), d0);
                    vst1q_f64(dst.add(i + 2), d1);
                    i += 4;
                }
                if i + 2 <= rem {
                    let mut d0 = vld1q_f64(dst.add(i));
                    d0 = vfmsq_f64(d0, vld1q_f64(s0.add(i)), vl0);
                    d0 = vfmsq_f64(d0, vld1q_f64(s1.add(i)), vl1);
                    d0 = vfmsq_f64(d0, vld1q_f64(s2.add(i)), vl2);
                    d0 = vfmsq_f64(d0, vld1q_f64(s3.add(i)), vl3);
                    vst1q_f64(dst.add(i), d0);
                    i += 2;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if USE_AVX2 {
                use std::arch::x86_64::{
                    _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd,
                };
                unsafe {
                    let (vl0, vl1, vl2, vl3) = (
                        _mm256_set1_pd(l0),
                        _mm256_set1_pd(l1),
                        _mm256_set1_pd(l2),
                        _mm256_set1_pd(l3),
                    );
                    while i + 8 <= rem {
                        let mut d0 = _mm256_loadu_pd(dst.add(i));
                        let mut d1 = _mm256_loadu_pd(dst.add(i + 4));
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s0.add(i)), vl0, d0);
                        d1 = _mm256_fnmadd_pd(_mm256_loadu_pd(s0.add(i + 4)), vl0, d1);
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s1.add(i)), vl1, d0);
                        d1 = _mm256_fnmadd_pd(_mm256_loadu_pd(s1.add(i + 4)), vl1, d1);
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s2.add(i)), vl2, d0);
                        d1 = _mm256_fnmadd_pd(_mm256_loadu_pd(s2.add(i + 4)), vl2, d1);
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s3.add(i)), vl3, d0);
                        d1 = _mm256_fnmadd_pd(_mm256_loadu_pd(s3.add(i + 4)), vl3, d1);
                        _mm256_storeu_pd(dst.add(i), d0);
                        _mm256_storeu_pd(dst.add(i + 4), d1);
                        i += 8;
                    }
                    if i + 4 <= rem {
                        let mut d0 = _mm256_loadu_pd(dst.add(i));
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s0.add(i)), vl0, d0);
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s1.add(i)), vl1, d0);
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s2.add(i)), vl2, d0);
                        d0 = _mm256_fnmadd_pd(_mm256_loadu_pd(s3.add(i)), vl3, d0);
                        _mm256_storeu_pd(dst.add(i), d0);
                        i += 4;
                    }
                }
            }
            while i < rem {
                unsafe {
                    let v = *dst.add(i)
                        - (*s0.add(i) * l0 + *s1.add(i) * l1 + *s2.add(i) * l2 + *s3.add(i) * l3);
                    *dst.add(i) = v;
                }
                i += 1;
            }
            k += 4;
        }
        while k < j {
            let l_jk = unsafe { *ap.add(k * n + j) };
            let sk = unsafe { ap.add(k * n + j + 1) };
            let mut i = 0usize;
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::{vdupq_n_f64, vfmsq_f64, vld1q_f64, vst1q_f64};
                let vl = vdupq_n_f64(l_jk);
                while i + 2 <= rem {
                    vst1q_f64(dst.add(i), vfmsq_f64(vld1q_f64(dst.add(i)), vld1q_f64(sk.add(i)), vl));
                    i += 2;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if USE_AVX2 {
                use std::arch::x86_64::{_mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};
                unsafe {
                    let vl = _mm256_set1_pd(l_jk);
                    while i + 4 <= rem {
                        _mm256_storeu_pd(
                            dst.add(i),
                            _mm256_fnmadd_pd(_mm256_loadu_pd(sk.add(i)), vl, _mm256_loadu_pd(dst.add(i))),
                        );
                        i += 4;
                    }
                }
            }
            while i < rem {
                unsafe {
                    *dst.add(i) -= *sk.add(i) * l_jk;
                }
                i += 1;
            }
            k += 1;
        }
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::{vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64};
            let vinv = vdupq_n_f64(inv_l_jj);
            while i + 2 <= rem {
                vst1q_f64(dst.add(i), vmulq_f64(vld1q_f64(dst.add(i)), vinv));
                i += 2;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 {
            use std::arch::x86_64::{_mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd};
            unsafe {
                let vinv = _mm256_set1_pd(inv_l_jj);
                while i + 4 <= rem {
                    _mm256_storeu_pd(dst.add(i), _mm256_mul_pd(_mm256_loadu_pd(dst.add(i)), vinv));
                    i += 4;
                }
            }
        }
        while i < rem {
            unsafe {
                *dst.add(i) *= inv_l_jj;
            }
            i += 1;
        }
    }
    for j in 0..n {
        let col_j = j * n;
        let yj = unsafe { *rp.add(j) / *ap.add(col_j + j) };
        unsafe { *rp.add(j) = yj };
        let rem = n - (j + 1);
        let col = unsafe { ap.add(col_j + j + 1) };
        let r_dst = unsafe { rp.add(j + 1) };
        for i in 0..rem {
            unsafe {
                *r_dst.add(i) -= *col.add(i) * yj;
            }
        }
    }
    for j in (0..n).rev() {
        let col_j = j * n;
        let mut sum = unsafe { *rp.add(j) };
        let rem = n - (j + 1);
        let col = unsafe { ap.add(col_j + j + 1) };
        let r_src = unsafe { rp.add(j + 1) };
        for i in 0..rem {
            unsafe {
                sum -= *col.add(i) * *r_src.add(i);
            }
        }
        unsafe { *rp.add(j) = sum / *ap.add(col_j + j) };
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn cholesky_solve_avx2(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    cholesky_solve_body::<true>(a, rhs, n)
}

#[inline]
fn cholesky_solve_in_place(a: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    if n > 16 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA confirmed by runtime feature detection above.
        return unsafe { cholesky_solve_avx2(a, rhs, n) };
    }
    cholesky_solve_body::<false>(a, rhs, n)
}

#[inline]
fn damped_diag<S: Scalar>(h_ii: S, lambda: S, min_lambda: S) -> f64 {
    let d = h_ii * lambda;
    // Comparison rather than max() retains a NaN on the left.
    h_ii.to_f64() + (if d < min_lambda { min_lambda } else { d }).to_f64()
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
        let scale = diag_val.abs().sqrt();
        let inv_s = if scale > 0.0 { 1.0 / scale } else { 1.0 };
        inv_scales[i] = inv_s;
        lower[i * size + i] = diag_val * (inv_s * inv_s);
        rhs[i] = b_slice[i].to_f64() * inv_s;
    }
    for col in 0..size {
        let (inv_sc, col_off) = (inv_scales[col], col * size);
        for row in (col + 1)..size {
            let sym = 0.5 * (h_slice[col_off + row].to_f64() + h_slice[row * size + col].to_f64());
            lower[col_off + row] = sym * (inv_sc * inv_scales[row]);
        }
    }
    if !cholesky_solve_in_place(lower, rhs, size) {
        return false;
    }
    let mut ok = true;
    for i in 0..size {
        let v = S::from_literal(rhs[i] * inv_scales[i]);
        increment[i] = v;
        ok &= v.is_finite();
    }
    ok
}

/// Attempt `(H + diag(max(lambda * diag(H), min_lambda))) x = b` in f64.
///
/// Uses symmetric diagonally scaled Cholesky LLT first, falling back to full-pivot LU for
/// rounded indefinite or near-singular normal matrices. The caller owns retries.
///
/// # Errors
/// Returns [`DampedSolveError::ShapeMismatch`] before writing the output when dimensions disagree.
/// A numerical failure returns [`DampedSolveError::NonFinite`]; its output must not be applied.
///
/// ```
/// use kornia_staging_algebra::optim::solvers::solve_scaled_damped;
/// use nalgebra::{DMatrix, DVector};
/// let mut step = DVector::zeros(1);
/// assert!(solve_scaled_damped(&DMatrix::identity(1, 1), &DVector::repeat(1, 1.0_f64), 1.0, 0.0, &mut step).is_ok());
/// assert_eq!(step[0], 0.5);
/// ```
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
        return if v.is_finite() { increment[0] = v; Ok(()) } else { Err(DampedSolveError::NonFinite) };
    }
    // Stack path for frame-update systems (15x15); larger keyframe systems reuse per-thread buffers.
    let solved = if size <= 16 {
        let (mut lower, mut scales, mut rhs) = ([0.0f64; 256], [1.0f64; 16], [0.0f64; 16]);
        scaled_cholesky(h_slice, b_slice, (lambda, min_lambda), &mut lower[..size * size], &mut scales[..size], &mut rhs[..size], increment)
    } else {
        DAMPED_SCRATCH.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            let nn = size * size;
            if sc.lower.len() < nn { sc.lower.resize(nn, 0.0); }
            if sc.scales.len() < size { sc.scales.resize(size, 1.0); }
            if sc.rhs.len() < size { sc.rhs.resize(size, 0.0); }
            scaled_cholesky(h_slice, b_slice, (lambda, min_lambda), &mut sc.lower[..nn], &mut sc.scales[..size], &mut sc.rhs[..size], increment)
        })
    };
    if solved {
        return Ok(());
    }
    // Fallback to FullPivLU for rounded indefinite or rank-deficient systems.
    let mut working = h.map(|value| value.to_f64());
    for i in 0..size { working[(i, i)] = damped_diag(h[(i, i)], lambda, min_lambda); }
    let scales = DVector::from_iterator(size, (0..size).map(|i| {
        let s = working[(i, i)].abs().sqrt();
        if s > 0.0 { s } else { 1.0 }
    }));
    for col in 0..size {
        for row in 0..size { working[(row, col)] /= scales[row] * scales[col]; }
    }
    let factor = nalgebra::linalg::FullPivLU::new(working);
    let mut solution = b.map(|value| value.to_f64());
    solution.component_div_assign(&scales);
    if factor.solve_mut(&mut solution) {
        for i in 0..size { increment[i] = S::from_literal(solution[i] / scales[i]); }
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
