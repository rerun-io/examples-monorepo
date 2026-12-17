//! Orthogonal transforms over column-major buffers, with caller-owned scratch.

use crate::Scalar;
use nalgebra::{DVectorView, DVectorViewMut};

/// Build a unit Householder axis using two normalization passes; returns `(active, signed_diagonal)`.
#[inline]
pub fn make_householder_unchecked<S: Scalar>(column: &[S], axis: &mut [S]) -> (bool, S) {
    let len = column.len();
    axis[..len].copy_from_slice(column);
    let mut axis = DVectorViewMut::from_slice(&mut axis[..len], len);
    let squared_norm = axis.norm_squared();
    let norm = squared_norm.sqrt();
    let (modulus, sign) = axis[0].to_exp();
    let signed_norm = sign * norm;
    let factor = (squared_norm + modulus * norm) * S::from_literal(2.0);
    axis[0] += signed_norm;
    if factor != S::zero() {
        axis.unscale_mut(factor.sqrt());
        let _ = axis.normalize_mut();
        (true, -signed_norm)
    } else {
        (false, signed_norm)
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
pub(crate) unsafe fn dot8_simd_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
    use super::simd::F32x8;
    let (mut acc, mut i) = (F32x8::zero(), 0usize);
    while i + 8 <= n {
        acc = F32x8::load(a.add(i)).mul_add(F32x8::load(b.add(i)), acc);
        i += 8;
    }
    let mut dot = acc.fold_dot8();
    while i < n {
        dot += *a.add(i) * *b.add(i);
        i += 1;
    }
    dot
}

// Non-FMA SIMD axpy so rounding matches scalar bit-for-bit.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
pub(crate) unsafe fn axpy_simd_f32(dst: *mut f32, a: *const f32, factor: f32, n: usize) {
    use super::simd::{F32x4, F32x8};
    let vf8 = F32x8::splat(factor);
    let mut j = 0usize;
    while j + 8 <= n {
        let p = dst.add(j);
        vf8.mul_add(F32x8::load(a.add(j)), F32x8::load(p)).store(p);
        j += 8;
    }
    if j + 4 <= n {
        let p = dst.add(j);
        F32x4::splat(factor)
            .mul_add(F32x4::load(a.add(j)), F32x4::load(p))
            .store(p);
        j += 4;
    }
    while j < n {
        *dst.add(j) += factor * *a.add(j);
        j += 1;
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
pub(crate) unsafe fn apply_householder_simd_f32(
    mat: *mut f32,
    ax: *const f32,
    rows: usize,
    cols: usize,
    stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if rows >= 64 && cols >= 4 && super::simd::simd_tier() == super::simd::SimdTier::Avx512 {
        let full = cols & !3;
        reflect_wide(mat, ax, rows, full, stride);
        if full < cols {
            reflect_panel(mat.add(full * stride), ax, rows, cols - full, stride);
        }
        return;
    }
    reflect_panel(mat, ax, rows, cols, stride);
}

/// Reflect `cols` columns in groups of four using AVX-512.
///
/// # Safety
/// - The CPU must support AVX-512F.
/// - `cols` must be a multiple of 4.
/// - `ax` must be valid for reads of `rows` `f32` elements.
/// - `mat` must be valid for reads and writes of `cols` columns of length `rows` spaced by
///   `stride`, pairwise non-overlapping and disjoint from `ax`.
// Keep the dot and update in the same AVX-512 function for a whole run of
// dense panels. Products may widen, but each eight-lane sum must consume
// the low half first, then the high half (no reassociation or FMA).
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f")]
unsafe fn reflect_wide(mat: *mut f32, ax: *const f32, rows: usize, cols: usize, stride: usize) {
    use super::simd::{F32x4, F32x8};
    use std::arch::x86_64::*;
    debug_assert!(cols.is_multiple_of(4));
    debug_assert!(cols == 0 || rows == 0 || stride >= rows);
    for c in (0..cols).step_by(4) {
        let cs: [_; 4] = std::array::from_fn(|j| mat.add((c + j) * stride));
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 16 <= rows {
            let x = _mm512_loadu_ps(ax.add(i));
            for j in 0..4 {
                let p = _mm512_mul_ps(x, _mm512_loadu_ps(cs[j].add(i)));
                acc[j] = _mm256_add_ps(acc[j], _mm512_castps512_ps256(p));
                acc[j] = _mm256_add_ps(
                    acc[j],
                    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(p))),
                );
            }
            i += 16;
        }
        if i + 8 <= rows {
            let x = _mm256_loadu_ps(ax.add(i));
            for j in 0..4 {
                acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(x, _mm256_loadu_ps(cs[j].add(i))));
            }
            i += 8;
        }
        let mut d = fold_four([0.; 4], acc.map(|v| F32x8::from(v).fold_sum_4()));
        if i + 4 <= rows {
            let x = F32x4::load(ax.add(i));
            d = fold_four(d, cs.map(|p| x.mul(F32x4::load(p.add(i)))));
            i += 4;
        }
        while i < rows {
            for j in 0..4 {
                d[j] += *ax.add(i) * *cs[j].add(i);
            }
            i += 1;
        }
        let f = d.map(|v| v * -2.);
        if f.iter().all(|&v| v != 0.) {
            update_panel_wide(cs, ax, f, rows);
        } else {
            for j in 0..4 {
                if f[j] != 0. {
                    axpy_simd_f32(cs[j], ax, f[j], rows);
                }
            }
        }
    }
}

/// Apply a four-column AVX-512 AXPY (`cs[k] += f[k] * ax`) over `rows` elements.
///
/// # Safety
/// - The CPU must support AVX-512F.
/// - `ax` must be valid for reads of `rows` `f32` elements.
/// - Each `cs[k]` must be valid for reads and writes of `rows` `f32` elements, pairwise
///   non-overlapping and disjoint from `ax`.
// The trailing panel in marginalization can be hundreds of rows tall.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f")]
unsafe fn update_panel_wide(cs: [*mut f32; 4], ax: *const f32, f: [f32; 4], rows: usize) {
    use std::arch::x86_64::*;
    let factors = f.map(|x| _mm512_set1_ps(x));
    let mut j = 0;
    while j + 16 <= rows {
        let x = _mm512_loadu_ps(ax.add(j));
        for k in 0..4 {
            let p = cs[k].add(j);
            _mm512_storeu_ps(
                p,
                _mm512_add_ps(_mm512_loadu_ps(p), _mm512_mul_ps(factors[k], x)),
            );
        }
        j += 16;
    }
    if j < rows {
        let mask = (1u16 << (rows - j)) - 1;
        let x = _mm512_maskz_loadu_ps(mask, ax.add(j));
        for k in 0..4 {
            let p = cs[k].add(j);
            let y = _mm512_maskz_loadu_ps(mask, p);
            _mm512_mask_storeu_ps(p, mask, _mm512_add_ps(y, _mm512_mul_ps(factors[k], x)));
        }
    }
}

/// Sum each of four 4-lane columns into `sums` in strict lane order via a 4×4 transpose.
///
/// # Safety
/// The CPU must support SSE (on x86_64) or NEON (on aarch64).
// Transpose before folding so the four column sums share instructions
// without changing the left-to-right order inside a single dot product.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline]
unsafe fn fold_four(sums: [f32; 4], columns: [super::simd::F32x4; 4]) -> [f32; 4] {
    use super::simd::F32x4;
    let mut acc = F32x4::load(sums.as_ptr());
    for row in F32x4::transpose(columns) {
        acc = acc.add(row);
    }
    acc.to_array()
}

/// Reflect a strided column-major `rows × cols` `f32` panel in groups of four columns.
///
/// # Safety
/// - The CPU must support AVX2 (on x86_64) or NEON (on aarch64).
/// - `ax` must be valid for reads of `rows` `f32` elements.
/// - `mat` must be valid for reads and writes of `cols` columns of length `rows` spaced by
///   `stride`, pairwise non-overlapping and disjoint from `ax`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn reflect_panel(mat: *mut f32, ax: *const f32, rows: usize, cols: usize, stride: usize) {
    use super::simd::{F32x4, F32x8};
    debug_assert!(cols <= 1 || rows == 0 || stride >= rows);
    let mut col = 0usize;
    while col + 4 <= cols {
        let cs = [
            mat.add(col * stride),
            mat.add((col + 1) * stride),
            mat.add((col + 2) * stride),
            mat.add((col + 3) * stride),
        ];
        let (mut d, mut i) = ([0.0f32; 4], 0usize);
        if rows >= 8 {
            let mut acc = [F32x8::zero(); 4];
            while i + 8 <= rows {
                let xv = F32x8::load(ax.add(i));
                for k in 0..4 {
                    acc[k] = xv.mul_add(F32x8::load(cs[k].add(i)), acc[k]);
                }
                i += 8;
            }
            d = fold_four(d, acc.map(|v| v.fold_sum_4()));
        }
        if i + 4 <= rows {
            let x = F32x4::load(ax.add(i));
            d = fold_four(d, cs.map(|c| x.mul(F32x4::load(c.add(i)))));
            i += 4;
        }
        while i < rows {
            let xv = *ax.add(i);
            for k in 0..4 {
                d[k] += xv * *cs[k].add(i);
            }
            i += 1;
        }
        let f = d.map(|v| v * -2.0f32);
        if f.iter().all(|&v| v != 0.0) {
            let vf8 = [
                F32x8::splat(f[0]),
                F32x8::splat(f[1]),
                F32x8::splat(f[2]),
                F32x8::splat(f[3]),
            ];
            let mut j = 0usize;
            while j + 8 <= rows {
                let xv = F32x8::load(ax.add(j));
                for k in 0..4 {
                    let p = cs[k].add(j);
                    vf8[k].mul_add(xv, F32x8::load(p)).store(p);
                }
                j += 8;
            }
            if j + 4 <= rows {
                let xv = F32x4::load(ax.add(j));
                for k in 0..4 {
                    let p = cs[k].add(j);
                    F32x4::splat(f[k]).mul_add(xv, F32x4::load(p)).store(p);
                }
                j += 4;
            }
            while j < rows {
                let xv = *ax.add(j);
                for k in 0..4 {
                    *cs[k].add(j) += f[k] * xv;
                }
                j += 1;
            }
        } else if f.iter().any(|&v| v != 0.0) {
            for k in 0..4 {
                if f[k] != 0.0 {
                    axpy_simd_f32(cs[k], ax, f[k], rows);
                }
            }
        }
        col += 4;
    }
    while col < cols {
        let cptr = mat.add(col * stride);
        let dot = dot8_simd_f32(ax, cptr, rows);
        if dot != 0.0f32 {
            axpy_simd_f32(cptr, ax, dot * -2.0f32, rows);
        }
        col += 1;
    }
}

/// Reflect a strided column-major submatrix on the left without allocating.
#[inline]
pub fn apply_householder_unchecked<S: Scalar>(
    matrix: &mut [S],
    rows: usize,
    cols: usize,
    stride: usize,
    axis: &[S],
    active: bool,
) {
    if !active {
        return;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if super::simd::simd_tier() != super::simd::SimdTier::Scalar && (rows >= 4 || cols >= 4) {
        if let (Some(matrix_f32), Some(axis_f32)) = (
            super::simd::as_f32_slice_mut(matrix),
            super::simd::as_f32_slice(axis),
        ) {
            assert!(
                axis_f32.len() >= rows
                    && (cols == 0
                        || (cols - 1)
                            .checked_mul(stride)
                            .and_then(|off| off.checked_add(rows))
                            .is_some_and(|end| end <= matrix_f32.len())),
                "insufficient matrix/axis storage"
            );
            // SAFETY: active SIMD tier is vectorized and bounds are asserted above.
            unsafe {
                apply_householder_simd_f32(
                    matrix_f32.as_mut_ptr(),
                    axis_f32.as_ptr(),
                    rows,
                    cols,
                    stride,
                );
            }
            return;
        }
    }
    let axis = DVectorView::from_slice(&axis[..rows], rows);
    for col in 0..cols {
        let start = col * stride;
        let mut column = DVectorViewMut::from_slice(&mut matrix[start..start + rows], rows);
        let factor = axis.dotc(&column) * S::from_literal(-2.0);
        if factor == S::zero() {
            continue;
        }
        column.axpy(factor, &axis, S::one());
    }
}

/// A scaled two-row Givens rotation; coefficients follow `[c, -s; s, c]`.
#[derive(Debug, Clone, Copy)]
pub struct Givens<S: Scalar> {
    c: S,
    s: S,
}

impl<S: Scalar> Givens<S> {
    /// Construct a rotation cancelling `q` from `[p, q]`, scaling before squaring.
    /// Zero inputs produce the identity; non-finite inputs propagate.
    #[inline]
    pub fn cancel_y(p: S, q: S) -> Self {
        let scale = p.abs().max(q.abs());
        if scale == S::zero() {
            return Self {
                c: S::one(),
                s: S::zero(),
            };
        }
        let p = p / scale;
        let q = q / scale;
        if q == S::zero() {
            return Self {
                c: S::one(),
                s: S::zero(),
            };
        }
        let (modulus, sign) = p.to_exp();
        let denom = (modulus * modulus + q * q).sqrt();
        Self {
            c: modulus / denom,
            s: -q / (sign * denom),
        }
    }

    /// Rotate two adjacent rows of a column-major submatrix in place.
    #[inline]
    pub fn apply_unchecked(&self, matrix: &mut [S], cols: usize, stride: usize) {
        for col in 0..cols {
            let start = col * stride;
            let a = matrix[start];
            let b = matrix[start + 1];
            matrix[start] = a * self.c - self.s * b;
            matrix[start + 1] = self.s * a + b * self.c;
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use nalgebra::{DMatrix, DVector};
    use proptest::prelude::*;

    #[test]
    fn transforms_preserve_reference_bits_in_both_precisions() {
        fn check<S: Scalar>() {
            use nalgebra::linalg::{givens::GivensRotation, householder::reflection_axis_mut};
            use nalgebra::{DMatrix, DVector, Reflection, Unit, Vector2};
            for rows in (1..=72).chain(297..=313) {
                let input = DVector::from_iterator(
                    rows,
                    (0..rows).map(|i| S::from_literal((i as f64 + 0.7).sin())),
                );
                let mut reference_axis = input.clone();
                let (beta, active) = reflection_axis_mut(&mut reference_axis);
                let mut axis = vec![S::zero(); rows];
                let result = make_householder_unchecked(input.as_slice(), &mut axis);
                assert_eq!(result, (active, beta));
                assert_eq!(axis, reference_axis.as_slice());
                let mut reference = DMatrix::from_fn(rows, 9, |r, c| {
                    S::from_literal((r as f64 + c as f64 * 0.3).cos())
                });
                let mut actual = reference.clone();
                if active {
                    Reflection::new(Unit::new_unchecked(reference_axis), S::zero())
                        .reflect(&mut reference);
                }
                apply_householder_unchecked(actual.as_mut_slice(), rows, 9, rows, &axis, active);
                for (a, b) in actual.iter().zip(reference.iter()) {
                    assert_eq!(a.to_f64().to_bits(), b.to_f64().to_bits());
                }
            }
            for (p, q) in [
                (0.0, 0.0),
                (-0.0, 1.0),
                (3.0, 4.0),
                (-3.0, 4.0),
                (1e30, -1e30),
            ] {
                let p = S::from_literal(p);
                let q = S::from_literal(q);
                let scale = p.abs().max(q.abs());
                let rotation = if scale == S::zero() {
                    GivensRotation::identity()
                } else {
                    GivensRotation::cancel_y(&Vector2::new(p / scale, q / scale))
                        .map_or_else(GivensRotation::identity, |(r, _)| r)
                };
                let mut reference = DMatrix::from_row_slice(2, 2, &[p, q, q, p]);
                let mut actual = reference.clone();
                rotation.rotate(&mut reference.fixed_rows_mut::<2>(0));
                Givens::cancel_y(p, q).apply_unchecked(actual.as_mut_slice(), 2, 2);
                for (a, b) in actual.iter().zip(reference.iter()) {
                    assert_eq!(a.to_f64().to_bits(), b.to_f64().to_bits());
                }
            }
        }
        check::<f32>();
        check::<f64>();
    }

    proptest! {
        #[test]
        fn a_sub_block_reflection_preserves_its_surroundings(
            values in prop::collection::vec(-5.0f64..5.0, 42),
            start in 0usize..3,
        ) {
            let mut a = DMatrix::from_row_slice(7, 6, &values);
            let before = a.clone();
            let mut axis = [0.0; 4];
            let (active, beta) = make_householder_unchecked(&a.as_slice()[14 + start..18 + start], &mut axis);
            apply_householder_unchecked(&mut a.as_mut_slice()[2 * 7 + start..], 4, 3, 7, &axis, active);
            for i in 0..7 {
                for j in 0..6 {
                    if !(start..start + 4).contains(&i) || !(2..5).contains(&j) {
                        prop_assert_eq!(a[(i, j)], before[(i, j)]);
                    }
                }
            }
            prop_assert!((a[(start, 2)] - beta).abs() < 1e-12);
            for i in start + 1..start + 4 {
                prop_assert!(a[(i, 2)].abs() < 1e-12);
            }
            let mut residual = before.column(2).into_owned();
            apply_householder_unchecked(&mut residual.as_mut_slice()[start..], 4, 1, 7, &axis, active);
            prop_assert!((residual - a.column(2)).norm() < 1e-12);
        }

        #[test]
        fn givens_cancels_the_lower_coefficient(p in -100.0f64..100.0, q in -100.0f64..100.0) {
            let rotation = Givens::cancel_y(p, q);
            let mut a = DMatrix::from_row_slice(2, 1, &[p, q]);
            rotation.apply_unchecked(a.as_mut_slice(), 1, 2);
            prop_assert!(a[(1, 0)].abs() < 1e-12);
            prop_assert!((a.norm() - p.hypot(q)).abs() < 1e-12);
        }
    }

    proptest! {
        #[test]
        fn reflections_preserve_norms_and_form_an_orthogonal_q(
            values in prop::collection::vec(-10.0f64..10.0, 24),
        ) {
            let a = DMatrix::from_row_slice(6, 4, &values);
            // Carry an identity beside A to observe the same sequence of reflections.
            let mut augmented = DMatrix::zeros(6, 10);
            augmented.columns_mut(0, 4).copy_from(&a);
            augmented.columns_mut(4, 6).copy_from(&DMatrix::identity(6, 6));
            for col in 0..4 {
                let mut axis = [0.0; 6];
                let (active, _) = make_householder_unchecked(&augmented.as_slice()[col * 6 + col..(col + 1) * 6], &mut axis);
                apply_householder_unchecked(&mut augmented.as_mut_slice()[col..], 6 - col, 10, 6, &axis, active);
            }
            let r = augmented.columns(0, 4);
            let qt = augmented.columns(4, 6);
            prop_assert!((qt * qt.transpose() - DMatrix::identity(6, 6)).norm() < 1e-12);
            prop_assert!((r.norm() - a.norm()).abs() < 1e-12 * (1.0 + a.norm()));
            prop_assert!((qt * &a - r).norm() < 1e-12 * (1.0 + a.norm()));
            for col in 0..4 {
                for row in col + 1..6 {
                    prop_assert!(r[(row, col)].abs() < 1e-12 * (1.0 + a.norm()));
                }
            }
        }
    }

    /// `QRvsLLT` and `QRvsLLTRankDef`, as the assertion they
    /// demonstrate: for a `10 x 6` `J`, the `R` of a Householder QR and the `Lᵀ` of
    /// the Cholesky of `JᵀJ` agree row by row up to a sign.
    ///
    /// The QR is built from this port's own crate Householder primitives, so
    /// the test is on the port, not on nalgebra.
    #[test]
    fn householder_qr_matches_the_cholesky_of_the_normal_equations() {
        for (case, rank_deficient) in [("full rank", false), ("rank deficient", true)] {
            let mut seed: u64 = 0xfeed_1235;
            let mut j: DMatrix<f64> = DMatrix::zeros(10, 6);
            for r in 0..10 {
                for c in 0..6 {
                    seed ^= seed >> 12;
                    seed ^= seed << 25;
                    seed ^= seed >> 27;
                    let value = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
                    j[(r, c)] = (value >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                }
            }
            if rank_deficient {
                // `J.col(2) = J.col(4)`.
                let col4: DVector<f64> = j.column(4).into_owned();
                j.set_column(2, &col4);
            }

            let r_qr: DMatrix<f64> = householder_r(&j);
            let ata: DMatrix<f64> = j.transpose() * &j;

            if rank_deficient {
                // For singular `JᵀJ`, QR still yields triangular `R` with `RᵀR = JᵀJ`.
                let rtr: DMatrix<f64> = r_qr.transpose() * &r_qr;
                assert!(
                    (&rtr - &ata).norm() <= 1e-9 * ata.norm(),
                    "{case}: RᵀR != JᵀJ"
                );
                continue;
            }

            let llt = ata.clone().cholesky().expect("full rank");
            let u: DMatrix<f64> = llt.l().transpose();
            for row in 0..6 {
                // Up to the sign of the row, which is all a QR is free in.
                let sign: f64 = if r_qr[(row, row)] * u[(row, row)] < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                for col in 0..6 {
                    let got: f64 = sign * r_qr[(row, col)];
                    assert!(
                        (got - u[(row, col)]).abs() <= 1e-9 * u.norm(),
                        "{case}: R[{row},{col}] = {got}, Lᵀ = {}",
                        u[(row, col)]
                    );
                }
            }
        }
    }

    /// The upper-triangular factor of a Householder QR, driven exactly as
    /// `performQRHouseholder` drives it, through the port's own primitives.
    fn householder_r(j: &DMatrix<f64>) -> DMatrix<f64> {
        let rows: usize = j.nrows();
        let cols: usize = j.ncols();
        let mut work: DMatrix<f64> = j.clone();
        let mut scratch = vec![0.0; rows];
        for k in 0..rows.min(cols) {
            let offset = k * rows + k;
            let len = rows - k;
            let (active, beta) =
                make_householder_unchecked(&work.as_slice()[offset..offset + len], &mut scratch);
            apply_householder_unchecked(
                &mut work.as_mut_slice()[offset..],
                len,
                cols - k,
                rows,
                &scratch,
                active,
            );
            work[(k, k)] = beta;
            work.as_mut_slice()[offset + 1..offset + len].fill(0.0);
        }
        let mut r: DMatrix<f64> = DMatrix::zeros(cols, cols);
        for row in 0..cols {
            for col in row..cols {
                r[(row, col)] = work[(row, col)];
            }
        }
        r
    }

    macro_rules! pivot_boundary_properties {
        ($name:ident, $scalar:ty) => {
            proptest! {
                #[test]
                fn $name(
                    distance in 0.01f64..0.49,
                    above in any::<bool>(),
                    residual in -4.0f64..4.0,
                    lead_row in 0usize..5,
                    pivot_row in 0usize..5,
                    flip_lead in any::<bool>(),
                    flip_pivot in any::<bool>(),
                ) {
                    // Rows are placed at random and signs flipped so every accepted
                    // column needs a real two-row reflection, not a no-op. Entries
                    // stay one per column so the arithmetic is exact and the pivot
                    // sits exactly where `distance` puts it against the threshold.
                    prop_assume!(lead_row != pivot_row);
                    let threshold = <$scalar>::EPSILON.sqrt();
                    let pivot = threshold * (1.0 + if above { distance as $scalar } else { -distance as $scalar });
                    let lead_sign: $scalar = if flip_lead { -1.0 } else { 1.0 };
                    let pivot_sign: $scalar = if flip_pivot { -1.0 } else { 1.0 };
                    let mut storage = DMatrix::<$scalar>::zeros(5, 5);
                    storage[(lead_row, 0)] = 2.0 * lead_sign;
                    storage[(lead_row, 1)] = 4.0 * lead_sign; // dependent column
                    storage[(pivot_row, 3)] = pivot * pivot_sign; // column 2 is zero
                    storage[(pivot_row, 4)] = residual as $scalar * pivot_sign;
                    let mut axis = [0.0; 5];
                    let mut rank = 0;
                    for col in 0..4 {
                        let rows = 5 - rank;
                        let (active, beta) = make_householder_unchecked(&storage.as_slice()[col * 5 + rank..(col + 1) * 5], &mut axis);
                        if beta.abs() > threshold {
                            apply_householder_unchecked(&mut storage.as_mut_slice()[col * 5 + rank..], rows, 5 - col, 5, &axis, active);
                            rank += 1;
                        }
                    }
                    prop_assert_eq!(rank, 1 + usize::from(above));
                    // An accepted pivot column is reflected to row `rank`; a rejected
                    // one is left where it was, except that the lead column's
                    // reflection swaps rows 0 and `lead_row`.
                    let pivot_at: usize = if above { 1 } else if pivot_row == 0 { lead_row } else { pivot_row };
                    prop_assert!((storage.column(4).norm_squared() - (residual as $scalar).powi(2)).abs() <= 32.0 * <$scalar>::EPSILON * (1.0 + residual.abs() as $scalar).powi(2));
                    prop_assert!((storage[(pivot_at, 3)].abs() - pivot).abs() <= 8.0 * <$scalar>::EPSILON * pivot);
                    prop_assert!((storage[(pivot_at, 3)] * storage[(pivot_at, 4)] - pivot * residual as $scalar).abs() <= 32.0 * <$scalar>::EPSILON * pivot * (1.0 + residual.abs() as $scalar));
                }
            }
        };
    }
    pivot_boundary_properties!(pivot_boundary_f32, f32);
    pivot_boundary_properties!(pivot_boundary_f64, f64);

    #[test]
    fn householder_simd_tiers_match_scalar_bits_across_tall_and_short_panels() {
        use super::super::simd::{supported_simd_tiers, with_simd_tier_cap, SimdTier};
        for &(rows, cols) in &[(5, 6), (17, 9), (64, 8), (83, 11)] {
            let stride = rows + 3;
            let mut axis = vec![0.0f32; rows];
            let col0: Vec<f32> = (0..rows)
                .map(|r| ((r * 19 + 7) % 41) as f32 * 0.05 - 1.0)
                .collect();
            let (active, _) = make_householder_unchecked(&col0, &mut axis);
            assert!(active);
            let initial: Vec<f32> = (0..cols * stride)
                .map(|i| ((i * 29 + 11) % 67) as f32 * 0.03 - 1.0)
                .collect();
            let mut expected = initial.clone();
            with_simd_tier_cap(SimdTier::Scalar, || {
                apply_householder_unchecked(&mut expected, rows, cols, stride, &axis, true);
            });
            for tier in supported_simd_tiers() {
                let mut actual = initial.clone();
                with_simd_tier_cap(tier, || {
                    apply_householder_unchecked(&mut actual, rows, cols, stride, &axis, true);
                });
                let got_bits: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
                let want_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got_bits, want_bits, "tier={tier:?} rows={rows} cols={cols}");
            }
        }
    }
}
