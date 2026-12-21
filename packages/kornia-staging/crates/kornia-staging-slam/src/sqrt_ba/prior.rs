//! Square-root prior arithmetic with fixed left folds.
use super::{with_zero_buf, SqrtBaError};
use kornia_staging_algebra::Scalar;
use nalgebra::{DMatrix, DVector};
use std::cell::RefCell;

/// Borrowed prior Jacobian, residual and current displacement from its frozen origin.
#[derive(Debug, Clone, Copy)]
pub struct PriorLinearization<'a, S: Scalar> {
    j: &'a DMatrix<S>,
    residual: &'a DVector<S>,
    delta: &'a DVector<S>,
}

thread_local! {
    static PRIOR_JT_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::zero(), |acc, (&x, &y)| acc + x * y)
}

/// Transpose `nrows x ncols` column-major `j_slice` into row-major `jt` (`nrows x stride`),
/// zeroing trailing padding lanes so row-major SIMD preserves exact `k = 0..k_end` non-FMA order.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn transpose_prior_f32(
    j_slice: &[f32],
    nrows: usize,
    ncols: usize,
    stride: usize,
    jt: &mut Vec<f32>,
) {
    let total = nrows * stride;
    jt.clear();
    jt.resize(total, 0.0f32);
    let src = j_slice.as_ptr();
    let dst = jt.as_mut_ptr();
    // SAFETY: `j_slice.len() == nrows * ncols` and `jt.len() == nrows * stride`, `ncols <= stride`.
    #[allow(unsafe_code)]
    unsafe {
        for col in 0..ncols {
            let cp = src.add(col * nrows);
            for r in 0..nrows {
                *dst.add(r * stride + col) = *cp.add(r);
            }
        }
    }
}

// Shared outer-product SYRK preserving exact left-to-right `k = 0..k_lim` non-FMA order.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn add_dense_syrk_simd_f32(
    j_slice: &[f32],
    jt: &[f32],
    rhs_term: &[f32],
    col_nz: &[usize],
    nrows: usize,
    ncols: usize,
    stride: usize,
    rhs_finite: bool,
    h_rows: usize,
    h_slice: &mut [f32],
    b_slice: &mut [f32],
) {
    use kornia_staging_algebra::linalg::simd::F32x8;
    let (jp, jtp, rp, hp, bp) = (
        j_slice.as_ptr(),
        jt.as_ptr(),
        rhs_term.as_ptr(),
        h_slice.as_mut_ptr(),
        b_slice.as_mut_ptr(),
    );
    // The transpose has zero padding up to an eight-column boundary.
    // Include diagonal and partial tiles in the vector loop, then scatter
    // only the upper triangle and mirror each off-diagonal contribution.
    for j in (0..ncols).step_by(4) {
        let end = (j + 4).min(ncols);
        let nz_max_j = col_nz[j..end].iter().copied().max().unwrap_or(0);
        let cjs: [_; 4] = std::array::from_fn(|k| jp.add((j + k).min(end - 1) * nrows));
        for i in (0..end).step_by(8) {
            let k_lim = col_nz[i..(i + 8).min(end)]
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .min(nz_max_j);
            let mut acc = [F32x8::zero(); 4];
            for k in 0..k_lim {
                let vi = F32x8::load(jtp.add(k * stride + i));
                for jj in 0..4 {
                    acc[jj] = vi.mul_add(F32x8::splat(*cjs[jj].add(k)), acc[jj]);
                }
            }
            for (col, a) in (j..end).zip(acc) {
                for (row, v) in (i..=col).zip(a.to_array()) {
                    *hp.add(col * h_rows + row) += v;
                    if row != col {
                        *hp.add(row * h_rows + col) += v;
                    }
                }
            }
        }
    }
    let mut c = 0usize;
    while c + 8 <= ncols {
        let k_lim = if rhs_finite {
            col_nz[c..c + 8].iter().copied().max().unwrap_or(0)
        } else {
            nrows
        };
        let mut acc = F32x8::zero();
        for k in 0..k_lim {
            acc = F32x8::load(jtp.add(k * stride + c)).mul_add(F32x8::splat(*rp.add(k)), acc);
        }
        let bp_c = bp.add(c);
        F32x8::load(bp_c).add(acc).store(bp_c);
        c += 8;
    }
    while c < ncols {
        let k_b = if rhs_finite { col_nz[c] } else { nrows };
        *bp.add(c) += dot(
            std::slice::from_raw_parts(jp.add(c * nrows), k_b),
            std::slice::from_raw_parts(rp, k_b),
        );
        c += 1;
    }
}

impl<'a, S: Scalar> PriorLinearization<'a, S> {
    /// Borrow a prior and validate its vector lengths once.
    /// # Errors
    /// Rejects residual or displacement lengths that differ from the matrix shape.
    pub fn new(
        j: &'a DMatrix<S>,
        residual: &'a DVector<S>,
        delta: &'a DVector<S>,
    ) -> Result<Self, SqrtBaError> {
        if residual.len() != j.nrows() || delta.len() != j.ncols() {
            return Err(SqrtBaError::Shape);
        }
        Ok(Self { j, residual, delta })
    }
    fn displacement_into(&self, out: &mut [S]) {
        let (nrows, ncols) = self.j.shape();
        out.fill(S::zero());
        let (j_slice, d_slice) = (self.j.as_slice(), self.delta.as_slice());
        // Column-major traversal preserves exact left-to-right `col = 0..ncols` summation per row.
        for col in 0..ncols {
            let dj = d_slice[col];
            for (acc, &val) in out.iter_mut().zip(&j_slice[col * nrows..(col + 1) * nrows]) {
                *acc += val * dj;
            }
        }
    }
    fn error_from_displacement(&self, h_delta: &[S]) -> S {
        let half = S::from_literal(0.5);
        h_delta
            .iter()
            .zip(self.residual.as_slice())
            .fold(S::zero(), |acc, (&hd, &r)| acc + hd * (half * hd + r))
    }
    /// Constant-free prior cost `deltaᵀ Jᵀ(0.5 J delta + r)`; it can be negative.
    pub fn error(&self) -> S {
        with_zero_buf(self.j.nrows(), S::zero(), |h_delta| {
            self.displacement_into(h_delta);
            self.error_from_displacement(h_delta)
        })
    }
    /// Add Jᵀ(J delta + r) when the caller already holds the frozen JᵀJ.
    /// The destination must cover the prior prefix.
    pub fn add_rhs(&self, b: &mut DVector<S>) {
        let rows = self.j.nrows();
        with_zero_buf(rows, S::zero(), |rhs| {
            self.displacement_into(rhs);
            for (v, &r) in rhs.iter_mut().zip(self.residual.iter()) {
                *v = r + *v;
            }
            for (dst, col) in b.as_mut_slice()[..self.j.ncols()]
                .iter_mut()
                .zip(self.j.column_iter())
            {
                *dst += dot(col.as_slice(), rhs);
            }
        });
    }

    /// Add the prior normal equations into an already-validated destination and return its cost.
    /// The caller guarantees room for the prior columns in both matrix dimensions
    /// and the vector. The destination need not be square.
    pub fn add_dense(&self, h: &mut DMatrix<S>, b: &mut DVector<S>) -> S {
        let (nrows, ncols) = self.j.shape();
        let (j_slice, r_slice) = (self.j.as_slice(), self.residual.as_slice());
        with_zero_buf(nrows, S::zero(), |h_delta| {
            self.displacement_into(h_delta);
            with_zero_buf(nrows, S::zero(), |rhs_term| {
                for k in 0..nrows {
                    rhs_term[k] = r_slice[k] + h_delta[k];
                }
                let all_finite = j_slice.iter().all(|v| v.is_finite());
                if !all_finite {
                    for i in 0..ncols {
                        let ci = &j_slice[i * nrows..(i + 1) * nrows];
                        for j in 0..ncols {
                            h[(i, j)] += dot(ci, &j_slice[j * nrows..(j + 1) * nrows]);
                        }
                        b[i] += dot(ci, rhs_term);
                    }
                    return self.error_from_displacement(h_delta);
                }
                let rhs_finite = rhs_term.iter().all(|v| v.is_finite());
                with_zero_buf(ncols, 0usize, |col_nz| {
                    for (col, nz) in col_nz.iter_mut().enumerate() {
                        let c = &j_slice[col * nrows..(col + 1) * nrows];
                        *nz = c.iter().rposition(|&v| v != S::zero()).map_or(0, |k| k + 1);
                    }
                    let (h_rows, h_slice, b_slice) =
                        (h.nrows(), h.as_mut_slice(), b.as_mut_slice());
                    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                    #[allow(unsafe_code)]
                    if kornia_staging_algebra::linalg::simd::simd_tier()
                        != kornia_staging_algebra::linalg::simd::SimdTier::Scalar
                    {
                        if let (Some(j_f32), Some(r_f32), Some(h_f32), Some(b_f32)) = (
                            kornia_staging_algebra::linalg::simd::as_f32_slice(j_slice),
                            kornia_staging_algebra::linalg::simd::as_f32_slice(rhs_term),
                            kornia_staging_algebra::linalg::simd::as_f32_slice_mut(h_slice),
                            kornia_staging_algebra::linalg::simd::as_f32_slice_mut(b_slice),
                        ) {
                            let stride = ncols.next_multiple_of(8);
                            PRIOR_JT_SCRATCH.with(|cell| {
                                let mut jt = cell.borrow_mut();
                                // SAFETY: active SIMD tier guarantees ISA support; caller guarantees `h`/`b` cover `ncols`.
                                unsafe {
                                    transpose_prior_f32(j_f32, nrows, ncols, stride, &mut jt);
                                    add_dense_syrk_simd_f32(
                                        j_f32, &jt, r_f32, col_nz, nrows, ncols, stride,
                                        rhs_finite, h_rows, h_f32, b_f32,
                                    );
                                }
                            });
                            return;
                        }
                    }
                    for j in 0..ncols {
                        let (cj, nz_j) = (&j_slice[j * nrows..(j + 1) * nrows], col_nz[j]);
                        for i in 0..=j {
                            let k_end = col_nz[i].min(nz_j);
                            let acc = dot(&j_slice[i * nrows..i * nrows + k_end], &cj[..k_end]);
                            h_slice[j * h_rows + i] += acc;
                            if i != j {
                                h_slice[i * h_rows + j] += acc;
                            }
                        }
                        let k_b = if rhs_finite { nz_j } else { nrows };
                        b_slice[j] += dot(&cj[..k_b], &rhs_term[..k_b]);
                    }
                });
                self.error_from_displacement(h_delta)
            })
        })
    }
    /// Write the prior rows and re-anchor the residual as `J delta + r`.
    /// The caller guarantees enough columns and space through
    /// `start + j.nrows()` in both outputs.
    pub fn write_stacked(&self, output: &mut DMatrix<S>, residual: &mut DVector<S>, start: usize) {
        let (nrows, ncols) = self.j.shape();
        let (out_rows, j_slice, out_slice) =
            (output.nrows(), self.j.as_slice(), output.as_mut_slice());
        for col in 0..ncols {
            out_slice[col * out_rows + start..col * out_rows + start + nrows]
                .copy_from_slice(&j_slice[col * nrows..(col + 1) * nrows]);
        }
        let res_out = &mut residual.as_mut_slice()[start..start + nrows];
        self.displacement_into(res_out);
        for (dst, &r) in res_out.iter_mut().zip(self.residual.as_slice()) {
            *dst += r;
        }
    }
    /// Predicted cost change, subtracting one row at a time.
    /// The increment must have one entry per prior column.
    pub fn model_cost_change(&self, increment: &DVector<S>) -> S {
        debug_assert_eq!(increment.len(), self.j.ncols());
        let (nrows, ncols) = self.j.shape();
        let (j_slice, d_slice, inc_slice, r_slice) = (
            self.j.as_slice(),
            self.delta.as_slice(),
            increment.as_slice(),
            self.residual.as_slice(),
        );
        let half = S::from_literal(0.5);
        with_zero_buf(nrows, S::zero(), |b_jd| {
            with_zero_buf(nrows, S::zero(), |j_inc| {
                for col in 0..ncols {
                    let (dc, ic) = (d_slice[col], inc_slice[col]);
                    for (r, &v) in j_slice[col * nrows..(col + 1) * nrows].iter().enumerate() {
                        b_jd[r] += v * dc;
                        j_inc[r] += v * ic;
                    }
                }
                (0..nrows).fold(S::zero(), |l_diff, k| {
                    l_diff - j_inc[k] * (b_jd[k] + r_slice[k] + half * j_inc[k])
                })
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::AddAssign;
    #[test]
    fn prior_adds_partial_tiles_to_a_larger_system() {
        for width in 1..=19 {
            let j = DMatrix::from_fn(
                13,
                width,
                |i, k| {
                    if i > k {
                        0.0
                    } else {
                        (i + k) as f32 - 3.0
                    }
                },
            );
            let residual = DVector::repeat(13, 2.0);
            let delta = DVector::zeros(width);
            let mut h = DMatrix::repeat(width + 3, width + 1, 1.0);
            let mut b = DVector::repeat(width + 2, 3.0);
            let mut expected = h.clone();
            let mut rhs = b.clone();
            expected
                .view_mut((0, 0), (width, width))
                .add_assign(j.transpose() * &j);
            rhs.rows_mut(0, width).add_assign(j.transpose() * &residual);
            PriorLinearization::new(&j, &residual, &delta)
                .unwrap()
                .add_dense(&mut h, &mut b);
            assert_eq!(h, expected);
            assert_eq!(b, rhs);
        }
    }
    #[test]
    fn prior_preserves_constant_free_cost_and_rejects_shapes() {
        let j = DMatrix::from_column_slice(2, 1, &[2.0, 3.0]);
        let r = DVector::from_column_slice(&[1.0, -1.0]);
        let delta = DVector::repeat(1, 2.0);
        assert!(PriorLinearization::new(&j, &DVector::zeros(1), &delta).is_err());
        let prior = PriorLinearization::new(&j, &r, &delta).unwrap();
        assert_eq!(prior.error(), 24.0);
        let mut rhs = DVector::repeat(2, 1.0);
        prior.add_rhs(&mut rhs);
        assert_eq!(rhs.as_slice(), &[26.0, 1.0]);
        assert_eq!(prior.model_cost_change(&DVector::repeat(1, -1.0)), 18.5);
    }

    #[test]
    fn prior_add_rhs_matches_add_dense_b_bits() {
        use kornia_staging_algebra::linalg::simd::{supported_simd_tiers, with_simd_tier_cap};
        for tier in supported_simd_tiers() {
            with_simd_tier_cap(tier, || {
                for width in 1..=19 {
                    for nonfinite_rhs in [false, true] {
                        let nrows = 15;
                        let j = DMatrix::from_fn(nrows, width, |i, k| {
                            if i > k + 2 {
                                0.0
                            } else {
                                ((i * 7 + k * 13) as f32 * 0.23).sin()
                            }
                        });
                        let mut residual =
                            DVector::from_fn(nrows, |i, _| ((i * 5 + 1) as f32).cos());
                        if nonfinite_rhs {
                            residual[nrows - 1] = f32::NAN;
                        }
                        let delta = DVector::from_fn(width, |k, _| (k as f32 * 0.17).sin());
                        let prior = PriorLinearization::new(&j, &residual, &delta).unwrap();

                        let mut h = DMatrix::zeros(width + 2, width + 2);
                        let mut b_dense = DVector::from_fn(width + 2, |k, _| (k as f32) * 0.25);
                        let mut b_rhs = b_dense.clone();
                        prior.add_dense(&mut h, &mut b_dense);
                        prior.add_rhs(&mut b_rhs);

                        for i in 0..b_dense.len() {
                            assert_eq!(
                                b_rhs[i].to_bits(),
                                b_dense[i].to_bits(),
                                "tier={tier:?} width={width} nonfinite={nonfinite_rhs} i={i}"
                            );
                        }
                    }
                }
            });
        }
    }
}
