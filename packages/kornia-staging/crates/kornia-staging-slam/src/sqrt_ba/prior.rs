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

// Shared outer-product SYRK driver preserving exact left-to-right `k = 0..k_lim` non-FMA order.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn add_dense_syrk_f32<const W: usize>(
    j_slice: &[f32],
    rhs_term: &[f32],
    col_nz: &[usize],
    nrows: usize,
    ncols: usize,
    rhs_finite: bool,
    h_rows: usize,
    h_slice: &mut [f32],
    b_slice: &mut [f32],
    tile4: impl Fn(*const f32, [*const f32; 4], usize, usize) -> [[f32; W]; 4],
    vec_b: impl Fn(*const f32, *const f32, *mut f32, usize, usize),
) {
    let stride = ncols.next_multiple_of(W);
    PRIOR_JT_SCRATCH.with(|cell| {
        let mut jt = cell.borrow_mut();
        transpose_prior_f32(j_slice, nrows, ncols, stride, &mut jt);
        let (jp, jtp, rp, hp, bp) = (
            j_slice.as_ptr(),
            jt.as_ptr(),
            rhs_term.as_ptr(),
            h_slice.as_mut_ptr(),
            b_slice.as_mut_ptr(),
        );
        let mut j = 0usize;
        while j + 4 <= ncols {
            let cjs = std::array::from_fn::<_, 4, _>(|jj| jp.add((j + jj) * nrows));
            let nz_max_j = col_nz[j..j + 4].iter().copied().max().unwrap_or(0);
            let mut i = 0usize;
            while i + W <= j {
                let nz_i = col_nz[i..i + W].iter().copied().max().unwrap_or(0);
                let tmp = tile4(jtp.add(i), cjs, stride, nz_i.min(nz_max_j));
                for (jj, col_tmp) in tmp.iter().enumerate() {
                    let col_j = j + jj;
                    let dst_col = hp.add(col_j * h_rows + i);
                    for (ii, &v) in col_tmp.iter().enumerate() {
                        *dst_col.add(ii) += v;
                        *hp.add((i + ii) * h_rows + col_j) += v;
                    }
                }
                i += W;
            }
            for jj in 0..4 {
                let (col_j, cj, nz_j) = (j + jj, cjs[jj], col_nz[j + jj]);
                for (r, &nz_r) in col_nz.iter().enumerate().take(col_j + 1).skip(i) {
                    let k_end = nz_r.min(nz_j);
                    let acc = dot(
                        std::slice::from_raw_parts(jp.add(r * nrows), k_end),
                        std::slice::from_raw_parts(cj, k_end),
                    );
                    *hp.add(col_j * h_rows + r) += acc;
                    if r != col_j {
                        *hp.add(r * h_rows + col_j) += acc;
                    }
                }
            }
            j += 4;
        }
        while j < ncols {
            let (cj, nz_j) = (jp.add(j * nrows), col_nz[j]);
            for (i, &nz_i) in col_nz.iter().enumerate().take(j + 1) {
                let k_end = nz_i.min(nz_j);
                let acc = dot(
                    std::slice::from_raw_parts(jp.add(i * nrows), k_end),
                    std::slice::from_raw_parts(cj, k_end),
                );
                *hp.add(j * h_rows + i) += acc;
                if i != j {
                    *hp.add(i * h_rows + j) += acc;
                }
            }
            j += 1;
        }
        let mut c = 0usize;
        while c + W <= ncols {
            let k_lim = if rhs_finite {
                col_nz[c..c + W].iter().copied().max().unwrap_or(0)
            } else {
                nrows
            };
            vec_b(jtp.add(c), rp, bp.add(c), stride, k_lim);
            c += W;
        }
        while c < ncols {
            let k_b = if rhs_finite { col_nz[c] } else { nrows };
            *bp.add(c) += dot(
                std::slice::from_raw_parts(jp.add(c * nrows), k_b),
                std::slice::from_raw_parts(rp, k_b),
            );
            c += 1;
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn add_dense_syrk_neon_f32(
    j_slice: &[f32],
    rhs_term: &[f32],
    col_nz: &[usize],
    nrows: usize,
    ncols: usize,
    rhs_finite: bool,
    h_rows: usize,
    h_slice: &mut [f32],
    b_slice: &mut [f32],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
    add_dense_syrk_f32::<4>(
        j_slice,
        rhs_term,
        col_nz,
        nrows,
        ncols,
        rhs_finite,
        h_rows,
        h_slice,
        b_slice,
        |mut row_p, cjs, stride, k_lim| {
            let mut acc = [vdupq_n_f32(0.0); 4];
            for k in 0..k_lim {
                let vi = vld1q_f32(row_p);
                for jj in 0..4 {
                    acc[jj] = vaddq_f32(acc[jj], vmulq_f32(vi, vdupq_n_f32(*cjs[jj].add(k))));
                }
                row_p = row_p.add(stride);
            }
            let mut tmp = [[0.0f32; 4]; 4];
            for jj in 0..4 {
                vst1q_f32(tmp[jj].as_mut_ptr(), acc[jj]);
            }
            tmp
        },
        |mut row_p, rp, bp_c, stride, k_lim| {
            let mut acc = vdupq_n_f32(0.0);
            for k in 0..k_lim {
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(row_p), vdupq_n_f32(*rp.add(k))));
                row_p = row_p.add(stride);
            }
            vst1q_f32(bp_c, vaddq_f32(vld1q_f32(bp_c), acc));
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn add_dense_syrk_avx2_f32(
    j_slice: &[f32],
    rhs_term: &[f32],
    col_nz: &[usize],
    nrows: usize,
    ncols: usize,
    rhs_finite: bool,
    h_rows: usize,
    h_slice: &mut [f32],
    b_slice: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    add_dense_syrk_f32::<8>(
        j_slice,
        rhs_term,
        col_nz,
        nrows,
        ncols,
        rhs_finite,
        h_rows,
        h_slice,
        b_slice,
        |mut row_p, cjs, stride, k_lim| {
            let mut acc = [_mm256_setzero_ps(); 4];
            for k in 0..k_lim {
                let vi = _mm256_loadu_ps(row_p);
                for jj in 0..4 {
                    acc[jj] =
                        _mm256_add_ps(acc[jj], _mm256_mul_ps(vi, _mm256_set1_ps(*cjs[jj].add(k))));
                }
                row_p = row_p.add(stride);
            }
            let mut tmp = [[0.0f32; 8]; 4];
            for jj in 0..4 {
                _mm256_storeu_ps(tmp[jj].as_mut_ptr(), acc[jj]);
            }
            tmp
        },
        |mut row_p, rp, bp_c, stride, k_lim| {
            let mut acc = _mm256_setzero_ps();
            for k in 0..k_lim {
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_loadu_ps(row_p), _mm256_set1_ps(*rp.add(k))),
                );
                row_p = row_p.add(stride);
            }
            _mm256_storeu_ps(bp_c, _mm256_add_ps(_mm256_loadu_ps(bp_c), acc));
        },
    );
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
                    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
                        #[cfg(target_arch = "x86_64")]
                        let use_simd = std::is_x86_feature_detected!("avx2");
                        #[cfg(target_arch = "aarch64")]
                        let use_simd = true;
                        if use_simd {
                            // SAFETY: TypeId guarantees `S == f32`, caller guarantees `h` and `b` cover `ncols`.
                            unsafe {
                                let j_f32 = std::slice::from_raw_parts(
                                    j_slice.as_ptr().cast::<f32>(),
                                    j_slice.len(),
                                );
                                let r_f32 = std::slice::from_raw_parts(
                                    rhs_term.as_ptr().cast::<f32>(),
                                    rhs_term.len(),
                                );
                                let h_f32 = std::slice::from_raw_parts_mut(
                                    h_slice.as_mut_ptr().cast::<f32>(),
                                    h_slice.len(),
                                );
                                let b_f32 = std::slice::from_raw_parts_mut(
                                    b_slice.as_mut_ptr().cast::<f32>(),
                                    b_slice.len(),
                                );
                                #[cfg(target_arch = "aarch64")]
                                add_dense_syrk_neon_f32(
                                    j_f32, r_f32, col_nz, nrows, ncols, rhs_finite, h_rows, h_f32,
                                    b_f32,
                                );
                                #[cfg(target_arch = "x86_64")]
                                add_dense_syrk_avx2_f32(
                                    j_f32, r_f32, col_nz, nrows, ncols, rhs_finite, h_rows, h_f32,
                                    b_f32,
                                );
                            }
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
    #[test]
    fn prior_preserves_constant_free_cost_and_rejects_shapes() {
        let j = DMatrix::from_column_slice(2, 1, &[2.0, 3.0]);
        let r = DVector::from_column_slice(&[1.0, -1.0]);
        let delta = DVector::repeat(1, 2.0);
        assert!(PriorLinearization::new(&j, &DVector::zeros(1), &delta).is_err());
        let prior = PriorLinearization::new(&j, &r, &delta).unwrap();
        assert_eq!(prior.error(), 24.0);
        assert_eq!(prior.model_cost_change(&DVector::repeat(1, -1.0)), 18.5);
    }
}
