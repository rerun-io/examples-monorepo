//! Square-root prior arithmetic with fixed left folds.
use super::SqrtBaError;
use kornia_staging_algebra::Scalar;
use nalgebra::{DMatrix, DVector};
/// Borrowed prior Jacobian, residual and current displacement from its frozen origin.
/// The Jacobian is packed column-major; no frame ordering or state is retained.
#[derive(Debug, Clone, Copy)]
pub struct PriorLinearization<'a, S: Scalar> {
    j: &'a DMatrix<S>,
    residual: &'a DVector<S>,
    delta: &'a DVector<S>,
}
#[inline]
fn with_zero_buf<T: Copy, R>(len: usize, zero: T, f: impl FnOnce(&mut [T]) -> R) -> R {
    let mut stack = [zero; 128];
    let mut heap;
    let buf: &mut [T] = if len <= 128 {
        &mut stack[..len]
    } else {
        heap = vec![zero; len];
        &mut heap
    };
    f(buf)
}

#[inline]
fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::zero(), |acc, (&x, &y)| acc + x * y)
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
                    let (h_rows, h_slice, b_slice) = (h.nrows(), h.as_mut_slice(), b.as_mut_slice());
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
        let (out_rows, j_slice, out_slice) = (output.nrows(), self.j.as_slice(), output.as_mut_slice());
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
