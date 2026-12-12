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
        let nrows = self.j.nrows();
        let ncols = self.j.ncols();
        out.fill(S::zero());
        let j_slice = self.j.as_slice();
        let d_slice = self.delta.as_slice();
        // Column-major traversal preserves exact left-to-right `col = 0..ncols` summation per row.
        for col in 0..ncols {
            let dj = d_slice[col];
            let j_col = &j_slice[col * nrows..(col + 1) * nrows];
            for (acc, &val) in out.iter_mut().zip(j_col) {
                *acc += val * dj;
            }
        }
    }
    fn error_from_displacement(&self, h_delta: &[S]) -> S {
        let half = S::from_literal(0.5);
        let r_slice = self.residual.as_slice();
        h_delta
            .iter()
            .zip(r_slice)
            .fold(S::zero(), |acc, (&hd, &r)| acc + hd * (half * hd + r))
    }
    /// Constant-free prior cost `deltaᵀ Jᵀ(0.5 J delta + r)`; it can be negative.
    pub fn error(&self) -> S {
        let nrows = self.j.nrows();
        if nrows <= 128 {
            let mut h_delta = [S::zero(); 128];
            self.displacement_into(&mut h_delta[..nrows]);
            self.error_from_displacement(&h_delta[..nrows])
        } else {
            let mut h_delta = vec![S::zero(); nrows];
            self.displacement_into(&mut h_delta);
            self.error_from_displacement(&h_delta)
        }
    }
    /// Add the prior normal equations into an already-validated destination and return its cost.
    /// The caller guarantees room for the prior columns in both matrix dimensions
    /// and the vector. The destination need not be square.
    pub fn add_dense(&self, h: &mut DMatrix<S>, b: &mut DVector<S>) -> S {
        let nrows = self.j.nrows();
        let ncols = self.j.ncols();
        let j_slice = self.j.as_slice();
        let r_slice = self.residual.as_slice();

        let mut stack_hd = [S::zero(); 128];
        let mut heap_hd;
        let h_delta: &mut [S] = if nrows <= 128 {
            &mut stack_hd[..nrows]
        } else {
            heap_hd = vec![S::zero(); nrows];
            &mut heap_hd
        };
        self.displacement_into(h_delta);

        let mut stack_rhs = [S::zero(); 128];
        let mut heap_rhs;
        let rhs_term: &mut [S] = if nrows <= 128 {
            &mut stack_rhs[..nrows]
        } else {
            heap_rhs = vec![S::zero(); nrows];
            &mut heap_rhs
        };
        for k in 0..nrows {
            rhs_term[k] = r_slice[k] + h_delta[k];
        }

        // When all entries of J are finite, `J^T J` is symmetric and trailing exact-zero rows
        // (upper-triangular QR priors) contribute zero to the dot product.
        let all_finite = j_slice.iter().all(|v| v.is_finite());
        let rhs_finite = all_finite && rhs_term.iter().all(|v| v.is_finite());

        if all_finite {
            let mut stack_nz = [0usize; 128];
            let mut heap_nz;
            let col_nz: &mut [usize] = if ncols <= 128 {
                &mut stack_nz[..ncols]
            } else {
                heap_nz = vec![0usize; ncols];
                &mut heap_nz
            };
            for col in 0..ncols {
                let c = &j_slice[col * nrows..(col + 1) * nrows];
                let mut end = nrows;
                while end > 0 && c[end - 1] == S::zero() {
                    end -= 1;
                }
                col_nz[col] = end;
            }
            let h_rows = h.nrows();
            let h_slice = h.as_mut_slice();
            let b_slice = b.as_mut_slice();
            for j in 0..ncols {
                let cj = &j_slice[j * nrows..(j + 1) * nrows];
                let nz_j = col_nz[j];
                for i in 0..=j {
                    let k_end = col_nz[i].min(nz_j);
                    let ci = &j_slice[i * nrows..i * nrows + k_end];
                    let cj_sub = &cj[..k_end];
                    let mut acc = S::zero();
                    for (&a, &c_val) in ci.iter().zip(cj_sub) {
                        acc += a * c_val;
                    }
                    h_slice[j * h_rows + i] += acc;
                    if i != j {
                        h_slice[i * h_rows + j] += acc;
                    }
                }
                let k_b = if rhs_finite { nz_j } else { nrows };
                let mut b_acc = S::zero();
                for (&a, &rv) in cj[..k_b].iter().zip(&rhs_term[..k_b]) {
                    b_acc += a * rv;
                }
                b_slice[j] += b_acc;
            }
        } else {
            for i in 0..ncols {
                let ci = &j_slice[i * nrows..(i + 1) * nrows];
                for j in 0..ncols {
                    let cj = &j_slice[j * nrows..(j + 1) * nrows];
                    let mut acc = S::zero();
                    for (&a, &c_val) in ci.iter().zip(cj) {
                        acc += a * c_val;
                    }
                    h[(i, j)] += acc;
                }
                let mut acc = S::zero();
                for (&a, &rv) in ci.iter().zip(rhs_term.iter()) {
                    acc += a * rv;
                }
                b[i] += acc;
            }
        }
        self.error_from_displacement(h_delta)
    }
    /// Write the prior rows and re-anchor the residual as `J delta + r`.
    /// The caller guarantees enough columns and space through
    /// `start + j.nrows()` in both outputs.
    pub fn write_stacked(&self, output: &mut DMatrix<S>, residual: &mut DVector<S>, start: usize) {
        let nrows = self.j.nrows();
        let ncols = self.j.ncols();
        let out_rows = output.nrows();
        let j_slice = self.j.as_slice();
        let out_slice = output.as_mut_slice();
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
        let nrows = self.j.nrows();
        let ncols = self.j.ncols();
        let j_slice = self.j.as_slice();
        let d_slice = self.delta.as_slice();
        let inc_slice = increment.as_slice();
        let r_slice = self.residual.as_slice();
        let half = S::from_literal(0.5);
        let mut b_jd_stack = [S::zero(); 128];
        let mut j_inc_stack = [S::zero(); 128];
        let mut b_jd_heap = Vec::new();
        let mut j_inc_heap = Vec::new();
        let (b_jd, j_inc): (&mut [S], &mut [S]) = if nrows <= 128 {
            (&mut b_jd_stack[..nrows], &mut j_inc_stack[..nrows])
        } else {
            b_jd_heap.resize(nrows, S::zero());
            j_inc_heap.resize(nrows, S::zero());
            (&mut b_jd_heap, &mut j_inc_heap)
        };
        for col in 0..ncols {
            let dc = d_slice[col];
            let ic = inc_slice[col];
            let j_col = &j_slice[col * nrows..(col + 1) * nrows];
            for r in 0..nrows {
                let v = j_col[r];
                b_jd[r] += v * dc;
                j_inc[r] += v * ic;
            }
        }
        let mut l_diff = S::zero();
        for k in 0..nrows {
            let b_jdelta = b_jd[k] + r_slice[k];
            l_diff -= j_inc[k] * (b_jdelta + half * j_inc[k]);
        }
        l_diff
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
