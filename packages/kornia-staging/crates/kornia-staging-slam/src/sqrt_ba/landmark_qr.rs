//! Numerical elimination over caller-owned padded landmark rows.
use kornia_staging_algebra::{
    linalg::qr::{apply_householder_unchecked, make_householder_unchecked, Givens},
    Scalar,
};
use nalgebra::{DMatrixView, Matrix3, Vector3};

use super::SqrtBaError;
/// Outcome of the original triangular solve. A non-finite result must never be
/// applied to a landmark, but QR itself preserves full-width NaN propagation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BackSubstitution<S: Scalar> {
    /// The absolute product of the triangular diagonal is exactly zero.
    Singular,
    /// The solve or model-cost contraction produced a non-finite value.
    NonFinite,
    /// A finite landmark increment and the model-cost term to subtract.
    Solved {
        /// Increment of [direction x, direction y, inverse distance].
        increment: [S; 3],
        /// Absolute, left-associated product of the triangular diagonal.
        determinant: S,
        /// Caller subtracts this term from its model cost change, in block order.
        cost_term: S,
    },
}
/// Validated padded layout, active pose columns and reusable reflection scratch.
/// Storage stays with the caller. Assemble rows before elimination: inactive
/// pose columns and the final three damping rows must initially be zero.
#[derive(Debug, Clone, PartialEq)]
pub struct LandmarkQr<S: Scalar> {
    active_cols: Vec<usize>,
    qr_full_width: bool,
    padding_idx: usize,
    lm_idx: usize,
    res_idx: usize,
    num_rows: usize,
    _scalar: std::marker::PhantomData<S>,
}
impl<S: Scalar> LandmarkQr<S> {
    /// Validate dimensions and active columns once and allocate reusable scratch.
    /// Rows are `2*observations+3`; columns are pose, padding to four, landmark(3), residual.
    /// # Errors
    /// Rejects overflowing/unaddressable dimensions and unsorted, duplicate or out-of-range active columns.
    /// ```
    /// use kornia_staging_slam::sqrt_ba::LandmarkQr;
    /// let mut qr = LandmarkQr::<f64>::new(2, 6, (0..6).collect())?;
    /// let mut storage = vec![0.0; qr.rows()*qr.columns()];
    /// qr.eliminate_householder_unchecked(&mut storage);
    /// # Ok::<(), kornia_staging_slam::sqrt_ba::SqrtBaError>(())
    /// ```
    pub fn new(
        observations: usize,
        pose_columns: usize,
        active_cols: Vec<usize>,
    ) -> Result<Self, SqrtBaError> {
        let padding_idx = pose_columns;
        let num_rows = observations
            .checked_mul(2)
            .and_then(|n| n.checked_add(3))
            .ok_or(SqrtBaError::LayoutOverflow)?;
        let padding_size = (4 - padding_idx % 4) % 4;
        let lm_idx = padding_idx
            .checked_add(padding_size)
            .ok_or(SqrtBaError::LayoutOverflow)?;
        let res_idx = lm_idx.checked_add(3).ok_or(SqrtBaError::LayoutOverflow)?;
        let num_cols = res_idx.checked_add(1).ok_or(SqrtBaError::LayoutOverflow)?;
        if !num_rows
            .checked_mul(num_cols)
            .and_then(|n| n.checked_mul(size_of::<S>()))
            .is_some_and(|n| n <= isize::MAX as usize)
        {
            return Err(SqrtBaError::BlockTooLarge {
                rows: num_rows,
                cols: num_cols,
            });
        }
        if active_cols.last().is_some_and(|&c| c >= padding_idx)
            || active_cols.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(SqrtBaError::ActiveColumns);
        }
        Ok(Self {
            active_cols,
            qr_full_width: false,
            padding_idx,
            lm_idx,
            res_idx,
            num_rows,
            _scalar: std::marker::PhantomData,
        })
    }
    /// Column count of compact storage `[active_cols | J_l(3) | r(1)]`.
    #[inline]
    pub fn compact_columns(&self) -> usize {
        self.active_cols.len() + 4
    }
    /// Compact offset of the three landmark columns.
    #[inline]
    pub fn compact_landmark_column(&self) -> usize {
        self.active_cols.len()
    }
    /// Compact offset of the residual column.
    #[inline]
    pub fn compact_residual_column(&self) -> usize {
        self.active_cols.len() + 3
    }
    /// Total rows, including the three zero damping rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.num_rows
    }
    /// Padded column count.
    #[inline]
    pub fn columns(&self) -> usize {
        // The constructor checked this addition; the residual is the final column.
        self.res_idx + 1
    }
    /// Pose width before padding.
    #[inline]
    pub fn pose_columns(&self) -> usize {
        self.padding_idx
    }
    /// Offset of the three landmark columns.
    #[inline]
    pub fn landmark_column(&self) -> usize {
        self.lm_idx
    }
    /// Offset of the residual column.
    #[inline]
    pub fn residual_column(&self) -> usize {
        self.res_idx
    }
    /// Ascending unique pose columns written by row assembly.
    #[inline]
    pub fn active_columns(&self) -> &[usize] {
        &self.active_cols
    }
    /// Whether the last elimination transformed every column, including inactive columns.
    #[inline]
    pub fn used_full_width(&self) -> bool {
        self.qr_full_width
    }
    /// Three reflections over active columns, at full width for non-finite axes.
    /// Storage must match the validated layout. Initial inactive columns must be zero.
    pub fn eliminate_householder_unchecked(&mut self, packed: &mut [S]) {
        self.qr_full_width = false;
        let mut stack_axis = [S::zero(); 64];
        let mut heap_axis: Vec<S> = Vec::new();
        let work: &mut [S] = if self.num_rows <= stack_axis.len() {
            &mut stack_axis[..self.num_rows]
        } else {
            heap_axis.resize(self.num_rows, S::zero());
            &mut heap_axis
        };
        for k in 0..3 {
            // Exclude damping rows from reflection. Skip an empty reflection when fewer
            // than two observations leave insufficient rows; malformed sparse blocks must
            // not cause an out-of-range access.
            let remaining_rows: usize = self.num_rows.saturating_sub(k + 3);
            if remaining_rows == 0 {
                continue;
            }
            let (tau, _beta) = make_householder_unchecked(
                &packed[(self.lm_idx + k) * self.num_rows + k
                    ..(self.lm_idx + k) * self.num_rows + k + remaining_rows],
                work,
            );
            let axis = &work[..remaining_rows];
            if axis.iter().all(|value| value.is_finite()) {
                // A finite reflection leaves an untouched zero column at zero.
                for column in self
                    .active_cols
                    .iter()
                    .copied()
                    .chain(self.lm_idx..self.columns())
                {
                    apply_householder_unchecked(
                        &mut packed[column * self.num_rows + k..],
                        remaining_rows,
                        1,
                        self.num_rows,
                        axis,
                        tau,
                    );
                }
            } else {
                // Non-finite axes must propagate through the unobserved columns.
                self.qr_full_width = true;
                apply_householder_unchecked(
                    &mut packed[k..],
                    remaining_rows,
                    self.columns(),
                    self.num_rows,
                    axis,
                    tau,
                );
            }
        }
    }

    /// Three reflections over compact `[active_cols | J_l(3) | r(1)]` storage in one contiguous
    /// pass per reflection. Returns `false` if any reflection axis is non-finite (caller should
    /// expand to full width and call [`Self::eliminate_householder_unchecked`] for NaN propagation).
    pub fn eliminate_householder_compact(&mut self, compact: &mut [S]) -> bool {
        self.qr_full_width = false;
        let compact_cols = self.compact_columns();
        let lm_col = self.compact_landmark_column();
        debug_assert_eq!(compact.len(), self.num_rows * compact_cols);
        let mut stack_axis = [S::zero(); 64];
        let mut heap_axis: Vec<S> = Vec::new();
        let work: &mut [S] = if self.num_rows <= stack_axis.len() {
            &mut stack_axis[..self.num_rows]
        } else {
            heap_axis.resize(self.num_rows, S::zero());
            &mut heap_axis
        };
        for k in 0..3 {
            let remaining_rows: usize = self.num_rows.saturating_sub(k + 3);
            if remaining_rows == 0 {
                continue;
            }
            let (tau, _beta) = make_householder_unchecked(
                &compact[(lm_col + k) * self.num_rows + k
                    ..(lm_col + k) * self.num_rows + k + remaining_rows],
                work,
            );
            let axis = &work[..remaining_rows];
            if !axis.iter().all(|value| value.is_finite()) {
                return false;
            }
            apply_householder_unchecked(
                &mut compact[k..],
                remaining_rows,
                compact_cols,
                self.num_rows,
                axis,
                tau,
            );
        }
        true
    }

    /// Back-substitute directly over compact `[active_cols | J_l(3) | r(1)]` storage.
    pub fn back_substitute_compact(
        &self,
        compact: &[S],
        pose_inc: &[S],
        pose_inc_is_finite: bool,
    ) -> BackSubstitution<S> {
        let compact_cols = self.compact_columns();
        let lm_col = self.compact_landmark_column();
        let res_col = self.compact_residual_column();
        debug_assert_eq!(compact.len(), self.num_rows * compact_cols);
        let storage = DMatrixView::from_slice(compact, self.num_rows, compact_cols);
        let mut q1jl: Matrix3<S> = Matrix3::zeros();
        for r in 0..3 {
            for col in r..3 {
                q1jl[(r, col)] = storage[(r, lm_col + col)];
            }
        }
        let det: S = (q1jl[(0, 0)] * q1jl[(1, 1)] * q1jl[(2, 2)]).abs();
        if det == S::zero() {
            return BackSubstitution::Singular;
        }
        if !pose_inc_is_finite {
            return BackSubstitution::NonFinite;
        }
        let q2_rows: usize = self.num_rows - 3;
        let active_rows: usize = q2_rows.max(3);
        let mut qj_stack = [S::zero(); 64];
        let mut qj_heap: Vec<S> = Vec::new();
        let qj_buf: &mut [S] = if active_rows <= qj_stack.len() {
            &mut qj_stack[..active_rows]
        } else {
            qj_heap.resize(active_rows, S::zero());
            &mut qj_heap
        };
        accumulate_compact_qj(
            compact,
            self.num_rows,
            &self.active_cols,
            pose_inc,
            qj_buf,
        );
        let mut rhs: Vector3<S> = Vector3::zeros();
        for r in 0..3 {
            rhs[r] = compact[res_col * self.num_rows + r] + qj_buf[r];
        }
        let mut inc: Vector3<S> = Vector3::zeros();
        for r in (0..3usize).rev() {
            let mut acc: S = S::zero();
            for k in (r + 1)..3 {
                acc += q1jl[(r, k)] * inc[k];
            }
            inc[r] = (rhs[r] - acc) / q1jl[(r, r)];
        }
        inc = -inc;
        let half = S::from_literal(0.5);
        let res_slice = &compact[res_col * self.num_rows..res_col * self.num_rows + q2_rows];
        let mut diff: S = S::zero();
        for r in 0..q2_rows {
            let mut qj: S = qj_buf[r];
            if r < 3 {
                let mut lm = S::zero();
                for k in r..3 {
                    lm += compact[(lm_col + k) * self.num_rows + r] * inc[k];
                }
                qj += lm;
            }
            diff += qj * (half * qj + res_slice[r]);
        }
        if !inc.iter().all(|v| v.is_finite()) || !diff.is_finite() {
            return BackSubstitution::NonFinite;
        }
        BackSubstitution::Solved {
            increment: inc.into(),
            determinant: det,
            cost_term: diff,
        }
    }

    /// Givens QR (Golub & Van Loan Algorithm 5.2.4), retained to check Householder elimination.
    /// Storage must match the validated layout.
    pub fn eliminate_givens_unchecked(&mut self, packed: &mut [S]) {
        self.qr_full_width = true;
        // Guard empty observation sets before subtracting the row offset.
        if self.num_rows < 4 {
            return;
        }
        for n in 0..3 {
            let mut m: usize = self.num_rows - 4;
            while m > n {
                let rot = Givens::cancel_y(
                    packed[(self.lm_idx + n) * self.num_rows + m - 1],
                    packed[(self.lm_idx + n) * self.num_rows + m],
                );
                rot.apply_unchecked(&mut packed[m - 1..], self.columns(), self.num_rows);
                m -= 1;
            }
        }
    }

    /// Recover a step after the caller established both packed lengths.
    /// `pose_inc_is_finite` is shared across blocks by the absolute-system caller;
    /// false retains all zero-times-NaN multiplications of the original kernel.
    pub fn back_substitute_unchecked(
        &self,
        packed: &[S],
        pose_inc: &[S],
        pose_inc_is_finite: bool,
    ) -> BackSubstitution<S> {
        let storage = DMatrixView::from_slice(packed, self.num_rows, self.columns());
        // `Q1Jl`, the upper triangle of the 3x3 at the top of the
        // landmark columns.
        let mut q1jl: Matrix3<S> = Matrix3::zeros();
        for r in 0..3 {
            for col in r..3 {
                q1jl[(r, col)] = storage[(r, self.lm_idx + col)];
            }
        }

        // The product of the triangular diagonal detects a singular landmark.
        let det: S = (q1jl[(0, 0)] * q1jl[(1, 1)] * q1jl[(2, 2)]).abs();
        if det == S::zero() {
            return BackSubstitution::Singular;
        }
        // `Q1Jr + Q1Jp * pose_inc`.
        let mut rhs: Vector3<S> = Vector3::zeros();
        for r in 0..3 {
            let mut acc: S = S::zero();
            for k in self.back_substitution_columns(pose_inc_is_finite) {
                acc += storage[(r, k)] * pose_inc[k];
            }
            rhs[r] = storage[(r, self.res_idx)] + acc;
        }

        // Back-substitute from the last row, then negate the solution.
        let mut inc: Vector3<S> = Vector3::zeros();
        for r in (0..3usize).rev() {
            let mut acc: S = S::zero();
            for k in (r + 1)..3 {
                acc += q1jl[(r, k)] * inc[k];
            }
            inc[r] = (rhs[r] - acc) / q1jl[(r, r)];
        }
        inc = -inc;

        // No landmark damping is applied before the model cost change. The
        // three damping rows are provably still zero — `storage` starts zeroed,
        // the observations fill rows `0..2*obs`, and both QR paths stop at
        // `num_rows - 3` — so there is nothing to undo.

        // `QJinc = storage.topLeftCorner(num_rows - 3, padding_idx) * pose_inc`
        // then `QJinc.head<3>() += Q1Jl * inc`, folded directly into `diff` without heap allocation.
        let q2_rows: usize = self.num_rows - 3;
        let half = S::from_literal(0.5);
        let mut diff: S = S::zero();
        for r in 0..q2_rows {
            let mut qj: S = S::zero();
            for k in self.back_substitution_columns(pose_inc_is_finite) {
                qj += storage[(r, k)] * pose_inc[k];
            }
            if r < 3 {
                // Separate accumulator keeps addition order bit-exact with `qjinc[r] += (Q1Jl * inc)[r]`.
                let mut lm = S::zero();
                for k in r..3 {
                    lm += storage[(r, self.lm_idx + k)] * inc[k];
                }
                qj += lm;
            }
            diff += qj * (half * qj + storage[(r, self.res_idx)]);
        }
        if !inc.iter().all(|v| v.is_finite()) || !diff.is_finite() {
            return BackSubstitution::NonFinite;
        }
        BackSubstitution::Solved {
            increment: inc.into(),
            determinant: det,
            cost_term: diff,
        }
    }
    /// Finite-axis Householder QR leaves inactive columns at zero. Full-width
    /// QR or a non-finite increment needs the original multiply order.
    fn back_substitution_columns(
        &self,
        pose_inc_is_finite: bool,
    ) -> impl Iterator<Item = usize> + '_ {
        let (active, full) = if pose_inc_is_finite && !self.qr_full_width {
            (self.active_cols.as_slice(), 0..0)
        } else {
            (&[][..], 0..self.padding_idx)
        };
        active.iter().copied().chain(full)
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn accumulate_compact_qj_neon_f32(
    compact: *const f32,
    num_rows: usize,
    xs: &[f32],
    qj: &mut [f32],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
    let m = qj.len();
    let qp = qj.as_mut_ptr();
    let ncols = xs.len();
    let mut r = 0usize;
    while r + 8 <= m {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut col_ptr = compact.add(r);
        for &x in xs {
            let vx = vdupq_n_f32(x);
            a0 = vaddq_f32(a0, vmulq_f32(vld1q_f32(col_ptr), vx));
            a1 = vaddq_f32(a1, vmulq_f32(vld1q_f32(col_ptr.add(4)), vx));
            col_ptr = col_ptr.add(num_rows);
        }
        vst1q_f32(qp.add(r), a0);
        vst1q_f32(qp.add(r + 4), a1);
        r += 8;
    }
    if r + 4 <= m {
        let mut a0 = vdupq_n_f32(0.0);
        let mut col_ptr = compact.add(r);
        for &x in xs {
            let vx = vdupq_n_f32(x);
            a0 = vaddq_f32(a0, vmulq_f32(vld1q_f32(col_ptr), vx));
            col_ptr = col_ptr.add(num_rows);
        }
        vst1q_f32(qp.add(r), a0);
        r += 4;
    }
    while r < m {
        let mut acc = 0.0f32;
        let mut col_ptr = compact.add(r);
        for &x in xs.iter().take(ncols) {
            acc += *col_ptr * x;
            col_ptr = col_ptr.add(num_rows);
        }
        *qp.add(r) = acc;
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_compact_qj_avx2_f32(
    compact: *const f32,
    num_rows: usize,
    xs: &[f32],
    qj: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps,
        _mm_storeu_ps,
    };
    let m = qj.len();
    let qp = qj.as_mut_ptr();
    let mut r = 0usize;
    while r + 16 <= m {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut col_ptr = compact.add(r);
        for &x in xs {
            let vx = _mm256_set1_ps(x);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(col_ptr), vx));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(col_ptr.add(8)), vx));
            col_ptr = col_ptr.add(num_rows);
        }
        _mm256_storeu_ps(qp.add(r), a0);
        _mm256_storeu_ps(qp.add(r + 8), a1);
        r += 16;
    }
    if r + 8 <= m {
        let mut a0 = _mm256_setzero_ps();
        let mut col_ptr = compact.add(r);
        for &x in xs {
            let vx = _mm256_set1_ps(x);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(col_ptr), vx));
            col_ptr = col_ptr.add(num_rows);
        }
        _mm256_storeu_ps(qp.add(r), a0);
        r += 8;
    }
    if r + 4 <= m {
        let mut a0 = _mm_setzero_ps();
        let mut col_ptr = compact.add(r);
        for &x in xs {
            let vx = _mm_set1_ps(x);
            a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(col_ptr), vx));
            col_ptr = col_ptr.add(num_rows);
        }
        _mm_storeu_ps(qp.add(r), a0);
        r += 4;
    }
    while r < m {
        let mut acc = 0.0f32;
        let mut col_ptr = compact.add(r);
        for &x in xs {
            acc += *col_ptr * x;
            col_ptr = col_ptr.add(num_rows);
        }
        *qp.add(r) = acc;
        r += 1;
    }
}

/// Column-major non-FMA `qj[0..m] = compact[0..m, 0..active_cols.len()] * pose_inc[active_cols]`,
/// bit-exact with left-to-right per-row dot products.
#[inline]
fn accumulate_compact_qj<S: Scalar>(
    compact: &[S],
    num_rows: usize,
    active_cols: &[usize],
    pose_inc: &[S],
    qj: &mut [S],
) {
    let m = qj.len();
    let ncols = active_cols.len();
    debug_assert!(m <= num_rows);
    debug_assert!(ncols * num_rows <= compact.len());
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        let mut xs_stack = [0.0f32; 128];
        let mut xs_heap: Vec<f32> = Vec::new();
        let xs: &mut [f32] = if ncols <= xs_stack.len() {
            &mut xs_stack[..ncols]
        } else {
            xs_heap.resize(ncols, 0.0);
            &mut xs_heap
        };
        // SAFETY: TypeId guarantees S == f32.
        let pose_f32: &[f32] =
            unsafe { std::slice::from_raw_parts(pose_inc.as_ptr().cast::<f32>(), pose_inc.len()) };
        for (dst, &col) in xs.iter_mut().zip(active_cols) {
            *dst = pose_f32[col];
        }
        let compact_ptr = compact.as_ptr().cast::<f32>();
        let qj_f32: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(qj.as_mut_ptr().cast::<f32>(), m) };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            accumulate_compact_qj_neon_f32(compact_ptr, num_rows, xs, qj_f32);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                accumulate_compact_qj_avx2_f32(compact_ptr, num_rows, xs, qj_f32);
            }
            return;
        }
    }
    qj.fill(S::zero());
    for (slot, &col) in active_cols.iter().enumerate() {
        let x = pose_inc[col];
        let col_slice = &compact[slot * num_rows..slot * num_rows + m];
        for (acc, &v) in qj.iter_mut().zip(col_slice) {
            *acc += v * x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;
    fn schur_equivalence<S: Scalar>(tolerance: f64) {
        for givens in [false, true] {
            let mut qr = LandmarkQr::<S>::new(4, 6, vec![0, 1, 2, 3, 4, 5]).unwrap();
            let mut matrix = DMatrix::zeros(qr.rows(), qr.columns());
            for r in 0..8 {
                for c in 0..qr.columns() {
                    if (6..qr.landmark_column()).contains(&c) {
                        continue;
                    }
                    matrix[(r, c)] = S::from_literal(((r * 13 + c * 7 + 1) as f64).sin());
                }
            }
            // A well-conditioned landmark system independent of the pose columns.
            for k in 0..3 {
                matrix[(k, qr.landmark_column() + k)] += S::from_literal(5.0);
            }
            let j = matrix.columns(0, 6).into_owned();
            let l = matrix.columns(qr.landmark_column(), 3).into_owned();
            let expected = j.transpose() * &j
                - j.transpose()
                    * &l
                    * (l.transpose() * &l).try_inverse().unwrap()
                    * l.transpose()
                    * &j;
            if givens {
                qr.eliminate_givens_unchecked(matrix.as_mut_slice());
            } else {
                qr.eliminate_householder_unchecked(matrix.as_mut_slice());
            }
            let reduced = matrix.view((3, 0), (qr.rows() - 3, 6));
            let actual = reduced.transpose() * reduced;
            assert!((actual - expected).amax().to_f64() < tolerance);
        }
    }
    #[test]
    fn eliminated_rows_match_schur_complement_in_both_precisions() {
        schur_equivalence::<f64>(1e-11);
        schur_equivalence::<f32>(2e-4);
    }
    #[test]
    fn triangular_solve_and_cost_have_known_values() {
        let qr = LandmarkQr::<f64>::new(2, 0, vec![]).unwrap();
        let mut matrix = DMatrix::zeros(qr.rows(), qr.columns());
        for (i, (diagonal, residual)) in [(2.0, 2.0), (3.0, 6.0), (4.0, 12.0)]
            .into_iter()
            .enumerate()
        {
            matrix[(i, qr.landmark_column() + i)] = diagonal;
            matrix[(i, qr.residual_column())] = residual;
        }
        assert_eq!(
            qr.back_substitute_unchecked(matrix.as_slice(), &[], true),
            BackSubstitution::Solved {
                increment: [-1.0, -2.0, -3.0],
                determinant: 24.0,
                cost_term: -92.0
            }
        );
        matrix[(2, qr.landmark_column() + 2)] = 0.0;
        assert_eq!(
            qr.back_substitute_unchecked(matrix.as_slice(), &[], true),
            BackSubstitution::Singular
        );
    }
    #[test]
    fn nonfinite_reflector_reaches_inactive_columns_and_resets_next_time() {
        let mut qr = LandmarkQr::<f64>::new(2, 6, vec![0]).unwrap();
        let mut data = vec![0.0; qr.rows() * qr.columns()];
        data[qr.landmark_column() * qr.rows()] = f64::NAN;
        qr.eliminate_householder_unchecked(&mut data);
        assert!(qr.used_full_width());
        assert!(data[qr.rows()].is_nan());
        data.fill(0.0);
        qr.eliminate_householder_unchecked(&mut data);
        assert!(!qr.used_full_width());
        qr.eliminate_givens_unchecked(&mut data);
        assert!(qr.used_full_width());
    }
    #[test]
    fn invalid_landmark_layout_is_rejected() {
        assert!(LandmarkQr::<f64>::new(2, 6, vec![4, 3]).is_err());
        assert!(LandmarkQr::<f64>::new(usize::MAX, 6, vec![]).is_err());
        let qr = LandmarkQr::<f64>::new(2, 6, (0..6).collect()).unwrap();
        assert_eq!(
            (
                qr.rows(),
                qr.columns(),
                qr.landmark_column(),
                qr.residual_column()
            ),
            (7, 12, 8, 11)
        );
    }
}
