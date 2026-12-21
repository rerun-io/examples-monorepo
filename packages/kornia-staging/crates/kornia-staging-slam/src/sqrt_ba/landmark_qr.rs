//! Numerical elimination over caller-owned padded landmark rows.
use kornia_staging_algebra::{
    linalg::qr::{apply_householder_unchecked, make_householder_unchecked, Givens},
    Scalar,
};
use nalgebra::{DMatrixView, Matrix3, Vector3};

use super::{with_zero_buf, SqrtBaError};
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
    /// Validate dimensions and active columns once.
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
    /// Recover the active column buffer for the next window layout.
    pub fn into_active_columns(self) -> Vec<usize> {
        self.active_cols
    }
    /// Whether the last elimination transformed every column, including inactive columns.
    #[inline]
    pub fn used_full_width(&self) -> bool {
        self.qr_full_width
    }
    /// Three reflections over active columns, at full width for non-finite axes.
    pub fn eliminate_householder_unchecked(&mut self, packed: &mut [S]) {
        self.qr_full_width = false;
        with_zero_buf(self.num_rows, S::zero(), |work| {
            for k in 0..3 {
                // Exclude damping rows; guard sparse blocks with fewer than two observations.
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
                    // Non-finite axes must propagate through unobserved columns.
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
        });
    }

    /// Three reflections over compact `[active_cols | J_l(3) | r(1)]` storage; returns `false` if
    /// any axis is non-finite (caller expands to full width for NaN propagation).
    pub fn eliminate_householder_compact(&mut self, compact: &mut [S]) -> bool {
        self.eliminate_compact(compact, None)
    }

    /// Eliminate the landmark and pack finite, undamped Q₂ rows for dense assembly.
    /// Like compact elimination, returns false on a non-finite axis.
    pub fn eliminate_householder_packed(&mut self, compact: &mut [S], packed: &mut Vec<S>) -> bool {
        self.eliminate_compact(compact, Some(packed))
    }

    fn eliminate_compact(&mut self, compact: &mut [S], mut packed: Option<&mut Vec<S>>) -> bool {
        self.qr_full_width = false;
        let rows = self.num_rows;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let live = rows - 3;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let cols = self.compact_landmark_column();
        assert_eq!(compact.len(), rows * self.compact_columns());
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        #[allow(unsafe_code)]
        if kornia_staging_algebra::linalg::simd::simd_tier()
            != kornia_staging_algebra::linalg::simd::SimdTier::Scalar
            && cols >= 4
        {
            type ReflectTracksFn = unsafe fn(*mut f32, usize, Option<*mut f32>) -> Option<bool>;
            let kernel: Option<ReflectTracksFn> = match live {
                4 => Some(reflect_tracks::<4>),
                6 => Some(reflect_tracks::<6>),
                8 => Some(reflect_tracks::<8>),
                10 => Some(reflect_tracks::<10>),
                12 => Some(reflect_tracks::<12>),
                14 => Some(reflect_tracks::<14>),
                _ => None,
            };
            if let (Some(kernel), Some(compact_f32)) = (
                kernel,
                kornia_staging_algebra::linalg::simd::as_f32_slice_mut(compact),
            ) {
                let stride = super::dense::packed_row_stride(cols);
                let dst = packed.as_mut().and_then(|out| {
                    out.resize((live - 3) * stride, S::zero());
                    kornia_staging_algebra::linalg::simd::as_f32_slice_mut(out.as_mut_slice())
                        .map(<[f32]>::as_mut_ptr)
                });
                // SAFETY: active SIMD tier guarantees AVX2 or NEON. Each of cols + 4 columns
                // has live + 3 rows. Optional output holds live - 3 padded rows.
                let result = unsafe { kernel(compact_f32.as_mut_ptr(), cols, dst) };
                if let Some(finite) = result {
                    if !finite {
                        if let Some(out) = packed {
                            out.clear();
                        }
                    }
                    return true;
                }
                // A non-finite axis leaves compact unchanged. Replay the ordinary
                // path to preserve partial updates before full-width fallback.
            }
        }
        let ok = self.eliminate_standard(compact);
        if let Some(out) = packed {
            super::DenseBlock::new_compact(self, compact)
                .undamped()
                .pack_rows(out);
        }
        ok
    }

    fn eliminate_standard(&mut self, compact: &mut [S]) -> bool {
        let (compact_cols, lm_col) = (self.compact_columns(), self.compact_landmark_column());
        debug_assert_eq!(compact.len(), self.num_rows * compact_cols);
        with_zero_buf(self.num_rows, S::zero(), |work| {
            for k in 0..3 {
                let remaining_rows: usize = self.num_rows.saturating_sub(k + 3);
                if remaining_rows == 0 {
                    continue;
                }
                let start = (lm_col + k) * self.num_rows + k;
                let column = &compact[start..start + remaining_rows];
                let (tau, _) = make_householder_unchecked(column, &mut work[..remaining_rows]);
                let axis = &work[..remaining_rows];
                if !axis.iter().fold(true, |ok, value| ok & value.is_finite()) {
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
        })
    }
    fn back_substitute_common(
        &self,
        storage: &[S],
        lm_col: usize,
        res_col: usize,
        fill_qj: impl FnOnce(&mut [S]),
    ) -> BackSubstitution<S> {
        let mut q1jl: Matrix3<S> = Matrix3::zeros();
        for r in 0..3 {
            for col in r..3 {
                q1jl[(r, col)] = storage[(lm_col + col) * self.num_rows + r];
            }
        }
        let det: S = (q1jl[(0, 0)] * q1jl[(1, 1)] * q1jl[(2, 2)]).abs();
        if det == S::zero() {
            return BackSubstitution::Singular;
        }
        let q2_rows: usize = self.num_rows - 3;
        with_zero_buf(q2_rows.max(3), S::zero(), |qj_buf| {
            fill_qj(qj_buf);
            let mut rhs: Vector3<S> = Vector3::zeros();
            for r in 0..3 {
                rhs[r] = storage[res_col * self.num_rows + r] + qj_buf[r];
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
            let res_slice = &storage[res_col * self.num_rows..res_col * self.num_rows + q2_rows];
            // Only the first three rows contain the triangular landmark block.
            // Fold each landmark term separately before adding it to QJ.
            for r in 0..3 {
                let mut lm = S::zero();
                for k in r..3 {
                    lm += q1jl[(r, k)] * inc[k];
                }
                qj_buf[r] += lm;
            }
            let mut diff = S::zero();
            for (&qj, &res) in qj_buf.iter().zip(res_slice) {
                diff += qj * (half * qj + res);
            }
            if !inc.iter().all(|v| v.is_finite()) || !diff.is_finite() {
                return BackSubstitution::NonFinite;
            }
            BackSubstitution::Solved {
                increment: inc.into(),
                determinant: det,
                cost_term: diff,
            }
        })
    }

    /// Back-substitute directly over compact `[active_cols | J_l(3) | r(1)]` storage.
    pub fn back_substitute_compact(
        &self,
        compact: &[S],
        pose_inc: &[S],
        pose_inc_is_finite: bool,
    ) -> BackSubstitution<S> {
        debug_assert_eq!(compact.len(), self.num_rows * self.compact_columns());
        if !pose_inc_is_finite {
            // Preserve Singular-before-NonFinite precedence.
            let lm = self.compact_landmark_column();
            let det = (compact[lm * self.num_rows]
                * compact[(lm + 1) * self.num_rows + 1]
                * compact[(lm + 2) * self.num_rows + 2])
                .abs();
            return if det == S::zero() {
                BackSubstitution::Singular
            } else {
                BackSubstitution::NonFinite
            };
        }
        self.back_substitute_common(
            compact,
            self.compact_landmark_column(),
            self.compact_residual_column(),
            |qj| accumulate_compact_qj(compact, self.num_rows, &self.active_cols, pose_inc, qj),
        )
    }

    /// Givens QR (Golub & Van Loan Algorithm 5.2.4), retained to check Householder elimination.
    pub fn eliminate_givens_unchecked(&mut self, packed: &mut [S]) {
        self.qr_full_width = true;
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
    /// `pose_inc_is_finite == false` retains all zero-times-NaN multiplications.
    pub fn back_substitute_unchecked(
        &self,
        packed: &[S],
        pose_inc: &[S],
        pose_inc_is_finite: bool,
    ) -> BackSubstitution<S> {
        let storage = DMatrixView::from_slice(packed, self.num_rows, self.columns());
        self.back_substitute_common(packed, self.lm_idx, self.res_idx, |qj_buf| {
            for (r, slot) in qj_buf.iter_mut().enumerate() {
                let mut acc = S::zero();
                for k in self.back_substitution_columns(pose_inc_is_finite) {
                    acc += storage[(r, k)] * pose_inc[k];
                }
                *slot = acc;
            }
        })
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

/// Accumulate `qj = sum_i compact_col[i] * pose[active[i]]` across `VECTORS` 8-lane SIMD vectors.
///
/// # Safety
/// - The CPU must support AVX2 (on x86_64) or NEON (on aarch64).
/// - `8 <= qj.len() <= 8 * VECTORS` and `stride >= qj.len()`.
/// - `compact` must be readable for `active.len()` columns of stride `stride` (each covering at least
///   `qj.len()` elements), and every `col` in `active` must satisfy `col < pose.len()`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn accumulate_compact_qj_simd_f32<const VECTORS: usize>(
    compact: *const f32,
    stride: usize,
    active: &[usize],
    pose: &[f32],
    qj: &mut [f32],
) {
    use kornia_staging_algebra::linalg::simd::F32x8;
    debug_assert!(qj.len() >= 8 && qj.len() <= 8 * VECTORS && stride >= qj.len());
    // Each output lane uses exactly the same ascending column order.
    // Overlap the final vector to avoid a scalar tail. Gather each pose
    // coefficient only once, even for a long track.
    let offsets: [usize; VECTORS] = std::array::from_fn(|i| (8 * i).min(qj.len() - 8));
    let mut sums = [F32x8::zero(); VECTORS];
    for (i, &col) in active.iter().enumerate() {
        let x = F32x8::splat(pose[col]);
        let p = compact.add(i * stride);
        for j in 0..VECTORS {
            sums[j] = F32x8::load(p.add(offsets[j])).mul_add(x, sums[j]);
        }
    }
    for j in 0..VECTORS {
        sums[j].store(qj.as_mut_ptr().add(offsets[j]));
    }
}

#[inline]
fn accumulate_compact_qj<S: Scalar>(
    compact: &[S],
    num_rows: usize,
    active_cols: &[usize],
    pose_inc: &[S],
    qj: &mut [S],
) {
    let m = qj.len();
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if (4..=48).contains(&m)
        && kornia_staging_algebra::linalg::simd::simd_tier()
            != kornia_staging_algebra::linalg::simd::SimdTier::Scalar
    {
        use kornia_staging_algebra::linalg::simd::{as_f32_slice, as_f32_slice_mut, F32x4};
        if let (Some(pose), Some(dst), Some(compact_f32)) = (
            as_f32_slice(pose_inc),
            as_f32_slice_mut(qj),
            as_f32_slice(compact),
        ) {
            assert!(m <= num_rows && active_cols.len() <= compact_f32.len() / num_rows);
            let src = compact_f32.as_ptr();
            // SAFETY: active SIMD tier guarantees ISA support. All columns
            // contain at least m values. The first and last vectors, including
            // overlapping lanes, lie inside the m-row slice.
            unsafe {
                if m < 8 {
                    let mut lo = F32x4::zero();
                    let mut hi = F32x4::zero();
                    for (i, &col) in active_cols.iter().enumerate() {
                        let x = F32x4::splat(pose[col]);
                        let p = src.add(i * num_rows);
                        lo = F32x4::load(p).mul_add(x, lo);
                        hi = F32x4::load(p.add(m - 4)).mul_add(x, hi);
                    }
                    lo.store(dst.as_mut_ptr());
                    hi.store(dst.as_mut_ptr().add(m - 4));
                } else {
                    macro_rules! dispatch {
                        ($($n:literal),*) => {
                            match m.div_ceil(8) {
                                $($n => accumulate_compact_qj_simd_f32::<$n>(src, num_rows, active_cols, pose, dst),)*
                                _ => unreachable!(),
                            }
                        };
                    }
                    dispatch!(1, 2, 3, 4, 5, 6);
                }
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

/// Apply three landmark Householder reflections in register-transposed 4-column panels and
/// optionally write packed Q₂ rows to `packed`.
///
/// Returns `None` if any reflection axis is non-finite (leaving `mat` unchanged), or
/// `Some(all_finite)` after updating `mat` (and `packed` if provided).
///
/// # Safety
/// - The CPU must support AVX2 (on x86_64) or NEON (on aarch64).
/// - `N >= 4` and `cols >= 4`.
/// - `mat` must point to a writable column-major `(N + 3) × (cols + 4)` `f32` matrix.
/// - If `packed` is `Some(dst)`, `dst` must be writable for `(N - 3) * packed_row_stride(cols)`
///   `f32` elements and must not overlap `mat`.
// Each lane holds one pose column. The row-major panel stays in registers
// across all three axes and can be written directly to the packed output.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn reflect_tracks<const N: usize>(
    mat: *mut f32,
    cols: usize,
    packed: Option<*mut f32>,
) -> Option<bool> {
    use kornia_staging_algebra::linalg::simd::F32x4 as V;
    debug_assert!(N >= 4 && cols >= 4);
    let rows = N + 3;
    let stride = super::dense::packed_row_stride(cols);
    let load = |ptrs: [*mut f32; 4]| {
        let mut panel = [V::zero(); N];
        for r in (0..N).step_by(4) {
            let values = V::transpose(ptrs.map(|p| V::load(p.add(r))));
            let count = (N - r).min(4);
            panel[r..r + count].copy_from_slice(&values[..count]);
        }
        panel
    };
    let store = |ptrs: [*mut f32; 4], panel: [V; N]| {
        for r in (0..N - 3).step_by(4) {
            let columns = V::transpose(std::array::from_fn(|j| panel[r + j]));
            for (p, v) in ptrs.into_iter().zip(columns) {
                v.store(p.add(r));
            }
        }
        for (r, v) in panel.iter().enumerate().skip(N & !3) {
            for (p, x) in ptrs.into_iter().zip(v.to_array()) {
                *p.add(r) = x;
            }
        }
    };
    let reflect = |panel: &mut [V; N], axes: &[[f32; N]; 3], active: [bool; 3], k: usize| {
        if !active[k] {
            return;
        }
        // Match dot8: accumulate groups of eight, fold high into low,
        // then add the remaining products in increasing row order.
        let product = |r: usize| V::splat(axes[k][r]).mul(panel[r]);
        let mut dot = V::zero();
        // At most one complete group for these track sizes.
        let mut start = k;
        if N - k >= 8 {
            for j in k..k + 4 {
                dot = dot.add(product(j).add(product(j + 4)));
            }
            start += 8;
        }
        for r in start..N {
            dot = dot.add(product(r));
        }
        let factor = dot.mul(V::splat(-2.));
        for (v, &a) in panel[k..].iter_mut().zip(&axes[k][k..]) {
            *v = factor.update_nonzero(V::splat(a), *v);
        }
    };
    let last = std::array::from_fn(|j| mat.add((cols + j) * rows));
    let mut tail = load(last);
    let mut axes = [[0.; N]; 3];
    let mut active = [false; 3];
    let mut build = |k: usize| {
        let column = tail.map(|v| v.to_array()[k]);
        active[k] = make_householder_unchecked(&column[k..], &mut axes[k][k..]).0;
        if !axes[k].iter().fold(true, |ok, v| ok & v.is_finite()) {
            return None;
        }
        reflect(&mut tail, &axes, active, k);
        Some(())
    };
    build(0)?;
    build(1)?;
    build(2)?;
    store(last, tail);
    let mut finite = V::zero();
    for c in (0..cols).step_by(4) {
        // Duplicate the last column into unused lanes. All reads precede
        // all stores, so those lanes write identical bits at the same address.
        let ptrs: [_; 4] = std::array::from_fn(|j| mat.add((c + j).min(cols - 1) * rows));
        let mut panel = load(ptrs);
        reflect(&mut panel, &axes, active, 0);
        reflect(&mut panel, &axes, active, 1);
        reflect(&mut panel, &axes, active, 2);
        store(ptrs, panel);
        if let Some(dst) = packed {
            for (r, v) in panel.into_iter().enumerate() {
                if r >= 3 {
                    let out = dst.add((r - 3) * stride + c);
                    v.store(out);
                    finite = v.mul_add(V::zero(), finite);
                }
            }
        }
    }
    if let Some(dst) = packed {
        for r in 3..N {
            let out = dst.add((r - 3) * stride + cols);
            *out = *mat.add((cols + 3) * rows + r);
            if !(*out).is_finite() {
                return Some(false);
            }
            std::ptr::write_bytes(out.add(1), 0, stride - cols - 1);
        }
    }
    Some(finite.to_array().iter().all(|v| v.is_finite()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;
    #[test]
    fn compact_reflections_match_full_columns_bit_for_bit() {
        for observations in 2..=26 {
            for cols in [4, 5, 6, 7, 12, 18, 24, 30] {
                let mut qr =
                    LandmarkQr::<f32>::new(observations, cols, (0..cols).collect()).unwrap();
                let mut full = DMatrix::zeros(qr.rows(), qr.columns());
                for c in (0..cols).chain(qr.landmark_column()..qr.columns()) {
                    for r in 0..2 * observations {
                        if (r + c) % 3 != 0 {
                            full[(r, c)] = ((17 * r + 31 * c) as f32).sin();
                        }
                    }
                }
                let mut compact: Vec<_> = (0..cols)
                    .chain(qr.landmark_column()..qr.columns())
                    .flat_map(|c| full.column(c).as_slice().to_vec())
                    .collect();
                qr.eliminate_householder_unchecked(full.as_mut_slice());
                let mut packed = vec![f32::NAN; 512];
                assert!(qr.eliminate_householder_packed(&mut compact, &mut packed));
                let mut expected = Vec::new();
                super::super::DenseBlock::new_compact(&qr, &compact)
                    .undamped()
                    .pack_rows(&mut expected);
                assert_eq!(
                    packed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                let step: Vec<_> = (0..cols).map(|i| (i as f32).cos()).collect();
                assert_eq!(
                    qr.back_substitute_compact(&compact, &step, true),
                    qr.back_substitute_unchecked(full.as_slice(), &step, true)
                );
                for (actual, c) in compact
                    .chunks_exact(qr.rows())
                    .zip((0..cols).chain(qr.landmark_column()..qr.columns()))
                {
                    for (&a, &b) in actual.iter().zip(full.column(c).iter()) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{observations} observations, column {c}"
                        );
                    }
                }
            }
        }
    }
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
