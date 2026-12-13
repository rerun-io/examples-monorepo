//! Deterministic dense scatter from packed column-major landmark rows.
use super::{LandmarkQr, SqrtBaError};
use kornia_staging_algebra::Scalar;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
const LANES: usize = 8;
/// Borrowed numerical Q₂ rows; no landmark identity or state is retained.
#[derive(Clone, Copy, Debug)]
pub struct DenseBlock<'a, S: Scalar> {
    qr: &'a LandmarkQr<S>,
    storage: &'a [S],
    compact: bool,
}
impl<'a, S: Scalar> DenseBlock<'a, S> {
    /// Borrow storage belonging to this validated landmark layout.
    /// # Panics
    /// The packed storage length must match the layout.
    #[inline]
    pub fn new(qr: &'a LandmarkQr<S>, storage: &'a [S]) -> Self {
        debug_assert_eq!(storage.len(), qr.rows() * qr.columns());
        Self {
            qr,
            storage,
            compact: false,
        }
    }
    /// Borrow compact `[active_cols | J_l(3) | r(1)]` storage belonging to this landmark layout.
    /// # Panics
    /// The compact storage length must match `qr.rows() * qr.compact_columns()`.
    #[inline]
    pub fn new_compact(qr: &'a LandmarkQr<S>, storage: &'a [S]) -> Self {
        debug_assert_eq!(storage.len(), qr.rows() * qr.compact_columns());
        Self {
            qr,
            storage,
            compact: true,
        }
    }
    #[inline]
    fn q2(&self, row: usize, column: usize) -> S {
        self.storage[3 + row + column * self.qr.rows()]
    }
    fn fill_rows(&self, columns: impl ExactSizeIterator<Item = usize>, rows: &mut Vec<S>) -> usize {
        let live = columns.len();
        let stride = (live + 1).div_ceil(LANES) * LANES;
        rows.clear();
        rows.resize(self.rows() * stride, S::zero());
        if self.compact {
            let active = self.qr.active_columns();
            for (slot, column) in columns.enumerate() {
                if let Ok(local) = active.binary_search(&column) {
                    for r in 0..self.rows() {
                        rows[r * stride + slot] = self.q2(r, local);
                    }
                }
            }
            let res_col = self.qr.compact_residual_column();
            for r in 0..self.rows() {
                rows[r * stride + live] = self.q2(r, res_col);
            }
        } else {
            for (slot, column) in columns.enumerate() {
                for r in 0..self.rows() {
                    rows[r * stride + slot] = self.q2(r, column);
                }
            }
            for r in 0..self.rows() {
                rows[r * stride + live] = self.q2(r, self.qr.residual_column());
            }
        }
        stride
    }
    /// Copy active columns + residual into row-major `rows`, returning `None` if any active or
    /// residual entry is non-finite (or inactive columns are non-zero when `used_full_width()`).
    #[allow(unsafe_code)]
    fn fill_rows_checked(&self, columns: &[usize], rows: &mut Vec<S>) -> Option<usize> {
        if !self.compact && self.qr.used_full_width() {
            if !self.active_writeback_is_exact() {
                return None;
            }
            return Some(self.fill_rows(columns.iter().copied(), rows));
        }
        let live = columns.len();
        let nrows = self.rows();
        let stride = (live + 1).div_ceil(LANES) * LANES;
        let col_stride = self.qr.rows();
        let total = nrows * stride;
        if rows.len() < total {
            rows.resize(total, S::zero());
        } else {
            rows.truncate(total);
        }
        if self.compact && std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
            // SAFETY: TypeId guarantees `S == f32`; `rows.len() == nrows * stride`,
            // `self.storage.len() == col_stride * self.qr.compact_columns()`, and
            // `live < self.qr.compact_columns()` with `res_col = self.qr.compact_residual_column()`.
            let ok = unsafe {
                let src_base = self.storage.as_ptr().cast::<f32>().add(3);
                let dst_base = rows.as_mut_ptr().cast::<f32>();
                let res_col = self.qr.compact_residual_column();
                fill_compact_f32_transpose(
                    src_base, dst_base, nrows, live, col_stride, stride, res_col,
                )
            };
            return ok.then_some(stride);
        }
        // Only padding lanes `(live + 1)..stride` need zeroing; live + residual are overwritten below.
        for r in 0..nrows {
            rows[r * stride + live + 1..(r + 1) * stride].fill(S::zero());
        }
        // `v * 0.0` is `NaN` iff `v` is NaN or ±Inf, fusing finiteness detection into the transpose pass.
        let mut finite_acc = S::zero();
        if self.compact {
            for slot in 0..live {
                let src = &self.storage[3 + slot * col_stride..3 + nrows + slot * col_stride];
                for (r, &v) in src.iter().enumerate() {
                    finite_acc += v * S::zero();
                    rows[r * stride + slot] = v;
                }
            }
            let res_col = self.qr.compact_residual_column();
            let res_src = &self.storage[3 + res_col * col_stride..3 + nrows + res_col * col_stride];
            for (r, &v) in res_src.iter().enumerate() {
                finite_acc += v * S::zero();
                rows[r * stride + live] = v;
            }
        } else {
            for (slot, &column) in columns.iter().enumerate() {
                let src = &self.storage[3 + column * col_stride..3 + nrows + column * col_stride];
                for (r, &v) in src.iter().enumerate() {
                    finite_acc += v * S::zero();
                    rows[r * stride + slot] = v;
                }
            }
            let res_col = self.qr.residual_column();
            let res_src = &self.storage[3 + res_col * col_stride..3 + nrows + res_col * col_stride];
            for (r, &v) in res_src.iter().enumerate() {
                finite_acc += v * S::zero();
                rows[r * stride + live] = v;
            }
        }
        finite_acc.is_finite().then_some(stride)
    }
    /// Number of pose columns.
    pub fn pose_columns(&self) -> usize {
        self.qr.pose_columns()
    }
    /// Number of reduced rows, including damping rows.
    pub fn rows(&self) -> usize {
        self.qr.rows() - 3
    }
    /// Copy Q₂ rows into a dynamic matrix and residual vector.
    ///
    /// Caller guarantees room for `start + self.rows()` and all pose columns, and when
    /// `!self.qr.used_full_width()` that inactive pose columns in rows `start..start + self.rows()`
    /// are already zeroed.
    pub fn write_stacked_unchecked(
        &self,
        output: &mut DMatrix<S>,
        residual: &mut DVector<S>,
        start: usize,
    ) {
        let rows = self.rows();
        let stride = self.qr.rows();
        let res_col = if self.compact {
            self.qr.compact_residual_column()
        } else {
            self.qr.residual_column()
        };
        residual.as_mut_slice()[start..start + rows]
            .copy_from_slice(&self.storage[3 + res_col * stride..3 + rows + res_col * stride]);
        let out_rows = output.nrows();
        let out_slice = output.as_mut_slice();
        if self.compact {
            for (slot, &k) in self.qr.active_columns().iter().enumerate() {
                out_slice[k * out_rows + start..k * out_rows + start + rows]
                    .copy_from_slice(&self.storage[3 + slot * stride..3 + rows + slot * stride]);
            }
        } else if !self.qr.used_full_width() {
            for &k in self.qr.active_columns() {
                out_slice[k * out_rows + start..k * out_rows + start + rows]
                    .copy_from_slice(&self.storage[3 + k * stride..3 + rows + k * stride]);
            }
        } else {
            for k in 0..self.qr.pose_columns() {
                out_slice[k * out_rows + start..k * out_rows + start + rows]
                    .copy_from_slice(&self.storage[3 + k * stride..3 + rows + k * stride]);
            }
        }
    }
    /// Whether sparse symmetric scatter preserves every Q₂ coefficient, including NaNs and signed zero.
    ///
    /// When `!self.qr.used_full_width()`, relies on the `LandmarkQr::eliminate_householder_unchecked`
    /// precondition that inactive columns started zeroed and were never written.
    pub fn active_writeback_is_exact(&self) -> bool {
        let rows: usize = self.qr.rows() - 3;
        let stride = self.qr.rows();
        if self.compact {
            let live = self.qr.active_columns().len();
            for slot in 0..live {
                let col_slice = &self.storage[3 + slot * stride..3 + rows + slot * stride];
                if !col_slice.iter().all(|v| v.is_finite()) {
                    return false;
                }
            }
            let res_col = self.qr.compact_residual_column();
            return self.storage[3 + res_col * stride..3 + rows + res_col * stride]
                .iter()
                .all(|v| v.is_finite());
        }
        if !self.qr.used_full_width() {
            // Finite-axis Householder QR never writes inactive columns, so only active + residual need finiteness checks.
            for &column in self.qr.active_columns() {
                let col_slice = &self.storage[3 + column * stride..3 + rows + column * stride];
                if !col_slice.iter().all(|v| v.is_finite()) {
                    return false;
                }
            }
            let res_col = self.qr.residual_column();
            return self.storage[3 + res_col * stride..3 + rows + res_col * stride]
                .iter()
                .all(|v| v.is_finite());
        }
        let mut active = self.qr.active_columns().iter().copied().peekable();
        for column in 0..self.qr.pose_columns() {
            if active.next_if_eq(&column).is_some() {
                for r in 0..rows {
                    if !self.storage[3 + r + column * stride].is_finite() {
                        return false;
                    }
                }
            } else {
                // `-0.0 == 0.0`, which is what this wants: either zero makes
                // every product `±0.0`.
                for r in 0..rows {
                    if self.storage[3 + r + column * stride] != S::zero() {
                        return false;
                    }
                }
            }
        }
        // The residual column, the other factor of `b`.
        (0..rows).all(|r| self.storage[3 + r + self.qr.residual_column() * stride].is_finite())
    }

    /// Add every pose column, preserving non-finite propagation.
    /// Caller guarantees `h` has at least the pose width in both dimensions,
    /// and `b` has at least the pose width.
    pub fn add_full_unchecked(
        &self,
        h: &mut DMatrix<S>,
        b: &mut DVector<S>,
        scratch: &mut DenseHbWorkspace<S>,
    ) {
        self.coefficients(
            self.pose_columns(),
            |i| i,
            scratch,
            |i, j, value| {
                if let Some(j) = j {
                    h[(i, j)] += value;
                } else {
                    b[i] += value;
                }
            },
        );
    }
    /// Contract selected columns in ascending row order, without an intermediate zero addition.
    /// Caller guarantees that `columns` are valid pose-column indices.
    pub fn coefficients_unchecked(
        &self,
        columns: &[usize],
        scratch: &mut DenseHbWorkspace<S>,
        write: impl FnMut(usize, Option<usize>, S),
    ) {
        self.coefficients(columns.len(), |i| columns[i], scratch, write);
    }
    fn coefficients(
        &self,
        live: usize,
        column: impl Fn(usize) -> usize,
        scratch: &mut DenseHbWorkspace<S>,
        mut write: impl FnMut(usize, Option<usize>, S),
    ) {
        let stride = self.fill_rows((0..live).map(&column), &mut scratch.rows);
        for slot in 0..live {
            let i = column(slot);
            for lo in (0..stride).step_by(LANES) {
                let partial = contract_rows(&scratch.rows, stride, slot, lo);
                for (offset, &value) in partial.iter().enumerate().take((live + 1 - lo).min(LANES))
                {
                    let j = lo + offset;
                    write(i, if j < live { Some(column(j)) } else { None }, value);
                }
            }
        }
    }
}
#[derive(Debug, Clone)]
struct ChunkScratch<S: Scalar> {
    rows: Vec<S>,
    h: Vec<S>,
    b: Vec<S>,
    has_nonexact: bool,
}

impl<S: Scalar> Default for ChunkScratch<S> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            h: Vec::new(),
            b: Vec::new(),
            has_nonexact: false,
        }
    }
}

/// Fixed chunk count for parallel/serial `reduce_blocks_into` so accumulation order is
/// independent of worker thread count (D31) while keeping each chunk's `n x n` matrix L1-hot.
const FIXED_CHUNKS: usize = 4;

/// Accumulate one chunk of dense blocks into chunk-local lower-triangle `h` and `b`.
#[inline(always)]
fn accumulate_chunk_body<S: Scalar>(
    chunk: &[DenseBlock<'_, S>],
    n: usize,
    rows: &mut Vec<S>,
    h: &mut [S],
    b: &mut [S],
    contract4: impl Fn(&[S], usize, usize, usize) -> [[S; LANES]; 4],
    contract1: impl Fn(&[S], usize, usize, usize) -> [S; LANES],
) -> bool {
    for block in chunk {
        let columns = block.qr.active_columns();
        let Some(stride) = block.fill_rows_checked(columns, rows) else {
            return false;
        };
        let live = columns.len();
        let mut slot = 0usize;
        while slot + 4 <= live {
            let cols4 = [
                columns[slot],
                columns[slot + 1],
                columns[slot + 2],
                columns[slot + 3],
            ];
            let bases4 = [cols4[0] * n, cols4[1] * n, cols4[2] * n, cols4[3] * n];
            for lo in ((slot / LANES * LANES)..stride).step_by(LANES) {
                let partials = contract4(rows, stride, slot, lo);
                let end = (live + 1 - lo).min(LANES);
                if lo + LANES <= live && lo >= slot + 4 {
                    let dst_cols = &columns[lo..lo + LANES];
                    for k in 0..4 {
                        let col_base = bases4[k];
                        let p = &partials[k];
                        for offset in 0..LANES {
                            h[col_base + dst_cols[offset]] += p[offset];
                        }
                    }
                } else {
                    for k in 0..4 {
                        let sk = slot + k;
                        let start = sk.saturating_sub(lo);
                        let col_base = bases4[k];
                        let i = cols4[k];
                        let p = &partials[k];
                        for (offset, &val) in p.iter().enumerate().take(end).skip(start) {
                            let j = lo + offset;
                            if j < live {
                                h[col_base + columns[j]] += val;
                            } else {
                                b[i] += val;
                            }
                        }
                    }
                }
            }
            slot += 4;
        }
        while slot < live {
            let i = columns[slot];
            let col_base = i * n;
            for lo in ((slot / LANES * LANES)..stride).step_by(LANES) {
                let partial = contract1(rows, stride, slot, lo);
                let start = slot.saturating_sub(lo);
                let end = (live + 1 - lo).min(LANES);
                for (offset, &val) in partial.iter().enumerate().take(end).skip(start) {
                    let j = lo + offset;
                    if j < live {
                        h[col_base + columns[j]] += val;
                    } else {
                        b[i] += val;
                    }
                }
            }
            slot += 1;
        }
    }
    true
}

/// Transpose compact column-major `[active_cols(live) | ... | r]` (`nrows` rows, column stride
/// `col_stride`) into row-major `dst` (`nrows x stride`), zeroing padding lanes `(live+1)..stride`
/// and returning `false` iff any active or residual float is NaN/Inf.
#[allow(unsafe_code)]
unsafe fn fill_compact_f32_transpose(
    src_base: *const f32,
    dst_base: *mut f32,
    nrows: usize,
    live: usize,
    col_stride: usize,
    stride: usize,
    res_col: usize,
) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    let mut nonfinite = false;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            vandq_u32, vceqq_u32, vdupq_n_u32, vget_high_f32, vget_lane_u64, vget_low_f32,
            vld1q_f32, vmaxq_u32, vmovn_u32, vreinterpret_u64_u16, vreinterpretq_f32_f64,
            vreinterpretq_f64_f32, vreinterpretq_u32_f32, vst1_f32, vst1q_f32, vtrn1q_f32,
            vtrn2q_f32, vzip1q_f64, vzip2q_f64,
        };
        let exp = vdupq_n_u32(EXP_MASK);
        // Every finite f32 has `(bits & EXP_MASK) < EXP_MASK`, while NaN/Inf have `== EXP_MASK`,
        // so unsigned lane-wise max equals `EXP_MASK` iff any entry was non-finite.
        let mut exp_max = vdupq_n_u32(0);
        let mut slot = 0usize;
        while slot + 4 <= live {
            let c0 = src_base.add(slot * col_stride);
            let c1 = src_base.add((slot + 1) * col_stride);
            let c2 = src_base.add((slot + 2) * col_stride);
            let c3 = src_base.add((slot + 3) * col_stride);
            let mut r = 0usize;
            while r + 4 <= nrows {
                let v0 = vld1q_f32(c0.add(r));
                let v1 = vld1q_f32(c1.add(r));
                let v2 = vld1q_f32(c2.add(r));
                let v3 = vld1q_f32(c3.add(r));
                let e01 = vmaxq_u32(
                    vandq_u32(vreinterpretq_u32_f32(v0), exp),
                    vandq_u32(vreinterpretq_u32_f32(v1), exp),
                );
                let e23 = vmaxq_u32(
                    vandq_u32(vreinterpretq_u32_f32(v2), exp),
                    vandq_u32(vreinterpretq_u32_f32(v3), exp),
                );
                exp_max = vmaxq_u32(exp_max, vmaxq_u32(e01, e23));
                let t0 = vreinterpretq_f64_f32(vtrn1q_f32(v0, v1));
                let t1 = vreinterpretq_f64_f32(vtrn2q_f32(v0, v1));
                let t2 = vreinterpretq_f64_f32(vtrn1q_f32(v2, v3));
                let t3 = vreinterpretq_f64_f32(vtrn2q_f32(v2, v3));
                let dp = dst_base.add(r * stride + slot);
                vst1q_f32(dp, vreinterpretq_f32_f64(vzip1q_f64(t0, t2)));
                vst1q_f32(dp.add(stride), vreinterpretq_f32_f64(vzip1q_f64(t1, t3)));
                vst1q_f32(
                    dp.add(2 * stride),
                    vreinterpretq_f32_f64(vzip2q_f64(t0, t2)),
                );
                vst1q_f32(
                    dp.add(3 * stride),
                    vreinterpretq_f32_f64(vzip2q_f64(t1, t3)),
                );
                r += 4;
            }
            while r < nrows {
                let (x0, x1, x2, x3) = (*c0.add(r), *c1.add(r), *c2.add(r), *c3.add(r));
                nonfinite |= ((x0.to_bits() & EXP_MASK) == EXP_MASK)
                    | ((x1.to_bits() & EXP_MASK) == EXP_MASK)
                    | ((x2.to_bits() & EXP_MASK) == EXP_MASK)
                    | ((x3.to_bits() & EXP_MASK) == EXP_MASK);
                let dp = dst_base.add(r * stride + slot);
                *dp = x0;
                *dp.add(1) = x1;
                *dp.add(2) = x2;
                *dp.add(3) = x3;
                r += 1;
            }
            slot += 4;
        }
        if slot + 2 <= live {
            let c0 = src_base.add(slot * col_stride);
            let c1 = src_base.add((slot + 1) * col_stride);
            let mut r = 0usize;
            while r + 4 <= nrows {
                let v0 = vld1q_f32(c0.add(r));
                let v1 = vld1q_f32(c1.add(r));
                let e01 = vmaxq_u32(
                    vandq_u32(vreinterpretq_u32_f32(v0), exp),
                    vandq_u32(vreinterpretq_u32_f32(v1), exp),
                );
                exp_max = vmaxq_u32(exp_max, e01);
                let t0 = vtrn1q_f32(v0, v1);
                let t1 = vtrn2q_f32(v0, v1);
                let dp = dst_base.add(r * stride + slot);
                vst1_f32(dp, vget_low_f32(t0));
                vst1_f32(dp.add(stride), vget_low_f32(t1));
                vst1_f32(dp.add(2 * stride), vget_high_f32(t0));
                vst1_f32(dp.add(3 * stride), vget_high_f32(t1));
                r += 4;
            }
            while r < nrows {
                let (x0, x1) = (*c0.add(r), *c1.add(r));
                nonfinite |= ((x0.to_bits() & EXP_MASK) == EXP_MASK)
                    | ((x1.to_bits() & EXP_MASK) == EXP_MASK);
                let dp = dst_base.add(r * stride + slot);
                *dp = x0;
                *dp.add(1) = x1;
                r += 1;
            }
            slot += 2;
        }
        while slot < live {
            let c = src_base.add(slot * col_stride);
            for r in 0..nrows {
                let v = *c.add(r);
                nonfinite |= (v.to_bits() & EXP_MASK) == EXP_MASK;
                *dst_base.add(r * stride + slot) = v;
            }
            slot += 1;
        }
        let nf_acc = vceqq_u32(exp_max, exp);
        nonfinite |= vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(nf_acc)), 0) != 0;
    }

    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{
            _mm_and_si128, _mm_castps_si128, _mm_cmpeq_epi32, _mm_loadu_ps, _mm_movehl_ps,
            _mm_movelh_ps, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi32, _mm_setzero_si128,
            _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
        };
        let exp = _mm_set1_epi32(EXP_MASK as i32);
        let mut nf_acc = _mm_setzero_si128();
        let mut slot = 0usize;
        while slot + 4 <= live {
            let c0 = src_base.add(slot * col_stride);
            let c1 = src_base.add((slot + 1) * col_stride);
            let c2 = src_base.add((slot + 2) * col_stride);
            let c3 = src_base.add((slot + 3) * col_stride);
            let mut r = 0usize;
            while r + 4 <= nrows {
                let v0 = _mm_loadu_ps(c0.add(r));
                let v1 = _mm_loadu_ps(c1.add(r));
                let v2 = _mm_loadu_ps(c2.add(r));
                let v3 = _mm_loadu_ps(c3.add(r));
                nf_acc = _mm_or_si128(
                    nf_acc,
                    _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v0), exp), exp),
                );
                nf_acc = _mm_or_si128(
                    nf_acc,
                    _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v1), exp), exp),
                );
                nf_acc = _mm_or_si128(
                    nf_acc,
                    _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v2), exp), exp),
                );
                nf_acc = _mm_or_si128(
                    nf_acc,
                    _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v3), exp), exp),
                );
                let t0 = _mm_unpacklo_ps(v0, v1);
                let t1 = _mm_unpackhi_ps(v0, v1);
                let t2 = _mm_unpacklo_ps(v2, v3);
                let t3 = _mm_unpackhi_ps(v2, v3);
                let dp = dst_base.add(r * stride + slot);
                _mm_storeu_ps(dp, _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(dp.add(stride), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(dp.add(2 * stride), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(dp.add(3 * stride), _mm_movehl_ps(t3, t1));
                r += 4;
            }
            while r < nrows {
                let (x0, x1, x2, x3) = (*c0.add(r), *c1.add(r), *c2.add(r), *c3.add(r));
                nonfinite |= ((x0.to_bits() & EXP_MASK) == EXP_MASK)
                    | ((x1.to_bits() & EXP_MASK) == EXP_MASK)
                    | ((x2.to_bits() & EXP_MASK) == EXP_MASK)
                    | ((x3.to_bits() & EXP_MASK) == EXP_MASK);
                let dp = dst_base.add(r * stride + slot);
                *dp = x0;
                *dp.add(1) = x1;
                *dp.add(2) = x2;
                *dp.add(3) = x3;
                r += 1;
            }
            slot += 4;
        }
        while slot < live {
            let c = src_base.add(slot * col_stride);
            for r in 0..nrows {
                let v = *c.add(r);
                nonfinite |= (v.to_bits() & EXP_MASK) == EXP_MASK;
                *dst_base.add(r * stride + slot) = v;
            }
            slot += 1;
        }
        nonfinite |= _mm_movemask_epi8(nf_acc) != 0;
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for slot in 0..live {
            let c = src_base.add(slot * col_stride);
            for r in 0..nrows {
                let v = *c.add(r);
                nonfinite |= (v.to_bits() & EXP_MASK) == EXP_MASK;
                *dst_base.add(r * stride + slot) = v;
            }
        }
    }

    // Write residual column and zero padding lanes `(live + 1)..stride` per row.
    let res_ptr = src_base.add(res_col * col_stride);
    let pad = stride - (live + 1);
    for r in 0..nrows {
        let v = *res_ptr.add(r);
        nonfinite |= (v.to_bits() & EXP_MASK) == EXP_MASK;
        let dp = dst_base.add(r * stride + live);
        *dp = v;
        for p in 1..=pad {
            *dp.add(p) = 0.0;
        }
    }
    !nonfinite
}

/// True when `columns` is a sequence of contiguous 6-column pose blocks (all VIO landmarks).
#[inline]
fn is_pose6_blocked(columns: &[usize]) -> bool {
    let live = columns.len();
    live >= 6
        && live.is_multiple_of(6)
        && (0..live / 6).all(|p| columns[p * 6 + 5] == columns[p * 6] + 5)
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn accumulate_pose6_neon_f32(
    rows: &[f32],
    stride: usize,
    columns: &[usize],
    n: usize,
    h: &mut [f32],
    b: &mut [f32],
) {
    use std::arch::aarch64::{
        vadd_f32, vaddq_f32, vcombine_f32, vdup_n_f32, vdupq_n_f32, vget_high_f32, vget_low_f32,
        vld1_f32, vld1q_f32, vmul_f32, vmulq_f32, vmulq_lane_f32, vmulq_laneq_f32, vmulq_n_f32,
        vst1_f32, vst1q_f32, vzip1q_f32, vzip2q_f32,
    };
    let live = columns.len();
    let num_poses = live / 6;
    let h_ptr = h.as_mut_ptr();
    let b_ptr = b.as_mut_ptr();
    for pi in 0..num_poses {
        let base_i = *columns.get_unchecked(pi * 6);
        let off_i = pi * 6;
        // Accumulate b[base_i..base_i+6] and diagonal 6x6 tile (pj == pi) in one pass.
        // Pack the 6x2 tail into 3x 128-bit vectors (`[r0_4, r0_5, r1_4, r1_5]`, ...) to halve tail FMAs.
        let mut b4 = vdupq_n_f32(0.0);
        let mut b2 = vdup_n_f32(0.0);
        let mut d4 = [vdupq_n_f32(0.0); 4];
        let mut d2 = [vdupq_n_f32(0.0); 3];
        for row in rows.chunks_exact(stride) {
            let rp = row.as_ptr();
            let vi0 = vld1q_f32(rp.add(off_i));
            let vi1 = vld1_f32(rp.add(off_i + 4));
            let vi1_q = vcombine_f32(vi1, vi1);
            let rv = *rp.add(live);
            b4 = vaddq_f32(b4, vmulq_n_f32(vi0, rv));
            b2 = vadd_f32(b2, vmul_f32(vi1, vdup_n_f32(rv)));
            d4[0] = vaddq_f32(d4[0], vmulq_laneq_f32(vi0, vi0, 0));
            d4[1] = vaddq_f32(d4[1], vmulq_laneq_f32(vi0, vi0, 1));
            d4[2] = vaddq_f32(d4[2], vmulq_laneq_f32(vi0, vi0, 2));
            d4[3] = vaddq_f32(d4[3], vmulq_laneq_f32(vi0, vi0, 3));
            d2[0] = vaddq_f32(d2[0], vmulq_f32(vi1_q, vzip1q_f32(vi0, vi0)));
            d2[1] = vaddq_f32(d2[1], vmulq_f32(vi1_q, vzip2q_f32(vi0, vi0)));
            d2[2] = vaddq_f32(d2[2], vmulq_f32(vi1_q, vzip1q_f32(vi1_q, vi1_q)));
        }
        vst1q_f32(
            b_ptr.add(base_i),
            vaddq_f32(vld1q_f32(b_ptr.add(base_i)), b4),
        );
        vst1_f32(
            b_ptr.add(base_i + 4),
            vadd_f32(vld1_f32(b_ptr.add(base_i + 4)), b2),
        );
        // Diagonal tile writeback (only lower triangle col <= row: l >= k).
        let mut tmp4 = [0.0f32; 4];
        let mut tmp2 = [0.0f32; 2];
        let d2_rows = [
            vget_low_f32(d2[0]),
            vget_high_f32(d2[0]),
            vget_low_f32(d2[1]),
            vget_high_f32(d2[1]),
            vget_low_f32(d2[2]),
            vget_high_f32(d2[2]),
        ];
        for (k, &dk) in d4.iter().enumerate() {
            vst1q_f32(tmp4.as_mut_ptr(), dk);
            let hp = h_ptr.add((base_i + k) * n + base_i);
            for (l, &val) in tmp4.iter().enumerate().skip(k) {
                *hp.add(l) += val;
            }
            vst1_f32(hp.add(4), vadd_f32(vld1_f32(hp.add(4)), d2_rows[k]));
        }
        let hp4 = h_ptr.add((base_i + 4) * n + base_i + 4);
        vst1_f32(hp4, vadd_f32(vld1_f32(hp4), d2_rows[4]));
        vst1_f32(tmp2.as_mut_ptr(), d2_rows[5]);
        *h_ptr.add((base_i + 5) * n + base_i + 5) += tmp2[1];

        // Off-diagonal 6x6 tiles: all 36 entries lie strictly in the lower triangle (base_i < base_j).
        // Pair two pj tiles (18 accum + 5 vi + 4 vj = 27/32 NEON regs) to halve vi loads/zips and
        // saturate wide Apple/X925 NEON FMA pipelines with bit-identical row-order accumulation.
        let mut pj = pi + 1;
        while pj + 2 <= num_poses {
            let base_ja = *columns.get_unchecked(pj * 6);
            let base_jb = *columns.get_unchecked((pj + 1) * 6);
            let off_ja = pj * 6;
            let off_jb = (pj + 1) * 6;
            let mut a4 = [vdupq_n_f32(0.0); 6];
            let mut a2 = [vdupq_n_f32(0.0); 3];
            let mut b4 = [vdupq_n_f32(0.0); 6];
            let mut b2 = [vdupq_n_f32(0.0); 3];
            for row in rows.chunks_exact(stride) {
                let rp = row.as_ptr();
                let vi0 = vld1q_f32(rp.add(off_i));
                let vi1 = vld1_f32(rp.add(off_i + 4));
                let vi1_q = vcombine_f32(vi1, vi1);
                let vz0 = vzip1q_f32(vi0, vi0);
                let vz1 = vzip2q_f32(vi0, vi0);
                let vz2 = vzip1q_f32(vi1_q, vi1_q);

                let vja0 = vld1q_f32(rp.add(off_ja));
                let vja1 = vld1_f32(rp.add(off_ja + 4));
                let vja1_q = vcombine_f32(vja1, vja1);
                let vjb0 = vld1q_f32(rp.add(off_jb));
                let vjb1 = vld1_f32(rp.add(off_jb + 4));
                let vjb1_q = vcombine_f32(vjb1, vjb1);

                a4[0] = vaddq_f32(a4[0], vmulq_laneq_f32(vja0, vi0, 0));
                b4[0] = vaddq_f32(b4[0], vmulq_laneq_f32(vjb0, vi0, 0));
                a4[1] = vaddq_f32(a4[1], vmulq_laneq_f32(vja0, vi0, 1));
                b4[1] = vaddq_f32(b4[1], vmulq_laneq_f32(vjb0, vi0, 1));
                a4[2] = vaddq_f32(a4[2], vmulq_laneq_f32(vja0, vi0, 2));
                b4[2] = vaddq_f32(b4[2], vmulq_laneq_f32(vjb0, vi0, 2));
                a4[3] = vaddq_f32(a4[3], vmulq_laneq_f32(vja0, vi0, 3));
                b4[3] = vaddq_f32(b4[3], vmulq_laneq_f32(vjb0, vi0, 3));
                a4[4] = vaddq_f32(a4[4], vmulq_lane_f32(vja0, vi1, 0));
                b4[4] = vaddq_f32(b4[4], vmulq_lane_f32(vjb0, vi1, 0));
                a4[5] = vaddq_f32(a4[5], vmulq_lane_f32(vja0, vi1, 1));
                b4[5] = vaddq_f32(b4[5], vmulq_lane_f32(vjb0, vi1, 1));
                a2[0] = vaddq_f32(a2[0], vmulq_f32(vja1_q, vz0));
                b2[0] = vaddq_f32(b2[0], vmulq_f32(vjb1_q, vz0));
                a2[1] = vaddq_f32(a2[1], vmulq_f32(vja1_q, vz1));
                b2[1] = vaddq_f32(b2[1], vmulq_f32(vjb1_q, vz1));
                a2[2] = vaddq_f32(a2[2], vmulq_f32(vja1_q, vz2));
                b2[2] = vaddq_f32(b2[2], vmulq_f32(vjb1_q, vz2));
            }
            let a2_rows = [
                vget_low_f32(a2[0]),
                vget_high_f32(a2[0]),
                vget_low_f32(a2[1]),
                vget_high_f32(a2[1]),
                vget_low_f32(a2[2]),
                vget_high_f32(a2[2]),
            ];
            let b2_rows = [
                vget_low_f32(b2[0]),
                vget_high_f32(b2[0]),
                vget_low_f32(b2[1]),
                vget_high_f32(b2[1]),
                vget_low_f32(b2[2]),
                vget_high_f32(b2[2]),
            ];
            for k in 0..6 {
                let hpa = h_ptr.add((base_i + k) * n + base_ja);
                vst1q_f32(hpa, vaddq_f32(vld1q_f32(hpa), a4[k]));
                vst1_f32(hpa.add(4), vadd_f32(vld1_f32(hpa.add(4)), a2_rows[k]));

                let hpb = h_ptr.add((base_i + k) * n + base_jb);
                vst1q_f32(hpb, vaddq_f32(vld1q_f32(hpb), b4[k]));
                vst1_f32(hpb.add(4), vadd_f32(vld1_f32(hpb.add(4)), b2_rows[k]));
            }
            pj += 2;
        }
        while pj < num_poses {
            let base_j = *columns.get_unchecked(pj * 6);
            let off_j = pj * 6;
            let mut a4 = [vdupq_n_f32(0.0); 6];
            let mut a2 = [vdupq_n_f32(0.0); 3];
            for row in rows.chunks_exact(stride) {
                let rp = row.as_ptr();
                let vi0 = vld1q_f32(rp.add(off_i));
                let vi1 = vld1_f32(rp.add(off_i + 4));
                let vi1_q = vcombine_f32(vi1, vi1);
                let vj0 = vld1q_f32(rp.add(off_j));
                let vj1 = vld1_f32(rp.add(off_j + 4));
                let vj1_q = vcombine_f32(vj1, vj1);
                a4[0] = vaddq_f32(a4[0], vmulq_laneq_f32(vj0, vi0, 0));
                a4[1] = vaddq_f32(a4[1], vmulq_laneq_f32(vj0, vi0, 1));
                a4[2] = vaddq_f32(a4[2], vmulq_laneq_f32(vj0, vi0, 2));
                a4[3] = vaddq_f32(a4[3], vmulq_laneq_f32(vj0, vi0, 3));
                a4[4] = vaddq_f32(a4[4], vmulq_lane_f32(vj0, vi1, 0));
                a4[5] = vaddq_f32(a4[5], vmulq_lane_f32(vj0, vi1, 1));
                a2[0] = vaddq_f32(a2[0], vmulq_f32(vj1_q, vzip1q_f32(vi0, vi0)));
                a2[1] = vaddq_f32(a2[1], vmulq_f32(vj1_q, vzip2q_f32(vi0, vi0)));
                a2[2] = vaddq_f32(a2[2], vmulq_f32(vj1_q, vzip1q_f32(vi1_q, vi1_q)));
            }
            let a2_rows = [
                vget_low_f32(a2[0]),
                vget_high_f32(a2[0]),
                vget_low_f32(a2[1]),
                vget_high_f32(a2[1]),
                vget_low_f32(a2[2]),
                vget_high_f32(a2[2]),
            ];
            for k in 0..6 {
                let hp = h_ptr.add((base_i + k) * n + base_j);
                vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a4[k]));
                vst1_f32(hp.add(4), vadd_f32(vld1_f32(hp.add(4)), a2_rows[k]));
            }
            pj += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn accumulate_chunk_neon_f32(
    chunk: &[DenseBlock<'_, f32>],
    n: usize,
    rows: &mut Vec<f32>,
    h: &mut [f32],
    b: &mut [f32],
) -> bool {
    for block in chunk {
        let columns = block.qr.active_columns();
        let Some(stride) = block.fill_rows_checked(columns, rows) else {
            return false;
        };
        if is_pose6_blocked(columns) {
            accumulate_pose6_neon_f32(rows, stride, columns, n, h, b);
        } else {
            accumulate_chunk_body(
                std::slice::from_ref(block),
                n,
                rows,
                h,
                b,
                contract_rows_k::<4, f32>,
                contract_rows::<f32>,
            );
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_pose6_avx2_f32(
    rows: &[f32],
    stride: usize,
    columns: &[usize],
    n: usize,
    h: &mut [f32],
    b: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_castps256_ps128, _mm256_extractf128_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm_add_ps, _mm_cvtss_f32, _mm_loadu_ps,
        _mm_movehdup_ps, _mm_storeu_ps,
    };
    let live = columns.len();
    let num_poses = live / 6;
    let h_ptr = h.as_mut_ptr();
    let b_ptr = b.as_mut_ptr();
    for pi in 0..num_poses {
        let base_i = *columns.get_unchecked(pi * 6);
        let off_i = pi * 6;
        debug_assert!(off_i + 8 <= stride);
        let mut ab = _mm256_setzero_ps();
        let mut diag = [_mm256_setzero_ps(); 6];
        for row in rows.chunks_exact(stride) {
            let rp = row.as_ptr();
            let vi = _mm256_loadu_ps(rp.add(off_i));
            ab = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(live)), vi), ab);
            diag[0] = _mm256_add_ps(
                _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i)), vi),
                diag[0],
            );
            diag[1] = _mm256_add_ps(
                _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 1)), vi),
                diag[1],
            );
            diag[2] = _mm256_add_ps(
                _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 2)), vi),
                diag[2],
            );
            diag[3] = _mm256_add_ps(
                _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 3)), vi),
                diag[3],
            );
            diag[4] = _mm256_add_ps(
                _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 4)), vi),
                diag[4],
            );
            diag[5] = _mm256_add_ps(
                _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 5)), vi),
                diag[5],
            );
        }
        let b_lo = _mm256_castps256_ps128(ab);
        let b_hi = _mm256_extractf128_ps(ab, 1);
        _mm_storeu_ps(
            b_ptr.add(base_i),
            _mm_add_ps(_mm_loadu_ps(b_ptr.add(base_i)), b_lo),
        );
        *b_ptr.add(base_i + 4) += _mm_cvtss_f32(b_hi);
        *b_ptr.add(base_i + 5) += _mm_cvtss_f32(_mm_movehdup_ps(b_hi));
        let mut tmp = [0.0f32; 8];
        for (k, &dk) in diag.iter().enumerate() {
            std::arch::x86_64::_mm256_storeu_ps(tmp.as_mut_ptr(), dk);
            let hp = h_ptr.add((base_i + k) * n + base_i);
            for (l, &val) in tmp.iter().enumerate().take(6).skip(k) {
                *hp.add(l) += val;
            }
        }
        let mut pj = pi + 1;
        // Pair two off-diagonal 6x6 pose tiles (15/16 YMM regs) to halve `vi` broadcasts and
        // double independent FMA chains with bit-identical row-order accumulation.
        while pj + 2 <= num_poses {
            let base_ja = *columns.get_unchecked(pj * 6);
            let base_jb = *columns.get_unchecked((pj + 1) * 6);
            let off_ja = pj * 6;
            let off_jb = (pj + 1) * 6;
            debug_assert!(off_jb + 8 <= stride);
            let mut acc_a = [_mm256_setzero_ps(); 6];
            let mut acc_b = [_mm256_setzero_ps(); 6];
            for row in rows.chunks_exact(stride) {
                let rp = row.as_ptr();
                let vja = _mm256_loadu_ps(rp.add(off_ja));
                let vjb = _mm256_loadu_ps(rp.add(off_jb));
                for k in 0..6 {
                    let vi = _mm256_broadcast_ss(&*rp.add(off_i + k));
                    acc_a[k] = _mm256_add_ps(_mm256_mul_ps(vi, vja), acc_a[k]);
                    acc_b[k] = _mm256_add_ps(_mm256_mul_ps(vi, vjb), acc_b[k]);
                }
            }
            for k in 0..6 {
                let hpa = h_ptr.add((base_i + k) * n + base_ja);
                let lo = _mm256_castps256_ps128(acc_a[k]);
                let hi = _mm256_extractf128_ps(acc_a[k], 1);
                _mm_storeu_ps(hpa, _mm_add_ps(_mm_loadu_ps(hpa), lo));
                *hpa.add(4) += _mm_cvtss_f32(hi);
                *hpa.add(5) += _mm_cvtss_f32(_mm_movehdup_ps(hi));

                let hpb = h_ptr.add((base_i + k) * n + base_jb);
                let lo = _mm256_castps256_ps128(acc_b[k]);
                let hi = _mm256_extractf128_ps(acc_b[k], 1);
                _mm_storeu_ps(hpb, _mm_add_ps(_mm_loadu_ps(hpb), lo));
                *hpb.add(4) += _mm_cvtss_f32(hi);
                *hpb.add(5) += _mm_cvtss_f32(_mm_movehdup_ps(hi));
            }
            pj += 2;
        }
        while pj < num_poses {
            let base_j = *columns.get_unchecked(pj * 6);
            let off_j = pj * 6;
            debug_assert!(off_j + 8 <= stride);
            let mut acc = [_mm256_setzero_ps(); 6];
            for row in rows.chunks_exact(stride) {
                let rp = row.as_ptr();
                let vj = _mm256_loadu_ps(rp.add(off_j));
                acc[0] = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i)), vj),
                    acc[0],
                );
                acc[1] = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 1)), vj),
                    acc[1],
                );
                acc[2] = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 2)), vj),
                    acc[2],
                );
                acc[3] = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 3)), vj),
                    acc[3],
                );
                acc[4] = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 4)), vj),
                    acc[4],
                );
                acc[5] = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + 5)), vj),
                    acc[5],
                );
            }
            for (k, &ak) in acc.iter().enumerate() {
                let hp = h_ptr.add((base_i + k) * n + base_j);
                let lo = _mm256_castps256_ps128(ak);
                let hi = _mm256_extractf128_ps(ak, 1);
                _mm_storeu_ps(hp, _mm_add_ps(_mm_loadu_ps(hp), lo));
                *hp.add(4) += _mm_cvtss_f32(hi);
                *hp.add(5) += _mm_cvtss_f32(_mm_movehdup_ps(hi));
            }
            pj += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_chunk_avx2_f32(
    chunk: &[DenseBlock<'_, f32>],
    n: usize,
    rows: &mut Vec<f32>,
    h: &mut [f32],
    b: &mut [f32],
) -> bool {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    for block in chunk {
        let columns = block.qr.active_columns();
        let Some(stride) = block.fill_rows_checked(columns, rows) else {
            return false;
        };
        if is_pose6_blocked(columns) {
            accumulate_pose6_avx2_f32(rows, stride, columns, n, h, b);
        } else {
            accumulate_chunk_body(
                std::slice::from_ref(block),
                n,
                rows,
                h,
                b,
                |rows, stride, slot, lo| unsafe {
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();
                    for row in rows.chunks_exact(stride) {
                        let v = _mm256_loadu_ps(row.as_ptr().add(lo));
                        a0 = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(*row.get_unchecked(slot)), v),
                            a0,
                        );
                        a1 = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(*row.get_unchecked(slot + 1)), v),
                            a1,
                        );
                        a2 = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(*row.get_unchecked(slot + 2)), v),
                            a2,
                        );
                        a3 = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(*row.get_unchecked(slot + 3)), v),
                            a3,
                        );
                    }
                    let mut out = [[0.0f32; LANES]; 4];
                    _mm256_storeu_ps(out[0].as_mut_ptr(), a0);
                    _mm256_storeu_ps(out[1].as_mut_ptr(), a1);
                    _mm256_storeu_ps(out[2].as_mut_ptr(), a2);
                    _mm256_storeu_ps(out[3].as_mut_ptr(), a3);
                    out
                },
                |rows, stride, slot, lo| unsafe {
                    let mut a0 = _mm256_setzero_ps();
                    for row in rows.chunks_exact(stride) {
                        let v = _mm256_loadu_ps(row.as_ptr().add(lo));
                        a0 = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(*row.get_unchecked(slot)), v),
                            a0,
                        );
                    }
                    let mut out = [0.0f32; LANES];
                    _mm256_storeu_ps(out.as_mut_ptr(), a0);
                    out
                },
            );
        }
    }
    true
}

fn accumulate_chunk<S: Scalar>(
    chunk: &[DenseBlock<'_, S>],
    n: usize,
    scratch: &mut ChunkScratch<S>,
) {
    scratch.h.clear();
    scratch.h.resize(n * n, S::zero());
    scratch.b.clear();
    scratch.b.resize(n, S::zero());
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        // SAFETY: TypeId guarantees `S == f32`, and NEON is mandatory on aarch64.
        let ok = unsafe {
            let chunk_f32: &[DenseBlock<'_, f32>] = std::mem::transmute(chunk);
            let rows_f32: &mut Vec<f32> = &mut *std::ptr::from_mut(&mut scratch.rows).cast();
            let h_f32: &mut [f32] = std::slice::from_raw_parts_mut(
                scratch.h.as_mut_ptr().cast::<f32>(),
                scratch.h.len(),
            );
            let b_f32: &mut [f32] = std::slice::from_raw_parts_mut(
                scratch.b.as_mut_ptr().cast::<f32>(),
                scratch.b.len(),
            );
            accumulate_chunk_neon_f32(chunk_f32, n, rows_f32, h_f32, b_f32)
        };
        scratch.has_nonexact = !ok;
        return;
    }
    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>()
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: TypeId guarantees `S == f32`, and runtime detection confirmed AVX2 + FMA.
        let ok = unsafe {
            let chunk_f32: &[DenseBlock<'_, f32>] = std::mem::transmute(chunk);
            let rows_f32: &mut Vec<f32> = &mut *std::ptr::from_mut(&mut scratch.rows).cast();
            let h_f32: &mut [f32] = std::slice::from_raw_parts_mut(
                scratch.h.as_mut_ptr().cast::<f32>(),
                scratch.h.len(),
            );
            let b_f32: &mut [f32] = std::slice::from_raw_parts_mut(
                scratch.b.as_mut_ptr().cast::<f32>(),
                scratch.b.len(),
            );
            accumulate_chunk_avx2_f32(chunk_f32, n, rows_f32, h_f32, b_f32)
        };
        scratch.has_nonexact = !ok;
        return;
    }
    let ok = accumulate_chunk_body(
        chunk,
        n,
        &mut scratch.rows,
        &mut scratch.h,
        &mut scratch.b,
        contract_rows_k::<4, S>,
        contract_rows::<S>,
    );
    scratch.has_nonexact = !ok;
}

/// Reusable row-transpose scratch. Output buffers remain owned by the caller.
#[derive(Debug, Clone)]
pub struct DenseHbWorkspace<S: Scalar> {
    rows: Vec<S>,
    chunks: Vec<ChunkScratch<S>>,
}
impl<S: Scalar> Default for DenseHbWorkspace<S> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            chunks: Vec::new(),
        }
    }
}
/// Mirror lower-triangle entries (`col < row`, stored at `col * n + row`) into the upper triangle.
#[inline]
fn mirror_lower_to_upper<S: Copy>(h: &mut [S], n: usize) {
    for col in 0..n {
        for row in (col + 1)..n {
            h[row * n + col] = h[col * n + row];
        }
    }
}

impl<S: Scalar> DenseHbWorkspace<S> {
    /// Accumulate a slice of dense blocks into `h` and `b`, optionally parallelizing across `pool`.
    /// Splits blocks into a fixed number of chunks, accumulates each chunk into a local `n x n`
    /// lower-triangle buffer, and merges chunks in fixed order so results are bit-for-bit identical
    /// across worker thread counts (D31) without an intermediate per-block scatter buffer.
    pub fn reduce_blocks_into(
        &mut self,
        blocks: &[DenseBlock<'_, S>],
        h: &mut DMatrix<S>,
        b: &mut DVector<S>,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(), SqrtBaError> {
        let n = b.len();
        if h.shape() != (n, n) {
            return Err(SqrtBaError::Shape);
        }
        if blocks.len() < 32 {
            return self.reduce_into(blocks.iter().copied(), h, b);
        }
        for block in blocks {
            if block.qr.pose_columns() > n {
                return Err(SqrtBaError::SystemSize {
                    expected: block.qr.pose_columns(),
                    found: n,
                });
            }
        }
        let n_chunks = if blocks.len() < 200 { 1 } else { FIXED_CHUNKS };
        let chunk_size = blocks.len().div_ceil(n_chunks);
        let actual_chunks = blocks.len().div_ceil(chunk_size);
        if self.chunks.len() < actual_chunks {
            self.chunks
                .resize_with(actual_chunks, ChunkScratch::default);
        }
        let active_chunks = &mut self.chunks[..actual_chunks];
        if let Some(tp) = pool.filter(|tp| tp.current_num_threads() > 1) {
            tp.install(|| {
                blocks
                    .par_chunks(chunk_size)
                    .zip(active_chunks.par_iter_mut())
                    .for_each(|(chunk, scratch)| accumulate_chunk(chunk, n, scratch));
            });
        } else {
            blocks
                .chunks(chunk_size)
                .zip(active_chunks.iter_mut())
                .for_each(|(chunk, scratch)| accumulate_chunk(chunk, n, scratch));
        }
        if active_chunks.iter().any(|s| s.has_nonexact) {
            return self.reduce_into(blocks.iter().copied(), h, b);
        }
        let h_slice = h.as_mut_slice();
        let b_slice = b.as_mut_slice();
        if actual_chunks == 4 {
            // Single-pass 4-chunk merge keeps exact left-to-right summation order while cutting
            // destination write traffic 4x.
            let (h0, h1, h2, h3) = (
                &active_chunks[0].h,
                &active_chunks[1].h,
                &active_chunks[2].h,
                &active_chunks[3].h,
            );
            for col in 0..n {
                let lo = col * n + col;
                let hi = col * n + n;
                let dst = &mut h_slice[lo..hi];
                let (s0, s1, s2, s3) = (&h0[lo..hi], &h1[lo..hi], &h2[lo..hi], &h3[lo..hi]);
                for i in 0..dst.len() {
                    dst[i] = ((s0[i] + s1[i]) + s2[i]) + s3[i];
                }
            }
            let (b0, b1, b2, b3) = (
                &active_chunks[0].b,
                &active_chunks[1].b,
                &active_chunks[2].b,
                &active_chunks[3].b,
            );
            for i in 0..n {
                b_slice[i] = ((b0[i] + b1[i]) + b2[i]) + b3[i];
            }
        } else {
            for col in 0..n {
                let base = col * n;
                let dst = &mut h_slice[base + col..base + n];
                dst.copy_from_slice(&active_chunks[0].h[base + col..base + n]);
                for chunk in &active_chunks[1..] {
                    let src = &chunk.h[base + col..base + n];
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            }
            b_slice.copy_from_slice(&active_chunks[0].b);
            for chunk in &active_chunks[1..] {
                for (d, &s) in b_slice.iter_mut().zip(&chunk.b) {
                    *d += s;
                }
            }
        }
        mirror_lower_to_upper(h_slice, n);
        Ok(())
    }

    /// Reset the square output to positive zero, then fold blocks in iterator order.
    ///
    /// # Errors
    /// Rejects wrong output lengths or a block wider than the output. Earlier blocks
    /// may already have been accumulated when a later block has the wrong width.
    /// ```
    /// use kornia_staging_slam::sqrt_ba::{DenseHbWorkspace, DenseBlock, LandmarkQr};
    /// let qr = LandmarkQr::<f64>::new(1, 2, vec![0,1])?;
    /// let storage = vec![0.0; qr.rows()*qr.columns()];
    /// let block = DenseBlock::new(&qr, &storage);
    /// use nalgebra::{DMatrix, DVector};
    /// DenseHbWorkspace::default().reduce_into([block], &mut DMatrix::zeros(2,2), &mut DVector::zeros(2))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reduce_into<'a>(
        &mut self,
        blocks: impl IntoIterator<Item = DenseBlock<'a, S>>,
        h: &mut DMatrix<S>,
        b: &mut DVector<S>,
    ) -> Result<(), SqrtBaError> {
        let n = b.len();
        if h.shape() != (n, n) {
            return Err(SqrtBaError::Shape);
        }
        h.fill(S::zero());
        b.fill(S::zero());
        let mut any_full = false;
        for block in blocks {
            if block.qr.pose_columns() > n {
                return Err(SqrtBaError::SystemSize {
                    expected: block.qr.pose_columns(),
                    found: n,
                });
            }
            if !block.active_writeback_is_exact() {
                if !any_full {
                    mirror_lower_to_upper(h.as_mut_slice(), n);
                    any_full = true;
                }
                block.add_full_unchecked(h, b, self);
                continue;
            }
            let columns = block.qr.active_columns();
            let live = columns.len();
            let stride = block.fill_rows(columns.iter().copied(), &mut self.rows);
            let h_slice = h.as_mut_slice();
            let b_slice = b.as_mut_slice();
            for (slot, &i) in columns.iter().enumerate() {
                let col_base = i * n;
                for lo in ((slot / LANES * LANES)..stride).step_by(LANES) {
                    let partial = contract_rows(&self.rows, stride, slot, lo);
                    for (offset, value) in partial.into_iter().enumerate() {
                        let j = lo + offset;
                        if j < slot {
                            continue;
                        }
                        if j < live {
                            let column = columns[j];
                            h_slice[col_base + column] += value;
                            if any_full && j != slot {
                                h_slice[column * n + i] += value;
                            }
                        } else if j == live {
                            b_slice[i] += value;
                        }
                    }
                }
            }
        }
        if !any_full {
            mirror_lower_to_upper(h.as_mut_slice(), n);
        }
        Ok(())
    }
}

/// Contract `K` consecutive slots against the same 8-lane row slice in one pass.
#[inline]
fn contract_rows_k<const K: usize, S: Scalar>(
    rows: &[S],
    stride: usize,
    slot: usize,
    lo: usize,
) -> [[S; LANES]; K] {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        // SAFETY: TypeId guarantees S == f32; chunks_exact(stride), slot + K <= stride, and lo + 8 <= stride hold.
        unsafe {
            use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
            let rows_f32 = std::slice::from_raw_parts(rows.as_ptr().cast::<f32>(), rows.len());
            let mut acc = [[vdupq_n_f32(0.0); 2]; K];
            for row in rows_f32.chunks_exact(stride) {
                let ptr = row.as_ptr().add(lo);
                let (v0, v1) = (vld1q_f32(ptr), vld1q_f32(ptr.add(4)));
                for (k, a) in acc.iter_mut().enumerate() {
                    let fk = vdupq_n_f32(*row.get_unchecked(slot + k));
                    a[0] = vaddq_f32(a[0], vmulq_f32(fk, v0));
                    a[1] = vaddq_f32(a[1], vmulq_f32(fk, v1));
                }
            }
            let mut out = [[0.0f32; LANES]; K];
            for (o, a) in out.iter_mut().zip(&acc) {
                vst1q_f32(o.as_mut_ptr(), a[0]);
                vst1q_f32(o.as_mut_ptr().add(4), a[1]);
            }
            return std::mem::transmute_copy(&out);
        }
    }
    let mut partial = [[S::zero(); LANES]; K];
    for row in rows.chunks_exact(stride) {
        let vals = &row[lo..lo + LANES];
        for (k, dst) in partial.iter_mut().enumerate() {
            let fk = row[slot + k];
            for (sum, &value) in dst.iter_mut().zip(vals) {
                *sum += fk * value;
            }
        }
    }
    partial
}

/// Each lane folds rows in input order, starting from positive zero.
#[inline]
fn contract_rows<S: Scalar>(rows: &[S], stride: usize, slot: usize, lo: usize) -> [S; LANES] {
    contract_rows_k::<1, S>(rows, stride, slot, lo)[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dense_rejects_wrong_output_shape_or_width() {
        let qr = LandmarkQr::<f64>::new(2, 2, vec![0, 1]).unwrap();
        let data = vec![0.0; qr.rows() * qr.columns()];
        let block = DenseBlock::new(&qr, &data);
        assert!(DenseHbWorkspace::default()
            .reduce_into([block], &mut DMatrix::zeros(1, 1), &mut DVector::zeros(2))
            .is_err());
        assert!(DenseHbWorkspace::default()
            .reduce_into([block], &mut DMatrix::zeros(1, 1), &mut DVector::zeros(1))
            .is_err());
    }
    fn compare<S: Scalar>(nan: bool, width: usize) {
        let qr = LandmarkQr::<S>::new(4, width, vec![0, 2, width - 1]).unwrap();
        let mut data = vec![S::zero(); qr.rows() * qr.columns()];
        for col in [0, 2, width - 1, qr.residual_column()] {
            for r in 3..qr.rows() {
                data[r + col * qr.rows()] = S::from_literal(((r * 13 + col * 7) as f64).sin());
            }
        }
        // Inactive signed zero is safe, but nonfinite residuals require every column.
        data[3 + qr.rows()] = -S::zero();
        let first_data = data.clone();
        let first = DenseBlock::new(&qr, &first_data);
        if nan {
            data[3 + qr.residual_column() * qr.rows()] = S::from_literal(f64::NAN);
        }
        let block = DenseBlock::new(&qr, &data);
        assert_eq!(block.active_writeback_is_exact(), !nan);
        let mut actual_h = DMatrix::repeat(width, width, S::one());
        let mut actual_b = DVector::repeat(width, S::one());
        DenseHbWorkspace::default()
            .reduce_into([first, block], &mut actual_h, &mut actual_b)
            .unwrap();
        let mut h = vec![S::zero(); width * width];
        let mut b = vec![S::zero(); width];
        for data in [&first_data, &data] {
            for i in 0..width {
                for j in 0..width {
                    let mut sum = S::zero();
                    for r in 3..qr.rows() {
                        sum += data[r + i * qr.rows()] * data[r + j * qr.rows()];
                    }
                    h[i + j * width] += sum;
                }
                let mut sum = S::zero();
                for r in 3..qr.rows() {
                    sum += data[r + i * qr.rows()] * data[r + qr.residual_column() * qr.rows()];
                }
                b[i] += sum;
            }
        }
        for (actual, expected) in actual_h.iter().chain(&actual_b).zip(h.iter().chain(&b)) {
            assert_eq!(actual.to_f64().to_bits(), expected.to_f64().to_bits());
        }
    }
    #[test]
    fn row_fold_and_full_width_nan_bits_are_preserved() {
        for width in [6, 17] {
            compare::<f32>(false, width);
            compare::<f64>(false, width);
            compare::<f32>(true, width);
            compare::<f64>(true, width);
        }
    }
    #[test]
    fn reduce_blocks_into_matches_serial_bit_exact() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let width = 36usize;
        let mut qrs = Vec::new();
        let mut datas = Vec::new();
        for idx in 0..48usize {
            let active: Vec<usize> = (0..12)
                .map(|k| (idx * 3 + k) % 30)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let qr = LandmarkQr::<f32>::new(3 + (idx % 3), width, active.clone()).unwrap();
            let mut data = vec![0.0f32; qr.rows() * qr.columns()];
            for r in 3..qr.rows() {
                for &col in active.iter().chain(&[qr.residual_column()]) {
                    let seed = ((idx * 31 + r * 17 + col * 13) % 97) as f32;
                    data[r + col * qr.rows()] = (seed - 48.0) * 0.05;
                }
            }
            qrs.push(qr);
            datas.push(data);
        }
        let blocks: Vec<_> = qrs
            .iter()
            .zip(&datas)
            .map(|(qr, data)| DenseBlock::new(qr, data))
            .collect();
        let mut ser_h = DMatrix::zeros(width, width);
        let mut ser_b = DVector::zeros(width);
        DenseHbWorkspace::default()
            .reduce_blocks_into(&blocks, &mut ser_h, &mut ser_b, None)
            .unwrap();
        let mut par_h = DMatrix::zeros(width, width);
        let mut par_b = DVector::zeros(width);
        DenseHbWorkspace::default()
            .reduce_blocks_into(&blocks, &mut par_h, &mut par_b, Some(&pool))
            .unwrap();
        for (a, b) in par_h.iter().chain(&par_b).zip(ser_h.iter().chain(&ser_b)) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut ref_h = DMatrix::zeros(width, width);
        let mut ref_b = DVector::zeros(width);
        DenseHbWorkspace::default()
            .reduce_into(blocks.iter().copied(), &mut ref_h, &mut ref_b)
            .unwrap();
        for (a, b) in par_h.iter().chain(&par_b).zip(ref_h.iter().chain(&ref_b)) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "got {a}, want {b}");
        }
    }

    #[test]
    fn reduce_blocks_into_pose6_matches_reference() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let width = 48usize;
        let mut qrs = Vec::new();
        let mut datas = Vec::new();
        for idx in 0..48usize {
            let mut active = Vec::new();
            for p in 0..3 {
                let pose = ((idx + p * 2) % 8) * 6;
                active.extend(pose..pose + 6);
            }
            active.sort_unstable();
            active.dedup();
            assert!(is_pose6_blocked(&active));
            let qr = LandmarkQr::<f32>::new(3 + (idx % 4), width, active.clone()).unwrap();
            let mut data = vec![0.0f32; qr.rows() * qr.compact_columns()];
            for r in 3..qr.rows() {
                for slot in 0..active.len() {
                    let seed = ((idx * 29 + r * 17 + slot * 11) % 97) as f32;
                    data[r + slot * qr.rows()] = (seed - 48.0) * 0.05;
                }
                let rc = qr.compact_residual_column();
                data[r + rc * qr.rows()] = ((idx * 13 + r * 7) % 41) as f32 * 0.02;
            }
            qrs.push(qr);
            datas.push(data);
        }
        let blocks: Vec<_> = qrs
            .iter()
            .zip(&datas)
            .map(|(qr, data)| DenseBlock::new_compact(qr, data))
            .collect();
        let mut ser_h = DMatrix::zeros(width, width);
        let mut ser_b = DVector::zeros(width);
        DenseHbWorkspace::default()
            .reduce_blocks_into(&blocks, &mut ser_h, &mut ser_b, None)
            .unwrap();
        let mut par_h = DMatrix::zeros(width, width);
        let mut par_b = DVector::zeros(width);
        DenseHbWorkspace::default()
            .reduce_blocks_into(&blocks, &mut par_h, &mut par_b, Some(&pool))
            .unwrap();
        for (a, b) in par_h.iter().chain(&par_b).zip(ser_h.iter().chain(&ser_b)) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut ref_h = DMatrix::zeros(width, width);
        let mut ref_b = DVector::zeros(width);
        DenseHbWorkspace::default()
            .reduce_into(blocks.iter().copied(), &mut ref_h, &mut ref_b)
            .unwrap();
        for (a, b) in par_h.iter().chain(&par_b).zip(ref_h.iter().chain(&ref_b)) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "got {a}, want {b}");
        }
    }
}
