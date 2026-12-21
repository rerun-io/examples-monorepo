//! Deterministic dense scatter from packed column-major landmark rows.
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;
mod pose6;
#[cfg(test)]
mod tests;

use super::{LandmarkQr, SqrtBaError};
use kornia_staging_algebra::Scalar;
use nalgebra::{DMatrix, DVector};
use pose6::{accumulate_chunk, accumulate_chunk_into};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use pose6::{as_f32_blocks, pose_pair_kernel, reduce_pose_panels};
use rayon::prelude::*;
const LANES: usize = 8;

/// Minimum landmark blocks to parallelize across 6-column pose panels.
/// Preserves serial block summation order (does not change floating-point bits).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const POSE_PANEL_MIN_BLOCKS: usize = 32;

/// Minimum landmark blocks to switch from serial/panel reduction to `FIXED_CHUNKS` chunked
/// reduction. Crossing this threshold changes floating-point summation order (and therefore bits).
const FOUR_CHUNK_MIN_BLOCKS: usize = 200;

#[inline]
pub(super) const fn packed_row_stride(live_cols: usize) -> usize {
    (live_cols + 1).next_multiple_of(LANES)
}
/// Borrowed numerical Q₂ rows; no landmark identity or state is retained.
#[derive(Clone, Copy, Debug)]
pub struct DenseBlock<'a, S: Scalar> {
    pub(super) qr: &'a LandmarkQr<S>,
    pub(super) storage: &'a [S],
    pub(super) packed: Option<&'a [S]>,
    compact: bool,
    undamped: bool,
}
impl<'a, S: Scalar> DenseBlock<'a, S> {
    /// Borrow storage belonging to this validated landmark layout.
    /// # Panics
    /// The packed storage length must match the layout.
    #[inline]
    pub fn new(qr: &'a LandmarkQr<S>, storage: &'a [S]) -> Self {
        assert_eq!(storage.len(), qr.rows() * qr.columns());
        Self {
            qr,
            storage,
            packed: None,
            compact: false,
            undamped: false,
        }
    }
    /// Borrow compact `[active_cols | J_l(3) | r(1)]` storage belonging to this landmark layout.
    /// # Panics
    /// The compact storage length must match `qr.rows() * qr.compact_columns()`.
    #[inline]
    pub fn new_compact(qr: &'a LandmarkQr<S>, storage: &'a [S]) -> Self {
        assert_eq!(storage.len(), qr.rows() * qr.compact_columns());
        Self {
            qr,
            storage,
            packed: None,
            compact: true,
            undamped: false,
        }
    }
    /// Borrow undamped compact storage together with optional pre-packed Q₂ rows.
    /// # Panics
    /// `rows`, when `Some`, must have length `active_rows() * packed_stride()`.
    #[inline]
    pub fn packed(qr: &'a LandmarkQr<S>, storage: &'a [S], rows: Option<&'a [S]>) -> Self {
        let mut block = Self::new_compact(qr, storage);
        block.undamped = true;
        if let Some(rows) = rows {
            assert_eq!(rows.len(), block.active_rows() * block.packed_stride());
            block.packed = Some(rows);
        }
        block
    }
    /// Omit the final three rows from normal-equation assembly when
    /// the caller guarantees that landmark damping is zero. Stacked QR
    /// export retains them to preserve its row alignment.
    #[must_use]
    pub fn undamped(mut self) -> Self {
        self.undamped = true;
        self
    }

    /// Pack Q2 before the QR worker releases the block. Empty rows request checked assembly.
    pub fn pack_rows(&self, rows: &mut Vec<S>) {
        rows.clear();
        if self
            .fill_rows_checked(self.qr.active_columns(), rows)
            .is_none()
        {
            rows.clear();
        }
    }
    pub(super) fn active_rows(&self) -> usize {
        if self.undamped {
            self.rows().saturating_sub(3)
        } else {
            self.rows()
        }
    }
    pub(super) fn packed_stride(&self) -> usize {
        packed_row_stride(self.qr.active_columns().len())
    }
    #[inline]
    fn q2(&self, row: usize, column: usize) -> S {
        self.storage[3 + row + column * self.qr.rows()]
    }
    fn res_col(&self) -> usize {
        if self.compact {
            self.qr.compact_residual_column()
        } else {
            self.qr.residual_column()
        }
    }
    fn fill_rows(&self, columns: impl ExactSizeIterator<Item = usize>, rows: &mut Vec<S>) -> usize {
        let live = columns.len();
        let stride = packed_row_stride(live);
        rows.clear();
        rows.resize(self.rows() * stride, S::zero());
        let active = self.qr.active_columns();
        for (slot, column) in columns.enumerate() {
            let src_col = if self.compact {
                let Ok(local) = active.binary_search(&column) else {
                    continue;
                };
                local
            } else {
                column
            };
            for r in 0..self.rows() {
                rows[r * stride + slot] = self.q2(r, src_col);
            }
        }
        let res_col = self.res_col();
        for r in 0..self.rows() {
            rows[r * stride + live] = self.q2(r, res_col);
        }
        stride
    }
    /// Copy active columns + residual into row-major `rows`, returning `None` if any active or
    /// residual entry is non-finite (or inactive columns are non-zero when `used_full_width()`).
    #[allow(unsafe_code)]
    pub(super) fn fill_rows_checked(&self, columns: &[usize], rows: &mut Vec<S>) -> Option<usize> {
        if !self.compact && self.qr.used_full_width() {
            if !self.active_writeback_is_exact() {
                return None;
            }
            return Some(self.fill_rows(columns.iter().copied(), rows));
        }
        let live = columns.len();
        let nrows = self.active_rows();
        let stride = packed_row_stride(live);
        let col_stride = self.qr.rows();
        let total = nrows * stride;
        if rows.len() < total {
            rows.resize(total, S::zero());
        } else {
            rows.truncate(total);
        }
        if self.compact {
            if let (Some(storage_f32), Some(rows_f32)) = (
                kornia_staging_algebra::linalg::simd::as_f32_slice(self.storage),
                kornia_staging_algebra::linalg::simd::as_f32_slice_mut(rows),
            ) {
                // SAFETY: `rows_f32.len() == nrows * stride`, `storage_f32.len() == col_stride * compact_columns()`,
                // and `live < compact_columns()` with `res_col = compact_residual_column()`.
                let ok = unsafe {
                    let src_base = storage_f32.as_ptr().add(3);
                    let dst_base = rows_f32.as_mut_ptr();
                    let res_col = self.qr.compact_residual_column();
                    fill_compact_f32_transpose(
                        src_base, dst_base, nrows, live, col_stride, stride, res_col,
                    )
                };
                return ok.then_some(stride);
            }
        }
        // Only padding lanes `(live + 1)..stride` need zeroing; live + residual are overwritten below.
        for r in 0..nrows {
            rows[r * stride + live + 1..(r + 1) * stride].fill(S::zero());
        }
        // `v * 0.0` is `NaN` iff `v` is NaN or ±Inf, fusing finiteness detection into the transpose pass.
        let mut finite_acc = S::zero();
        for slot in 0..live {
            let col = if self.compact { slot } else { columns[slot] };
            let src = &self.storage[3 + col * col_stride..3 + nrows + col * col_stride];
            for (r, &v) in src.iter().enumerate() {
                finite_acc += v * S::zero();
                rows[r * stride + slot] = v;
            }
        }
        let res_col = self.res_col();
        let res_src = &self.storage[3 + res_col * col_stride..3 + nrows + res_col * col_stride];
        for (r, &v) in res_src.iter().enumerate() {
            finite_acc += v * S::zero();
            rows[r * stride + live] = v;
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
        let res_col = self.res_col();
        residual.as_mut_slice()[start..start + rows]
            .copy_from_slice(&self.storage[3 + res_col * stride..3 + rows + res_col * stride]);
        let out_rows = output.nrows();
        let out_slice = output.as_mut_slice();
        let mut copy_col = |dst_col: usize, src_col: usize| {
            out_slice[dst_col * out_rows + start..dst_col * out_rows + start + rows]
                .copy_from_slice(&self.storage[3 + src_col * stride..3 + rows + src_col * stride]);
        };
        if self.compact || !self.qr.used_full_width() {
            for (slot, &k) in self.qr.active_columns().iter().enumerate() {
                copy_col(k, if self.compact { slot } else { k });
            }
        } else {
            for k in 0..self.qr.pose_columns() {
                copy_col(k, k);
            }
        }
    }
    /// Whether sparse symmetric scatter preserves every Q₂ coefficient, including NaNs and signed zero.
    pub fn active_writeback_is_exact(&self) -> bool {
        let rows: usize = self.qr.rows() - 3;
        let stride = self.qr.rows();
        let col_finite = |col: usize| {
            self.storage[3 + col * stride..3 + rows + col * stride]
                .iter()
                .all(|v| v.is_finite())
        };
        if self.compact || !self.qr.used_full_width() {
            let active_ok = self
                .qr
                .active_columns()
                .iter()
                .enumerate()
                .all(|(slot, &col)| col_finite(if self.compact { slot } else { col }));
            return active_ok && col_finite(self.res_col());
        }
        let mut active = self.qr.active_columns().iter().copied().peekable();
        for column in 0..self.qr.pose_columns() {
            let slice = &self.storage[3 + column * stride..3 + rows + column * stride];
            if active.next_if_eq(&column).is_some() {
                if !slice.iter().all(|v| v.is_finite()) {
                    return false;
                }
            } else if slice.iter().any(|&v| v != S::zero()) {
                // `-0.0 == 0.0`, which is what this wants: either zero makes every product `±0.0`.
                return false;
            }
        }
        col_finite(self.qr.residual_column())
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
pub(super) struct ChunkScratch<S: Scalar> {
    pub(super) rows: Vec<S>,
    pub(super) h: Vec<S>,
    pub(super) b: Vec<S>,
    pub(super) has_nonexact: bool,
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scatter_lane<S: Scalar>(
    columns: &[usize],
    live: usize,
    lo: usize,
    sk: usize,
    col_base: usize,
    i: usize,
    partial: &[S; LANES],
    h: &mut [S],
    b: &mut [S],
) {
    let end = (live + 1 - lo).min(LANES);
    for (offset, &val) in partial
        .iter()
        .enumerate()
        .take(end)
        .skip(sk.saturating_sub(lo))
    {
        let j = lo + offset;
        if j < live {
            h[col_base + columns[j]] += val;
        } else {
            b[i] += val;
        }
    }
}

/// Accumulate one chunk of dense blocks into chunk-local lower-triangle `h` and `b`.
#[inline(always)]
pub(super) fn accumulate_chunk_body<S: Scalar>(
    chunk: &[DenseBlock<'_, S>],
    n: usize,
    rows: &mut Vec<S>,
    h: &mut [S],
    b: &mut [S],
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
            let bases4 = cols4.map(|c| c * n);
            for lo in ((slot / LANES * LANES)..stride).step_by(LANES) {
                let partials = contract_rows_k::<4, S>(rows, stride, slot, lo);
                if lo + LANES <= live && lo >= slot + 4 {
                    let dst_cols = &columns[lo..lo + LANES];
                    for k in 0..4 {
                        for offset in 0..LANES {
                            h[bases4[k] + dst_cols[offset]] += partials[k][offset];
                        }
                    }
                } else {
                    for k in 0..4 {
                        scatter_lane(
                            columns,
                            live,
                            lo,
                            slot + k,
                            bases4[k],
                            cols4[k],
                            &partials[k],
                            h,
                            b,
                        );
                    }
                }
            }
            slot += 4;
        }
        while slot < live {
            let i = columns[slot];
            for lo in ((slot / LANES * LANES)..stride).step_by(LANES) {
                let partial = contract_rows::<S>(rows, stride, slot, lo);
                scatter_lane(columns, live, lo, slot, i * n, i, &partial, h, b);
            }
            slot += 1;
        }
    }
    true
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn transpose_4col_scalar_tail(
    cs: [*const f32; 4],
    dst_base: *mut f32,
    mut r: usize,
    nrows: usize,
    stride: usize,
    slot: usize,
    nonfinite: &mut bool,
) {
    const EXP_MASK: u32 = 0x7f80_0000;
    while r < nrows {
        let dp = dst_base.add(r * stride + slot);
        for (k, &cp) in cs.iter().enumerate() {
            let x = *cp.add(r);
            *nonfinite |= (x.to_bits() & EXP_MASK) == EXP_MASK;
            *dp.add(k) = x;
        }
        r += 1;
    }
}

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
    let mut slot = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            vandq_u32, vceqq_u32, vdupq_n_u32, vget_lane_u64, vld1q_f32, vmaxq_u32, vmovn_u32,
            vreinterpret_u64_u16, vreinterpretq_f32_f64, vreinterpretq_f64_f32,
            vreinterpretq_u32_f32, vst1q_f32, vtrn1q_f32, vtrn2q_f32, vzip1q_f64, vzip2q_f64,
        };
        let exp = vdupq_n_u32(EXP_MASK);
        // Unsigned lane-wise max equals `EXP_MASK` iff any entry was NaN/Inf.
        let mut exp_max = vdupq_n_u32(0);
        while slot + 4 <= live {
            let cs = std::array::from_fn::<_, 4, _>(|k| src_base.add((slot + k) * col_stride));
            let mut r = 0usize;
            while r + 4 <= nrows {
                let [v0, v1, v2, v3] = cs.map(|c| vld1q_f32(c.add(r)));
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
            transpose_4col_scalar_tail(cs, dst_base, r, nrows, stride, slot, &mut nonfinite);
            slot += 4;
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
        while slot + 4 <= live {
            let cs = std::array::from_fn::<_, 4, _>(|k| src_base.add((slot + k) * col_stride));
            let mut r = 0usize;
            while r + 4 <= nrows {
                let vs = cs.map(|c| _mm_loadu_ps(c.add(r)));
                for v in vs {
                    nf_acc = _mm_or_si128(
                        nf_acc,
                        _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v), exp), exp),
                    );
                }
                let [v0, v1, v2, v3] = vs;
                let (t0, t1) = (_mm_unpacklo_ps(v0, v1), _mm_unpackhi_ps(v0, v1));
                let (t2, t3) = (_mm_unpacklo_ps(v2, v3), _mm_unpackhi_ps(v2, v3));
                let dp = dst_base.add(r * stride + slot);
                _mm_storeu_ps(dp, _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(dp.add(stride), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(dp.add(2 * stride), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(dp.add(3 * stride), _mm_movehl_ps(t3, t1));
                r += 4;
            }
            transpose_4col_scalar_tail(cs, dst_base, r, nrows, stride, slot, &mut nonfinite);
            slot += 4;
        }
        nonfinite |= _mm_movemask_epi8(nf_acc) != 0;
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

    // Padded lanes never scatter. Reused buffers already contain initialized values.
    let res_ptr = src_base.add(res_col * col_stride);
    for r in 0..nrows {
        let v = *res_ptr.add(r);
        nonfinite |= (v.to_bits() & EXP_MASK) == EXP_MASK;
        let dp = dst_base.add(r * stride + live);
        *dp = v;
    }
    !nonfinite
}

/// Reusable row-transpose scratch. Output buffers remain owned by the caller.
#[derive(Debug, Clone)]
pub struct DenseHbWorkspace<S: Scalar> {
    rows: Vec<S>,
    chunks: Vec<ChunkScratch<S>>,
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    transposed: Vec<(Vec<f32>, usize)>,
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    panels: Vec<Vec<(usize, usize)>>,
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    active_bases: Vec<usize>,
}
impl<S: Scalar> Default for DenseHbWorkspace<S> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            chunks: Vec::new(),
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            transposed: Vec::new(),
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            panels: Vec::new(),
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            active_bases: Vec::new(),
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
    /// Small windows partition by output pose to preserve the serial sum.
    /// Larger ones split blocks into fixed chunks, accumulate each chunk into a local `n x n`
    /// lower-triangle buffer, and merge chunks in fixed order so results are bit-for-bit identical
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
        if blocks.is_empty() {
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
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if let Some(tp) = pool.filter(|tp| {
            (POSE_PANEL_MIN_BLOCKS..FOUR_CHUNK_MIN_BLOCKS).contains(&blocks.len())
                && tp.current_num_threads() > 1
                && pose_pair_kernel().is_some()
        }) {
            if let (Some(blocks_f32), Some(h_f32), Some(b_f32)) = (
                as_f32_blocks(blocks),
                kornia_staging_algebra::linalg::simd::as_f32_slice_mut(h.as_mut_slice()),
                kornia_staging_algebra::linalg::simd::as_f32_slice_mut(b.as_mut_slice()),
            ) {
                let ok = reduce_pose_panels(
                    blocks_f32,
                    &mut self.transposed,
                    &mut self.panels,
                    &mut self.active_bases,
                    h_f32,
                    b_f32,
                    tp,
                );
                if ok {
                    return Ok(());
                }
            }
        }
        let n_chunks = if blocks.len() < FOUR_CHUNK_MIN_BLOCKS {
            1
        } else {
            FIXED_CHUNKS
        };
        let chunk_size = blocks.len().div_ceil(n_chunks);
        let actual_chunks = blocks.len().div_ceil(chunk_size);
        if actual_chunks == 1 {
            h.fill(S::zero());
            b.fill(S::zero());
            let (h_slice, b_slice) = (h.as_mut_slice(), b.as_mut_slice());
            if !accumulate_chunk_into(blocks, n, &mut self.rows, h_slice, b_slice) {
                return self.reduce_into(blocks.iter().copied(), h, b);
            }
            mirror_lower_to_upper(h_slice, n);
            return Ok(());
        }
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
        let (h_slice, b_slice) = (h.as_mut_slice(), b.as_mut_slice());
        debug_assert_eq!(actual_chunks, 4);
        let [c0, c1, c2, c3] = &active_chunks[..4] else {
            unreachable!()
        };
        for col in 0..n {
            let (lo, hi) = (col * n + col, col * n + n);
            for (i, d) in h_slice[lo..hi].iter_mut().enumerate() {
                let k = lo + i;
                *d = ((c0.h[k] + c1.h[k]) + c2.h[k]) + c3.h[k];
            }
        }
        for (i, d) in b_slice.iter_mut().enumerate() {
            *d = ((c0.b[i] + c1.b[i]) + c2.b[i]) + c3.b[i];
        }
        mirror_lower_to_upper(h_slice, n);
        Ok(())
    }

    /// Reset the square output to positive zero, then fold blocks in iterator order.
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

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn contract_rows_k_simd_f32<const K: usize>(
    rows: &[f32],
    stride: usize,
    slot: usize,
    lo: usize,
) -> [[f32; LANES]; K] {
    use kornia_staging_algebra::linalg::simd::F32x8;
    let mut acc = [F32x8::zero(); K];
    for row in rows.chunks_exact(stride) {
        let v = F32x8::load(row.as_ptr().add(lo));
        for (k, a) in acc.iter_mut().enumerate() {
            *a = F32x8::splat(*row.get_unchecked(slot + k)).mul_add(v, *a);
        }
    }
    let mut out = [[0.0f32; LANES]; K];
    for (o, a) in out.iter_mut().zip(acc) {
        a.store(o.as_mut_ptr());
    }
    out
}

/// Contract `K` consecutive slots against the same 8-lane row slice in one pass.
#[inline]
fn contract_rows_k<const K: usize, S: Scalar>(
    rows: &[S],
    stride: usize,
    slot: usize,
    lo: usize,
) -> [[S; LANES]; K] {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if kornia_staging_algebra::linalg::simd::simd_tier()
        != kornia_staging_algebra::linalg::simd::SimdTier::Scalar
    {
        if let Some(rows_f32) = kornia_staging_algebra::linalg::simd::as_f32_slice(rows) {
            // SAFETY: active SIMD tier guarantees ISA support; `S == f32` and bounds hold per caller.
            unsafe {
                let out = contract_rows_k_simd_f32::<K>(rows_f32, stride, slot, lo);
                return std::mem::transmute_copy(&out);
            }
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
