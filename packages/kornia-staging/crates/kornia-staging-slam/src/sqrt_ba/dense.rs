//! Deterministic dense scatter from packed column-major landmark rows.
use super::{LandmarkQr, SqrtBaError};
use kornia_staging_algebra::Scalar;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
const LANES: usize = 8;

#[inline]
pub(super) const fn packed_row_stride(live_cols: usize) -> usize {
    (live_cols + 1).next_multiple_of(LANES)
}
/// Borrowed numerical Q₂ rows; no landmark identity or state is retained.
#[derive(Clone, Copy, Debug)]
pub struct DenseBlock<'a, S: Scalar> {
    qr: &'a LandmarkQr<S>,
    storage: &'a [S],
    packed: &'a [S],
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
            packed: &[],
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
            packed: &[],
            compact: true,
            undamped: false,
        }
    }
    /// Omit the final three rows from normal-equation assembly when
    /// the caller guarantees that landmark damping is zero. Stacked QR
    /// export retains them to preserve its row alignment.
    ///
    /// Must be called before [`Self::with_packed_rows`].
    #[must_use]
    pub fn undamped(mut self) -> Self {
        assert!(
            self.packed.is_empty(),
            "DenseBlock::undamped must be called before with_packed_rows"
        );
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
    /// Reuse finite rows produced by `pack_rows` on this unchanged block.
    #[must_use]
    pub fn with_packed_rows(mut self, rows: &'a [S]) -> Self {
        if !rows.is_empty() {
            assert_eq!(rows.len(), self.active_rows() * self.packed_stride());
            self.packed = rows;
        }
        self
    }
    fn active_rows(&self) -> usize {
        if self.undamped {
            self.rows().saturating_sub(3)
        } else {
            self.rows()
        }
    }
    fn packed_stride(&self) -> usize {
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
    fn fill_rows_checked(&self, columns: &[usize], rows: &mut Vec<S>) -> Option<usize> {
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
fn accumulate_chunk_body<S: Scalar>(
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

/// True when `columns` is a sequence of contiguous 6-column pose blocks (all VIO landmarks).
#[inline]
fn is_pose6_blocked(columns: &[usize]) -> bool {
    let live = columns.len();
    live >= 6
        && live.is_multiple_of(6)
        && (0..live / 6).all(|p| columns[p * 6 + 5] == columns[p * 6] + 5)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_f32x8_6(dst: *mut f32, v: kornia_staging_algebra::linalg::simd::F32x8) {
    let tmp = v.to_array();
    for (k, &val) in tmp.iter().enumerate().take(6) {
        *dst.add(k) += val;
    }
}

#[cfg(target_arch = "x86_64")]
// `k` indexes the pose row of `rp`, `acc` and `h_ptr` together; iterator chains over three of them read worse.
#[allow(unsafe_code, clippy::too_many_arguments, clippy::needless_range_loop)]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn accum_offdiag_simd<const TILES: usize>(
    rows: &[f32],
    stride: usize,
    columns: &[usize],
    off_i: usize,
    pj: usize,
    n: usize,
    h_ptr: *mut f32,
) {
    use kornia_staging_algebra::linalg::simd::F32x8;
    let bases: [usize; TILES] = std::array::from_fn(|t| *columns.get_unchecked((pj + t) * 6));
    let offs: [usize; TILES] = std::array::from_fn(|t| (pj + t) * 6);
    debug_assert!(offs[TILES - 1] + 8 <= stride);
    let mut acc = [[F32x8::zero(); 6]; TILES];
    for row in rows.chunks_exact(stride) {
        let rp = row.as_ptr();
        let mut vj = [F32x8::zero(); TILES];
        for t in 0..TILES {
            vj[t] = F32x8::load(rp.add(offs[t]));
        }
        for k in 0..6 {
            let vi = F32x8::splat(*rp.add(off_i + k));
            for t in 0..TILES {
                acc[t][k] = vi.mul_add(vj[t], acc[t][k]);
            }
        }
    }
    for k in 0..6 {
        for t in 0..TILES {
            add_f32x8_6(h_ptr.add(k * n + bases[t]), acc[t][k]);
        }
    }
}

/// Accumulate the 6-row pose panel `pi` against all poses `pj >= pi` into `(h, b)` using AVX-512.
///
/// # Safety
/// - The CPU must support AVX-512F.
/// - `rows.len()` is a multiple of `stride`, with `stride > columns.len()`.
/// - `columns.len()` is a multiple of 6, `(pi + 1) * 6 <= columns.len()`, and every pose base
///   `columns[j]` satisfies `columns[j] + 6 <= n`.
/// - `h.len() >= 6 * n` and `b.len() >= 6`.
// Process two adjacent six-DoF poses per vector. The two poses are contiguous
// in the packed rows but may be separated by velocity/bias columns in H.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f")]
unsafe fn accumulate_pose_pair(
    rows: &[f32],
    stride: usize,
    columns: &[usize],
    n: usize,
    h: &mut [f32],
    b: &mut [f32],
    pi: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(stride > columns.len() && rows.len().is_multiple_of(stride));
    debug_assert!(columns.len().is_multiple_of(6) && (pi + 1) * 6 <= columns.len());
    debug_assert!(h.len() >= 6 * n && b.len() >= 6);
    let i = pi * 6;
    let mut j = i;
    while j < columns.len() {
        let pair = j + 12 <= columns.len();
        let mask = if pair { 0xfff } else { 0x3f };
        let mut acc = [_mm512_setzero_ps(); 6];
        let mut rhs = _mm512_setzero_ps();
        for row in rows.chunks_exact(stride) {
            let p = row.as_ptr();
            let x = _mm512_maskz_loadu_ps(mask, p.add(j));
            if j == i {
                let r = _mm512_set1_ps(*p.add(columns.len()));
                rhs = _mm512_add_ps(rhs, _mm512_mul_ps(r, x));
            }
            for (k, sum) in acc.iter_mut().enumerate() {
                let y = _mm512_set1_ps(*p.add(i + k));
                *sum = _mm512_add_ps(*sum, _mm512_mul_ps(y, x));
            }
        }
        if j == i {
            let dst = b.as_mut_ptr();
            let sum = _mm512_add_ps(_mm512_maskz_loadu_ps(0x3f, dst), rhs);
            _mm512_mask_storeu_ps(dst, 0x3f, sum);
        }
        let first = columns[j];
        let adjacent = pair && columns[j + 6] == first + 6;
        let first_mask = if adjacent { 0xfff } else { 0x3f };
        for (k, sum) in acc.into_iter().enumerate() {
            // Upper triangle is overwritten by mirror_lower_to_upper.
            let dst = h.as_mut_ptr().add(k * n + first);
            let v = _mm512_add_ps(_mm512_maskz_loadu_ps(first_mask, dst), sum);
            _mm512_mask_storeu_ps(dst, first_mask, v);
            if pair && !adjacent {
                let dst = h.as_mut_ptr().add(k * n + columns[j + 6] - 6);
                let v = _mm512_add_ps(_mm512_maskz_loadu_ps(0xfc0, dst), sum);
                _mm512_mask_storeu_ps(dst, 0xfc0, v);
            }
        }
        j += 12;
    }
}

/// Accumulate the 6-row pose panel `pi` against all poses `pj >= pi` into `(h, b)` using AVX2.
///
/// # Safety
/// - The CPU must support AVX2.
/// - `rows.len()` is a multiple of `stride`, with `stride >= columns.len() + 2` so every 6-DoF
///   pose starts at least 8 `f32` elements before the end of the row.
/// - `columns.len()` is a multiple of 6, `(pi + 1) * 6 <= columns.len()`, and every pose base
///   `columns[j]` satisfies `columns[j] + 6 <= n`.
/// - `h.len() >= 6 * n` and `b.len() >= 6`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_pose6_simd_f32(
    rows: &[f32],
    stride: usize,
    columns: &[usize],
    n: usize,
    h: &mut [f32],
    b: &mut [f32],
    pi: usize,
) {
    use kornia_staging_algebra::linalg::simd::F32x8;
    let (live, num_poses) = (columns.len(), columns.len() / 6);
    debug_assert!(rows.len().is_multiple_of(stride) && stride > live);
    debug_assert!(live.is_multiple_of(6) && pi < num_poses);
    debug_assert!(h.len() >= 6 * n && b.len() >= 6);
    let (h_ptr, b_ptr) = (h.as_mut_ptr(), b.as_mut_ptr());
    let (base_i, off_i) = (*columns.get_unchecked(pi * 6), pi * 6);
    debug_assert!(off_i + 8 <= stride);
    let (mut ab, mut diag) = (F32x8::zero(), [F32x8::zero(); 6]);
    for row in rows.chunks_exact(stride) {
        let rp = row.as_ptr();
        let vi = F32x8::load(rp.add(off_i));
        ab = F32x8::splat(*rp.add(live)).mul_add(vi, ab);
        for (k, dk) in diag.iter_mut().enumerate() {
            *dk = F32x8::splat(*rp.add(off_i + k)).mul_add(vi, *dk);
        }
    }
    add_f32x8_6(b_ptr, ab);
    for (k, &dk) in diag.iter().enumerate() {
        let tmp = dk.to_array();
        let hp = h_ptr.add(k * n + base_i);
        for (l, &val) in tmp.iter().enumerate().take(6).skip(k) {
            *hp.add(l) += val;
        }
    }
    let mut pj = pi + 1;
    while pj + 2 <= num_poses {
        accum_offdiag_simd::<2>(rows, stride, columns, off_i, pj, n, h_ptr);
        pj += 2;
    }
    if pj < num_poses {
        accum_offdiag_simd::<1>(rows, stride, columns, off_i, pj, n, h_ptr);
    }
}

#[cfg(target_arch = "aarch64")]
use accum_pose_pair_neon as accumulate_pose6_simd_f32;

/// Accumulate the 6-row pose panel `pi` against all poses `pj >= pi` into `(h, b)` using NEON.
///
/// # Safety
/// - The CPU must support NEON.
/// - `rows.len()` is a multiple of `stride`, with `stride > columns.len()`.
/// - `columns.len()` is a multiple of 6, `(pi + 1) * 6 <= columns.len()`, and every pose base
///   `columns[j]` satisfies `columns[j] + 6 <= n`.
/// - `h.len() >= 6 * n` and `b.len() >= 6`.
// Each pair of poses contributes a 6x6 tile. The packed columns are contiguous,
// but adjacent poses may be separated by velocity and bias columns in H.
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn accum_pose_pair_neon(
    rows: &[f32],
    stride: usize,
    columns: &[usize],
    n: usize,
    h: &mut [f32],
    b: &mut [f32],
    pi: usize,
) {
    use std::arch::aarch64::*;
    debug_assert!(stride > columns.len() && rows.len().is_multiple_of(stride));
    debug_assert!(columns.len().is_multiple_of(6) && (pi + 1) * 6 <= columns.len());
    debug_assert!(h.len() >= 6 * n && b.len() >= 6);
    // SAFETY: both callers validate the pose layout and pass six columns of H
    // and six entries of b starting at pose pi. Each row ends with a residual.
    unsafe {
        let add = |dst: *mut f32, (head, tail)| {
            vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), head));
            let dst = dst.add(4);
            vst1_f32(dst, vadd_f32(vld1_f32(dst), tail));
        };
        let i = pi * 6;
        for j in (i..columns.len()).step_by(6) {
            let zero = (vdupq_n_f32(0.), vdup_n_f32(0.));
            let mut acc = [zero; 6];
            let mut rhs = zero;
            for row in rows.chunks_exact(stride) {
                let p = row.as_ptr();
                let head = vld1q_f32(p.add(j));
                let tail = vld1_f32(p.add(j + 4));
                // Keep each dot product in row order, with two roundings per row.
                let accumulate = |(lo, hi), y| {
                    (
                        vaddq_f32(lo, vmulq_n_f32(head, y)),
                        vadd_f32(hi, vmul_n_f32(tail, y)),
                    )
                };
                if i == j {
                    rhs = accumulate(rhs, *p.add(columns.len()));
                }
                for (k, sum) in acc.iter_mut().enumerate() {
                    *sum = accumulate(*sum, *p.add(i + k));
                }
            }
            if i == j {
                add(b.as_mut_ptr(), rhs);
            }
            // The mirror pass overwrites the upper half of a diagonal tile.
            let dst = h.as_mut_ptr().add(columns[j]);
            for (k, sum) in acc.into_iter().enumerate() {
                add(dst.add(k * n), sum);
            }
        }
    }
}

/// Accumulate all `(block_idx, pose_idx)` entries belonging to one 6-row pose panel using AVX-512.
///
/// # Safety
/// - The CPU must support AVX-512F.
/// - Every `(i, pi)` in `panel` must satisfy `accumulate_pose_pair`'s layout contract for
///   `blocks[i]` (or `transposed[i]` when `!cached`).
/// - `hp.len() >= 6 * n` and `bp.len() == 6`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f")]
unsafe fn accumulate_pose_panel_avx512(
    panel: &[(usize, usize)],
    blocks: &[DenseBlock<'_, f32>],
    transposed: &[(Vec<f32>, usize)],
    cached: bool,
    n: usize,
    hp: &mut [f32],
    bp: &mut [f32],
) {
    debug_assert!(hp.len() >= 6 * n && bp.len() == 6);
    let mut local_b = [0.0; 6];
    for &(i, pi) in panel {
        let (rows, stride) = if cached {
            (blocks[i].packed, blocks[i].packed_stride())
        } else {
            (transposed[i].0.as_slice(), transposed[i].1)
        };
        accumulate_pose_pair(
            rows,
            stride,
            blocks[i].qr.active_columns(),
            n,
            hp,
            &mut local_b,
            pi,
        );
    }
    bp.copy_from_slice(&local_b);
}

/// Accumulate all `(block_idx, pose_idx)` entries belonging to one 6-row pose panel using AVX2/NEON.
///
/// # Safety
/// - The CPU must support AVX2 (on x86_64) or NEON (on aarch64).
/// - Every `(i, pi)` in `panel` must satisfy `accumulate_pose6_simd_f32`'s layout contract for
///   `blocks[i]` (or `transposed[i]` when `!cached`).
/// - `hp.len() >= 6 * n` and `bp.len() == 6`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn accumulate_pose_panel_simd(
    panel: &[(usize, usize)],
    blocks: &[DenseBlock<'_, f32>],
    transposed: &[(Vec<f32>, usize)],
    cached: bool,
    n: usize,
    hp: &mut [f32],
    bp: &mut [f32],
) {
    debug_assert!(hp.len() >= 6 * n && bp.len() == 6);
    let mut local_b = [0.0; 6];
    for &(i, pi) in panel {
        let (rows, stride) = if cached {
            (blocks[i].packed, blocks[i].packed_stride())
        } else {
            (transposed[i].0.as_slice(), transposed[i].1)
        };
        accumulate_pose6_simd_f32(
            rows,
            stride,
            blocks[i].qr.active_columns(),
            n,
            hp,
            &mut local_b,
            pi,
        );
    }
    bp.copy_from_slice(&local_b);
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn accumulate_chunk_simd_f32(
    chunk: &[DenseBlock<'_, f32>],
    n: usize,
    rows: &mut Vec<f32>,
    h: &mut [f32],
    b: &mut [f32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    let avx512 = kornia_staging_algebra::linalg::simd::simd_tier()
        == kornia_staging_algebra::linalg::simd::SimdTier::Avx512;
    for block in chunk {
        let columns = block.qr.active_columns();
        let (packed, stride) = if !block.packed.is_empty() {
            (block.packed, block.packed_stride())
        } else if let Some(stride) = block.fill_rows_checked(columns, rows) {
            (rows.as_slice(), stride)
        } else {
            return false;
        };
        if is_pose6_blocked(columns) {
            #[allow(
                unknown_lints,
                clippy::chunks_exact_to_as_chunks,
                reason = "as_chunks changes the x86_64 release loop"
            )]
            for (pi, pose) in columns.chunks_exact(6).enumerate() {
                #[cfg(target_arch = "x86_64")]
                if avx512 {
                    accumulate_pose_pair(
                        packed,
                        stride,
                        columns,
                        n,
                        &mut h[pose[0] * n..],
                        &mut b[pose[0]..],
                        pi,
                    );
                    continue;
                }
                accumulate_pose6_simd_f32(
                    packed,
                    stride,
                    columns,
                    n,
                    &mut h[pose[0] * n..],
                    &mut b[pose[0]..],
                    pi,
                );
            }
        } else {
            accumulate_chunk_body(std::slice::from_ref(block), n, rows, h, b);
        }
    }
    true
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline(always)]
fn as_f32_blocks<'a, S: Scalar>(
    blocks: &'a [DenseBlock<'a, S>],
) -> Option<&'a [DenseBlock<'a, f32>]> {
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        // SAFETY: `TypeId` equality guarantees `S` is `f32`, so `DenseBlock<'a, S>` and `DenseBlock<'a, f32>` are identical types.
        Some(unsafe {
            std::mem::transmute::<&'a [DenseBlock<'a, S>], &'a [DenseBlock<'a, f32>]>(blocks)
        })
    } else {
        None
    }
}

fn accumulate_chunk_into<S: Scalar>(
    chunk: &[DenseBlock<'_, S>],
    n: usize,
    rows: &mut Vec<S>,
    h: &mut [S],
    b: &mut [S],
) -> bool {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if kornia_staging_algebra::linalg::simd::simd_tier()
        != kornia_staging_algebra::linalg::simd::SimdTier::Scalar
    {
        if let (Some(chunk_f32), Some(h_f32), Some(b_f32)) = (
            as_f32_blocks(chunk),
            kornia_staging_algebra::linalg::simd::as_f32_slice_mut(h),
            kornia_staging_algebra::linalg::simd::as_f32_slice_mut(b),
        ) {
            // SAFETY: active SIMD tier guarantees ISA support and `S == f32` guarantees `Vec<S>` layout equals `Vec<f32>`.
            return unsafe {
                let rows_f32: &mut Vec<f32> = &mut *std::ptr::from_mut(rows).cast();
                accumulate_chunk_simd_f32(chunk_f32, n, rows_f32, h_f32, b_f32)
            };
        }
    }
    accumulate_chunk_body(chunk, n, rows, h, b)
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
    scratch.has_nonexact =
        !accumulate_chunk_into(chunk, n, &mut scratch.rows, &mut scratch.h, &mut scratch.b);
}

// A column panel owns all six columns of one global pose. Each panel visits
// landmarks in input order, even when Rayon steals work between panels.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
fn reduce_pose_panels(
    blocks: &[DenseBlock<'_, f32>],
    transposed: &mut Vec<(Vec<f32>, usize)>,
    panels: &mut Vec<Vec<(usize, usize)>>,
    active_bases: &mut Vec<usize>,
    h: &mut [f32],
    b: &mut [f32],
    pool: &rayon::ThreadPool,
) -> bool {
    let n = b.len();
    panels.resize_with(n, Vec::new);
    for panel in panels.iter_mut() {
        panel.clear();
    }
    for (i, block) in blocks.iter().enumerate() {
        let columns = block.qr.active_columns();
        if !is_pose6_blocked(columns) {
            return false;
        }
        #[allow(
            unknown_lints,
            clippy::chunks_exact_to_as_chunks,
            reason = "as_chunks changes the x86_64 release loop"
        )]
        for (pi, pose) in columns.chunks_exact(6).enumerate() {
            panels[pose[0]].push((i, pi));
        }
    }
    let mut jobs = Vec::with_capacity(n / 6);
    active_bases.clear();
    h.fill(0.0);
    b.fill(0.0);
    let (mut ht, mut bt) = (&mut *h, &mut *b);
    let mut end = 0;
    for (base, panel) in panels.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        if base < end {
            return false;
        }
        active_bases.push(base);
        let (hp, rest_h) = ht[(base - end) * n..].split_at_mut(6 * n);
        let (bp, rest_b) = bt[base - end..].split_at_mut(6);
        jobs.push((panel, hp, bp));
        ht = rest_h;
        bt = rest_b;
        end = base + 6;
    }
    // A few hosts account for most of the work. Schedule them early.
    jobs.sort_unstable_by_key(|(panel, _, _)| std::cmp::Reverse(panel.len()));
    let cached = blocks
        .iter()
        .all(|b| !b.packed.is_empty() || b.active_rows() == 0);
    if !cached && transposed.len() < blocks.len() {
        transposed.resize_with(blocks.len(), Default::default);
    }
    #[cfg(target_arch = "x86_64")]
    let avx512 = kornia_staging_algebra::linalg::simd::simd_tier()
        == kornia_staging_algebra::linalg::simd::SimdTier::Avx512;
    let ok = pool.install(|| {
        if !cached
            && !blocks
                .par_iter()
                .zip(transposed.par_iter_mut())
                .with_min_len(8)
                .all(|(block, (rows, stride))| {
                    let Some(s) = block.fill_rows_checked(block.qr.active_columns(), rows) else {
                        return false;
                    };
                    *stride = s;
                    true
                })
        {
            return false;
        }
        jobs.into_par_iter().for_each(|(panel, hp, bp)| {
            // Adjacent six-entry RHS panels share a cache line. Keep writes
            // local until all landmarks for this pose have been accumulated.
            // SAFETY: SIMD checked by caller. Each panel spans six disjoint
            // columns, and every active row belongs to a validated pose.
            unsafe {
                #[cfg(target_arch = "x86_64")]
                if avx512 {
                    accumulate_pose_panel_avx512(panel, blocks, transposed, cached, n, hp, bp);
                    return;
                }
                accumulate_pose_panel_simd(panel, blocks, transposed, cached, n, hp, bp);
            }
        });
        true
    });
    if ok {
        // Velocity and bias columns are still zero. Touch only active pose tiles.
        for (idx, &base) in active_bases.iter().enumerate() {
            for &other in &active_bases[idx..] {
                for row in other..other + 6 {
                    for col in base..(base + 6).min(row) {
                        h[row * n + col] = h[col * n + row];
                    }
                }
            }
        }
    }
    ok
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
            (32..200).contains(&blocks.len())
                && tp.current_num_threads() > 1
                && kornia_staging_algebra::linalg::simd::simd_tier()
                    != kornia_staging_algebra::linalg::simd::SimdTier::Scalar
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
        let n_chunks = if blocks.len() < 200 { 1 } else { FIXED_CHUNKS };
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
    fn check_reduce_blocks(width: usize, blocks: &[DenseBlock<'_, f32>]) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let (mut ser_h, mut ser_b) = (DMatrix::zeros(width, width), DVector::zeros(width));
        let (mut par_h, mut par_b) = (DMatrix::zeros(width, width), DVector::zeros(width));
        let (mut ref_h, mut ref_b) = (DMatrix::zeros(width, width), DVector::zeros(width));
        DenseHbWorkspace::default()
            .reduce_blocks_into(blocks, &mut ser_h, &mut ser_b, None)
            .unwrap();
        DenseHbWorkspace::default()
            .reduce_blocks_into(blocks, &mut par_h, &mut par_b, Some(&pool))
            .unwrap();
        DenseHbWorkspace::default()
            .reduce_into(blocks.iter().copied(), &mut ref_h, &mut ref_b)
            .unwrap();
        for (a, b) in par_h.iter().chain(&par_b).zip(ser_h.iter().chain(&ser_b)) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in par_h.iter().chain(&par_b).zip(ref_h.iter().chain(&ref_b)) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "got {a}, want {b}");
        }
    }
    #[test]
    fn reduce_blocks_into_matches_serial_bit_exact() {
        let (width, mut qrs, mut datas) = (36usize, Vec::new(), Vec::new());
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
                    data[r + col * qr.rows()] =
                        (((idx * 31 + r * 17 + col * 13) % 97) as f32 - 48.0) * 0.05;
                }
            }
            qrs.push(qr);
            datas.push(data);
        }
        let blocks: Vec<_> = qrs
            .iter()
            .zip(&datas)
            .map(|(q, d)| DenseBlock::new(q, d))
            .collect();
        check_reduce_blocks(width, &blocks);
    }

    #[test]
    fn reduce_blocks_into_pose6_matches_reference() {
        let (width, mut qrs, mut datas) = (48usize, Vec::new(), Vec::new());
        for idx in 0..48usize {
            let mut active: Vec<usize> = (0..3)
                .flat_map(|p| {
                    let pose = ((idx + p * 2) % 8) * 6;
                    pose..pose + 6
                })
                .collect();
            active.sort_unstable();
            active.dedup();
            assert!(is_pose6_blocked(&active));
            let qr = LandmarkQr::<f32>::new(3 + (idx % 4), width, active.clone()).unwrap();
            let mut data = vec![0.0f32; qr.rows() * qr.compact_columns()];
            for r in 3..qr.rows() {
                for slot in 0..active.len() {
                    data[r + slot * qr.rows()] =
                        (((idx * 29 + r * 17 + slot * 11) % 97) as f32 - 48.0) * 0.05;
                }
                data[r + qr.compact_residual_column() * qr.rows()] =
                    ((idx * 13 + r * 7) % 41) as f32 * 0.02;
            }
            qrs.push(qr);
            datas.push(data);
        }
        let blocks: Vec<_> = qrs
            .iter()
            .zip(&datas)
            .map(|(q, d)| DenseBlock::new_compact(q, d))
            .collect();
        check_reduce_blocks(width, &blocks);
        let mut packed = vec![Vec::new(); blocks.len()];
        let cached: Vec<_> = blocks
            .iter()
            .copied()
            .zip(&mut packed)
            .map(|(b, rows)| {
                b.pack_rows(rows);
                b.with_packed_rows(rows)
            })
            .collect();
        check_reduce_blocks(width, &cached);
        let large: Vec<_> = cached.iter().copied().cycle().take(208).collect();
        check_reduce_blocks(width, &large);
        // Windows below the four-chunk boundary must preserve the single left fold across every SIMD tier.
        use kornia_staging_algebra::linalg::simd::{supported_simd_tiers, with_simd_tier_cap};
        let repeated: Vec<_> = blocks.iter().copied().cycle().take(199).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for tier in supported_simd_tiers() {
            with_simd_tier_cap(tier, || {
                check_reduce_blocks(width, &cached);
                check_reduce_blocks(width, &large);
                for size in [17, 31, 32, 199] {
                    let (mut h, mut b) = (DMatrix::zeros(width, width), DVector::zeros(width));
                    let (mut expected_h, mut expected_b) = (h.clone(), b.clone());
                    let mut workspace = DenseHbWorkspace::default();
                    workspace
                        .reduce_into(
                            repeated[..size].iter().copied(),
                            &mut expected_h,
                            &mut expected_b,
                        )
                        .unwrap();
                    workspace
                        .reduce_blocks_into(&repeated[..size], &mut h, &mut b, Some(&pool))
                        .unwrap();
                    for (v, expected) in
                        h.iter().chain(&b).zip(expected_h.iter().chain(&expected_b))
                    {
                        assert_eq!(v.to_bits(), expected.to_bits(), "tier={tier:?} size={size}");
                    }
                }
            });
        }
    }
}
