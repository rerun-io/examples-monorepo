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
        for slot in 0..live {
            let col = if self.compact { slot } else { columns[slot] };
            let src = &self.storage[3 + col * col_stride..3 + nrows + col * col_stride];
            for (r, &v) in src.iter().enumerate() {
                finite_acc += v * S::zero();
                rows[r * stride + slot] = v;
            }
        }
        let res_col = if self.compact {
            self.qr.compact_residual_column()
        } else {
            self.qr.residual_column()
        };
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
        let res_col = if self.compact {
            self.qr.compact_residual_column()
        } else {
            self.qr.residual_column()
        };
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
            let res_col = if self.compact {
                self.qr.compact_residual_column()
            } else {
                self.qr.residual_column()
            };
            return active_ok && col_finite(res_col);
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
            vandq_u32, vceqq_u32, vdupq_n_u32, vget_high_f32, vget_lane_u64, vget_low_f32,
            vld1q_f32, vmaxq_u32, vmovn_u32, vreinterpret_u64_u16, vreinterpretq_f32_f64,
            vreinterpretq_f64_f32, vreinterpretq_u32_f32, vst1_f32, vst1q_f32, vtrn1q_f32,
            vtrn2q_f32, vzip1q_f64, vzip2q_f64,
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
        // Every 6-wide pose block hits `6 % 4 == 2`, so keep the 2-col NEON fast path.
        if slot + 2 <= live {
            let (c0, c1) = (
                src_base.add(slot * col_stride),
                src_base.add((slot + 1) * col_stride),
            );
            let mut r = 0usize;
            while r + 4 <= nrows {
                let (v0, v1) = (vld1q_f32(c0.add(r)), vld1q_f32(c1.add(r)));
                exp_max = vmaxq_u32(
                    exp_max,
                    vmaxq_u32(
                        vandq_u32(vreinterpretq_u32_f32(v0), exp),
                        vandq_u32(vreinterpretq_u32_f32(v1), exp),
                    ),
                );
                let (t0, t1) = (vtrn1q_f32(v0, v1), vtrn2q_f32(v0, v1));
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
#[inline(always)]
unsafe fn unpack_d2_rows(
    d2: [std::arch::aarch64::float32x4_t; 3],
) -> [std::arch::aarch64::float32x2_t; 6] {
    use std::arch::aarch64::{vget_high_f32, vget_low_f32};
    [
        vget_low_f32(d2[0]),
        vget_high_f32(d2[0]),
        vget_low_f32(d2[1]),
        vget_high_f32(d2[1]),
        vget_low_f32(d2[2]),
        vget_high_f32(d2[2]),
    ]
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn writeback_neon_6x6(
    h_ptr: *mut f32,
    n: usize,
    base_i: usize,
    base_j: usize,
    a4: [std::arch::aarch64::float32x4_t; 6],
    a2: [std::arch::aarch64::float32x4_t; 3],
) {
    use std::arch::aarch64::{vadd_f32, vaddq_f32, vld1_f32, vld1q_f32, vst1_f32, vst1q_f32};
    let a2_rows = unpack_d2_rows(a2);
    for k in 0..6 {
        let hp = h_ptr.add((base_i + k) * n + base_j);
        vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a4[k]));
        vst1_f32(hp.add(4), vadd_f32(vld1_f32(hp.add(4)), a2_rows[k]));
    }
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
        vadd_f32, vaddq_f32, vcombine_f32, vdup_n_f32, vdupq_n_f32, vld1_f32, vld1q_f32, vmul_f32,
        vmulq_f32, vmulq_lane_f32, vmulq_laneq_f32, vmulq_n_f32, vst1_f32, vst1q_f32, vzip1q_f32,
        vzip2q_f32,
    };
    let live = columns.len();
    let num_poses = live / 6;
    let h_ptr = h.as_mut_ptr();
    let b_ptr = b.as_mut_ptr();
    for pi in 0..num_poses {
        let base_i = *columns.get_unchecked(pi * 6);
        let off_i = pi * 6;
        // Pack the 6x2 tail into 3x 128-bit vectors to halve tail multiplies.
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
        let mut tmp4 = [0.0f32; 4];
        let mut tmp2 = [0.0f32; 2];
        let d2_rows = unpack_d2_rows(d2);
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

        // Pair two pj tiles (27/32 NEON regs) to halve vi loads/zips.
        let mut pj = pi + 1;
        while pj + 2 <= num_poses {
            let (base_ja, base_jb) = (
                *columns.get_unchecked(pj * 6),
                *columns.get_unchecked((pj + 1) * 6),
            );
            let (off_ja, off_jb) = (pj * 6, (pj + 1) * 6);
            let (mut a4, mut a2) = ([vdupq_n_f32(0.0); 6], [vdupq_n_f32(0.0); 3]);
            let (mut b4, mut b2) = ([vdupq_n_f32(0.0); 6], [vdupq_n_f32(0.0); 3]);
            for row in rows.chunks_exact(stride) {
                let rp = row.as_ptr();
                let vi0 = vld1q_f32(rp.add(off_i));
                let vi1 = vld1_f32(rp.add(off_i + 4));
                let vi1_q = vcombine_f32(vi1, vi1);
                let (vz0, vz1, vz2) = (
                    vzip1q_f32(vi0, vi0),
                    vzip2q_f32(vi0, vi0),
                    vzip1q_f32(vi1_q, vi1_q),
                );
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
            writeback_neon_6x6(h_ptr, n, base_i, base_ja, a4, a2);
            writeback_neon_6x6(h_ptr, n, base_i, base_jb, b4, b2);
            pj += 2;
        }
        while pj < num_poses {
            let (base_j, off_j) = (*columns.get_unchecked(pj * 6), pj * 6);
            let (mut a4, mut a2) = ([vdupq_n_f32(0.0); 6], [vdupq_n_f32(0.0); 3]);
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
            writeback_neon_6x6(h_ptr, n, base_i, base_j, a4, a2);
            pj += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_avx2_6(dst: *mut f32, v: std::arch::x86_64::__m256) {
    use std::arch::x86_64::{
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm_add_ps, _mm_cvtss_f32, _mm_loadu_ps,
        _mm_movehdup_ps, _mm_storeu_ps,
    };
    let (lo, hi) = (_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    _mm_storeu_ps(dst, _mm_add_ps(_mm_loadu_ps(dst), lo));
    *dst.add(4) += _mm_cvtss_f32(hi);
    *dst.add(5) += _mm_cvtss_f32(_mm_movehdup_ps(hi));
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
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    let (live, num_poses) = (columns.len(), columns.len() / 6);
    let (h_ptr, b_ptr) = (h.as_mut_ptr(), b.as_mut_ptr());
    for pi in 0..num_poses {
        let (base_i, off_i) = (*columns.get_unchecked(pi * 6), pi * 6);
        debug_assert!(off_i + 8 <= stride);
        let mut ab = _mm256_setzero_ps();
        let mut diag = [_mm256_setzero_ps(); 6];
        for row in rows.chunks_exact(stride) {
            let rp = row.as_ptr();
            let vi = _mm256_loadu_ps(rp.add(off_i));
            ab = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(live)), vi), ab);
            for (k, dk) in diag.iter_mut().enumerate() {
                *dk = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + k)), vi),
                    *dk,
                );
            }
        }
        add_avx2_6(b_ptr.add(base_i), ab);
        let mut tmp = [0.0f32; 8];
        for (k, &dk) in diag.iter().enumerate() {
            _mm256_storeu_ps(tmp.as_mut_ptr(), dk);
            let hp = h_ptr.add((base_i + k) * n + base_i);
            for (l, &val) in tmp.iter().enumerate().take(6).skip(k) {
                *hp.add(l) += val;
            }
        }
        // Pair two off-diagonal 6x6 pose tiles (15/16 YMM regs) to halve `vi` broadcasts.
        let mut pj = pi + 1;
        while pj + 2 <= num_poses {
            let (base_ja, base_jb) = (
                *columns.get_unchecked(pj * 6),
                *columns.get_unchecked((pj + 1) * 6),
            );
            let (off_ja, off_jb) = (pj * 6, (pj + 1) * 6);
            debug_assert!(off_jb + 8 <= stride);
            let (mut acc_a, mut acc_b) = ([_mm256_setzero_ps(); 6], [_mm256_setzero_ps(); 6]);
            for row in rows.chunks_exact(stride) {
                let rp = row.as_ptr();
                let (vja, vjb) = (
                    _mm256_loadu_ps(rp.add(off_ja)),
                    _mm256_loadu_ps(rp.add(off_jb)),
                );
                for k in 0..6 {
                    let vi = _mm256_broadcast_ss(&*rp.add(off_i + k));
                    acc_a[k] = _mm256_add_ps(_mm256_mul_ps(vi, vja), acc_a[k]);
                    acc_b[k] = _mm256_add_ps(_mm256_mul_ps(vi, vjb), acc_b[k]);
                }
            }
            for k in 0..6 {
                add_avx2_6(h_ptr.add((base_i + k) * n + base_ja), acc_a[k]);
                add_avx2_6(h_ptr.add((base_i + k) * n + base_jb), acc_b[k]);
            }
            pj += 2;
        }
        while pj < num_poses {
            let (base_j, off_j) = (*columns.get_unchecked(pj * 6), pj * 6);
            debug_assert!(off_j + 8 <= stride);
            let mut acc = [_mm256_setzero_ps(); 6];
            for row in rows.chunks_exact(stride) {
                let rp = row.as_ptr();
                let vj = _mm256_loadu_ps(rp.add(off_j));
                for (k, ak) in acc.iter_mut().enumerate() {
                    *ak = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_broadcast_ss(&*rp.add(off_i + k)), vj),
                        *ak,
                    );
                }
            }
            for (k, &ak) in acc.iter().enumerate() {
                add_avx2_6(h_ptr.add((base_i + k) * n + base_j), ak);
            }
            pj += 1;
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn accumulate_chunk_simd_f32(
    chunk: &[DenseBlock<'_, f32>],
    n: usize,
    rows: &mut Vec<f32>,
    h: &mut [f32],
    b: &mut [f32],
    pose6: impl Fn(&[f32], usize, &[usize], usize, &mut [f32], &mut [f32]),
) -> bool {
    for block in chunk {
        let columns = block.qr.active_columns();
        let Some(stride) = block.fill_rows_checked(columns, rows) else {
            return false;
        };
        if is_pose6_blocked(columns) {
            pose6(rows, stride, columns, n, h, b);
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
unsafe fn accumulate_chunk_avx2_f32(
    chunk: &[DenseBlock<'_, f32>],
    n: usize,
    rows: &mut Vec<f32>,
    h: &mut [f32],
    b: &mut [f32],
) -> bool {
    accumulate_chunk_simd_f32(chunk, n, rows, h, b, |r, s, c, n, h, b| {
        accumulate_pose6_avx2_f32(r, s, c, n, h, b);
    })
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
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        #[cfg(target_arch = "x86_64")]
        let use_simd = std::is_x86_feature_detected!("avx2");
        #[cfg(target_arch = "aarch64")]
        let use_simd = true;
        if use_simd {
            // SAFETY: TypeId guarantees `S == f32`, and CPU feature was checked.
            let ok = unsafe {
                let chunk_f32: &[DenseBlock<'_, f32>] = std::mem::transmute(chunk);
                let rows_f32: &mut Vec<f32> = &mut *std::ptr::from_mut(&mut scratch.rows).cast();
                let h_f32 = std::slice::from_raw_parts_mut(
                    scratch.h.as_mut_ptr().cast::<f32>(),
                    scratch.h.len(),
                );
                let b_f32 = std::slice::from_raw_parts_mut(
                    scratch.b.as_mut_ptr().cast::<f32>(),
                    scratch.b.len(),
                );
                #[cfg(target_arch = "aarch64")]
                {
                    accumulate_chunk_simd_f32(
                        chunk_f32,
                        n,
                        rows_f32,
                        h_f32,
                        b_f32,
                        |r, s, c, n, h, b| accumulate_pose6_neon_f32(r, s, c, n, h, b),
                    )
                }
                #[cfg(target_arch = "x86_64")]
                accumulate_chunk_avx2_f32(chunk_f32, n, rows_f32, h_f32, b_f32)
            };
            scratch.has_nonexact = !ok;
            return;
        }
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
            debug_assert_eq!(actual_chunks, 1);
            for col in 0..n {
                let (lo, hi) = (col * n + col, col * n + n);
                h_slice[lo..hi].copy_from_slice(&active_chunks[0].h[lo..hi]);
            }
            b_slice.copy_from_slice(&active_chunks[0].b);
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
