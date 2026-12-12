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
}
impl<'a, S: Scalar> DenseBlock<'a, S> {
    /// Borrow storage belonging to this validated landmark layout.
    /// # Panics
    /// The packed storage length must match the layout.
    #[inline]
    pub fn new(qr: &'a LandmarkQr<S>, storage: &'a [S]) -> Self {
        debug_assert_eq!(storage.len(), qr.rows() * qr.columns());
        Self { qr, storage }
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
        for (slot, column) in columns.enumerate() {
            for r in 0..self.rows() {
                rows[r * stride + slot] = self.q2(r, column);
            }
        }
        for r in 0..self.rows() {
            rows[r * stride + live] = self.q2(r, self.qr.residual_column());
        }
        stride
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
        let res_col = self.qr.residual_column();
        residual.as_mut_slice()[start..start + rows]
            .copy_from_slice(&self.storage[3 + res_col * stride..3 + rows + res_col * stride]);
        let out_rows = output.nrows();
        let out_slice = output.as_mut_slice();
        if !self.qr.used_full_width() {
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
        (0..rows).all(|r| {
            self.storage[3 + r + self.qr.residual_column() * stride].is_finite()
        })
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
    exact_flags: Vec<bool>,
    vals: Vec<S>,
}

impl<S: Scalar> Default for ChunkScratch<S> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            exact_flags: Vec::new(),
            vals: Vec::new(),
        }
    }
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
    /// Contracts each block's Q2^T Q2 products in parallel chunks and scatters into `h`/`b` in
    /// exact input block order so results are bit-for-bit identical to serial `reduce_into`
    /// regardless of thread count.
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
        let Some(tp) = pool.filter(|tp| blocks.len() >= 32 && tp.current_num_threads() > 1) else {
            return self.reduce_into(blocks.iter().copied(), h, b);
        };
        for block in blocks {
            if block.qr.pose_columns() > n {
                return Err(SqrtBaError::SystemSize {
                    expected: block.qr.pose_columns(),
                    found: n,
                });
            }
        }
        let num_chunks = tp.current_num_threads().min(8);
        let chunk_size = blocks.len().div_ceil(num_chunks);
        let actual_chunks = blocks.len().div_ceil(chunk_size);
        if self.chunks.len() < actual_chunks {
            self.chunks.resize_with(actual_chunks, ChunkScratch::default);
        }
        // Parallel phase: chunk scratch is reused across LM iterations and frames.
        let active_chunks = &mut self.chunks[..actual_chunks];
        tp.install(|| {
            blocks
                .par_chunks(chunk_size)
                .zip(active_chunks.par_iter_mut())
                .for_each(|(chunk, scratch)| {
                    scratch.exact_flags.clear();
                    scratch.vals.clear();
                    for block in chunk {
                        if !block.active_writeback_is_exact() {
                            scratch.exact_flags.push(false);
                            continue;
                        }
                        scratch.exact_flags.push(true);
                        let columns = block.qr.active_columns();
                        let live = columns.len();
                        scratch.vals.reserve(live * (live + 3) / 2);
                        let stride = block.fill_rows(columns.iter().copied(), &mut scratch.rows);
                        let mut slot = 0usize;
                        while slot + 4 <= live {
                            let len0 = live + 1 - slot;
                            let len1 = len0 - 1;
                            let len2 = len0 - 2;
                            let len3 = len0 - 3;
                            let base = scratch.vals.len();
                            scratch.vals.resize(base + len0 + len1 + len2 + len3, S::zero());
                            let offs = [
                                base,
                                base + len0,
                                base + len0 + len1,
                                base + len0 + len1 + len2,
                            ];
                            for lo in ((slot / LANES * LANES)..stride).step_by(LANES) {
                                let partials = contract_rows_4(&scratch.rows, stride, slot, lo);
                                let end = (live + 1 - lo).min(LANES);
                                for k in 0..4 {
                                    let sk = slot + k;
                                    let start = sk.saturating_sub(lo);
                                    if start < end {
                                        let dst_off = offs[k] + (lo + start) - sk;
                                        scratch.vals[dst_off..dst_off + (end - start)]
                                            .copy_from_slice(&partials[k][start..end]);
                                    }
                                }
                            }
                            slot += 4;
                        }
                        while slot < live {
                            for lo in ((slot / LANES * LANES)..stride).step_by(LANES) {
                                let partial = contract_rows(&scratch.rows, stride, slot, lo);
                                let start = slot.saturating_sub(lo);
                                let end = (live + 1 - lo).min(LANES);
                                if start < end {
                                    scratch.vals.extend_from_slice(&partial[start..end]);
                                }
                            }
                            slot += 1;
                        }
                    }
                });
        });
        // Serial ordered scatter: exact bit-for-bit accumulation order as `reduce_into`.
        h.fill(S::zero());
        b.fill(S::zero());
        let mut any_full = false;
        let mut block_idx = 0usize;
        let mut fallback_ws = DenseHbWorkspace::<S>::default();
        for scratch in &self.chunks[..actual_chunks] {
            let mut cursor = 0usize;
            for &is_exact in &scratch.exact_flags {
                let block = blocks[block_idx];
                block_idx += 1;
                if !is_exact {
                    if !any_full {
                        mirror_lower_to_upper(h.as_mut_slice(), n);
                        any_full = true;
                    }
                    block.add_full_unchecked(h, b, &mut fallback_ws);
                    continue;
                }
                let columns = block.qr.active_columns();
                let live = columns.len();
                let h_slice = h.as_mut_slice();
                let b_slice = b.as_mut_slice();
                // Accumulate lower triangle (`col = i`, `row = column >= i`) so consecutive
                // 6-DOF pose columns write contiguously within column `i` in L1 cache.
                for (slot, &i) in columns.iter().enumerate() {
                    let count = live - slot;
                    let row_vals = &scratch.vals[cursor..cursor + count];
                    cursor += count;
                    let col_base = i * n;
                    for (&column, &value) in columns[slot..live].iter().zip(row_vals) {
                        h_slice[col_base + column] += value;
                        if any_full && column != i {
                            h_slice[column * n + i] += value;
                        }
                    }
                    b_slice[i] += scratch.vals[cursor];
                    cursor += 1;
                }
            }
        }
        if !any_full {
            mirror_lower_to_upper(h.as_mut_slice(), n);
        }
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

/// Contract four consecutive slots against the same 8-lane row slice in one pass
/// (4x fewer L1 loads of `rows`, bit-exact row fold order).
#[inline]
fn contract_rows_4<S: Scalar>(
    rows: &[S],
    stride: usize,
    slot: usize,
    lo: usize,
) -> [[S; LANES]; 4] {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        // SAFETY: TypeId check guarantees S == f32; chunks_exact(stride), slot + 4 <= stride, and lo + 8 <= stride hold.
        unsafe {
            use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
            let rows_f32 =
                std::slice::from_raw_parts(rows.as_ptr().cast::<f32>(), rows.len());
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a20 = vdupq_n_f32(0.0);
            let mut a21 = vdupq_n_f32(0.0);
            let mut a30 = vdupq_n_f32(0.0);
            let mut a31 = vdupq_n_f32(0.0);
            for row in rows_f32.chunks_exact(stride) {
                let f0 = vdupq_n_f32(*row.get_unchecked(slot));
                let f1 = vdupq_n_f32(*row.get_unchecked(slot + 1));
                let f2 = vdupq_n_f32(*row.get_unchecked(slot + 2));
                let f3 = vdupq_n_f32(*row.get_unchecked(slot + 3));
                let ptr = row.as_ptr().add(lo);
                let v0 = vld1q_f32(ptr);
                let v1 = vld1q_f32(ptr.add(4));
                a00 = vaddq_f32(a00, vmulq_f32(f0, v0));
                a01 = vaddq_f32(a01, vmulq_f32(f0, v1));
                a10 = vaddq_f32(a10, vmulq_f32(f1, v0));
                a11 = vaddq_f32(a11, vmulq_f32(f1, v1));
                a20 = vaddq_f32(a20, vmulq_f32(f2, v0));
                a21 = vaddq_f32(a21, vmulq_f32(f2, v1));
                a30 = vaddq_f32(a30, vmulq_f32(f3, v0));
                a31 = vaddq_f32(a31, vmulq_f32(f3, v1));
            }
            let mut out = [[0.0f32; LANES]; 4];
            vst1q_f32(out[0].as_mut_ptr(), a00);
            vst1q_f32(out[0].as_mut_ptr().add(4), a01);
            vst1q_f32(out[1].as_mut_ptr(), a10);
            vst1q_f32(out[1].as_mut_ptr().add(4), a11);
            vst1q_f32(out[2].as_mut_ptr(), a20);
            vst1q_f32(out[2].as_mut_ptr().add(4), a21);
            vst1q_f32(out[3].as_mut_ptr(), a30);
            vst1q_f32(out[3].as_mut_ptr().add(4), a31);
            return std::mem::transmute_copy(&out);
        }
    }
    let mut partial = [[S::zero(); LANES]; 4];
    for row in rows.chunks_exact(stride) {
        let f0 = row[slot];
        let f1 = row[slot + 1];
        let f2 = row[slot + 2];
        let f3 = row[slot + 3];
        let vals = &row[lo..lo + LANES];
        for (sum, &value) in partial[0].iter_mut().zip(vals) {
            *sum += f0 * value;
        }
        for (sum, &value) in partial[1].iter_mut().zip(vals) {
            *sum += f1 * value;
        }
        for (sum, &value) in partial[2].iter_mut().zip(vals) {
            *sum += f2 * value;
        }
        for (sum, &value) in partial[3].iter_mut().zip(vals) {
            *sum += f3 * value;
        }
    }
    partial
}

/// Each lane folds rows in input order, starting from positive zero.
#[inline]
fn contract_rows<S: Scalar>(rows: &[S], stride: usize, slot: usize, lo: usize) -> [S; LANES] {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        // SAFETY: TypeId check guarantees S == f32; chunks_exact(stride) and lo + 8 <= stride hold.
        unsafe {
            use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
            let rows_f32 =
                std::slice::from_raw_parts(rows.as_ptr().cast::<f32>(), rows.len());
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            for row in rows_f32.chunks_exact(stride) {
                let factor = vdupq_n_f32(*row.get_unchecked(slot));
                let ptr = row.as_ptr().add(lo);
                acc0 = vaddq_f32(acc0, vmulq_f32(factor, vld1q_f32(ptr)));
                acc1 = vaddq_f32(acc1, vmulq_f32(factor, vld1q_f32(ptr.add(4))));
            }
            let mut out = [0.0f32; LANES];
            vst1q_f32(out.as_mut_ptr(), acc0);
            vst1q_f32(out.as_mut_ptr().add(4), acc1);
            return std::mem::transmute_copy(&out);
        }
    }
    let mut partial = [S::zero(); LANES];
    for row in rows.chunks_exact(stride) {
        let factor = row[slot];
        for (sum, &value) in partial.iter_mut().zip(&row[lo..lo + LANES]) {
            *sum += factor * value;
        }
    }
    partial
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
            let active: Vec<usize> = (0..12).map(|k| (idx * 3 + k) % 30).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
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
            .reduce_into(blocks.iter().copied(), &mut ser_h, &mut ser_b)
            .unwrap();
        let mut par_h = DMatrix::zeros(width, width);
        let mut par_b = DVector::zeros(width);
        DenseHbWorkspace::default()
            .reduce_blocks_into(&blocks, &mut par_h, &mut par_b, Some(&pool))
            .unwrap();
        for (a, b) in par_h.iter().chain(&par_b).zip(ser_h.iter().chain(&ser_b)) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
