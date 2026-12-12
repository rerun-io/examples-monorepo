//! Eliminate marginalized variables from a square-root system.
//! [`marginalize`] consumes dynamic matrices by value and produces
//! the prior Jacobian and residual. Put marginalized columns first, then sweep
//! QR left to right; rows below their rank constrain only kept variables.
//! Only square-root marginalization is supported.

use std::collections::BTreeSet;

use nalgebra::{DMatrix, DVector, DVectorView};
use rayon::prelude::*;

use crate::Scalar;

use crate::linalg::qr::{apply_householder_unchecked, make_householder_unchecked};

/// Invalid square-root system dimensions or column partition.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MarginalizationError {
    /// Kept and marginalized counts do not cover the system.
    #[error("{keep} kept plus {marg} marginalized indices do not cover {total} columns")]
    IndexCountMismatch {
        /// Size of `idx_to_keep`.
        keep: usize,
        /// Size of `idx_to_marg`.
        marg: usize,
        /// Columns of the system.
        total: usize,
    },
    /// An index names a nonexistent system column.
    #[error("index {index} is out of range for a system of {total} columns")]
    IndexOutOfRange {
        /// The offending index.
        index: usize,
        /// Columns of the system.
        total: usize,
    },
    /// An index is in both sets, which would double-count a column.
    #[error("index {index} is both kept and marginalized")]
    IndexInBothSets {
        /// The offending index.
        index: usize,
    },
    /// The residual length differs from the Jacobian row count.
    #[error("the system has {rows} rows and the right-hand side {rhs}")]
    RhsLengthMismatch {
        /// Rows of the matrix.
        rows: usize,
        /// Rows of the vector.
        rhs: usize,
    },
}

/// What the marginalization helper returns: the reduced system over the kept
/// variables, as a square-root prior.
#[derive(Debug, Clone, PartialEq)]
pub struct ReducedSystem<S: Scalar> {
    /// Prior Jacobian over kept columns.
    pub h: DMatrix<S>,
    /// Prior residual, with one entry per Jacobian row.
    pub b: DVector<S>,
}

/// Apply a single column reflection using tracked `[first_nz, last_nz)` bounds.
/// Updates `span` in place if the reflection writes into `[start_row, start_row + axis.len())`.
/// Align `[raw_lo, raw_hi)` to 8-element boundaries relative to `origin` so 8-way SIMD and
/// `nalgebra::dotx` keep the lane pairing of full-span `apply_householder_unchecked`.
#[inline]
fn align8(raw_lo: usize, raw_hi: usize, origin: usize, end: usize) -> (usize, usize) {
    let lo = origin + ((raw_lo - origin) & !7);
    let hi = end.min(origin + ((raw_hi - origin + 7) & !7));
    (lo, hi)
}

#[inline]
fn reflect_single_col_sparse<S: Scalar>(
    col_full: &mut [S],
    start_row: usize,
    axis: &[S],
    span: &mut (usize, usize),
) {
    let end_row = start_row + axis.len();
    let raw_lo = start_row.max(span.0);
    let raw_hi = end_row.min(span.1);
    if raw_lo >= raw_hi {
        return;
    }
    let (lo, hi) = align8(raw_lo, raw_hi, start_row, end_row);
    let ax_sub = &axis[lo - start_row..hi - start_row];
    let col_sub = &col_full[lo..hi];

    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
        // SAFETY: TypeId guarantees S == f32; slices are in bounds.
        unsafe {
            let d = crate::linalg::qr::dot8_f32(
                ax_sub.as_ptr().cast::<f32>(),
                col_sub.as_ptr().cast::<f32>(),
                hi - lo,
            );
            if d == 0.0 {
                return;
            }
            crate::linalg::qr::axpy4_f32(
                col_full.as_mut_ptr().add(start_row).cast::<f32>(),
                axis.as_ptr().cast::<f32>(),
                -2.0 * d,
                axis.len(),
            );
            span.0 = span.0.min(start_row);
            span.1 = span.1.max(end_row);
            return;
        }
    }

    let d = DVectorView::from_slice(ax_sub, ax_sub.len())
        .dotc(&DVectorView::from_slice(col_sub, col_sub.len()));
    if d == S::zero() {
        return;
    }
    let f = d * S::from_literal(-2.0);
    let dst = &mut col_full[start_row..end_row];
    for (cv, &a) in dst.iter_mut().zip(axis) {
        *cv += f * a;
    }
    span.0 = span.0.min(start_row);
    span.1 = span.1.max(end_row);
}

/// Apply reflection across a contiguous column chunk with optional tracked non-zero spans.
fn reflect_col_chunk_sparse<S: Scalar>(
    data: &mut [S],
    rows: usize,
    start_row: usize,
    axis: &[S],
    spans: &mut [(usize, usize)],
) {
    let active_rows = axis.len();
    if active_rows == 0 {
        return;
    }
    let end_row = start_row + active_rows;
    let cols = spans.len();
    let mut c = 0usize;
    while c + 4 <= cols {
        let s0 = spans[c];
        let s1 = spans[c + 1];
        let s2 = spans[c + 2];
        let s3 = spans[c + 3];
        // Skip entire 4-column group in 4 integer compares when disjoint from `axis`.
        if s0.1 <= start_row && s1.1 <= start_row && s2.1 <= start_row && s3.1 <= start_row {
            c += 4;
            continue;
        }
        if s0.0 >= end_row && s1.0 >= end_row && s2.0 >= end_row && s3.0 >= end_row {
            c += 4;
            continue;
        }
        // Fast 4-column SIMD batch when all 4 columns cover most of the active span.
        let full_overlap = s0.0 <= start_row
            && s0.1 >= end_row
            && s1.0 <= start_row
            && s1.1 >= end_row
            && s2.0 <= start_row
            && s2.1 >= end_row
            && s3.0 <= start_row
            && s3.1 >= end_row;
        if full_overlap {
            reflect_col_chunk(&mut data[c * rows..(c + 4) * rows], rows, start_row, axis, true);
        } else {
            for off in 0..4 {
                reflect_single_col_sparse(
                    &mut data[(c + off) * rows..(c + off + 1) * rows],
                    start_row,
                    axis,
                    &mut spans[c + off],
                );
            }
        }
        c += 4;
    }
    while c < cols {
        reflect_single_col_sparse(
            &mut data[c * rows..(c + 1) * rows],
            start_row,
            axis,
            &mut spans[c],
        );
        c += 1;
    }
}

/// Four-column Householder update; the 8-lane dot keeps nalgebra's `dotx` accumulation order.
fn reflect_col_chunk<S: Scalar>(
    data: &mut [S],
    rows: usize,
    start_row: usize,
    axis: &[S],
    skip_zero_dot: bool,
) {
    let active_rows = axis.len();
    if active_rows == 0 {
        return;
    }
    let end_row = start_row + active_rows;
    let cols = data.len() / rows;
    let neg_two = S::from_literal(-2.0);
    let mut c = 0usize;
    while c + 4 <= cols {
        let (left, tail) = data.split_at_mut((c + 2) * rows);
        let (s0, s1) = left[c * rows..].split_at_mut(rows);
        let (s2, s3) = tail.split_at_mut(rows);
        let col0 = &mut s0[start_row..end_row];
        let col1 = &mut s1[start_row..end_row];
        let col2 = &mut s2[start_row..end_row];
        let col3 = &mut s3[start_row..end_row];
        #[cfg(target_arch = "aarch64")]
        #[allow(unsafe_code)]
        if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
            // SAFETY: TypeId guarantees S == f32; all 5 slices share length active_rows.
            // 8-wide vmulq + vaddq matches nalgebra::dotx's 8-way accumulator order bit-for-bit.
            unsafe {
                use std::arch::aarch64::{
                    vaddq_f32, vdupq_n_f32, vgetq_lane_f32, vld1q_f32, vmulq_f32, vst1q_f32,
                };
                let a_ptr = axis.as_ptr().cast::<f32>();
                let p0 = col0.as_mut_ptr().cast::<f32>();
                let p1 = col1.as_mut_ptr().cast::<f32>();
                let p2 = col2.as_mut_ptr().cast::<f32>();
                let p3 = col3.as_mut_ptr().cast::<f32>();
                let mut v0a = vdupq_n_f32(0.0);
                let mut v0b = vdupq_n_f32(0.0);
                let mut v1a = vdupq_n_f32(0.0);
                let mut v1b = vdupq_n_f32(0.0);
                let mut v2a = vdupq_n_f32(0.0);
                let mut v2b = vdupq_n_f32(0.0);
                let mut v3a = vdupq_n_f32(0.0);
                let mut v3b = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i + 8 <= active_rows {
                    let va0 = vld1q_f32(a_ptr.add(i));
                    let va1 = vld1q_f32(a_ptr.add(i + 4));
                    v0a = vaddq_f32(v0a, vmulq_f32(va0, vld1q_f32(p0.add(i))));
                    v0b = vaddq_f32(v0b, vmulq_f32(va1, vld1q_f32(p0.add(i + 4))));
                    v1a = vaddq_f32(v1a, vmulq_f32(va0, vld1q_f32(p1.add(i))));
                    v1b = vaddq_f32(v1b, vmulq_f32(va1, vld1q_f32(p1.add(i + 4))));
                    v2a = vaddq_f32(v2a, vmulq_f32(va0, vld1q_f32(p2.add(i))));
                    v2b = vaddq_f32(v2b, vmulq_f32(va1, vld1q_f32(p2.add(i + 4))));
                    v3a = vaddq_f32(v3a, vmulq_f32(va0, vld1q_f32(p3.add(i))));
                    v3b = vaddq_f32(v3b, vmulq_f32(va1, vld1q_f32(p3.add(i + 4))));
                    i += 8;
                }
                let reduce8 = |va, vb| -> f32 {
                    let s = vaddq_f32(va, vb);
                    let mut r = 0.0f32;
                    r += vgetq_lane_f32(s, 0);
                    r += vgetq_lane_f32(s, 1);
                    r += vgetq_lane_f32(s, 2);
                    r += vgetq_lane_f32(s, 3);
                    r
                };
                let mut d0 = reduce8(v0a, v0b);
                let mut d1 = reduce8(v1a, v1b);
                let mut d2 = reduce8(v2a, v2b);
                let mut d3 = reduce8(v3a, v3b);
                while i < active_rows {
                    let a = *a_ptr.add(i);
                    d0 += a * *p0.add(i);
                    d1 += a * *p1.add(i);
                    d2 += a * *p2.add(i);
                    d3 += a * *p3.add(i);
                    i += 1;
                }
                if skip_zero_dot && d0 == 0.0 && d1 == 0.0 && d2 == 0.0 && d3 == 0.0 {
                    c += 4;
                    continue;
                }
                let (f0, f1, f2, f3) = (-2.0 * d0, -2.0 * d1, -2.0 * d2, -2.0 * d3);
                if !skip_zero_dot || (d0 != 0.0 && d1 != 0.0 && d2 != 0.0 && d3 != 0.0) {
                    let vf0 = vdupq_n_f32(f0);
                    let vf1 = vdupq_n_f32(f1);
                    let vf2 = vdupq_n_f32(f2);
                    let vf3 = vdupq_n_f32(f3);
                    i = 0;
                    while i + 4 <= active_rows {
                        let va = vld1q_f32(a_ptr.add(i));
                        vst1q_f32(p0.add(i), vaddq_f32(vld1q_f32(p0.add(i)), vmulq_f32(vf0, va)));
                        vst1q_f32(p1.add(i), vaddq_f32(vld1q_f32(p1.add(i)), vmulq_f32(vf1, va)));
                        vst1q_f32(p2.add(i), vaddq_f32(vld1q_f32(p2.add(i)), vmulq_f32(vf2, va)));
                        vst1q_f32(p3.add(i), vaddq_f32(vld1q_f32(p3.add(i)), vmulq_f32(vf3, va)));
                        i += 4;
                    }
                    while i < active_rows {
                        let a = *a_ptr.add(i);
                        *p0.add(i) += f0 * a;
                        *p1.add(i) += f1 * a;
                        *p2.add(i) += f2 * a;
                        *p3.add(i) += f3 * a;
                        i += 1;
                    }
                } else {
                    for (p, f) in [(p0, f0), (p1, f1), (p2, f2), (p3, f3)] {
                        if f != 0.0 {
                            let vf = vdupq_n_f32(f);
                            let mut k = 0usize;
                            while k + 4 <= active_rows {
                                let va = vld1q_f32(a_ptr.add(k));
                                vst1q_f32(
                                    p.add(k),
                                    vaddq_f32(vld1q_f32(p.add(k)), vmulq_f32(vf, va)),
                                );
                                k += 4;
                            }
                            while k < active_rows {
                                *p.add(k) += f * *a_ptr.add(k);
                                k += 1;
                            }
                        }
                    }
                }
                c += 4;
                continue;
            }
        }
        let ax_v = DVectorView::from_slice(axis, active_rows);
        let d0 = ax_v.dotc(&DVectorView::from_slice(col0, active_rows));
        let d1 = ax_v.dotc(&DVectorView::from_slice(col1, active_rows));
        let d2 = ax_v.dotc(&DVectorView::from_slice(col2, active_rows));
        let d3 = ax_v.dotc(&DVectorView::from_slice(col3, active_rows));
        if skip_zero_dot
            && d0 == S::zero()
            && d1 == S::zero()
            && d2 == S::zero()
            && d3 == S::zero()
        {
            c += 4;
            continue;
        }
        let (f0, f1, f2, f3) = (d0 * neg_two, d1 * neg_two, d2 * neg_two, d3 * neg_two);
        if !skip_zero_dot
            || (d0 != S::zero() && d1 != S::zero() && d2 != S::zero() && d3 != S::zero())
        {
            for i in 0..active_rows {
                let a = axis[i];
                col0[i] += f0 * a;
                col1[i] += f1 * a;
                col2[i] += f2 * a;
                col3[i] += f3 * a;
            }
        } else {
            for (col, f) in [(col0, f0), (col1, f1), (col2, f2), (col3, f3)] {
                if f != S::zero() {
                    for i in 0..active_rows {
                        col[i] += f * axis[i];
                    }
                }
            }
        }
        c += 4;
    }
    while c < cols {
        let col = &mut data[c * rows + start_row..c * rows + end_row];
        let d = DVectorView::from_slice(axis, active_rows)
            .dotc(&DVectorView::from_slice(col, active_rows));
        if !skip_zero_dot || d != S::zero() {
            let f = d * neg_two;
            for i in 0..active_rows {
                col[i] += f * axis[i];
            }
        }
        c += 1;
    }
}

/// Validate complete, disjoint, in-range keep/marginalize index sets.
fn check_indices(
    idx_to_keep: &BTreeSet<usize>,
    idx_to_marg: &BTreeSet<usize>,
    total: usize,
) -> Result<(usize, usize), MarginalizationError> {
    let keep_size: usize = idx_to_keep.len();
    let marg_size: usize = idx_to_marg.len();
    if keep_size + marg_size != total {
        return Err(MarginalizationError::IndexCountMismatch {
            keep: keep_size,
            marg: marg_size,
            total,
        });
    }
    for index in idx_to_keep.iter().chain(idx_to_marg.iter()) {
        if *index >= total {
            return Err(MarginalizationError::IndexOutOfRange {
                index: *index,
                total,
            });
        }
    }
    if let Some(index) = idx_to_keep.intersection(idx_to_marg).next() {
        return Err(MarginalizationError::IndexInBothSets { index: *index });
    }
    Ok((keep_size, marg_size))
}

/// `MargHelper::marginalizeHelperSqrtToSqrt`.
///
/// A rank-revealing Householder QR over the whole stacked `[J_marg | J_keep]`,
/// swept column by column. Every column that produces a reflector with
/// `|beta| > sqrt(epsilon)` consumes one row of rank; a column that does not is
/// zeroed and the rank does not advance. `marg_rank` is the rank reached when
/// the last marginalized column is done, and the prior is the block of
/// rows `[marg_rank, total_rank)` against the kept columns — the
/// part of the residual the marginalized variables can no longer explain.
///
/// The rank policy uses the absolute threshold `sqrt(epsilon)` on `beta`.
/// It therefore depends on the units of the scaled problem. A rejected
/// column is zeroed without advancing the rank.
///
/// # Arguments
/// The Jacobian and residual are consumed by value. Column permutation allocates
/// a reordered matrix before elimination.
/// The sorted sets partition all columns. Marginalized columns come first,
/// then kept columns, each in ascending order.
///
/// # Errors
/// Returns [`MarginalizationError`] for invalid shapes, incomplete partitions,
/// out-of-range indices, or overlapping sets.
///
/// ```
/// use kornia_staging_algebra::optim::solvers::marginalize;
/// use nalgebra::{DMatrix, DVector};
/// let prior = marginalize(DMatrix::from_vec(2, 2, vec![1.0f64, 0.0, 0.0, 2.0]), DVector::from_vec(vec![3.0, 4.0]),
///     &[1].into_iter().collect(), &[0].into_iter().collect())?;
/// assert_eq!(prior.h.shape(), (1, 1));
/// assert!((prior.h[0].abs() - 2.0).abs() < 1e-12);
/// # Ok::<(), kornia_staging_algebra::optim::solvers::MarginalizationError>(())
/// ```
pub fn marginalize<S: Scalar>(
    q2jp: DMatrix<S>,
    q2r: DVector<S>,
    idx_to_keep: &BTreeSet<usize>,
    idx_to_marg: &BTreeSet<usize>,
) -> Result<ReducedSystem<S>, MarginalizationError> {
    marginalize_with_pool(q2jp, q2r, idx_to_keep, idx_to_marg, None)
}

/// Marginalize `idx_to_marg` columns from `(q2jp, q2r)` with optional parallel Householder
/// column reflections across `pool`. Results are bit-for-bit identical to [`marginalize`].
pub fn marginalize_with_pool<S: Scalar>(
    mut q2jp: DMatrix<S>,
    mut q2r: DVector<S>,
    idx_to_keep: &BTreeSet<usize>,
    idx_to_marg: &BTreeSet<usize>,
    pool: Option<&rayon::ThreadPool>,
) -> Result<ReducedSystem<S>, MarginalizationError> {
    let (rows, cols) = q2jp.shape();
    let (keep_size, marg_size) = check_indices(idx_to_keep, idx_to_marg, cols)?;
    if q2r.nrows() != rows {
        return Err(MarginalizationError::RhsLengthMismatch {
            rows,
            rhs: q2r.nrows(),
        });
    }

    // Permute marginalized columns first in place using a single-column cycle scratch buffer
    // to avoid allocating and zeroing a second full `rows x cols` matrix on every frame.
    let indices: Vec<usize> = idx_to_marg
        .iter()
        .chain(idx_to_keep.iter())
        .copied()
        .collect();
    // Reuse a full-height scratch buffer for both the in-place column permutation and reflections.
    let mut essential: Vec<S> = vec![S::zero(); rows];
    if rows > 0 && indices.iter().enumerate().any(|(i, &src)| i != src) {
        let mut visited = vec![false; cols];
        let data = q2jp.as_mut_slice();
        for start in 0..cols {
            if visited[start] || indices[start] == start {
                visited[start] = true;
                continue;
            }
            essential.copy_from_slice(&data[start * rows..(start + 1) * rows]);
            let mut dst = start;
            loop {
                visited[dst] = true;
                let src = indices[dst];
                if src == start {
                    data[dst * rows..(dst + 1) * rows].copy_from_slice(&essential);
                    break;
                }
                data.copy_within(src * rows..(src + 1) * rows, dst * rows);
                dst = src;
            }
        }
    }
    let all_finite: bool = q2jp.iter().all(|v| v.is_finite());

    // Track each column's `[first_nz, last_nz)` row span when finite so Householder reflections
    // skip disjoint zero columns in O(1) and skip already-upper-triangular columns completely.
    let mut col_spans: Vec<(usize, usize)> = if all_finite {
        let data = q2jp.as_slice();
        (0..cols)
            .map(|c| {
                let col = &data[c * rows..(c + 1) * rows];
                let first = col.iter().position(|&v| v != S::zero()).unwrap_or(rows);
                if first == rows {
                    (rows, 0)
                } else {
                    let last = col.iter().rposition(|&v| v != S::zero()).map_or(0, |i| i + 1);
                    (first, last)
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let rank_threshold: S = S::default_epsilon().sqrt();
    let mut marg_rank: usize = 0;
    let mut total_rank: usize = 0;

    // Enter the worker pool once for the whole column sweep so inner parallel panels avoid per-column futex wakeups.
    let active_pool =
        pool.filter(|tp| cols >= 32 && rows * cols >= 65_536 && tp.current_num_threads() > 1);
    let mut sweep = || {
        let num_threads = active_pool.map_or(1, rayon::ThreadPool::current_num_threads);
        for k in 0..cols {
            if total_rank >= rows {
                break;
            }
            let base: usize = total_rank;
            let remaining_rows: usize = rows - base;
            let remaining_cols: usize = cols - k - 1;

            if all_finite && col_spans[k].1 <= base {
                // Column is identically zero on `base..rows`; rank does not advance.
                if k + 1 == marg_size {
                    marg_rank = total_rank;
                }
                continue;
            }

            // Reflect this column over `base..rows` so `nalgebra::norm_squared` keeps exact
            // 4-way unroll parity, while `col_spans` skips disjoint trailing columns in O(1).
            let (h_coeff, beta) = make_householder_unchecked(
                &q2jp.as_slice()[k * rows + base..(k + 1) * rows],
                &mut essential,
            );

            if beta.abs() > rank_threshold {
                q2jp[(base, k)] = beta;
                if h_coeff && remaining_cols > 0 {
                    let full_axis = &essential[..remaining_rows];
                    let (start_row, axis) = if all_finite {
                        let raw_first = full_axis
                            .iter()
                            .position(|&v| v != S::zero())
                            .unwrap_or(remaining_rows);
                        let raw_last = full_axis
                            .iter()
                            .rposition(|&v| v != S::zero())
                            .map_or(0, |i| i + 1);
                        if raw_first < raw_last {
                            let (first_nz, last_nz) = align8(raw_first, raw_last, 0, remaining_rows);
                            (base + first_nz, &full_axis[first_nz..last_nz])
                        } else {
                            (base, &full_axis[0..0])
                        }
                    } else {
                        (base, full_axis)
                    };
                    if !axis.is_empty() {
                        let tail = &mut q2jp.as_mut_slice()[(k + 1) * rows..cols * rows];
                        let par_chunk_cols = (num_threads > 1
                            && remaining_cols >= 24
                            && axis.len() * remaining_cols >= 32_768)
                            .then(|| {
                                remaining_cols
                                    .div_ceil(num_threads)
                                    .max(4)
                                    .next_multiple_of(4)
                            });
                        match (all_finite, par_chunk_cols) {
                            (true, Some(cc)) => {
                                let tail_spans = &mut col_spans[k + 1..cols];
                                tail.par_chunks_mut(cc * rows)
                                    .zip(tail_spans.par_chunks_mut(cc))
                                    .for_each(|(chunk, span_chunk)| {
                                        reflect_col_chunk_sparse(
                                            chunk,
                                            rows,
                                            start_row,
                                            axis,
                                            span_chunk,
                                        );
                                    });
                            }
                            (true, None) => {
                                reflect_col_chunk_sparse(
                                    tail,
                                    rows,
                                    start_row,
                                    axis,
                                    &mut col_spans[k + 1..cols],
                                );
                            }
                            (false, Some(cc)) => {
                                tail.par_chunks_mut(cc * rows).for_each(|chunk| {
                                    reflect_col_chunk(chunk, rows, start_row, axis, false);
                                });
                            }
                            (false, None) => {
                                reflect_col_chunk(tail, rows, start_row, axis, false);
                            }
                        }
                    }
                }
                // the same reflection on the residual, in lockstep.
                apply_householder_unchecked(
                    &mut q2r.as_mut_slice()[base..],
                    remaining_rows,
                    1,
                    rows,
                    &essential[..remaining_rows],
                    h_coeff,
                );
                total_rank += 1;
            } else {
                q2jp[(base, k)] = S::zero();
            }

            // overwrite the Householder vector with zeros.
            let zero_end = if all_finite { col_spans[k].1 } else { rows };
            if zero_end > base + 1 {
                q2jp.as_mut_slice()[k * rows + base + 1..k * rows + zero_end].fill(S::zero());
            }

            // With no marginalized columns there is no boundary at which to capture marginal rank.
            if k + 1 == marg_size {
                marg_rank = total_rank;
            }
        }
    };
    if let Some(tp) = active_pool {
        tp.install(sweep);
    } else {
        sweep();
    }

    let keep_valid_rows: usize = (total_rank - marg_rank).max(1);
    let mut h: DMatrix<S> = DMatrix::zeros(keep_valid_rows, keep_size);
    let mut b: DVector<S> = DVector::zeros(keep_valid_rows);
    for i in 0..keep_valid_rows {
        let row: usize = marg_rank + i;
        // If marginalized variables exhaust the rank, leave the minimum output row zero:
        // no remaining constraint acts on kept variables.
        if row >= rows {
            break;
        }
        for j in 0..keep_size {
            h[(i, j)] = q2jp[(row, marg_size + j)];
        }
        b[i] = q2r[row];
    }

    Ok(ReducedSystem { h, b })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    // Keep probe constants at their recorded precision.
    #![allow(clippy::excessive_precision)]

    use super::*;
    use proptest::prelude::*;

    #[test]
    fn empty_and_exhausted_systems_keep_one_zero_row() {
        for (rows, j, r) in [(0, vec![], vec![]), (1, vec![1.0f64, 0.0], vec![5.0])] {
            let result = super::marginalize(
                DMatrix::from_vec(rows, 2, j),
                DVector::from_vec(r),
                &[1].into_iter().collect(),
                &[0].into_iter().collect(),
            )
            .unwrap();
            assert_eq!(result.h.shape(), (1, 1));
            assert_eq!(result.h.as_slice(), [0.0]);
            assert_eq!(result.b.as_slice(), [0.0]);
        }
    }

    #[test]
    fn interleaved_partition_retains_sorted_kept_columns() {
        let result = super::marginalize(
            DMatrix::from_vec(3, 3, vec![2.0f64, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]),
            DVector::from_vec(vec![4.0, 6.0, 8.0]),
            &[0, 2].into_iter().collect(),
            &[1].into_iter().collect(),
        )
        .unwrap();
        let j = result.h;
        let r = result.b;
        approx::assert_relative_eq!(
            j.transpose() * &j,
            DMatrix::from_diagonal(&DVector::from_vec(vec![4.0, 16.0])),
            epsilon = 1e-12
        );
        approx::assert_relative_eq!(
            j.transpose() * r,
            DVector::from_vec(vec![8.0, 32.0]),
            epsilon = 1e-12
        );
    }

    #[test]
    fn known_rank_exhaustion_behavior_is_preserved() {
        // Open numerical issue: rank exhausts before the last marginalized column,
        // leaving marginal rank at zero and retaining a spurious kept constraint.
        let prior = marginalize(
            DMatrix::from_row_slice(1, 3, &[1.0f64, 0.0, 2.0]),
            DVector::repeat(1, 1.0),
            &[2].into_iter().collect(),
            &[0, 1].into_iter().collect(),
        )
        .unwrap();
        assert_eq!(prior.h.as_slice(), &[-2.0]);
        assert_eq!(prior.b.as_slice(), &[-1.0]);
    }

    // Generate distance from the threshold, so shrinking cannot cross it.
    macro_rules! rank_boundary_properties {
        ($name:ident, $scalar:ty) => {
            proptest! {
                #[test]
                fn $name(distance in 0.01f64..0.49, above in any::<bool>(), residual in -4.0f64..4.0) {
                    let threshold = <$scalar>::EPSILON.sqrt();
                    let pivot = threshold * (1.0 + if above { distance as $scalar } else { -distance as $scalar });
                    // Marginalize one direction and its duplicate. Keep a zero
                    // column, the boundary pivot, and another direction plus its duplicate.
                    let mut j = DMatrix::<$scalar>::zeros(6, 6);
                    j[(0, 0)] = 2.0;
                    j[(0, 1)] = 4.0;
                    j[(1, 3)] = pivot;
                    j[(2, 4)] = 3.0;
                    j[(2, 5)] = 6.0;
                    let r = DVector::from_vec(vec![1.0, residual as $scalar, 2.0, 0.0, 0.0, 0.0]);
                    let reduced = marginalize(j, r, &(2..6).collect(), &(0..2).collect()).unwrap();
                    prop_assert_eq!(reduced.h.nrows(), 1 + usize::from(above));
                    let h = reduced.h.transpose() * &reduced.h;
                    let b = reduced.h.transpose() * &reduced.b;
                    prop_assert_eq!(h[(0, 0)], 0.0);
                    let expected = if above { pivot * pivot } else { 0.0 };
                    prop_assert!((h[(1, 1)] - expected).abs() <= 16.0 * <$scalar>::EPSILON * pivot * pivot);
                    let expected_b = if above { pivot * residual as $scalar } else { 0.0 };
                    prop_assert!((b[1] - expected_b).abs() <= 16.0 * <$scalar>::EPSILON * pivot * (1.0 + residual.abs() as $scalar));
                    for (row, col, value) in [(2, 2, 9.0), (2, 3, 18.0), (3, 2, 18.0), (3, 3, 36.0)] {
                        prop_assert!((h[(row, col)] - value).abs() < 64.0 * <$scalar>::EPSILON * value);
                    }
                    prop_assert!((b[2] - 6.0).abs() < 64.0 * <$scalar>::EPSILON * 6.0);
                    prop_assert!((b[3] - 12.0).abs() < 64.0 * <$scalar>::EPSILON * 12.0);
                    let expected_residual = 4.0 + if above { (residual as $scalar).powi(2) } else { 0.0 };
                    prop_assert!((reduced.b.norm_squared() - expected_residual).abs() < 128.0 * <$scalar>::EPSILON * (1.0 + expected_residual));
                }
            }
        };
    }
    rank_boundary_properties!(rank_boundary_f32, f32);
    rank_boundary_properties!(rank_boundary_f64, f64);

    fn index_sets(keep: &[usize], marg: &[usize]) -> (BTreeSet<usize>, BTreeSet<usize>) {
        (
            keep.iter().copied().collect(),
            marg.iter().copied().collect(),
        )
    }

    fn random_jacobian(values: &[f64], rows: usize, cols: usize) -> DMatrix<f64> {
        DMatrix::from_fn(rows, cols, |i, j| values[(i * cols + j) % values.len()])
    }

    /// The dense Schur complement, written out independently of everything
    /// under test, for a full-rank marginalized block.
    fn dense_schur(
        h: &DMatrix<f64>,
        b: &DVector<f64>,
        keep: &[usize],
        marg: &[usize],
    ) -> (DMatrix<f64>, DVector<f64>) {
        let k: usize = keep.len();
        let m: usize = marg.len();
        let h_kk: DMatrix<f64> = DMatrix::from_fn(k, k, |i, j| h[(keep[i], keep[j])]);
        let h_km: DMatrix<f64> = DMatrix::from_fn(k, m, |i, j| h[(keep[i], marg[j])]);
        let h_mk: DMatrix<f64> = DMatrix::from_fn(m, k, |i, j| h[(marg[i], keep[j])]);
        let h_mm: DMatrix<f64> = DMatrix::from_fn(m, m, |i, j| h[(marg[i], marg[j])]);
        let b_k: DVector<f64> = DVector::from_fn(k, |i, _| b[keep[i]]);
        let b_m: DVector<f64> = DVector::from_fn(m, |i, _| b[marg[i]]);
        let h_mm_inv: DMatrix<f64> = h_mm.try_inverse().unwrap();
        let cross: DMatrix<f64> = &h_km * &h_mm_inv;
        (h_kk - &cross * h_mk, b_k - &cross * b_m)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        /// Square-root marginalization must equal the dense Schur complement for a full-rank problem.
        #[test]
        fn the_qr_marginalization_is_the_schur_complement(
            values in prop::collection::vec(-1.5f64..1.5, 96..97),
        ) {
            let rows: usize = 16;
            let cols: usize = 6;
            let j: DMatrix<f64> = random_jacobian(&values, rows, cols);
            let r: DVector<f64> = DVector::from_fn(rows, |i, _| values[(i * 7 + 3) % values.len()]);

            let keep: [usize; 4] = [2, 3, 4, 5];
            let marg: [usize; 2] = [0, 1];
            let (keep_set, marg_set) = index_sets(&keep, &marg);

            let reduced =
                marginalize(j.clone(), r.clone(), &keep_set, &marg_set)
                    .unwrap();

            let h: DMatrix<f64> = j.transpose() * &j;
            let b: DVector<f64> = j.transpose() * &r;
            let (schur_h, schur_b) = dense_schur(&h, &b, &keep, &marg);

            let got_h: DMatrix<f64> = reduced.h.transpose() * &reduced.h;
            let got_b: DVector<f64> = reduced.h.transpose() * &reduced.b;
            let scale: f64 = schur_h.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1.0);
            for i in 0..keep.len() {
                for jj in 0..keep.len() {
                    prop_assert!((got_h[(i, jj)] - schur_h[(i, jj)]).abs() < 1e-9 * scale);
                }
                prop_assert!((got_b[i] - schur_b[i]).abs() < 1e-9 * scale);
            }
        }

    }

    /// The index checks are typed errors, not out-of-range reads.
    #[test]
    fn inconsistent_index_sets_are_refused() {
        let j: DMatrix<f64> = DMatrix::identity(4, 4);
        let r: DVector<f64> = DVector::zeros(4);
        let (keep, marg) = index_sets(&[0, 1], &[2]);
        assert_eq!(
            marginalize(j.clone(), r.clone(), &keep, &marg),
            Err(MarginalizationError::IndexCountMismatch {
                keep: 2,
                marg: 1,
                total: 4
            })
        );

        let (keep, marg) = index_sets(&[0, 1, 2], &[2]);
        assert_eq!(
            marginalize(j.clone(), r.clone(), &keep, &marg),
            Err(MarginalizationError::IndexInBothSets { index: 2 })
        );

        let (keep, marg) = index_sets(&[0, 1, 9], &[2]);
        assert_eq!(
            marginalize(j.clone(), r.clone(), &keep, &marg),
            Err(MarginalizationError::IndexOutOfRange { index: 9, total: 4 })
        );

        let (keep, marg) = index_sets(&[0, 1, 2], &[3]);
        assert_eq!(
            marginalize(j, DVector::zeros(3), &keep, &marg),
            Err(MarginalizationError::RhsLengthMismatch { rows: 4, rhs: 3 })
        );
    }

    /// Marginalizing no variables preserves information.
    #[test]
    fn marginalizing_nothing_keeps_the_whole_system() {
        let j: DMatrix<f64> = DMatrix::from_fn(5, 3, |i, jj| ((i * 3 + jj) as f64).sin());
        let r: DVector<f64> = DVector::from_fn(5, |i, _| (i as f64).cos());
        let keep: BTreeSet<usize> = (0..3).collect();
        let marg: BTreeSet<usize> = BTreeSet::new();
        let reduced = marginalize(j.clone(), r.clone(), &keep, &marg).unwrap();
        let got: DMatrix<f64> = reduced.h.transpose() * &reduced.h;
        let want: DMatrix<f64> = j.transpose() * &j;
        for i in 0..3 {
            for jj in 0..3 {
                assert!((got[(i, jj)] - want[(i, jj)]).abs() < 1e-12);
            }
        }
    }

    /// A column of exact zeros never reaches the rank threshold, so the rank
    /// does not advance and the reduced system loses that direction.
    #[test]
    fn an_exactly_singular_column_does_not_advance_the_rank() {
        let mut j: DMatrix<f64> = DMatrix::from_fn(6, 4, |i, jj| ((i * 4 + jj + 1) as f64).sin());
        for i in 0..6 {
            j[(i, 3)] = 0.0;
        }
        let r: DVector<f64> = DVector::from_fn(6, |i, _| (i as f64 + 0.5).cos());
        let keep: BTreeSet<usize> = [2, 3].into_iter().collect();
        let marg: BTreeSet<usize> = [0, 1].into_iter().collect();
        let reduced = marginalize(j, r, &keep, &marg).unwrap();
        // Column 3 of the original is column 1 of the kept block, and it is
        // zero, so the prior says nothing about it.
        for i in 0..reduced.h.nrows() {
            assert_eq!(reduced.h[(i, 1)], 0.0);
        }
    }
}
