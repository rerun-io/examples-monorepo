//! Eliminate marginalized variables from a square-root system via rank-revealing Householder QR.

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
    /// An index slice is unsorted or contains duplicates.
    #[error("index slice must be strictly increasing without duplicates")]
    UnsortedOrDuplicateIndices,
    /// The residual length differs from the Jacobian row count.
    #[error("the system has {rows} rows and the right-hand side {rhs}")]
    RhsLengthMismatch {
        /// Rows of the matrix.
        rows: usize,
        /// Rows of the vector.
        rhs: usize,
    },
}

/// Reduced square-root prior over the kept variables.
#[derive(Debug, Clone, PartialEq)]
pub struct ReducedSystem<S: Scalar> {
    /// Prior Jacobian over kept columns.
    pub h: DMatrix<S>,
    /// Prior residual.
    pub b: DVector<S>,
}

// Align to 8-element boundaries relative to `origin` so 8-way SIMD and `nalgebra::dotx`
// keep the lane pairing of full-span `apply_householder_unchecked`.
#[inline]
fn align8(raw_lo: usize, raw_hi: usize, origin: usize, end: usize) -> (usize, usize) {
    let lo = origin + ((raw_lo - origin) & !7);
    let hi = end.min(origin + ((raw_hi - origin + 7) & !7));
    (lo, hi)
}

#[inline]
fn active_span(
    start_row: usize,
    end_row: usize,
    span: Option<&(usize, usize)>,
) -> Option<(usize, usize, bool)> {
    match span {
        Some(s) => {
            let (raw_lo, raw_hi) = (start_row.max(s.0), end_row.min(s.1));
            if raw_lo >= raw_hi {
                return None;
            }
            let (lo, hi) = align8(raw_lo, raw_hi, start_row, end_row);
            Some((lo, hi, true))
        }
        None => Some((start_row, end_row, false)),
    }
}

#[inline]
fn nz_span<S: Scalar>(slice: &[S]) -> (usize, usize) {
    // A branch per zero is costly for tall stacks with empty camera blocks.
    let empty = |block: &[S]| block.iter().fold(true, |zero, &v| zero & (v == S::zero()));
    let mut lo = 0;
    let mut hi = slice.len();
    while hi - lo >= 16 && empty(&slice[lo..lo + 16]) {
        lo += 16;
    }
    while hi - lo >= 16 && empty(&slice[hi - 16..hi]) {
        hi -= 16;
    }
    let Some(first) = slice[lo..hi].iter().position(|&v| v != S::zero()) else {
        return (slice.len(), 0);
    };
    lo += first;
    while slice[hi - 1] == S::zero() {
        hi -= 1;
    }
    (lo, hi)
}

#[inline]
fn reflect_col<S: Scalar>(
    col_full: &mut [S],
    start_row: usize,
    axis: &[S],
    span: Option<&mut (usize, usize)>,
) {
    let end_row = start_row + axis.len();
    let Some((lo, hi, skip_zero)) = active_span(start_row, end_row, span.as_deref()) else {
        return;
    };
    let (ax_sub, col_sub) = (&axis[lo - start_row..hi - start_row], &col_full[lo..hi]);
    let d = DVectorView::from_slice(ax_sub, ax_sub.len())
        .dotc(&DVectorView::from_slice(col_sub, col_sub.len()));
    if skip_zero && d == S::zero() {
        return;
    }
    let f = d * S::from_literal(-2.0);
    for (cv, &a) in col_full[start_row..end_row].iter_mut().zip(axis) {
        *cv += f * a;
    }
    if let Some(s) = span {
        s.0 = s.0.min(start_row);
        s.1 = s.1.max(end_row);
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn reflect_cols_simd_f32(
    data: &mut [f32],
    rows: usize,
    start_row: usize,
    axis: &[f32],
    mut spans: Option<&mut [(usize, usize)]>,
) {
    let (end_row, len, ncols) = (start_row + axis.len(), axis.len(), data.len() / rows);
    let (base_ptr, ax_base) = (data.as_mut_ptr(), axis.as_ptr());
    let mut c = 0usize;
    // A span reaching both edge groups already uses the entire aligned
    // dot range. Include it in the panel even if a few edge entries are zero.
    let first_end = (start_row + 8).min(end_row);
    let last_start = start_row + ((len - 1) & !7);
    while c < ncols {
        // Dispatch once per contiguous run of dense panels. Sparse columns
        // still use their individually aligned dot ranges below.
        let mut stop = c;
        while stop + 4 <= ncols
            && spans.as_deref().is_none_or(|s| {
                s[stop..stop + 4].iter().fold(true, |ok, &(lo, hi)| {
                    ok & (lo < first_end) & (hi > last_start)
                })
            })
        {
            stop += 4;
        }
        if stop != c {
            // Spans are conservative bounds. A zero dot can leave the
            // newly included entries zero, but never changes their values.
            if let Some(s) = spans.as_deref_mut() {
                for (lo, hi) in &mut s[c..stop] {
                    *lo = (*lo).min(start_row);
                    *hi = (*hi).max(end_row);
                }
            }
            crate::linalg::qr::apply_householder_simd_f32(
                base_ptr.add(c * rows + start_row),
                ax_base,
                len,
                stop - c,
                rows,
            );
            c = stop;
            continue;
        }
        let span = spans.as_deref_mut().map(|s| &mut s[c]);
        if let Some((lo, hi, skip_zero)) = active_span(start_row, end_row, span.as_deref()) {
            let col_ptr = base_ptr.add(c * rows);
            let dot = crate::linalg::qr::dot8_simd_f32(
                ax_base.add(lo - start_row),
                col_ptr.add(lo),
                hi - lo,
            );
            if !(skip_zero && dot == 0.0f32) {
                crate::linalg::qr::axpy_simd_f32(
                    col_ptr.add(start_row),
                    ax_base,
                    -2.0f32 * dot,
                    len,
                );
                if let Some(s) = span {
                    s.0 = s.0.min(start_row);
                    s.1 = s.1.max(end_row);
                }
            }
        }
        c += 1;
    }
}

fn reflect_cols<S: Scalar>(
    data: &mut [S],
    rows: usize,
    start_row: usize,
    axis: &[S],
    mut spans: Option<&mut [(usize, usize)]>,
) {
    if axis.is_empty() {
        return;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if crate::linalg::simd::simd_tier() != crate::linalg::simd::SimdTier::Scalar {
        if let (Some(data_f32), Some(axis_f32)) = (
            crate::linalg::simd::as_f32_slice_mut(data),
            crate::linalg::simd::as_f32_slice(axis),
        ) {
            // SAFETY: active SIMD tier guarantees ISA support.
            unsafe {
                reflect_cols_simd_f32(data_f32, rows, start_row, axis_f32, spans);
            }
            return;
        }
    }
    for (c, col) in data.chunks_exact_mut(rows).enumerate() {
        reflect_col(
            col,
            start_row,
            axis,
            spans.as_deref_mut().map(|s| &mut s[c]),
        );
    }
}

/// Validate complete, disjoint, in-range sorted keep/marginalize index slices.
fn check_indices(
    idx_to_keep: &[usize],
    idx_to_marg: &[usize],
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
    for &index in idx_to_keep.iter().chain(idx_to_marg.iter()) {
        if index >= total {
            return Err(MarginalizationError::IndexOutOfRange { index, total });
        }
    }
    if !idx_to_keep.windows(2).all(|w| w[0] < w[1]) || !idx_to_marg.windows(2).all(|w| w[0] < w[1])
    {
        return Err(MarginalizationError::UnsortedOrDuplicateIndices);
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < keep_size && j < marg_size {
        match idx_to_keep[i].cmp(&idx_to_marg[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                return Err(MarginalizationError::IndexInBothSets {
                    index: idx_to_keep[i],
                });
            }
        }
    }
    Ok((keep_size, marg_size))
}

/// Marginalize `idx_to_marg` columns from `(q2jp, q2r)` via rank-revealing Householder QR
/// (`|beta| > sqrt(epsilon)`).
pub fn marginalize<S: Scalar>(
    mut q2jp: DMatrix<S>,
    mut q2r: DVector<S>,
    idx_to_keep: &BTreeSet<usize>,
    idx_to_marg: &BTreeSet<usize>,
) -> Result<ReducedSystem<S>, MarginalizationError> {
    let keep: Vec<usize> = idx_to_keep.iter().copied().collect();
    let marg: Vec<usize> = idx_to_marg.iter().copied().collect();
    ReducedSystem::from_stacked(&mut q2jp, &mut q2r, &keep, &marg, None)
}

// Reuse the QR kernel's eight-lane order for both norms. Both divisions
// matter near the rank threshold, so neither can become a reciprocal multiply.
/// Build a unit Householder axis for `column` using 8-way SIMD dot products.
///
/// # Safety
/// - The CPU must support AVX2 (on x86_64) or NEON (on aarch64).
/// - `column` must be non-empty and `axis.len() >= column.len()`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn make_axis_f32(column: &[f32], axis: &mut [f32]) -> (bool, f32) {
    use crate::linalg::qr::dot8_simd_f32;
    let n = column.len();
    debug_assert!(n > 0 && axis.len() >= n);
    let squared = dot8_simd_f32(column.as_ptr(), column.as_ptr(), n);
    let norm = squared.sqrt();
    let signed = if column[0] >= 0. { norm } else { -norm };
    let factor = (squared + column[0].abs() * norm) * 2.;
    if factor == 0. {
        return (false, signed);
    }
    let scale = factor.sqrt();
    axis[0] = (column[0] + signed) / scale;
    for (a, &v) in axis[1..n].iter_mut().zip(&column[1..]) {
        *a = v / scale;
    }
    let scale = dot8_simd_f32(axis.as_ptr(), axis.as_ptr(), n).sqrt();
    for a in &mut axis[..n] {
        *a /= scale;
    }
    (true, -signed)
}

#[inline]
fn make_axis<S: Scalar>(column: &[S], axis: &mut [S]) -> (bool, S) {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if crate::linalg::simd::simd_tier() != crate::linalg::simd::SimdTier::Scalar {
        let axis_prefix = &mut axis[..column.len()];
        if let (Some(col), Some(out)) = (
            crate::linalg::simd::as_f32_slice(column),
            crate::linalg::simd::as_f32_slice_mut(axis_prefix),
        ) {
            // SAFETY: active SIMD tier guarantees ISA support.
            let (active, beta) = unsafe { make_axis_f32(col, out) };
            return (active, S::from_literal(f64::from(beta)));
        }
    }
    make_householder_unchecked(column, axis)
}

impl<S: Scalar> ReducedSystem<S> {
    /// Reduce a stacked Jacobian and residual in place. The input buffers are
    /// overwritten by QR and can be reused for the next window.
    /// Both `idx_to_keep` and `idx_to_marg` must be strictly increasing, disjoint,
    /// and partition `0..q2jp.ncols()`.
    pub fn from_stacked(
        q2jp: &mut DMatrix<S>,
        q2r: &mut DVector<S>,
        idx_to_keep: &[usize],
        idx_to_marg: &[usize],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Self, MarginalizationError> {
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
        // A branch per coefficient inhibits vectorization of this full matrix scan.
        let all_finite = q2jp
            .as_slice()
            .iter()
            .fold(true, |finite, v| finite & v.is_finite());

        let finite_system = all_finite && q2r.iter().all(|v| v.is_finite());
        let mut col_spans: Vec<(usize, usize)> = if all_finite && rows > 0 {
            q2jp.as_slice().chunks_exact(rows).map(nz_span).collect()
        } else {
            vec![(rows, 0); cols * usize::from(all_finite)]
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
                let base = total_rank;
                let remaining_cols = cols - k - 1;

                if all_finite && col_spans[k].1 <= base {
                    if k + 1 == marg_size {
                        marg_rank = total_rank;
                    }
                    continue;
                }

                // A zero suffix contributes nothing to the axis norm or residual
                // dot. Keep complete eight-lane groups so the reduction order
                // matches the full column, including its scalar remainder.
                let end = if finite_system {
                    align8(base, col_spans[k].1, base, rows).1
                } else {
                    rows
                };
                let remaining_rows = end - base;
                let (h_coeff, beta) = make_axis(
                    &q2jp.as_slice()[k * rows + base..k * rows + end],
                    &mut essential,
                );

                if beta.abs() > rank_threshold {
                    q2jp[(base, k)] = beta;
                    if h_coeff && remaining_cols > 0 {
                        let full_axis = &essential[..remaining_rows];
                        let (start_row, axis) = if all_finite {
                            let (raw_first, raw_last) = nz_span(full_axis);
                            if raw_first < raw_last {
                                let (lo, hi) = align8(raw_first, raw_last, 0, remaining_rows);
                                (base + lo, &full_axis[lo..hi])
                            } else {
                                (base, &full_axis[0..0])
                            }
                        } else {
                            (base, full_axis)
                        };
                        if !axis.is_empty() {
                            let tail = &mut q2jp.as_mut_slice()[(k + 1) * rows..cols * rows];
                            let par_cc = (num_threads > 1
                                && remaining_cols >= 24
                                && axis.len() * remaining_cols >= 32_768)
                                .then(|| remaining_cols.div_ceil(num_threads).max(4));
                            if let Some(cc) = par_cc {
                                if all_finite {
                                    tail.par_chunks_mut(cc * rows)
                                        .zip(col_spans[k + 1..cols].par_chunks_mut(cc))
                                        .for_each(|(c, s)| {
                                            reflect_cols(c, rows, start_row, axis, Some(s))
                                        });
                                } else {
                                    tail.par_chunks_mut(cc * rows)
                                        .for_each(|c| reflect_cols(c, rows, start_row, axis, None));
                                }
                            } else {
                                let spans = all_finite.then(|| &mut col_spans[k + 1..cols]);
                                reflect_cols(tail, rows, start_row, axis, spans);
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

                let zero_end = if all_finite { col_spans[k].1 } else { rows };
                if zero_end > base + 1 {
                    q2jp.as_mut_slice()[k * rows + base + 1..k * rows + zero_end].fill(S::zero());
                }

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
        if marg_rank == rows {
            return Ok(ReducedSystem {
                h: DMatrix::zeros(1, keep_size),
                b: DVector::zeros(1),
            });
        }
        // Every output cell is overwritten, including the rank-zero sentinel row.
        let mut data = Vec::with_capacity(keep_valid_rows * keep_size);
        for col in q2jp.as_slice()[marg_size * rows..].chunks_exact(rows) {
            data.extend_from_slice(&col[marg_rank..marg_rank + keep_valid_rows]);
        }
        let h = DMatrix::from_vec(keep_valid_rows, keep_size, data);
        let b = DVector::from_column_slice(&q2r.as_slice()[marg_rank..marg_rank + keep_valid_rows]);
        Ok(ReducedSystem { h, b })
    }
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
    fn zero_padding_preserves_the_reduced_prior() {
        let (keep, marg) = index_sets(&[0, 2, 3, 4, 6, 7], &[1, 5]);
        let reduce = |rows| {
            let h = DMatrix::from_fn(rows, 8, |r, c| {
                if (c * 8..c * 8 + 24).contains(&r) {
                    ((r * 13 + c * 3) % 17) as f32 - 8.
                } else {
                    0.
                }
            });
            let b = DVector::from_fn(rows, |r, _| if r < 80 { r as f32 } else { 0. });
            marginalize(h, b, &keep, &marg).unwrap()
        };
        let prior = reduce(96);
        for rows in 97..=113 {
            assert_eq!(reduce(rows), prior);
        }
    }

    #[test]
    fn panel_updates_match_isolated_columns_at_span_edges() {
        // Interleaved zero columns do not advance the rank. They prevent
        // four live columns from sharing a panel, giving a single-column
        // reference with exactly the same reflectors and residual.
        for rows in 297..=305 {
            let reduce = |spacing: usize| {
                let cols = 1 + 8 * spacing;
                let h = DMatrix::from_fn(rows, cols, |r, c| {
                    let j = c / spacing;
                    if !c.is_multiple_of(spacing) || r < j % 8 || r >= rows - (j * 3) % 8 {
                        0.0f32
                    } else {
                        ((r * (13 + j) + j * 7) % 101) as f32 / 17. - 3.
                    }
                });
                let b = DVector::from_fn(rows, |r, _| r as f32 / 11.);
                marginalize(h, b, &(1..cols).collect(), &[0].into_iter().collect()).unwrap()
            };
            let dense = reduce(1);
            let isolated = reduce(2);
            assert_eq!(dense.h.shape(), (8, 8));
            for c in 0..8 {
                assert!(dense
                    .h
                    .column(c)
                    .iter()
                    .zip(isolated.h.column(c * 2 + 1).iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert_eq!(dense.b.map(f32::to_bits), isolated.b.map(f32::to_bits));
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

    #[test]
    fn from_stacked_refuses_unsorted_or_duplicate_indices() {
        let mut j: DMatrix<f64> = DMatrix::identity(3, 3);
        let mut r: DVector<f64> = DVector::zeros(3);
        assert_eq!(
            ReducedSystem::from_stacked(&mut j, &mut r, &[0, 0], &[1], None),
            Err(MarginalizationError::UnsortedOrDuplicateIndices)
        );
        assert_eq!(
            ReducedSystem::from_stacked(&mut j, &mut r, &[2, 0], &[1], None),
            Err(MarginalizationError::UnsortedOrDuplicateIndices)
        );
        assert_eq!(
            ReducedSystem::from_stacked(&mut j, &mut r, &[0], &[2, 1], None),
            Err(MarginalizationError::UnsortedOrDuplicateIndices)
        );
    }

    #[test]
    fn make_axis_matches_make_householder_unchecked_bits_across_tiers() {
        use crate::linalg::simd::{supported_simd_tiers, with_simd_tier_cap};
        let mut ref_axis = Vec::new();
        let mut got_axis = Vec::new();
        for n in (1usize..=72).chain(297usize..=313) {
            let col: Vec<f32> = (0..n)
                .map(|i| {
                    let x = (i as f32 * 0.37 + n as f32 * 0.13).sin();
                    if i == 0 && n % 2 == 0 {
                        -x.abs() - 0.1
                    } else {
                        x
                    }
                })
                .collect();
            ref_axis.resize(n, 0.0);
            let (ref_active, ref_beta) = make_householder_unchecked(&col, &mut ref_axis);
            for tier in supported_simd_tiers() {
                with_simd_tier_cap(tier, || {
                    got_axis.resize(n, 0.0);
                    let (got_active, got_beta) = make_axis(&col, &mut got_axis);
                    assert_eq!(got_active, ref_active, "n={n} tier={tier:?}");
                    assert_eq!(
                        got_beta.to_bits(),
                        ref_beta.to_bits(),
                        "n={n} tier={tier:?}"
                    );
                    for i in 0..n {
                        assert_eq!(
                            got_axis[i].to_bits(),
                            ref_axis[i].to_bits(),
                            "n={n} i={i} tier={tier:?}"
                        );
                    }
                });
            }
        }
    }
}
