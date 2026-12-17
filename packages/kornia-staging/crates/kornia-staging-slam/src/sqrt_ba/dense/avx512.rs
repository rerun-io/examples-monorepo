//! AVX-512 6-DoF pose-pair accumulation for square-root BA dense assembly.
#![allow(unsafe_code)]

/// Accumulate the 6-row pose panel `pi` against all poses `pj >= pi` into `(h, b)` using AVX-512.
///
/// Process two adjacent six-DoF poses per vector. The two poses are contiguous in the packed rows
/// but may be separated by velocity/bias columns in `H`.
///
/// # Safety
/// - The CPU must support AVX-512F.
/// - `rows.len()` is a multiple of `stride`, with `stride > columns.len()`.
/// - `columns.len()` is a multiple of 6, `(pi + 1) * 6 <= columns.len()`, and every pose base
///   `columns[j]` satisfies `columns[j] + 6 <= n`.
/// - `h.len() >= 6 * n` and `b.len() >= 6`.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn accumulate_pose_pair(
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
