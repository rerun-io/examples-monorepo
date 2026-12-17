//! NEON 6-DoF pose-pair accumulation for square-root BA dense assembly.
#![allow(unsafe_code)]

/// Accumulate the 6-row pose panel `pi` against all poses `pj >= pi` into `(h, b)` using NEON.
///
/// Each pair of poses contributes a 6×6 tile. The packed columns are contiguous,
/// but adjacent poses may be separated by velocity and bias columns in `H`.
///
/// # Safety
/// - The CPU must support NEON.
/// - `rows.len()` is a multiple of `stride`, with `stride > columns.len()`.
/// - `columns.len()` is a multiple of 6, `(pi + 1) * 6 <= columns.len()`, and every pose base
///   `columns[j]` satisfies `columns[j] + 6 <= n`.
/// - `h.len() >= 6 * n` and `b.len() >= 6`.
pub(super) unsafe fn accumulate_pose_pair(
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
    // SAFETY: callers validate the pose layout and pass six columns of H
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
