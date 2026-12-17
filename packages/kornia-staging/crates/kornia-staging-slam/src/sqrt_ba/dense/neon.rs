//! NEON 6-DoF pose-pair accumulation for square-root BA dense assembly.
#![allow(unsafe_code)]

use std::arch::aarch64::*;

/// Add 6 `f32` lanes (`lo` followed by `hi`) into `dst[0..6]`.
///
/// # Safety
/// `dst` must be valid for reads and writes of 6 contiguous `f32` elements.
#[inline(always)]
unsafe fn add6(dst: *mut f32, lo: float32x4_t, hi: float32x2_t) {
    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), lo));
    let tail = dst.add(4);
    vst1_f32(tail, vadd_f32(vld1_f32(tail), hi));
}

/// Add 6 `f32` lanes (`head2` followed by `tail4`) into `dst[0..6]`.
///
/// # Safety
/// `dst` must be valid for reads and writes of 6 contiguous `f32` elements.
#[inline(always)]
unsafe fn add6_split24(dst: *mut f32, head2: float32x2_t, tail4: float32x4_t) {
    vst1_f32(dst, vadd_f32(vld1_f32(dst), head2));
    let tail = dst.add(2);
    vst1q_f32(tail, vaddq_f32(vld1q_f32(tail), tail4));
}

/// Accumulate diagonal tile `pi` and RHS `b` in one pass (used when `num_poses - pi` is odd).
/// Rows 4..6 only accumulate columns 4..6; `mirror_lower_to_upper` fills the strict upper triangle.
///
/// # Safety
/// - `off_i + 6 <= live < stride`, `rows.len().is_multiple_of(stride)`.
/// - `h_ptr` is valid for writes at `base_i + k * n + 0..6` (`k < 6`); `b_ptr` is valid for 6 `f32`s.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn accum_diag_only(
    rows: &[f32],
    stride: usize,
    live: usize,
    off_i: usize,
    base_i: usize,
    n: usize,
    h_ptr: *mut f32,
    b_ptr: *mut f32,
) {
    debug_assert!(off_i + 6 <= live && live < stride && rows.len().is_multiple_of(stride));
    let mut rhs0 = vdupq_n_f32(0.);
    let mut rhs1 = vdup_n_f32(0.);
    let mut acc0 = [vdupq_n_f32(0.); 4];
    let mut acc1 = [vdup_n_f32(0.); 6];
    for row in rows.chunks_exact(stride) {
        let rp = row.as_ptr();
        let vi0 = vld1q_f32(rp.add(off_i));
        let vi1 = vld1_f32(rp.add(off_i + 4));
        let r = *rp.add(live);
        // Keep each dot product in row order, with two roundings per row (no FMA contraction).
        rhs0 = vaddq_f32(rhs0, vmulq_n_f32(vi0, r));
        rhs1 = vadd_f32(rhs1, vmul_n_f32(vi1, r));
        macro_rules! diag_lane {
            ($k:expr) => {
                acc0[$k] = vaddq_f32(acc0[$k], vmulq_laneq_f32::<$k>(vi0, vi0));
                acc1[$k] = vadd_f32(acc1[$k], vmul_laneq_f32::<$k>(vi1, vi0));
            };
        }
        diag_lane!(0);
        diag_lane!(1);
        diag_lane!(2);
        diag_lane!(3);
        acc1[4] = vadd_f32(acc1[4], vmul_lane_f32::<0>(vi1, vi1));
        acc1[5] = vadd_f32(acc1[5], vmul_lane_f32::<1>(vi1, vi1));
    }
    add6(b_ptr, rhs0, rhs1);
    let dst = h_ptr.add(base_i);
    for k in 0..4 {
        add6(dst.add(k * n), acc0[k], acc1[k]);
    }
    for (k, sum) in acc1.into_iter().enumerate().skip(4) {
        let p = dst.add(k * n + 4);
        vst1_f32(p, vadd_f32(vld1_f32(p), sum));
    }
}

/// Accumulate diagonal tile `pi`, RHS `b`, and off-diagonal pose `pi + 1` in one 12-float (3-vector) pass.
///
/// # Safety
/// - `off_i + 12 <= live < stride`, `rows.len().is_multiple_of(stride)`.
/// - `h_ptr` is valid for writes at `base_i + k * n + 0..6` and `base_j + k * n + 0..6` (`k < 6`);
///   `b_ptr` is valid for 6 `f32`s.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn accum_diag_plus_one(
    rows: &[f32],
    stride: usize,
    live: usize,
    off_i: usize,
    base_i: usize,
    base_j: usize,
    n: usize,
    h_ptr: *mut f32,
    b_ptr: *mut f32,
) {
    debug_assert!(off_i + 12 <= live && live < stride && rows.len().is_multiple_of(stride));
    let mut rhs0 = vdupq_n_f32(0.);
    let mut rhs1 = vdup_n_f32(0.);
    let mut acc0 = [vdupq_n_f32(0.); 4];
    let mut acc1 = [vdupq_n_f32(0.); 6];
    let mut acc2 = [vdupq_n_f32(0.); 6];
    for row in rows.chunks_exact(stride) {
        let rp = row.as_ptr();
        let v0 = vld1q_f32(rp.add(off_i));
        let v1 = vld1q_f32(rp.add(off_i + 4));
        let v2 = vld1q_f32(rp.add(off_i + 8));
        let r = *rp.add(live);
        rhs0 = vaddq_f32(rhs0, vmulq_n_f32(v0, r));
        rhs1 = vadd_f32(rhs1, vmul_n_f32(vget_low_f32(v1), r));
        macro_rules! step_hi {
            ($k:expr) => {
                acc0[$k] = vaddq_f32(acc0[$k], vmulq_laneq_f32::<$k>(v0, v0));
                acc1[$k] = vaddq_f32(acc1[$k], vmulq_laneq_f32::<$k>(v1, v0));
                acc2[$k] = vaddq_f32(acc2[$k], vmulq_laneq_f32::<$k>(v2, v0));
            };
        }
        step_hi!(0);
        step_hi!(1);
        step_hi!(2);
        step_hi!(3);
        acc1[4] = vaddq_f32(acc1[4], vmulq_laneq_f32::<0>(v1, v1));
        acc2[4] = vaddq_f32(acc2[4], vmulq_laneq_f32::<0>(v2, v1));
        acc1[5] = vaddq_f32(acc1[5], vmulq_laneq_f32::<1>(v1, v1));
        acc2[5] = vaddq_f32(acc2[5], vmulq_laneq_f32::<1>(v2, v1));
    }
    add6(b_ptr, rhs0, rhs1);
    let dst_i = h_ptr.add(base_i);
    let dst_j = h_ptr.add(base_j);
    for k in 0..4 {
        add6(dst_i.add(k * n), acc0[k], vget_low_f32(acc1[k]));
        add6_split24(dst_j.add(k * n), vget_high_f32(acc1[k]), acc2[k]);
    }
    for k in 4..6 {
        let p = dst_i.add(k * n + 4);
        vst1_f32(p, vadd_f32(vld1_f32(p), vget_low_f32(acc1[k])));
        add6_split24(dst_j.add(k * n), vget_high_f32(acc1[k]), acc2[k]);
    }
}

/// Accumulate two consecutive off-diagonal poses `(pj, pj + 1)` (12 contiguous floats = 3× 128-bit vectors).
///
/// # Safety
/// - `off_i + 6 <= stride`, `off_j + 12 <= stride`, `rows.len().is_multiple_of(stride)`.
/// - `h_ptr` is valid for writes at `base0 + k * n + 0..6` and `base1 + k * n + 0..6` (`k < 6`).
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn accum_offdiag_2(
    rows: &[f32],
    stride: usize,
    off_i: usize,
    off_j: usize,
    base0: usize,
    base1: usize,
    n: usize,
    h_ptr: *mut f32,
) {
    debug_assert!(off_i + 6 <= stride && off_j + 12 <= stride && rows.len().is_multiple_of(stride));
    let mut acc0 = [vdupq_n_f32(0.); 6];
    let mut acc1 = [vdupq_n_f32(0.); 6];
    let mut acc2 = [vdupq_n_f32(0.); 6];
    for row in rows.chunks_exact(stride) {
        let rp = row.as_ptr();
        let vi0 = vld1q_f32(rp.add(off_i));
        let vi1 = vld1_f32(rp.add(off_i + 4));
        let vj0 = vld1q_f32(rp.add(off_j));
        let vj1 = vld1q_f32(rp.add(off_j + 4));
        let vj2 = vld1q_f32(rp.add(off_j + 8));
        macro_rules! step_q {
            ($k:expr) => {
                acc0[$k] = vaddq_f32(acc0[$k], vmulq_laneq_f32::<$k>(vj0, vi0));
                acc1[$k] = vaddq_f32(acc1[$k], vmulq_laneq_f32::<$k>(vj1, vi0));
                acc2[$k] = vaddq_f32(acc2[$k], vmulq_laneq_f32::<$k>(vj2, vi0));
            };
        }
        step_q!(0);
        step_q!(1);
        step_q!(2);
        step_q!(3);
        macro_rules! step_d {
            ($k:expr, $lane:expr) => {
                acc0[$k] = vaddq_f32(acc0[$k], vmulq_lane_f32::<$lane>(vj0, vi1));
                acc1[$k] = vaddq_f32(acc1[$k], vmulq_lane_f32::<$lane>(vj1, vi1));
                acc2[$k] = vaddq_f32(acc2[$k], vmulq_lane_f32::<$lane>(vj2, vi1));
            };
        }
        step_d!(4, 0);
        step_d!(5, 1);
    }
    let dst0 = h_ptr.add(base0);
    let dst1 = h_ptr.add(base1);
    for k in 0..6 {
        add6(dst0.add(k * n), acc0[k], vget_low_f32(acc1[k]));
        add6_split24(dst1.add(k * n), vget_high_f32(acc1[k]), acc2[k]);
    }
}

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
    let live = columns.len();
    let num_poses = live / 6;
    debug_assert!(stride > live && rows.len().is_multiple_of(stride));
    debug_assert!(live.is_multiple_of(6) && pi < num_poses);
    debug_assert!(h.len() >= 6 * n && b.len() >= 6);
    let (h_ptr, b_ptr) = (h.as_mut_ptr(), b.as_mut_ptr());
    let off_i = pi * 6;
    // SAFETY: caller contract guarantees `pi < num_poses`, `live == num_poses * 6 < stride`,
    // and every pose base `columns[p * 6] + 6 <= n`.
    unsafe {
        let base_i = *columns.get_unchecked(off_i);
        let mut pj = if (num_poses - pi).is_multiple_of(2) {
            let base_j = *columns.get_unchecked(off_i + 6);
            accum_diag_plus_one(rows, stride, live, off_i, base_i, base_j, n, h_ptr, b_ptr);
            pi + 2
        } else {
            accum_diag_only(rows, stride, live, off_i, base_i, n, h_ptr, b_ptr);
            pi + 1
        };
        while pj < num_poses {
            let off_j = pj * 6;
            let base0 = *columns.get_unchecked(off_j);
            let base1 = *columns.get_unchecked(off_j + 6);
            accum_offdiag_2(rows, stride, off_i, off_j, base0, base1, n, h_ptr);
            pj += 2;
        }
    }
}
