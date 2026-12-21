//! AVX2 6-DoF pose-pair accumulation for square-root BA dense assembly.
#![allow(unsafe_code)]

use kornia_staging_algebra::linalg::simd::F32x8;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_f32x8_6(dst: *mut f32, v: F32x8) {
    let tmp = v.to_array();
    for (k, &val) in tmp.iter().enumerate().take(6) {
        *dst.add(k) += val;
    }
}

// `k` indexes the pose row of `rp`, `acc` and `h_ptr` together; iterator chains over three of them read worse.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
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

/// Accumulate the 6-row pose panel `pi` against all poses `pj >= pi` into `(h, b)` using AVX2.
///
/// # Safety
/// - The CPU must support AVX2.
/// - `rows.len()` is a multiple of `stride`, with `stride >= columns.len() + 2` so every 6-DoF
///   pose starts at least 8 `f32` elements before the end of the row.
/// - `columns.len()` is a multiple of 6, `(pi + 1) * 6 <= columns.len()`, and every pose base
///   `columns[j]` satisfies `columns[j] + 6 <= n`.
/// - `h.len() >= 6 * n` and `b.len() >= 6`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate_pose_pair(
    rows: &[f32],
    stride: usize,
    columns: &[usize],
    n: usize,
    h: &mut [f32],
    b: &mut [f32],
    pi: usize,
) {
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
