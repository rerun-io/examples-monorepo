//! 6-column pose-panel SIMD accumulation for dense square-root BA assembly.

#[cfg(target_arch = "aarch64")]
use super::neon;
use super::{accumulate_chunk_body, ChunkScratch, DenseBlock};
#[cfg(target_arch = "x86_64")]
use super::{avx2, avx512};
use kornia_staging_algebra::Scalar;
use rayon::prelude::*;

/// True when `columns` is a sequence of contiguous 6-column pose blocks (all VIO landmarks).
#[inline]
pub(super) fn is_pose6_blocked(columns: &[usize]) -> bool {
    let live = columns.len();
    live >= 6
        && live.is_multiple_of(6)
        && (0..live / 6).all(|p| columns[p * 6 + 5] == columns[p * 6] + 5)
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) type PosePairKernel =
    unsafe fn(&[f32], usize, &[usize], usize, &mut [f32], &mut [f32], usize);

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
pub(super) fn pose_pair_kernel() -> Option<PosePairKernel> {
    use kornia_staging_algebra::linalg::simd::{simd_tier, SimdTier};
    match simd_tier() {
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512 => Some(avx512::accumulate_pose_pair),
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2 => Some(avx2::accumulate_pose_pair),
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => Some(neon::accumulate_pose_pair),
        _ => None,
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn rows_of<'a>(
    blocks: &'a [DenseBlock<'a, f32>],
    transposed: &'a [(Vec<f32>, usize)],
    cached: bool,
    i: usize,
) -> (&'a [f32], usize) {
    if cached {
        (blocks[i].packed.unwrap_or(&[]), blocks[i].packed_stride())
    } else {
        (transposed[i].0.as_slice(), transposed[i].1)
    }
}

/// Accumulate all `(block_idx, pose_idx)` entries belonging to one 6-row pose panel using `kernel`.
///
/// # Safety
/// - `kernel` must match the active host SIMD tier.
/// - Every `(i, pi)` in `panel` must satisfy `kernel`'s layout contract for `rows_of(i)`.
/// - `hp.len() >= 6 * n` and `bp.len() == 6`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn accumulate_pose_panel(
    kernel: PosePairKernel,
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
        let (rows, stride) = rows_of(blocks, transposed, cached, i);
        kernel(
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
unsafe fn accumulate_chunk_simd_f32(
    kernel: PosePairKernel,
    chunk: &[DenseBlock<'_, f32>],
    n: usize,
    rows: &mut Vec<f32>,
    h: &mut [f32],
    b: &mut [f32],
) -> bool {
    for block in chunk {
        let columns = block.qr.active_columns();
        let (packed, stride) = if let Some(packed) = block.packed {
            (packed, block.packed_stride())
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
                kernel(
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
pub(super) fn as_f32_blocks<'a, S: Scalar>(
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

pub(super) fn accumulate_chunk_into<S: Scalar>(
    chunk: &[DenseBlock<'_, S>],
    n: usize,
    rows: &mut Vec<S>,
    h: &mut [S],
    b: &mut [S],
) -> bool {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    if let Some(kernel) = pose_pair_kernel() {
        if let (Some(chunk_f32), Some(h_f32), Some(b_f32)) = (
            as_f32_blocks(chunk),
            kornia_staging_algebra::linalg::simd::as_f32_slice_mut(h),
            kornia_staging_algebra::linalg::simd::as_f32_slice_mut(b),
        ) {
            // SAFETY: `pose_pair_kernel()` matches the active SIMD tier and `S == f32` guarantees `Vec<S>` layout equals `Vec<f32>`.
            return unsafe {
                let rows_f32: &mut Vec<f32> = &mut *std::ptr::from_mut(rows).cast();
                accumulate_chunk_simd_f32(kernel, chunk_f32, n, rows_f32, h_f32, b_f32)
            };
        }
    }
    accumulate_chunk_body(chunk, n, rows, h, b)
}

pub(super) fn accumulate_chunk<S: Scalar>(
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
pub(super) fn reduce_pose_panels(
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
        .all(|b| b.packed.is_some() || b.active_rows() == 0);
    if !cached && transposed.len() < blocks.len() {
        transposed.resize_with(blocks.len(), Default::default);
    }
    let Some(kernel) = pose_pair_kernel() else {
        return false;
    };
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
            // SAFETY: `kernel` matches the active SIMD tier, each panel spans six disjoint
            // columns, and every active row belongs to a validated pose.
            unsafe {
                accumulate_pose_panel(kernel, panel, blocks, transposed, cached, n, hp, bp);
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
