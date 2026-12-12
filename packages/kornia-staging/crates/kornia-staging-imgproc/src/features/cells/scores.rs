#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))] // NEON kernels check bounds before vector loads/stores.
//! Single-pass FAST-9 scoring and selection in each eligible cell.
use super::grid::{KEY_ROW_SHIFT, KEY_SCORE_SHIFT};
use super::{
    block_filter_end, CellSelect, Occupancy, EDGE_THRESHOLD, FAST_BORDER, FAST_FILTER_LANES,
    FAST_RING_COLUMN, FAST_RING_ROW, NO_CELL_WINNER,
};
use kornia_image::Image;

/// First-pass threshold for exact two-tier cell selection: any surviving corner
/// with score > 32 cannot be beaten or suppressed by any pixel with score <= 32.
const FAST_PASS1_THRESHOLD: u8 = 32;

/// Reused across cells and frames; no per-row allocations or narrowed image.
#[derive(Default)]
pub(super) struct CellScores {
    scores: Vec<u8>,
    row: Vec<u8>,
}

#[inline]
fn in_bounds_dims(width: usize, height: usize, x: f32, y: f32, border: f32) -> bool {
    border <= x
        && x < (width as f32 - border - 1.0)
        && border <= y
        && y < (height as f32 - border - 1.0)
}

impl CellScores {
    pub(super) fn select(
        &mut self,
        image: &Image<u16, 1>,
        select: &CellSelect,
        eligibility: Option<(&Occupancy<'_>, &[bool])>,
        out: &mut Vec<u32>,
    ) {
        let pixels = image.as_slice();
        let (width, height) = (image.width(), image.height());
        self.select_with(width, height, select, eligibility, out, |ring, first_x, y, threshold, row| {
            score_row_u16(pixels, width, height, ring, first_x, y, threshold, row);
        });
    }

    pub(super) fn select_u8(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        select: &CellSelect,
        eligibility: Option<(&Occupancy<'_>, &[bool])>,
        out: &mut Vec<u32>,
    ) {
        assert!(pixels.len() >= width * height);
        self.select_with(width, height, select, eligibility, out, |ring, first_x, y, threshold, row| {
            score_row_u8(pixels, width, height, ring, first_x, y, threshold, row);
        });
    }

    fn select_with(
        &mut self,
        width: usize,
        height: usize,
        select: &CellSelect,
        eligibility: Option<(&Occupancy<'_>, &[bool])>,
        out: &mut Vec<u32>,
        mut score_row: impl FnMut(&[isize; 16], usize, usize, u8, &mut [u8]),
    ) {
        let grid = &select.grid;
        let (cells_x, cells_y) = grid.dimensions();
        out.clear();
        out.resize(cells_x * cells_y, NO_CELL_WINNER);
        // Kornia clamps its threshold to u8. A threshold of 255 admits nothing.
        let threshold = select.threshold.clamp(0, 255) as u8;
        if threshold == 255 || grid.cell <= 2 * FAST_BORDER {
            return;
        }
        let (filtered_end, use_filter) = block_filter_end(width);
        let ring: [isize; 16] = std::array::from_fn(|k| {
            FAST_RING_ROW[k] as isize * width as isize + FAST_RING_COLUMN[k] as isize
        });
        let safe_radius_sq = select.safe_radius * select.safe_radius;
        let half_w = (width / 2) as f32;
        let half_h = (height / 2) as f32;
        let use_two_tier = threshold < FAST_PASS1_THRESHOLD;

        for (column, row) in grid.cells() {
            let index = row * cells_x + column;
            if let Some((occupancy, masked)) = eligibility {
                if masked[index]
                    || row >= occupancy.rows
                    || column >= occupancy.columns
                    || occupancy.counts[row * occupancy.columns + column] >= 1
                {
                    continue;
                }
            }
            let first_x = grid.x_start + column * grid.cell + FAST_BORDER;
            let first_y = grid.y_start + row * grid.cell + FAST_BORDER;
            let last_x =
                (first_x + grid.cell - 2 * FAST_BORDER).min(width.saturating_sub(FAST_BORDER));
            let last_y =
                (first_y + grid.cell - 2 * FAST_BORDER).min(height.saturating_sub(FAST_BORDER));
            if first_x >= last_x || first_y >= last_y {
                continue;
            }
            let pitch = last_x - first_x + 2;
            let scores_len = pitch * (last_y - first_y + 2);
            self.scores.resize(scores_len, 0);
            // Only the wide-image block filter reads scores outside the cell.
            // Its blocks stay aligned to the image, including the scalar tail.
            let row_first = if use_filter {
                (first_x - 1).max(FAST_BORDER)
            } else {
                first_x
            };
            let row_last = if use_filter {
                (last_x + 1).min(width - FAST_BORDER)
            } else {
                last_x
            };
            self.row.resize(row_last - row_first, 0);

            let mut run_pass = |pass_threshold: u8| -> u32 {
                self.scores[..scores_len].fill(0);
                let mut any_candidate = false;
                for y in first_y..last_y {
                    score_row(&ring, row_first, y, pass_threshold, &mut self.row);
                    let row_base = (y - first_y + 1) * pitch + 1;
                    for x in first_x..last_x {
                        let offset = x - row_first;
                        let score = self.row[offset];
                        if score <= pass_threshold {
                            continue;
                        }
                        if use_filter && x < filtered_end {
                            let lane = (x - FAST_BORDER) % FAST_FILTER_LANES;
                            if (lane != 0 && score <= self.row[offset - 1])
                                || (lane != FAST_FILTER_LANES - 1 && score <= self.row[offset + 1])
                            {
                                continue;
                            }
                        }
                        self.scores[row_base + x - first_x] = score;
                        any_candidate = true;
                    }
                }
                if !any_candidate {
                    return NO_CELL_WINNER;
                }
                let mut best = NO_CELL_WINNER;
                for y in first_y..last_y {
                    let row_base = (y - first_y + 1) * pitch + 1;
                    for x in first_x..last_x {
                        let i = row_base + x - first_x;
                        let score = self.scores[i];
                        if score == 0 {
                            continue;
                        }
                        let key = ((255 - u32::from(score)) << KEY_SCORE_SHIFT)
                            | ((y as u32) << KEY_ROW_SHIFT)
                            | x as u32;
                        if key >= best {
                            continue;
                        }
                        // The zero rim is cell-local, as in suppress_non_maxima.
                        if self.scores[i - pitch - 1] >= score
                            || self.scores[i - pitch] >= score
                            || self.scores[i - pitch + 1] >= score
                            || self.scores[i - 1] >= score
                            || self.scores[i + 1] >= score
                            || self.scores[i + pitch - 1] >= score
                            || self.scores[i + pitch] >= score
                            || self.scores[i + pitch + 1] >= score
                        {
                            continue;
                        }
                        let (xf, yf) = (x as f32, y as f32);
                        if select.safe_radius != 0.0 {
                            let dx = xf - half_w;
                            let dy = yf - half_h;
                            // Keep exact sqrt parity with (dx * dx + dy * dy).sqrt() >= select.safe_radius.
                            if dx * dx + dy * dy >= safe_radius_sq
                                && (dx * dx + dy * dy).sqrt() >= select.safe_radius
                            {
                                continue;
                            }
                        }
                        if in_bounds_dims(width, height, xf, yf, EDGE_THRESHOLD) {
                            best = key;
                        }
                    }
                }
                best
            };

            let best = if use_two_tier {
                let hi = run_pass(FAST_PASS1_THRESHOLD);
                if hi != NO_CELL_WINNER {
                    hi
                } else {
                    run_pass(threshold)
                }
            } else {
                run_pass(threshold)
            };
            out[index] = best;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_row<P: Copy>(
    pixels: &[P],
    width: usize,
    #[cfg_attr(not(target_arch = "aarch64"), expect(unused_variables))] height: usize,
    ring: &[isize; 16],
    first_x: usize,
    y: usize,
    threshold: u8,
    out: &mut [u8],
    #[cfg(target_arch = "aarch64")] neon: unsafe fn(*const P, &[isize; 16], u8, *mut u8),
    scalar: fn(&[P], usize, &[isize; 16], u8) -> u8,
) {
    #[cfg(target_arch = "aarch64")]
    if out.len() >= 16 {
        // CellSelect is public: establish memory bounds even for a grid whose
        // caller supplied overflowing origins. Do not rely on debug assertions.
        assert!(
            first_x >= FAST_BORDER
                && first_x
                    .checked_add(out.len())
                    .and_then(|end| end.checked_add(FAST_BORDER))
                    .is_some_and(|end| end <= width)
        );
        assert!(
            y >= FAST_BORDER
                && y.checked_add(FAST_BORDER)
                    .is_some_and(|end| end < height)
        );
        let mut offset = 0;
        loop {
            // SAFETY: every centre is within the radius-three image border.
            // Each load covers 16 centres plus the same ring offset, so it
            // remains within its image row, within the dense image.
            // The store covers exactly 16 entries in out. NEON is mandatory
            // on aarch64. The final block overlaps instead of reading past
            // the window or paying for a scalar tail of up to 15 pixels.
            unsafe {
                neon(
                    pixels.as_ptr().add(y * width + first_x + offset),
                    ring,
                    threshold,
                    out.as_mut_ptr().add(offset),
                );
            }
            if offset + 16 == out.len() {
                return;
            }
            offset = (offset + 16).min(out.len() - 16);
        }
    }
    for (lane, score) in out.iter_mut().enumerate() {
        *score = scalar(pixels, y * width + first_x + lane, ring, threshold);
    }
}

#[allow(clippy::too_many_arguments)]
fn score_row_u16(
    pixels: &[u16],
    width: usize,
    height: usize,
    ring: &[isize; 16],
    first_x: usize,
    y: usize,
    threshold: u8,
    out: &mut [u8],
) {
    score_row(
        pixels,
        width,
        height,
        ring,
        first_x,
        y,
        threshold,
        out,
        #[cfg(target_arch = "aarch64")]
        score_neon_u16,
        score_scalar_u16,
    );
}

#[allow(clippy::too_many_arguments)]
fn score_row_u8(
    pixels: &[u8],
    width: usize,
    height: usize,
    ring: &[isize; 16],
    first_x: usize,
    y: usize,
    threshold: u8,
    out: &mut [u8],
) {
    score_row(
        pixels,
        width,
        height,
        ring,
        first_x,
        y,
        threshold,
        out,
        #[cfg(target_arch = "aarch64")]
        score_neon_u8,
        score_scalar_u8,
    );
}

/// Sixteen independent FAST scores from u16 pixels (high byte).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn score_neon_u16(base: *const u16, ring: &[isize; 16], threshold: u8, out: *mut u8) {
    use std::arch::aarch64::*;
    // SAFETY: score_row_u16 establishes the bounds of all ring loads and the store.
    unsafe {
        let load = |offset: isize| {
            let p = base.offset(offset);
            vcombine_u8(
                vshrn_n_u16::<8>(vld1q_u16(p)),
                vshrn_n_u16::<8>(vld1q_u16(p.add(8))),
            )
        };
        score_neon_core(load, ring, threshold, out);
    }
}

/// Sixteen independent FAST scores directly from packed u8 pixels.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn score_neon_u8(base: *const u8, ring: &[isize; 16], threshold: u8, out: *mut u8) {
    use std::arch::aarch64::*;
    // SAFETY: score_row_u8 establishes the bounds of all ring loads and the store.
    unsafe {
        let load = |offset: isize| vld1q_u8(base.offset(offset));
        score_neon_core(load, ring, threshold, out);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn score_neon_core(
    load: impl Fn(isize) -> std::arch::aarch64::uint8x16_t,
    ring: &[isize; 16],
    threshold: u8,
    out: *mut u8,
) {
    use std::arch::aarch64::*;
    // SAFETY: caller guarantees `load` and `out` pointers are in-bounds.
    unsafe {
        let center = load(0);
        let threshold = vdupq_n_u8(threshold);
        let zero = vdupq_n_u8(0);
        let mut pixels = [zero; 16];
        for k in [0, 4, 8, 12] {
            pixels[k] = load(ring[k]);
        }
        // Any arc of nine must include two adjacent cardinal points. If no
        // lane has such a pair, all sixteen scores are below the last rung.
        let mut possible = zero;
        for k in [0, 4, 8, 12] {
            let next = (k + 4) & 15;
            possible = vorrq_u8(
                possible,
                vcgtq_u8(
                    vqsubq_u8(center, vmaxq_u8(pixels[k], pixels[next])),
                    threshold,
                ),
            );
            possible = vorrq_u8(
                possible,
                vcgtq_u8(
                    vqsubq_u8(vminq_u8(pixels[k], pixels[next]), center),
                    threshold,
                ),
            );
        }
        if vmaxvq_u8(possible) == 0 {
            vst1q_u8(out, zero);
            return;
        }
        for k in 0..16 {
            if k % 4 != 0 {
                pixels[k] = load(ring[k]);
            }
        }
        // Move subtraction outside the extrema: min(center - p) is
        // center - max(p), and min(p - center) is min(p) - center. This needs
        // one ring, not separate dark/bright rings, and two saturated
        // subtractions at the end. Share pairs and quads between the eight
        // overlapping cores [k+1..k+8]; each core serves two nine-pixel arcs.
        let mut low2 = [zero; 8];
        let mut high2 = [zero; 8];
        for k in 0..8 {
            low2[k] = vminq_u8(pixels[2 * k + 1], pixels[(2 * k + 2) & 15]);
            high2[k] = vmaxq_u8(pixels[2 * k + 1], pixels[(2 * k + 2) & 15]);
        }
        let mut low4 = [zero; 8];
        let mut high4 = [zero; 8];
        for k in 0..8 {
            low4[k] = vminq_u8(low2[k], low2[(k + 1) & 7]);
            high4[k] = vmaxq_u8(high2[k], high2[(k + 1) & 7]);
        }
        let mut brightest_min = zero;
        let mut darkest_max = vdupq_n_u8(255);
        for k in 0..8 {
            let low8 = vminq_u8(low4[k], low4[(k + 2) & 7]);
            let high8 = vmaxq_u8(high4[k], high4[(k + 2) & 7]);
            let a = pixels[2 * k];
            let b = pixels[(2 * k + 9) & 15];
            brightest_min = vmaxq_u8(brightest_min, vminq_u8(low8, vmaxq_u8(a, b)));
            darkest_max = vminq_u8(darkest_max, vmaxq_u8(high8, vminq_u8(a, b)));
        }
        let score = vmaxq_u8(
            vqsubq_u8(brightest_min, center),
            vqsubq_u8(center, darkest_max),
        );
        vst1q_u8(out, vandq_u8(score, vcgtq_u8(score, threshold)));
    }
}

/// Raw FAST strength (OpenCV's integer score plus one), zero below the rung.
#[inline]
fn score_scalar_core(load: impl Fn(isize) -> u8, ring: &[isize; 16], threshold: u8) -> u8 {
    let center = load(0);
    // Cardinal fast-reject: any 9-pixel arc must include two adjacent cardinals.
    let p0 = load(ring[0]);
    let p4 = load(ring[4]);
    let p8 = load(ring[8]);
    let p12 = load(ring[12]);
    let d0 = center.saturating_sub(p0);
    let d4 = center.saturating_sub(p4);
    let d8 = center.saturating_sub(p8);
    let d12 = center.saturating_sub(p12);
    let b0 = p0.saturating_sub(center);
    let b4 = p4.saturating_sub(center);
    let b8 = p8.saturating_sub(center);
    let b12 = p12.saturating_sub(center);
    let dm = ((d0 > threshold) as u8)
        | (((d4 > threshold) as u8) << 1)
        | (((d8 > threshold) as u8) << 2)
        | (((d12 > threshold) as u8) << 3);
    let bm = ((b0 > threshold) as u8)
        | (((b4 > threshold) as u8) << 1)
        | (((b8 > threshold) as u8) << 2)
        | (((b12 > threshold) as u8) << 3);
    let dm2 = dm | (dm << 4);
    let bm2 = bm | (bm << 4);
    if ((dm2 & (dm2 >> 1)) | (bm2 & (bm2 >> 1))) & 0x0f == 0 {
        return 0;
    }

    let mut dark = [0u8; 16];
    let mut bright = [0u8; 16];
    dark[0] = d0;
    dark[4] = d4;
    dark[8] = d8;
    dark[12] = d12;
    bright[0] = b0;
    bright[4] = b4;
    bright[8] = b8;
    bright[12] = b12;
    let mut dark_mask = (u32::from(d0 > threshold))
        | (u32::from(d4 > threshold) << 4)
        | (u32::from(d8 > threshold) << 8)
        | (u32::from(d12 > threshold) << 12);
    let mut bright_mask = (u32::from(b0 > threshold))
        | (u32::from(b4 > threshold) << 4)
        | (u32::from(b8 > threshold) << 8)
        | (u32::from(b12 > threshold) << 12);
    for k in 0..16 {
        if k & 3 == 0 {
            continue;
        }
        let p = load(ring[k]);
        let dk = center.saturating_sub(p);
        let bk = p.saturating_sub(center);
        dark[k] = dk;
        bright[k] = bk;
        dark_mask |= u32::from(dk > threshold) << k;
        bright_mask |= u32::from(bk > threshold) << k;
    }
    // An arc must contain nine consecutive set bits in either doubled ring.
    let mut d = dark_mask | (dark_mask << 16);
    let mut b = bright_mask | (bright_mask << 16);
    for shift in [1, 2, 4] {
        d &= d >> shift;
        b &= b >> shift;
    }
    if (d & (dark_mask | (dark_mask << 16)) >> 8) | (b & (bright_mask | (bright_mask << 16)) >> 8)
        == 0
    {
        return 0;
    }
    let mut score = 0;
    for k in (0..16).step_by(2) {
        let mut core_d = dark[(k + 1) & 15];
        let mut core_b = bright[(k + 1) & 15];
        for i in 2..=8 {
            core_d = core_d.min(dark[(k + i) & 15]);
            core_b = core_b.min(bright[(k + i) & 15]);
        }
        score = score
            .max(core_d.min(dark[k].max(dark[(k + 9) & 15])))
            .max(core_b.min(bright[k].max(bright[(k + 9) & 15])));
    }
    score
}

#[inline]
fn score_scalar_u16(pixels: &[u16], index: usize, ring: &[isize; 16], threshold: u8) -> u8 {
    score_scalar_core(
        |off| (pixels[index.wrapping_add_signed(off)] >> 8) as u8,
        ring,
        threshold,
    )
}

#[inline]
fn score_scalar_u8(pixels: &[u8], index: usize, ring: &[isize; 16], threshold: u8) -> u8 {
    score_scalar_core(|off| pixels[index.wrapping_add_signed(off)], ring, threshold)
}

#[cfg(test)]
mod u8_tests {
    use super::*;
    use crate::features::CellGrid;

    #[test]
    #[allow(clippy::unwrap_used)]
    fn select_u8_and_two_tier_match_u16_across_widths_and_thresholds() {
        for (width, height) in [(131, 97), (640, 480), (832, 240)] {
            let mut img = crate::test_fixtures::zeros(width, height);
            let mut u8_pixels = vec![0u8; width * height];
            let mut rng = 0x5f71_4213u64;
            for (idx, pixel) in img.as_slice_mut().iter_mut().enumerate() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let (x, y) = ((idx % width) as f32, (idx / width) as f32);
                let base = if idx % 3 == 0 {
                    (rng >> 56) as u8
                } else {
                    (128.0 + 45.0 * (x / 9.0).sin() + 45.0 * (y / 7.0).cos())
                        .clamp(0.0, 255.0) as u8
                };
                u8_pixels[idx] = base;
                *pixel = (u16::from(base) << 8) | ((rng >> 48) as u16 & 0xff);
            }
            let grid = CellGrid::new(width, height, 50).unwrap();
            let mut cs = CellScores::default();
            for threshold in [5, 10, 31, 32, 33, 40] {
                let sel = CellSelect {
                    grid,
                    threshold,
                    safe_radius: if width == 640 { 340.0 } else { 0.0 },
                };
                let mut out_u16 = Vec::new();
                let mut out_u8 = Vec::new();
                cs.select(&img, &sel, None, &mut out_u16);
                cs.select_u8(&u8_pixels, width, height, &sel, None, &mut out_u8);
                assert_eq!(out_u16, out_u8, "mismatch at {width}x{height} thr={threshold}");
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    /// Compare every NEON lane, including overlapping final blocks, with the
    /// scalar scorer. Full u16 noise checks that only the high byte is read.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn neon_scores_match_scalar_on_random_and_textured_pixels() {
        let random = crate::test_fixtures::random_image(131, 97, 0x5f71_4213);
        let mut textured = crate::test_fixtures::zeros(960, 960);
        for (index, pixel) in textured.as_slice_mut().iter_mut().enumerate() {
            let (x, y) = ((index % 960) as f32, (index / 960) as f32);
            let waves = 128.0 + 60.0 * (x / 11.0).sin() + 50.0 * (y / 7.0).cos();
            *pixel = (waves.clamp(0.0, 255.0) as u16) << 8;
        }
        for image in [&random, &textured] {
            let u8_pixels: Vec<u8> = image.as_slice().iter().map(|&p| (p >> 8) as u8).collect();
            let ring = std::array::from_fn(|k| {
                FAST_RING_ROW[k] as isize * image.width() as isize + FAST_RING_COLUMN[k] as isize
            });
            for threshold in [1, 5, 10, 40, 127, 254, 255] {
                for len in [1, 15, 16, 17, 31, 32, 44, 64] {
                    let mut scores = vec![0; len];
                    let mut scores_u8 = vec![0; len];
                    for y in (3..image.height() - 3).step_by(7) {
                        for first_x in (3..=image.width() - 3 - len).step_by(53) {
                            score_row_u16(
                                image.as_slice(),
                                image.width(),
                                image.height(),
                                &ring,
                                first_x,
                                y,
                                threshold,
                                &mut scores,
                            );
                            score_row_u8(
                                &u8_pixels,
                                image.width(),
                                image.height(),
                                &ring,
                                first_x,
                                y,
                                threshold,
                                &mut scores_u8,
                            );
                            for lane in 0..len {
                                let expected = score_scalar_u16(
                                    image.as_slice(),
                                    y * image.width() + first_x + lane,
                                    &ring,
                                    threshold,
                                );
                                assert_eq!(
                                    scores[lane],
                                    expected,
                                    "u16 at ({}, {y}), threshold {threshold}, row length {len}",
                                    first_x + lane
                                );
                                assert_eq!(
                                    scores_u8[lane],
                                    expected,
                                    "u8 at ({}, {y}), threshold {threshold}, row length {len}",
                                    first_x + lane
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
