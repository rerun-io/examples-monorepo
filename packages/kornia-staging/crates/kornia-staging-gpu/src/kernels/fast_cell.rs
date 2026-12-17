//! Cell-local FAST-9 scoring, suppression and exact winner selection.
use super::{
    cell_select::{cell_key, min_tree, CellSelectGeometry, NO_WINNER},
    layout::Buffer,
};
use cubecl::prelude::*;

const UNITS: usize = 128;
const BORDER: usize = kornia_staging_imgproc::features::FAST_BORDER;
const EDGE: f32 = kornia_staging_imgproc::features::EDGE_THRESHOLD;
const FILTER_LANES: usize = kornia_staging_imgproc::features::backend::FAST_FILTER_LANES;
const FILTER_LAST: usize = FILTER_LANES - 1;
const STRIP_SPLIT_CELL: usize = 48;

/// Rows owned by a strip, splitting cells above 48px in two so shared memory stays <= 4 KiB on Mali-G610.
const fn fast_cell_strip_rows(cell: usize) -> usize {
    let side = cell.saturating_sub(2 * BORDER);
    if cell <= STRIP_SPLIT_CELL {
        side
    } else {
        side.div_ceil(2)
    }
}

/// Rows of packed scores including one shared boundary row for split cells.
const fn fast_cell_score_buf_rows(cell: usize) -> usize {
    let side = cell.saturating_sub(2 * BORDER);
    if cell <= STRIP_SPLIT_CELL {
        side
    } else {
        side.div_ceil(2) + 1
    }
}

#[cube]
fn tile_pixel(tile: &Shared<[u32]>, slot: usize) -> u32 {
    (tile[slot / 4usize] >> u32::cast_from(8usize * (slot % 4usize))) & 255u32
}

/// Apply kornia's width>=800 16-lane horizontal local-maximum filter on-the-fly from `scores`.
/// When `use_block_filter` is false (all widths < 800), compiles to a single `tile_pixel` read.
#[cube]
fn kept_score(
    scores: &Shared<[u32]>,
    row_off: usize,
    cx: usize,
    img_x: usize,
    filtered_end: usize,
    #[comptime] use_block_filter: bool,
) -> u32 {
    let mut v = tile_pixel(scores, row_off + cx);
    if comptime!(use_block_filter) && v > 0u32 && img_x < filtered_end {
        let lane = (img_x - BORDER) % FILTER_LANES;
        if (lane != 0usize && v <= tile_pixel(scores, row_off + cx - 1usize))
            || (lane != FILTER_LAST && v <= tile_pixel(scores, row_off + cx + 1usize))
        {
            v = 0u32;
        }
    }
    v
}

#[cube]
fn arc_max(diff: &Array<i32>, #[comptime] sign: i32) -> i32 {
    // Adjacent nine-pixel arcs share eight pixels. Take the better of
    // their two endpoints before applying the common minimum.
    let mut m2 = Array::<i32>::new(8usize);
    #[unroll]
    for k in 0..8usize {
        m2[k] = min(
            sign * diff[2usize * k + 1usize],
            sign * diff[(2usize * k + 2usize) % 16usize],
        );
    }
    let mut best = 0i32;
    #[unroll]
    for k in 0..8usize {
        let common = min(
            min(m2[k], m2[(k + 1usize) % 8usize]),
            min(m2[(k + 2usize) % 8usize], m2[(k + 3usize) % 8usize]),
        );
        let endpoint = max(
            sign * diff[2usize * k],
            sign * diff[(2usize * k + 9usize) % 16usize],
        );
        best = max(best, min(common, endpoint));
    }
    best
}

/// Scores below the final threshold cannot suppress an admitted corner. Every
/// nine-point arc contains a point from each antipodal cardinal pair, so the
/// four-point test rejects only pixels whose score cannot clear the threshold.
#[cube]
fn score_tile(
    tile: &Shared<[u32]>,
    x: usize,
    y: usize,
    threshold: u32,
    #[comptime] tile_w: usize,
) -> u32 {
    let center = i32::cast_from(tile_pixel(tile, y * tile_w + x));
    let t = i32::cast_from(threshold);
    let right = i32::cast_from(tile_pixel(tile, y * tile_w + x + 3usize)) - center;
    let down = i32::cast_from(tile_pixel(tile, (y + 3usize) * tile_w + x)) - center;
    let left = i32::cast_from(tile_pixel(tile, y * tile_w + x - 3usize)) - center;
    let up = i32::cast_from(tile_pixel(tile, (y - 3usize) * tile_w + x)) - center;
    let bright = max(right, left) > t && max(down, up) > t;
    let dark = min(right, left) < -t && min(down, up) < -t;
    let mut score = 0u32;
    if bright || dark {
        let mut diff = Array::<i32>::new(16usize);
        #[unroll]
        for k in 0..16usize {
            if comptime!(k == 0) {
                diff[k] = right;
            } else if comptime!(k == 4) {
                diff[k] = down;
            } else if comptime!(k == 8) {
                diff[k] = left;
            } else if comptime!(k == 12) {
                diff[k] = up;
            } else {
                let dy = comptime!(kornia_staging_imgproc::features::backend::FAST_RING_ROW[k] + 3)
                    as usize;
                let dx =
                    comptime!(kornia_staging_imgproc::features::backend::FAST_RING_COLUMN[k] + 3)
                        as usize;
                diff[k] = i32::cast_from(tile_pixel(
                    tile,
                    (y + dy - 3usize) * tile_w + x + dx - 3usize,
                )) - center;
            }
        }
        let mut best = 0i32;
        if bright {
            best = max(best, arc_max(&diff, 1));
        }
        if dark {
            best = max(best, arc_max(&diff, -1));
        }
        if best > t {
            score = u32::cast_from(best);
        }
    }
    score
}

const FAST_PASS1_THRESHOLD: u32 =
    kornia_staging_imgproc::features::backend::FAST_PASS1_THRESHOLD as u32;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil)]
fn fast_cell_kernel(
    frame: &[u16],
    best: &mut [u32],
    width: usize,
    height: usize,
    x_start: usize,
    y_start: usize,
    cells_x: usize,
    threshold: u32,
    safe_radius: f32,
    centre_x: f32,
    centre_y: f32,
    frame_base: usize,
    frame_stride: usize,
    key_stride: usize,
    filtered_end: usize,
    #[comptime] cell: usize,
    #[comptime] packed_u8: bool,
    #[comptime] use_block_filter: bool,
) {
    let unit = usize::cast_from(UNIT_POS_X);
    let camera = usize::cast_from(CUBE_POS_Z);
    let frame_base = frame_base + camera * frame_stride;
    let column = usize::cast_from(CUBE_POS_X);
    let row = usize::cast_from(CUBE_POS_Y);
    let origin_x = x_start + column * cell;
    let origin_y = y_start + row * cell;
    let side = cell - 2usize * BORDER;
    let halo = comptime!(if use_block_filter { 1usize } else { 0usize });
    let tile_w = comptime!(cell + 2 * halo);
    let score_w = comptime!(cell - 2 * BORDER + 2 * halo);
    // Split score tile into two strips for cell > 48 to stay <= 4 KiB on Mali-G610.
    let side_ct = comptime!(cell - 2 * BORDER);
    let strip_rows = comptime!(fast_cell_strip_rows(cell));
    let num_strips = comptime!(side_ct.div_ceil(strip_rows));
    let score_buf_rows = comptime!(fast_cell_score_buf_rows(cell));
    let mut tile = Shared::<[u32]>::new_slice((tile_w * cell).div_ceil(4).max(UNITS));
    let mut scores =
        Shared::<[u32]>::new_slice(comptime!(score_buf_rows * score_w).div_ceil(4).max(UNITS));
    for word in range_stepped(unit, (tile_w * cell).div_ceil(4), UNITS) {
        let i0 = word * 4usize;
        let col0 = i0 % tile_w;
        let y0 = origin_y + i0 / tile_w;
        let mut packed = 0u32;
        // Fast path: 4 horizontal in-bounds gray8 pixels load 2 (even) or 3 (odd) u16 pairs.
        if comptime!(packed_u8)
            && col0 + 3usize < tile_w
            && origin_x + col0 >= halo
            && origin_x + col0 - halo + 3usize < width
            && y0 < height
        {
            let x0 = origin_x + col0 - halo;
            let idx = y0 * width + x0;
            let base_w = frame_base + idx / 2usize;
            let w0 = u32::cast_from(frame[base_w]);
            let w1 = u32::cast_from(frame[base_w + 1usize]);
            packed = if (idx & 1usize) == 0usize {
                w0 | (w1 << 16u32)
            } else {
                let w2 = u32::cast_from(frame[base_w + 2usize]);
                (w0 >> 8u32) | (w1 << 8u32) | ((w2 & 255u32) << 24u32)
            };
        } else {
            for byte in 0..4usize {
                let i = i0 + byte;
                let col = i % tile_w;
                let y = origin_y + i / tile_w;
                if i < tile_w * cell
                    && origin_x + col >= halo
                    && origin_x + col - halo < width
                    && y < height
                {
                    let x = origin_x + col - halo;
                    let value = if comptime!(packed_u8) {
                        let idx = y * width + x;
                        let pair = u32::cast_from(frame[frame_base + idx / 2usize]);
                        (pair >> u32::cast_from(8usize * (idx & 1usize))) & 255u32
                    } else {
                        u32::cast_from(frame[frame_base + y * width + x]) >> 8u32
                    };
                    packed |= value << u32::cast_from(8usize * byte);
                }
            }
        }
        tile[word] = packed;
    }
    sync_cube();

    // Two-tier bit-exact threshold in a rolled 2-pass loop (one copy of score_tile in SPIR-V):
    // pass 0 tests FAST_PASS1_THRESHOLD to reject most pixels in 4 cardinal reads; pass 1
    // only runs on dark/flat cells where pass 0 returned NO_WINNER (workgroup-uniform branch).
    let mut winner = NO_WINNER.runtime();
    for pass in 0..2usize {
        if (pass == 0usize && threshold < FAST_PASS1_THRESHOLD)
            || (pass == 1usize && winner == NO_WINNER)
        {
            let t_run = select(pass == 0usize, FAST_PASS1_THRESHOLD.runtime(), threshold);
            let mut key = NO_WINNER.runtime();
            let mut best_score = 0u32;
            for strip in 0..num_strips {
                let y0 = strip * strip_rows;
                let y1 = min(y0 + strip_rows, side);
                let sy0 = select(y0 > 0usize, y0 - 1usize, 0usize);
                let sy1 = min(y1 + 1usize, side);
                let buf_pixels = (sy1 - sy0) * score_w;
                let buf_words = (buf_pixels + 3usize) / 4usize;
                for word in range_stepped(unit, buf_words, UNITS) {
                    let mut packed = 0u32;
                    for byte in 0..4usize {
                        let i = word * 4usize + byte;
                        if i < buf_pixels {
                            let cx = i % score_w;
                            let x = cx + BORDER;
                            let y = sy0 + i / score_w + BORDER;
                            if origin_x + x >= halo + BORDER
                                && origin_x + x - halo + BORDER < width
                                && origin_y + y + BORDER < height
                            {
                                let value = score_tile(&tile, x, y, t_run, tile_w);
                                packed |= (value & 255u32) << u32::cast_from(8usize * byte);
                            }
                        }
                    }
                    scores[word] = packed;
                }
                sync_cube();
                let strip_pixels = (y1 - y0) * score_w;
                let row_pad = y0 - sy0;
                let start_pix = row_pad * score_w;
                let end_pix = start_pix + strip_pixels;
                let w_start = start_pix / 4usize;
                let w_end = (end_pix + 3usize) / 4usize;
                // Word-level zero-skip: in pass 0 most score words are 0.
                for w in range_stepped(w_start + unit, w_end, UNITS) {
                    let packed = scores[w];
                    if packed != 0u32 {
                        for byte in 0..4usize {
                            let idx = w * 4usize + byte;
                            if idx >= start_pix && idx < end_pix {
                                let raw = (packed >> u32::cast_from(8usize * byte)) & 255u32;
                                // Any corner strictly below this thread's already-accepted winner cannot win
                                // the workgroup minimum (`cell_key` orders highest score first).
                                if raw > 0u32 && raw >= best_score {
                                    let j = idx - start_pix;
                                    let cx = j % score_w;
                                    if cx >= halo && cx < halo + side {
                                        let x = cx - halo;
                                        let local_y = j / score_w + row_pad;
                                        let y = y0 + j / score_w;
                                        let px = origin_x + x + BORDER;
                                        let value = kept_score(
                                            &scores,
                                            local_y * score_w,
                                            cx,
                                            px,
                                            filtered_end,
                                            use_block_filter,
                                        );
                                        if value > 0u32 && value >= best_score {
                                            let mut rival = 0u32;
                                            // Branchless neighbour reads: the Adreno 740 compiler miscompiles
                                            // the guarded, fully unrolled form and rejects true maxima.
                                            // Roll the rows so the block filter is emitted only three times.
                                            for dy in 0..3usize {
                                                #[unroll]
                                                for dx in 0..3usize {
                                                    if dx != 1usize || dy != 1usize {
                                                        let nx = x + dx;
                                                        let ny = y + dy;
                                                        let inside = nx > 0usize
                                                            && nx <= side
                                                            && ny > 0usize
                                                            && ny <= side;
                                                        let n_row = select(
                                                            inside,
                                                            (local_y + dy - 1usize) * score_w,
                                                            local_y * score_w,
                                                        );
                                                        let n_cx =
                                                            select(inside, nx - 1usize + halo, cx);
                                                        let n_px = select(
                                                            inside,
                                                            origin_x + nx + BORDER - 1usize,
                                                            px,
                                                        );
                                                        let neighbour = kept_score(
                                                            &scores,
                                                            n_row,
                                                            n_cx,
                                                            n_px,
                                                            filtered_end,
                                                            use_block_filter,
                                                        );
                                                        rival = max(
                                                            rival,
                                                            select(inside, neighbour, 0u32),
                                                        );
                                                    }
                                                }
                                            }
                                            if value > rival {
                                                let py = origin_y + y + BORDER;
                                                let cand = cell_key(
                                                    px,
                                                    py,
                                                    value,
                                                    f32::cast_from(width) - EDGE - 1.0f32,
                                                    f32::cast_from(height) - EDGE - 1.0f32,
                                                    safe_radius,
                                                    centre_x,
                                                    centre_y,
                                                );
                                                if cand != NO_WINNER {
                                                    key = min(key, cand);
                                                    best_score = max(best_score, value);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                sync_cube();
            }
            scores[unit] = key;
            min_tree(&mut scores, unit, UNITS);
            winner = scores[0usize];
            sync_cube();
        }
    }
    if unit == 0usize {
        best[camera * key_stride + row * cells_x + column] = winner;
    }
}

/// Shared storage required by the fused detector (including the optional 1-pixel horizontal
/// block-filter halo and stripped score tile for cell > 48).
pub(crate) fn cell_shared_bytes(cell: usize) -> usize {
    let side = cell - 2 * BORDER;
    let score_buf_rows = fast_cell_score_buf_rows(cell);
    (((cell + 2) * cell).div_ceil(4).max(UNITS)
        + (score_buf_rows * (side + 2)).div_ceil(4).max(UNITS))
        * size_of::<u32>()
}

/// Packed cell selection across contiguous cameras in a shared pyramid arena.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_fast_cell_batch<R: Runtime>(
    client: &ComputeClient<R>,
    frame: Buffer<'_>,
    best: Buffer<'_>,
    g: CellSelectGeometry,
    frame_base: usize,
    frame_stride: usize,
    key_stride: usize,
    cameras: usize,
    packed_u8: bool,
) {
    let (filtered_end, use_block_filter) =
        kornia_staging_imgproc::features::backend::block_filter_end(g.width);
    // SAFETY: The scanner allocates one key per grid cell and camera, with these camera
    // strides. Each group owns one cell; pixel reads are clipped to the supplied image
    // geometry.
    unsafe {
        fast_cell_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static(g.cells_x as u32, g.cells_y as u32, cameras as u32),
            CubeDim::new_1d(UNITS as u32),
            BufferArg::from_raw_parts(frame.0.clone(), frame.1),
            BufferArg::from_raw_parts(best.0.clone(), best.1),
            g.width,
            g.height,
            g.x_start,
            g.y_start,
            g.cells_x,
            g.threshold,
            g.safe_radius,
            g.centre_x,
            g.centre_y,
            frame_base,
            frame_stride,
            key_stride,
            filtered_end,
            g.cell,
            packed_u8,
            use_block_filter,
        );
    }
}
