//! CPU band scans, candidate caching, and host suppression.
use super::{
    decode_cell_key, fast, keys, nms, BandRequest, CellSelect, CenteredCellError, CornerScan,
    FastCorner, Occupancy, SelectionStatus, EDGE_THRESHOLD, NO_CELL_WINNER,
};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::{fast_detect_rect_u8, Rect as KorniaRect};

/// Radius of the FAST sampling ring and excluded image border.
pub const FAST_BORDER: usize = 3;

/// kornia's Bresenham ring: ring point `k` sits `FAST_RING_ROW[k]` rows and
/// [`FAST_RING_COLUMN`]`[k]` columns from the centre.
pub const FAST_RING_ROW: [i32; 16] = [0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1];
/// The column half of [`FAST_RING_ROW`]'s ring.
pub const FAST_RING_COLUMN: [i32; 16] = [3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3];

/// Lanes in one block of kornia's in-block local-maximum filter.
pub const FAST_FILTER_LANES: usize = 16;

/// The width at which kornia turns that filter on.
const FAST_FILTER_WIDTH: usize = 800;

/// End column and active flag of kornia's 16-lane in-block local-maximum filter.
// Must stay in sync with kornia-imgproc `features/fast.rs` (SIMD only, width >= 800).
pub fn block_filter_end(width: usize) -> (usize, bool) {
    let blocks: usize = width.saturating_sub(2 * FAST_BORDER) / FAST_FILTER_LANES;
    (
        FAST_BORDER + blocks * FAST_FILTER_LANES,
        width >= FAST_FILTER_WIDTH && kornia_uses_simd(),
    )
}

fn kornia_uses_simd() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::env::var("KORNIA_FAST_NEON").map_or(true, |value| value != "0")
    }
    #[cfg(target_arch = "x86_64")]
    {
        kornia_imgproc::simd::cpu_features().has_avx2
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

/// `cv::FAST`'s default segment length, `FastFeatureDetector::TYPE_9_16`.
const FAST_ARC_LENGTH: usize = 9;

/// Per-(rung, cell-row) cache of full-width FAST candidates.
// Whole-width scans are required so kornia's `width >= 800` block filter aligns to the left margin.
#[derive(Debug, Default)]
pub struct BandCache {
    slots: Vec<Vec<Option<Vec<FastCorner>>>>,
}

impl BandCache {
    /// Drop every band, keeping the two outer allocations.
    pub fn clear(&mut self) {
        for rows in &mut self.slots {
            for slot in rows.iter_mut() {
                *slot = None;
            }
        }
    }

    /// Bands currently held, for `Debug`.
    pub fn len(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Whether no band is cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the cached band at `(row, rung)`, populating it via `scan` on miss.
    pub fn get_or_insert_with(
        &mut self,
        row: usize,
        rung: usize,
        scan: impl FnOnce() -> Vec<FastCorner>,
    ) -> &[FastCorner] {
        if self.slots.len() <= rung {
            self.slots.resize_with(rung + 1, Vec::new);
        }
        let rows: &mut Vec<Option<Vec<FastCorner>>> = &mut self.slots[rung];
        if rows.len() <= row {
            rows.resize_with(row + 1, || None);
        }
        rows[row].get_or_insert_with(scan)
    }
}

/// High-threshold first-pass cutoff: any valid local max with score above this
/// strictly dominates every pixel at or below it in 3x3 NMS and cell-key order.
pub const FAST_PASS1_THRESHOLD: u8 = 32;

struct TileScan<'a> {
    size: [usize; 2],
    select: &'a CellSelect,
    filter_end: usize,
    simd: bool,
    lanes: usize,
}

#[derive(Default)]
struct Tile {
    pixels: Vec<u8>,
    raw: Vec<u8>,
    scores: Vec<u8>,
    candidates: Vec<usize>,
    masks: Vec<u32>,
}

// A nine-sample arc hits both a vertical and a horizontal cardinal.
// For starts 2i and 2i+1 the middle eight samples coincide. Reduce
// overlapping pairs once, then choose the better of the two endpoints.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! score_blocks {
    ($pixels:ident,$stride:ident,$out:ident,$threshold:ident,$lanes:literal,$load:ident,$store:ident,$min:ident,$max:ident,$sub:ident,$splat:ident,$empty:ident,$masks:ident,$mask:ident) => {{
        let t = $splat($threshold as _);
        for (i, dst) in $out.chunks_exact_mut($lanes).enumerate() {
            let base = $pixels.as_ptr().add(i * $lanes);
            let center = $load(base.add(3 * $stride + 3).cast());
            let ring = |k: usize| {
                $load(
                    base.add(
                        (3 + FAST_RING_ROW[k]) as usize * $stride
                            + (3 + FAST_RING_COLUMN[k]) as usize,
                    )
                    .cast(),
                )
            };
            let bright = $min($max(ring(0), ring(8)), $max(ring(4), ring(12)));
            let dark = $max($min(ring(0), ring(8)), $min(ring(4), ring(12)));
            if $empty($sub($max($sub(bright, center), $sub(center, dark)), t)) {
                dst.fill(0);
                $masks[i] = 0;
                continue;
            }
            macro_rules! arcs {
                ($inner:ident,$outer:ident) => {{
                    let pairs: [_; 8] =
                        std::array::from_fn(|j| $inner(ring(2 * j + 1), ring((2 * j + 2) % 16)));
                    let quads: [_; 8] =
                        std::array::from_fn(|j| $inner(pairs[j], pairs[(j + 1) % 8]));
                    let arc = |j: usize| {
                        $inner(
                            $inner(quads[j], quads[(j + 2) % 8]),
                            $outer(ring(2 * j), ring((2 * j + 9) % 16)),
                        )
                    };
                    let pair = |j: usize| $outer(arc(j), arc(j + 1));
                    $outer($outer(pair(0), pair(2)), $outer(pair(4), pair(6)))
                }};
            }
            let score = $max(
                $sub(arcs!($min, $max), center),
                $sub(center, arcs!($max, $min)),
            );
            $masks[i] = $mask(score, t);
            $store(dst.as_mut_ptr().cast(), score);
        }
    }};
}

/// Score one padded FAST-9 row into `out` and per-block pass bitmasks `masks` using AVX2.
///
/// # Safety
/// - The CPU must support AVX2.
/// - `stride >= out.len() + 6`, `pixels` covers 7 rows (`pixels.len() >= 6 * stride + out.len() + 6`),
///   and `masks.len() >= out.len().div_ceil(32)`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn avx_row(pixels: &[u8], stride: usize, out: &mut [u8], threshold: u8, masks: &mut [u32]) {
    use core::arch::x86_64::*;
    debug_assert!(stride >= out.len() + 6);
    debug_assert!(pixels.len() >= 6 * stride + out.len() + 6);
    debug_assert!(masks.len() >= out.len().div_ceil(32));
    let mask = |v, t| {
        !_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_subs_epu8(v, t),
            _mm256_setzero_si256(),
        )) as u32
    };
    let empty = |v| _mm256_testz_si256(v, v) != 0;
    // SAFETY: caller dispatches AVX2 and provides seven rows of stride
    // out.len()+6. All loads include at most six extra horizontal pixels.
    unsafe {
        score_blocks!(
            pixels,
            stride,
            out,
            threshold,
            32,
            _mm256_loadu_si256,
            _mm256_storeu_si256,
            _mm256_min_epu8,
            _mm256_max_epu8,
            _mm256_subs_epu8,
            _mm256_set1_epi8,
            empty,
            masks,
            mask
        );
    }
}

/// Score one padded FAST-9 row into `out` and per-block pass bitmasks `masks` using NEON.
///
/// # Safety
/// - The CPU must support NEON.
/// - `stride >= out.len() + 6`, `pixels` covers 7 rows (`pixels.len() >= 6 * stride + out.len() + 6`),
///   and `masks.len() >= out.len().div_ceil(16)`.
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn neon_row(pixels: &[u8], stride: usize, out: &mut [u8], threshold: u8, masks: &mut [u32]) {
    use core::arch::aarch64::*;
    debug_assert!(stride >= out.len() + 6);
    debug_assert!(pixels.len() >= 6 * stride + out.len() + 6);
    debug_assert!(masks.len() >= out.len().div_ceil(16));
    // SAFETY: NEON is baseline, and the seven padded rows each contain
    // out.len()+6 bytes, including both ring margins.
    unsafe {
        let bits = vld1q_u8([1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let mask = |v, t| {
            let passed = vandq_u8(vcgtq_u8(v, t), bits);
            // Collapse each group of eight disjoint bits into one byte.
            let pairs = vpadd_u8(vget_low_u8(passed), vget_high_u8(passed));
            let quads = vpadd_u8(pairs, pairs);
            let bytes = vpadd_u8(quads, quads);
            u32::from(vget_lane_u16::<0>(vreinterpret_u16_u8(bytes)).to_le())
        };
        let empty = |v| vmaxvq_u8(v) == 0;
        score_blocks!(
            pixels, stride, out, threshold, 16, vld1q_u8, vst1q_u8, vminq_u8, vmaxq_u8, vqsubq_u8,
            vdupq_n_u8, empty, masks, mask
        );
    }
}

fn scalar_row(pixels: &[u8], stride: usize, out: &mut [u8], threshold: u8, masks: &mut [u32]) {
    masks.fill(0);
    for (x, dst) in out.iter_mut().enumerate() {
        let c = pixels[3 * stride + 3 + x];
        let ring = |k: usize| {
            pixels
                [(3 + FAST_RING_ROW[k]) as usize * stride + x + (3 + FAST_RING_COLUMN[k]) as usize]
        };
        *dst = 0;
        if !fast::fast9_cardinal_prefilter(c, ring(0), ring(4), ring(8), ring(12), threshold) {
            continue;
        }
        *dst = fast::fast9_score_scalar(
            c,
            ring(0),
            ring(1),
            ring(2),
            ring(3),
            ring(4),
            ring(5),
            ring(6),
            ring(7),
            ring(8),
            ring(9),
            ring(10),
            ring(11),
            ring(12),
            ring(13),
            ring(14),
            ring(15),
            threshold,
        );
        if *dst != 0 {
            masks[x / 32] |= 1 << (x % 32);
        }
    }
}

impl Tile {
    #[allow(unsafe_code)]
    fn winner(&mut self, origin: [usize; 2], scan: &TileScan<'_>, threshold: u8) -> u32 {
        let [width, height] = scan.size;
        let [x, y] = origin;
        let n = scan.select.grid.cell - 6;
        let stride = self.raw.len() + 6;
        let pitch = n + 2;
        for &i in &self.candidates {
            self.scores[i] = 0;
        }
        self.candidates.clear();
        let lanes = scan.lanes;
        for row in 0..n {
            let pixels = &self.pixels[row * stride..][..7 * stride];
            let raw = &mut self.raw;
            if scan.simd {
                // SAFETY: runtime feature check, seven rows, each raw.len()+6
                // bytes wide. The padded output is a multiple of 32.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    avx_row(pixels, stride, raw, threshold, &mut self.masks);
                }
                #[cfg(target_arch = "aarch64")]
                // SAFETY: same padded input and output as the AVX2 path.
                unsafe {
                    neon_row(pixels, stride, raw, threshold, &mut self.masks);
                }
            } else {
                scalar_row(pixels, stride, raw, threshold, &mut self.masks);
            }
            let start = (row + 1) * pitch + 1;
            for (block, &bits) in self.masks.iter().enumerate() {
                let mut mask = bits;
                while mask != 0 {
                    let offset = block * lanes + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if offset == 0 || offset > n {
                        continue;
                    }
                    let col = offset - 1;
                    let s = raw[offset];
                    let px = x + col + 3;
                    if px < scan.filter_end {
                        let lane = (px - 3) % 16;
                        if nms::kept_score_lane(
                            s.into(),
                            raw[col].into(),
                            raw[col + 2].into(),
                            lane as u32,
                        ) == 0
                        {
                            continue;
                        }
                    }
                    self.scores[start + col] = s;
                    self.candidates.push(start + col);
                }
            }
        }
        let mut best = threshold;
        let mut winner = NO_CELL_WINNER;
        let scores = &self.scores;
        for &i in &self.candidates {
            let s = scores[i];
            if s <= best {
                continue;
            }
            let (above, below) = (i - pitch, i + pitch);
            if !nms::nms_3x3_strict(
                s.into(),
                scores[above - 1].into(),
                scores[above].into(),
                scores[above + 1].into(),
                scores[i - 1].into(),
                scores[i + 1].into(),
                scores[below - 1].into(),
                scores[below].into(),
                scores[below + 1].into(),
            ) {
                continue;
            }
            let column = x + i % pitch + 2;
            let row = y + i / pitch + 2;
            let (px, py) = (column as f32, row as f32);
            if px < EDGE_THRESHOLD
                || py < EDGE_THRESHOLD
                || px >= width as f32 - EDGE_THRESHOLD - 1.
                || py >= height as f32 - EDGE_THRESHOLD - 1.
            {
                continue;
            }
            let dx = px - (width / 2) as f32;
            let dy = py - (height / 2) as f32;
            if scan.select.safe_radius != 0.
                && (dx * dx + dy * dy).sqrt() >= scan.select.safe_radius
            {
                continue;
            }
            best = s;
            winner = keys::pack_cell_key(column as u32, row as u32, s.into());
        }
        winner
    }
}

/// CPU FAST scanner with reusable tile storage and a cached band fallback.
pub struct CpuCornerScan {
    gray: Option<Image<u8, 1>>,
    bands: BandCache,
    tiles: Vec<Tile>,
    select_by_cell: bool,
}

impl Default for CpuCornerScan {
    fn default() -> Self {
        Self::with_cell_selection(true)
    }
}

impl CpuCornerScan {
    /// An empty scanner with the same cell-selection policy.
    pub fn fresh(&self) -> Self {
        Self::with_cell_selection(self.select_by_cell)
    }

    /// A scanner that selects per cell (`true`) or always takes the band walk.
    #[must_use]
    pub fn with_cell_selection(select_by_cell: bool) -> Self {
        Self {
            gray: None,
            bands: BandCache::default(),
            tiles: Vec::new(),
            select_by_cell,
        }
    }

    fn ensure_gray(
        &mut self,
        width: usize,
        height: usize,
    ) -> Result<&mut Image<u8, 1>, CenteredCellError> {
        let fits: bool = self
            .gray
            .as_ref()
            .is_some_and(|gray| gray.width() == width && gray.height() == height);
        if !fits {
            let img = Image::from_size_val(ImageSize { width, height }, 0u8)
                .map_err(|_| CenteredCellError::GrayAllocation { width, height })?;
            self.gray = Some(img);
        }
        self.gray
            .as_mut()
            .ok_or(CenteredCellError::GrayAllocation { width, height })
    }

    fn narrow_u16(&mut self, image: &Image<u16, 1>) -> Result<(), CenteredCellError> {
        let gray = self.ensure_gray(image.width(), image.height())?;
        for (narrowed, wide) in gray.as_slice_mut().iter_mut().zip(image.as_slice()) {
            *narrowed = (*wide >> 8) as u8;
        }
        Ok(())
    }

    fn select_tiles<T: Copy + Sync>(
        &mut self,
        pixels: &[T],
        size: [usize; 2],
        narrow: impl Fn(T) -> u8 + Sync,
        select: &CellSelect,
        eligibility: Option<(&Occupancy<'_>, &[bool])>,
        out: &mut Vec<Option<FastCorner>>,
    ) {
        let [width, height] = size;
        let grid = &select.grid;
        let (cols, rows) = grid.dimensions();
        out.clear();
        out.resize(cols * rows, None);
        let threshold = select.threshold.min(255) as u8;
        let cell = grid.cell;
        if threshold == 255 || cell <= 6 || cell > width.min(height) {
            return;
        }
        let simd = kornia_uses_simd();
        let (end, filter) = block_filter_end(width);
        let filter_end = if filter { end } else { 0 };
        // Centre lanes start at offset one to allow one horizontal filter
        // neighbour on each side. Padding is never eligible for selection.
        let block = if cfg!(target_arch = "aarch64") && simd {
            16
        } else {
            32
        };
        // A 50px cell needs 46 scores including neighbours, or three NEON blocks.
        let lanes = (cell - 4).next_multiple_of(block);
        let stride = lanes + 6;
        // Split only inside the caller's pool. Keep the output in grid order
        // and give each band its own reusable FAST and suppression buffers.
        let bands = if out.len() >= 32 {
            crate::caller_pool_threads().map_or(1, |threads| (2 * threads).min(rows))
        } else {
            1
        };
        let chunk = out.len().div_ceil(bands).max(1);
        self.tiles.resize_with(bands, Tile::default);
        let tile_scan = TileScan {
            size,
            select,
            filter_end,
            simd,
            lanes: block,
        };
        let score_len = (cell - 4) * (cell - 4);
        let scan = |(band, (tile, slots)): (usize, (&mut Tile, &mut [Option<FastCorner>]))| {
            tile.pixels.resize(cell * stride, 0);
            tile.raw.resize(lanes, 0);
            tile.masks.resize(lanes / block, 0);
            if tile.scores.len() != score_len {
                tile.scores.clear();
                tile.scores.resize(score_len, 0);
                tile.candidates.clear();
            }
            for (i, slot) in slots.iter_mut().enumerate() {
                let idx = band * chunk + i;
                let (row, col) = (idx / cols, idx % cols);
                if eligibility.is_some_and(|(occ, mask)| {
                    mask[idx]
                        || row >= occ.rows
                        || col >= occ.columns
                        || occ.counts[row * occ.columns + col] >= 1
                }) {
                    continue;
                }
                let x = grid.x_start + col * cell;
                let y = grid.y_start + row * cell;
                let copy_w = width.saturating_sub(x).min(cell);
                let copy_h = height.saturating_sub(y).min(cell);
                if copy_w <= 2 * FAST_BORDER || copy_h <= 2 * FAST_BORDER {
                    continue;
                }
                if select.safe_radius != 0. {
                    let dx = (width / 2).abs_diff((width / 2).clamp(x + 3, x + cell - 4)) as f32;
                    let dy = (height / 2).abs_diff((height / 2).clamp(y + 3, y + cell - 4)) as f32;
                    if (dx * dx + dy * dy).sqrt() >= select.safe_radius {
                        continue;
                    }
                }
                let left = usize::from(filter && x > 0);
                let right = usize::from(filter && x + copy_w < width);
                let len = copy_w + left + right;
                // Zero-pad overhanging cells so their out-of-frame rim matches GPU fast_cell.
                if copy_w < cell || copy_h < cell {
                    tile.pixels.fill(0);
                }
                for (src, dst) in pixels[y * width..]
                    .chunks_exact(width)
                    .take(copy_h)
                    .zip(tile.pixels.chunks_exact_mut(stride))
                {
                    let src = &src[x - left..][..len];
                    for (d, &s) in dst[1 - left..][..len].iter_mut().zip(src) {
                        *d = narrow(s);
                    }
                }
                // Lower scores cannot suppress a survivor of the high pass.
                let cutoff = threshold.max(FAST_PASS1_THRESHOLD);
                let mut key = tile.winner([x, y], &tile_scan, cutoff);
                // `winner()` starts at `best = cutoff`, so a non-sentinel key is already > cutoff.
                if threshold < cutoff && key == NO_CELL_WINNER {
                    key = tile.winner([x, y], &tile_scan, threshold);
                }
                *slot = decode_cell_key(key);
            }
        };
        if bands > 1 {
            use rayon::prelude::*;
            self.tiles
                .par_iter_mut()
                .zip(out.par_chunks_mut(chunk))
                .enumerate()
                .for_each(scan);
        } else {
            self.tiles
                .iter_mut()
                .zip(out.chunks_mut(chunk))
                .enumerate()
                .for_each(scan);
        }
    }

    /// Select one corner per eligible cell directly from packed 8-bit grayscale pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn select_cells_u8(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        select: &CellSelect,
        eligibility: Option<(&Occupancy<'_>, &[bool])>,
        out: &mut Vec<Option<FastCorner>>,
    ) -> Result<SelectionStatus, CenteredCellError> {
        if !self.select_by_cell || !select.supports(width, height) || pixels.len() < width * height
        {
            return Ok(SelectionStatus::Unsupported);
        }
        self.select_tiles(pixels, [width, height], |v| v, select, eligibility, out);
        Ok(SelectionStatus::Selected)
    }
}

/// `kornia_image::Image` is not `Debug`, so the geometry is what this prints.
impl std::fmt::Debug for CpuCornerScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuCornerScan")
            .field("gray_size", &self.gray.as_ref().map(Image::size))
            .field("bands", &self.bands.len())
            .field("tiles", &self.tiles.len())
            .field("select_by_cell", &self.select_by_cell)
            .finish()
    }
}

impl CornerScan for CpuCornerScan {
    type Error = CenteredCellError;
    fn fork(&self) -> Option<Box<dyn CornerScan<Error = CenteredCellError>>> {
        Some(Box::new(self.fresh()))
    }

    fn select_cells(
        &mut self,
        _camera: usize,
        image: &Image<u16, 1>,
        select: &CellSelect,
        eligibility: Option<(&Occupancy<'_>, &[bool])>,
        out: &mut Vec<Option<FastCorner>>,
    ) -> Result<SelectionStatus, CenteredCellError> {
        if !self.select_by_cell || !select.supports(image.width(), image.height()) {
            return Ok(SelectionStatus::Unsupported);
        }
        self.select_tiles(
            image.as_slice(),
            [image.width(), image.height()],
            |v| (v >> 8) as u8,
            select,
            eligibility,
            out,
        );
        Ok(SelectionStatus::Selected)
    }

    fn scan(&mut self, _camera: usize, image: &Image<u16, 1>) -> Result<(), CenteredCellError> {
        self.bands.clear();
        self.narrow_u16(image)
    }

    fn band(&mut self, request: BandRequest) -> Result<&[FastCorner], CenteredCellError> {
        let Some(gray) = self.gray.as_ref() else {
            return Err(CenteredCellError::NotScanned);
        };
        let width: usize = gray.width();
        Ok(self
            .bands
            .get_or_insert_with(request.row, request.rung, || {
                fast_detect_rect_u8(
                    gray,
                    KorniaRect {
                        x: 0,
                        y: request.y,
                        w: width,
                        h: request.rows,
                    },
                    request.threshold as f32,
                    FAST_ARC_LENGTH,
                    FAST_BORDER,
                )
                .into_iter()
                .map(|corner| FastCorner {
                    xy: corner.xy,
                    response: opencv_corner_score(corner.response),
                })
                .collect()
            }))
    }
}

/// Convert normalized kornia FAST scores to OpenCV integer corner scores.
// Kornia reports the first rejecting threshold; OpenCV reports the last accepting one (1 less).
#[inline]
pub fn opencv_corner_score(normalized: f32) -> f32 {
    (normalized * 255.0).round() - 1.0
}

#[test]
fn cutoff_ties_use_row_order_and_a_stronger_late_peak_wins() {
    let select = CellSelect {
        grid: super::CellGrid::new(64, 64, 64).unwrap(),
        threshold: 5,
        safe_radius: 0.,
    };
    let mut pixels = vec![0; 64 * 64];
    // Isolated bright pixels have a FAST score equal to their intensity.
    pixels[24 * 64 + 38] = 32;
    let mut cpu = CpuCornerScan::default();
    let mut winners = Vec::new();
    for (intensity, xy) in [(32, [38., 24.]), (33, [24., 38.])] {
        pixels[38 * 64 + 24] = intensity;
        cpu.select_cells_u8(&pixels, 64, 64, &select, None, &mut winners)
            .unwrap();
        let corner = winners[0].unwrap();
        assert_eq!(corner.xy, xy);
        assert_eq!(corner.response, f32::from(intensity - 1));
    }
}

#[test]
fn default_selector_matches_band_winners() {
    use super::{
        detect_keypoints_with_cells, CellGrid, CellMasks, CenteredCellConfig,
        CenteredCellKeypoints, DetectorScratch,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let height = 150;
    let centered =
        |width, cell, contrast| (width, CellGrid::new(width, height, cell).unwrap(), contrast);
    // Exercise a partial last column and row even on CPU-only targets.
    let overhanging = CellGrid {
        cell: 50,
        x_start: 20,
        x_stop: 170,
        y_start: 10,
        y_stop: 110,
        columns: 4,
        rows: 3,
    };
    for (width, grid, contrast) in [
        centered(799, 50, 255),
        centered(800, 50, 31),
        centered(837, 37, 255),
        centered(801, 15, 63),
        centered(850, 50, 255),
        (200, overhanging, 255),
    ] {
        let mut seed = 73u32;
        let mut pixels = vec![0u8; width * height];
        crate::test_fixtures::lcg_bytes(&mut seed, &mut pixels);
        for px in &mut pixels {
            *px &= contrast;
        }
        let select = CellSelect {
            grid,
            threshold: 5,
            safe_radius: 360.0,
        };
        let mut winners = Vec::new();
        let mut cpu = CpuCornerScan::default();
        assert!(matches!(
            cpu.select_cells_u8(&pixels, width, height, &select, None, &mut winners)
                .unwrap(),
            SelectionStatus::Selected
        ));
        let image = Image::new(
            ImageSize { width, height },
            pixels.iter().map(|&v| u16::from(v) * 257).collect(),
        )
        .unwrap();
        let mut wide = Vec::new();
        pool.install(|| cpu.select_cells(0, &image, &select, None, &mut wide))
            .unwrap();
        let flatten = |v: &[Option<FastCorner>]| {
            grid.cells()
                .filter_map(|(x, y)| v[y * grid.dimensions().0 + x].map(|p| (p.xy, p.response)))
                .collect::<Vec<_>>()
        };
        let mut reference = CenteredCellKeypoints::default();
        let occupancy = Occupancy {
            counts: &vec![0; grid.rows * grid.columns],
            rows: grid.rows,
            columns: grid.columns,
        };
        let config = CenteredCellConfig {
            num_points_cell: 1,
            min_threshold: 5,
            max_threshold: 40,
            safe_radius: select.safe_radius,
        };
        detect_keypoints_with_cells(
            &image,
            0,
            &grid,
            &occupancy,
            &config,
            &CellMasks::default(),
            usize::MAX,
            &mut DetectorScratch::with_scanner(Box::new(CpuCornerScan::with_cell_selection(false))),
            &mut reference,
        )
        .unwrap();
        let expected = reference
            .corners
            .into_iter()
            .zip(reference.responses)
            .collect::<Vec<_>>();
        assert_eq!(flatten(&winners), expected);
        assert_eq!(flatten(&wide), expected);
    }
}

#[test]
fn scalar_fallback_matches_rectangle_candidates() {
    let width = 70;
    let mut state = 17u32;
    let mut buf = vec![0u8; width * 37];
    crate::test_fixtures::lcg_bytes(&mut state, &mut buf);
    let image = Image::new(ImageSize { width, height: 37 }, buf).unwrap();
    for threshold in [1, 5, 32, 40, 127, 254] {
        let expected = fast_detect_rect_u8(
            &image,
            KorniaRect {
                x: 0,
                y: 3,
                w: width,
                h: 31,
            },
            threshold as f32,
            9,
            3,
        );
        let mut actual = Vec::new();
        for row in 0..31 {
            let mut scores = [0; 64];
            let mut masks = [0; 2];
            scalar_row(
                &image.as_slice()[row * width..],
                width,
                &mut scores,
                threshold,
                &mut masks,
            );
            for (i, &score) in scores.iter().enumerate() {
                if masks[i / 32] & (1 << (i % 32)) != 0 {
                    actual.push(([(i + 3) as f32, (row + 3) as f32], f32::from(score) - 1.));
                }
            }
        }
        assert_eq!(
            actual,
            expected
                .iter()
                .map(|corner| (corner.xy, opencv_corner_score(corner.response)))
                .collect::<Vec<_>>()
        );
    }
}
