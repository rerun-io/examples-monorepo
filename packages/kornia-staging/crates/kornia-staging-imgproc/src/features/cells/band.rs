//! CPU band scans, candidate caching, and host suppression.
use super::{
    BandRequest, CellSelect, CenteredCellError, CornerScan, FastCorner, Occupancy, SelectionStatus,
    EDGE_THRESHOLD,
};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::{
    fast_detect_cells_u8_into, fast_detect_rect_u8, CellDetectConfig, CellDetectScratch,
    CellKeypoint, Rect as KorniaRect,
};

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

/// CPU FAST scanner with a reusable narrowed frame and cached row bands.
pub struct CpuCornerScan {
    gray: Option<Image<u8, 1>>,
    width: usize,
    height: usize,
    bands: BandCache,
    cell_cfg: CellDetectConfig,
    cell_occ: Vec<bool>,
    cell_scratch: CellDetectScratch,
    cell_kps: Vec<CellKeypoint>,
    select_by_cell: bool,
}

impl Default for CpuCornerScan {
    fn default() -> Self {
        Self::with_cell_selection(cfg!(target_arch = "aarch64") && kornia_uses_simd())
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
            width: 0,
            height: 0,
            bands: BandCache::default(),
            cell_cfg: CellDetectConfig::default(),
            cell_occ: Vec::new(),
            cell_scratch: CellDetectScratch::default(),
            cell_kps: Vec::new(),
            select_by_cell,
        }
    }

    fn ensure_gray(
        &mut self,
        width: usize,
        height: usize,
    ) -> Result<&mut Image<u8, 1>, CenteredCellError> {
        self.width = width;
        self.height = height;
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

    fn select_from_gray(
        &mut self,
        select: &CellSelect,
        eligibility: Option<(&Occupancy<'_>, &[bool])>,
        out: &mut Vec<Option<FastCorner>>,
    ) {
        let grid = &select.grid;
        let (cells_x, cells_y) = grid.dimensions();
        let total = cells_x * cells_y;
        out.clear();
        out.resize(total, None);
        // Kornia clamps its threshold to u8. A threshold of 255 admits nothing.
        let threshold = select.threshold.clamp(0, 255) as u8;
        if threshold == 255 || grid.cell <= 2 * FAST_BORDER {
            return;
        }
        let Some(gray) = self.gray.as_ref() else {
            return;
        };
        self.cell_occ.clear();
        self.cell_occ.resize(total, false);
        if let Some((occupancy, masked)) = eligibility {
            for row in 0..cells_y {
                for col in 0..cells_x {
                    let idx = row * cells_x + col;
                    self.cell_occ[idx] = masked[idx]
                        || row >= occupancy.rows
                        || col >= occupancy.columns
                        || occupancy.counts[row * occupancy.columns + col] >= 1;
                }
            }
        }
        self.cell_cfg.cell_size = grid.cell;
        self.cell_cfg.threshold_cascade.clear();
        self.cell_cfg.threshold_cascade.push(f32::from(threshold));
        self.cell_cfg.target_per_cell = usize::MAX;
        self.cell_cfg.arc_length = FAST_ARC_LENGTH;
        self.cell_cfg.border = FAST_BORDER;

        let roi = KorniaRect {
            x: grid.x_start,
            y: grid.y_start,
            w: cells_x * grid.cell,
            h: cells_y * grid.cell,
        };
        fast_detect_cells_u8_into(
            gray,
            roi,
            &self.cell_cfg,
            Some(&self.cell_occ),
            FAST_BORDER,
            true,
            &mut self.cell_scratch,
            &mut self.cell_kps,
        );

        let (width, height) = (self.width, self.height);
        let safe_radius_sq = select.safe_radius * select.safe_radius;
        let (half_w, half_h) = ((width / 2) as f32, (height / 2) as f32);
        let (max_x, max_y) = (
            width as f32 - EDGE_THRESHOLD - 1.0,
            height as f32 - EDGE_THRESHOLD - 1.0,
        );
        for kp in &self.cell_kps {
            let [x, y] = kp.xy;
            if !(EDGE_THRESHOLD <= x && x < max_x && EDGE_THRESHOLD <= y && y < max_y) {
                continue;
            }
            if select.safe_radius != 0.0 {
                let (dx, dy) = (x - half_w, y - half_h);
                let d2 = dx * dx + dy * dy;
                // Keep exact sqrt parity with d2.sqrt() >= select.safe_radius.
                if d2 >= safe_radius_sq && d2.sqrt() >= select.safe_radius {
                    continue;
                }
            }
            let response = opencv_corner_score(kp.response);
            if response <= 0.0 {
                continue;
            }
            let slot = &mut out[kp.cell_id as usize];
            // Strict `>` preserves row-major `(y, x)` scan-order tie breaking.
            if slot.is_none_or(|best| response > best.response) {
                *slot = Some(FastCorner {
                    xy: kp.xy,
                    response,
                });
            }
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
        let gray = self.ensure_gray(width, height)?;
        gray.as_slice_mut()
            .copy_from_slice(&pixels[..width * height]);
        self.select_from_gray(select, eligibility, out);
        Ok(SelectionStatus::Selected)
    }
}

/// `kornia_image::Image` is not `Debug`, so the geometry is what this prints.
impl std::fmt::Debug for CpuCornerScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuCornerScan")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("bands", &self.bands.len())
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
        self.narrow_u16(image)?;
        self.select_from_gray(select, eligibility, out);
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
        let width: usize = self.width;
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

// OpenCV `cv::FAST` NMS: survives iff strictly greater than all 8 neighbours (ties both die).
pub(super) fn suppress_non_maxima(
    corners: &mut Vec<FastCorner>,
    scores: &mut Vec<f32>,
    keep: &mut Vec<bool>,
    origin_x: usize,
    origin_y: usize,
    side: usize,
) {
    if scores.len() < side * side {
        scores.resize(side * side, 0.0);
    }
    let local = |corner: &FastCorner| -> (usize, usize) {
        (
            corner.xy[0] as usize - origin_x,
            corner.xy[1] as usize - origin_y,
        )
    };

    for corner in corners.iter() {
        let (lx, ly) = local(corner);
        scores[ly * side + lx] = corner.response;
    }

    keep.clear();
    keep.reserve(corners.len());
    for corner in corners.iter() {
        let (lx, ly) = local(corner);
        let score: f32 = corner.response;
        let mut peak: bool = true;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx: i32 = lx as i32 + dx;
                let ny: i32 = ly as i32 + dy;
                let neighbour: f32 = if nx < 0 || ny < 0 || nx >= side as i32 || ny >= side as i32 {
                    0.0
                } else {
                    scores[ny as usize * side + nx as usize]
                };
                peak &= score > neighbour;
            }
        }
        keep.push(peak);
    }

    for corner in corners.iter() {
        let (lx, ly) = local(corner);
        scores[ly * side + lx] = 0.0;
    }

    let mut index: usize = 0;
    corners.retain(|_| {
        let survives: bool = keep[index];
        index += 1;
        survives
    });
}
