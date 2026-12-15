//! Feature extraction and decoding.

/// Log-quadratic heatmap peak decoding.
mod heatmap;
pub use heatmap::{argmax_first, decode_peak_2d, refine_peak_log_quadratic};

/// 256-bit descriptors, Hamming distance and mutual matching.
mod hamming;
pub use hamming::{match_mutual, Descriptor256, MatchConfig};

mod cells;
pub use cells::{
    cell_select, detect_keypoints_with_cells, detect_prepared_keypoints_with_cells,
    opencv_corner_score, threshold_rungs, BandRequest, CellGrid, CellGridError, CellMasks,
    CellSelect, CenteredCellConfig, CenteredCellError, CenteredCellKeypoints, CornerScan,
    CpuCornerScan, DetectorScratch, FastCorner, MaskRect, Occupancy, SelectionStatus,
    EDGE_THRESHOLD, FAST_BORDER, LOWEST_THRESHOLD_RUNG, MAX_CELLS,
};

/// Shared CPU/device implementation contract.
#[doc(hidden)]
pub mod backend {
    pub use super::cells::{
        block_filter_end, decode_cell_key,
        fast::{fast9_cardinal_prefilter, fast9_score_scalar},
        geometry::{
            cell_grid_cells, cell_grid_x_start, cell_pixel_in_bounds, fast_cell_score_buf_rows,
            fast_cell_score_slot, fast_cell_strip_rows,
        },
        keys::{
            pack_cell_key, two_tier_dominance, unpack_cell_key_score, unpack_cell_key_x,
            unpack_cell_key_y,
        },
        nms::{kept_score_lane, nms_3x3_strict},
        BandCache, CELL_KEY_LIMIT, FAST_FILTER_LANES, FAST_PASS1_THRESHOLD, FAST_RING_COLUMN,
        FAST_RING_ROW, KEY_FIELD_MASK, KEY_ROW_SHIFT, KEY_SCORE_SHIFT, NO_CELL_WINNER,
    };
}
