//! Packed cell-winner key encoding shared with the device cell-selection layout.

use super::grid::{KEY_FIELD_MASK, KEY_ROW_SHIFT, KEY_SCORE_SHIFT};

/// Encode 12-bit coordinates and a positive byte score for minimum reduction.
pub const fn pack_cell_key(x: u32, y: u32, score: u32) -> u32 {
    ((255 - score) << KEY_SCORE_SHIFT) | (y << KEY_ROW_SHIFT) | x
}

/// Column of a packed cell key.
pub const fn unpack_cell_key_x(key: u32) -> u32 {
    key & KEY_FIELD_MASK
}

/// Row of a packed cell key.
pub const fn unpack_cell_key_y(key: u32) -> u32 {
    (key >> KEY_ROW_SHIFT) & KEY_FIELD_MASK
}

/// Raw contrast of a packed cell key.
pub const fn unpack_cell_key_score(key: u32) -> u32 {
    255 - (key >> KEY_SCORE_SHIFT)
}
