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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_key_order_and_decode() {
        let mut previous = None;
        for score in [255, 254, 33, 32, 1, 0] {
            for y in [0, 4095] {
                for x in [0, 4095] {
                    let key = pack_cell_key(x, y, score);
                    assert_eq!(unpack_cell_key_x(key), x);
                    assert_eq!(unpack_cell_key_y(key), y);
                    assert_eq!(unpack_cell_key_score(key), score);
                    assert!(previous.is_none_or(|k| k < key));
                    previous = Some(key);
                    let sentinel = (x, y, score) == (4095, 4095, 0);
                    assert_eq!(super::super::decode_cell_key(key).is_none(), sentinel);
                }
            }
        }
        assert_eq!(pack_cell_key(2, 1, 254), 0x0100_1002);
    }
}
