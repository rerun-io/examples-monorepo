//! Packed cell-winner key encoding and two-tier score dominance.

/// Encode 12-bit coordinates and a positive byte score for minimum reduction.
pub const fn pack_cell_key(x: u32, y: u32, score: u32) -> u32 {
    (255 - score) * 16_777_216 + y * 4096 + x
}

/// Column of a packed cell key.
pub const fn unpack_cell_key_x(key: u32) -> u32 {
    key & 4095
}

/// Row of a packed cell key.
pub const fn unpack_cell_key_y(key: u32) -> u32 {
    (key >> 12u32) & 4095
}

/// Raw contrast of a packed cell key.
pub const fn unpack_cell_key_score(key: u32) -> u32 {
    255 - (key >> 24u32)
}

/// Whether the two scores lie on opposite sides of the first-pass cutoff.
pub const fn two_tier_dominance(hi_score: u32, lo_score: u32, cutoff: u32) -> bool {
    (hi_score > cutoff) & (lo_score <= cutoff)
}
