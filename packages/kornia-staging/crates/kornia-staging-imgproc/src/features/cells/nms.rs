//! Scalar 3x3 non-maximum suppression and 16-lane horizontal filtering.

/// Strict maximum after replacing out-of-cell neighbors with zero.
#[allow(clippy::too_many_arguments)]
pub const fn nms_3x3_strict(
    c: u32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    n4: u32,
    n5: u32,
    n6: u32,
    n7: u32,
) -> bool {
    (c > n0) & (c > n1) & (c > n2) & (c > n3) & (c > n4) & (c > n5) & (c > n6) & (c > n7)
}

/// Horizontal suppression within a complete block. Lane is relative to the FAST border.
pub const fn kept_score_lane(
    score: u32,
    left: u32,
    right: u32,
    lane: u32,
    use_filter: bool,
    in_filtered: bool,
) -> u32 {
    let keep = !(use_filter & in_filtered)
        | (((lane == 0) | (score > left)) & ((lane == 15) | (score > right)));
    if keep {
        score
    } else {
        0
    }
}
