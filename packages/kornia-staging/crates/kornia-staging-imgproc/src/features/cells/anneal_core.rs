//! Scalar contracts for the FAST cell kernels. Scores here are raw contrasts,
//! before conversion to an OpenCV corner response.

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

/// A nine-sample arc intersects both diameters. Both hits need the same polarity.
pub const fn fast9_cardinal_prefilter(
    center: u8,
    right: u8,
    down: u8,
    left: u8,
    up: u8,
    threshold: u8,
) -> bool {
    let c = center as u32;
    let t = threshold as u32;
    let bright = (((right as u32) > c + t) | ((left as u32) > c + t))
        & (((down as u32) > c + t) | ((up as u32) > c + t));
    let dark = ((c > right as u32 + t) | (c > left as u32 + t))
        & ((c > down as u32 + t) | (c > up as u32 + t));
    bright | dark
}

const fn lower(a: u8, b: u8) -> u8 {
    if a > b {
        b
    } else {
        a
    }
}
const fn higher(a: u8, b: u8) -> u8 {
    if a > b {
        a
    } else {
        b
    }
}
#[allow(clippy::implicit_saturating_sub)]
const fn excess(a: u8, b: u8) -> u8 {
    if a > b {
        a - b
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
const fn lower_nine(p0: u8, p1: u8, p2: u8, p3: u8, p4: u8, p5: u8, p6: u8, p7: u8, p8: u8) -> u8 {
    lower(
        lower(lower(p0, p1), lower(p2, p3)),
        lower(lower(p4, p5), lower(p6, lower(p7, p8))),
    )
}

#[allow(clippy::too_many_arguments)]
const fn higher_nine(p0: u8, p1: u8, p2: u8, p3: u8, p4: u8, p5: u8, p6: u8, p7: u8, p8: u8) -> u8 {
    higher(
        higher(higher(p0, p1), higher(p2, p3)),
        higher(higher(p4, p5), higher(p6, higher(p7, p8))),
    )
}

// The weakest bright sample is the minimum intensity. The weakest dark
// sample is the maximum. Clamp negative contrast to zero in both cases.
#[allow(clippy::too_many_arguments)]
const fn arc(
    center: u8,
    p0: u8,
    p1: u8,
    p2: u8,
    p3: u8,
    p4: u8,
    p5: u8,
    p6: u8,
    p7: u8,
    p8: u8,
) -> u8 {
    let low = lower_nine(p0, p1, p2, p3, p4, p5, p6, p7, p8);
    let high = higher_nine(p0, p1, p2, p3, p4, p5, p6, p7, p8);
    higher(excess(low, center), excess(center, high))
}

#[allow(clippy::too_many_arguments)]
const fn four_arcs(
    center: u8,
    p0: u8,
    p1: u8,
    p2: u8,
    p3: u8,
    p4: u8,
    p5: u8,
    p6: u8,
    p7: u8,
    p8: u8,
    p9: u8,
    p10: u8,
    p11: u8,
) -> u8 {
    higher(
        higher(
            arc(center, p0, p1, p2, p3, p4, p5, p6, p7, p8),
            arc(center, p1, p2, p3, p4, p5, p6, p7, p8, p9),
        ),
        higher(
            arc(center, p2, p3, p4, p5, p6, p7, p8, p9, p10),
            arc(center, p3, p4, p5, p6, p7, p8, p9, p10, p11),
        ),
    )
}

/// Maximum raw contrast of any cyclic FAST-9 arc above the threshold.
/// Start at the right cardinal and advance clockwise in image coordinates.
#[allow(clippy::too_many_arguments)]
pub const fn fast9_score_scalar(
    center: u8,
    p0: u8,
    p1: u8,
    p2: u8,
    p3: u8,
    p4: u8,
    p5: u8,
    p6: u8,
    p7: u8,
    p8: u8,
    p9: u8,
    p10: u8,
    p11: u8,
    p12: u8,
    p13: u8,
    p14: u8,
    p15: u8,
    threshold: u8,
) -> u8 {
    let best = higher(
        higher(
            four_arcs(center, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11),
            four_arcs(center, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15),
        ),
        higher(
            four_arcs(center, p8, p9, p10, p11, p12, p13, p14, p15, p0, p1, p2, p3),
            four_arcs(center, p12, p13, p14, p15, p0, p1, p2, p3, p4, p5, p6, p7),
        ),
    );
    if best > threshold {
        best
    } else {
        0
    }
}
