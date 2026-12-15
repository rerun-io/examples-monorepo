//! Pyramid level dimensions and reflect-101 border indexing.

/// Geometry only. For N reductions the smallest source is level N-1.
pub const fn pyramid_level_fits(width: usize, height: usize, levels: usize) -> bool {
    if levels == 0 {
        return true;
    }
    if levels >= usize::BITS as usize {
        return false;
    }
    let shift = levels - 1;
    (width >> shift >= 3) & (height >> shift >= 3)
}

/// Raw tile row is the signed source coordinate plus two. After low
/// reflection only the tap exactly at h can cross the upper edge.
#[allow(clippy::manual_abs_diff, clippy::implicit_saturating_sub)]
pub const fn reflect101_composed(raw: usize, h: usize) -> usize {
    let x = if raw < 2 { 2 - raw } else { raw - 2 };
    if x < h {
        x
    } else if h >= 2 {
        h - 2
    } else {
        0
    }
}

/// Single high reflection for h >= 3 and x <= 2*(h-1).
pub const fn reflect101_high(x: usize, h: usize) -> usize {
    if x < h {
        x
    } else if h >= 2 && x - h <= h - 2 {
        h - 2 - (x - h)
    } else {
        0
    }
}

/// Distance from the lower edge without a signed intermediate.
#[allow(clippy::manual_abs_diff)]
pub const fn reflect101_low(twice: usize, k: usize) -> usize {
    if twice >= k {
        twice - k
    } else {
        k - twice
    }
}
