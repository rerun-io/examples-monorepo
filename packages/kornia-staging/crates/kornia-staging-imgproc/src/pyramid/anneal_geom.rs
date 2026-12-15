//! Scalar reference contracts for CPU and device indexing. The Anneal request
//! captures this file alone. Device dispatch and allocation are separate checks.

/// Number of complete cells (excludes the occupancy sentinel).
#[allow(clippy::manual_checked_ops)]
pub const fn cell_grid_cells(width: usize, cell: usize) -> usize {
    if cell == 0 {
        0
    } else {
        width / cell
    }
}

/// Left margin, with an odd extra pixel on the right.
pub const fn cell_grid_x_start(width: usize, cell: usize) -> usize {
    if cell == 0 {
        0
    } else {
        width % cell / 2
    }
}

/// Membership in a complete cell, without forming a potentially invalid offset.
pub const fn cell_pixel_in_bounds(width: usize, cell: usize, col: usize, local_x: usize) -> bool {
    local_x < cell && col < width / cell
}

/// Rows of packed scores including a shared boundary row for split cells.
pub const fn fast_cell_score_buf_rows(cell: usize) -> usize {
    if cell < 6 {
        0
    } else if cell <= 48 {
        cell - 6
    } else {
        (cell - 3) / 2
    }
}

/// Byte offset in a row-major score buffer. The buffer must fit in usize.
pub const fn fast_cell_score_slot(local_y: usize, score_w: usize, cx: usize) -> usize {
    local_y * score_w + cx
}

/// Rows owned by a strip, rounding up when splitting the interior in two.
pub const fn fast_cell_strip_rows(cell: usize) -> usize {
    if cell < 6 {
        0
    } else if cell <= 48 {
        cell - 6
    } else {
        (cell - 5) / 2
    }
}

/// Saturating subtraction spelled out for scalar MIR capture.
#[allow(clippy::implicit_saturating_sub)]
pub const fn onewait_budget_safe(capacity: usize, survivors: usize) -> usize {
    if survivors < capacity {
        capacity - survivors
    } else {
        0
    }
}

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

/// Floor-halved side length.
pub const fn pyramid_next_dim(dim: usize) -> usize {
    dim / 2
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

/// Advance one position, restarting at zero for an empty or stale index.
pub const fn ring_next_index(idx: usize, cap: usize) -> usize {
    if cap > 0 && idx < cap - 1 {
        idx + 1
    } else {
        0
    }
}
