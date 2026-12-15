//! Cell grid and shared-memory strip indexing shared by CPU and device scanners.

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
