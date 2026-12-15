//! Cell grid dimensions and centering margins.

/// Number of complete cells (excludes the occupancy sentinel).
#[allow(clippy::manual_checked_ops)]
pub const fn cell_grid_cells(width: usize, cell: usize) -> usize {
    if cell == 0 {
        0
    } else {
        width / cell
    }
}

/// Leading margin along an axis, leaving any odd extra pixel on the far edge.
pub const fn cell_grid_start(extent: usize, cell: usize) -> usize {
    if cell == 0 {
        0
    } else {
        extent % cell / 2
    }
}
