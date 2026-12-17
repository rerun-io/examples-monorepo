//! Cell grid dimensions and centering margins.

/// Number of complete cells (excludes the occupancy sentinel). `cell` must be positive.
pub const fn cell_grid_cells(width: usize, cell: usize) -> usize {
    width / cell
}

/// Leading margin along an axis, leaving any odd extra pixel on the far edge. `cell` must be positive.
pub const fn cell_grid_start(extent: usize, cell: usize) -> usize {
    extent % cell / 2
}
