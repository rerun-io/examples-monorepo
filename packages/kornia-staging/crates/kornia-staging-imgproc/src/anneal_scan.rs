//! Scalar indexing contracts. The proof captures this file without the device kernels.

/// Ranks per unit for a grid of at most 1024 cells.
#[allow(clippy::manual_div_ceil)]
pub const fn scan_chunk_size(cells: u32) -> u32 {
    (cells + 63) / 64
}

/// First rank of a unit in the 64-way scan. Idle units may start beyond the grid.
pub const fn scan_range_start(unit: u32, chunk: u32) -> u32 {
    unit * chunk
}

/// Exclusive stop for a scan range.
pub const fn scan_range_end(start: u32, chunk: u32, cells: u32) -> u32 {
    let stop = start + chunk;
    if stop < cells {
        stop
    } else {
        cells
    }
}

/// Row-major cell for a column-major rank in a nonempty grid of at most 1024 cells.
#[allow(clippy::manual_checked_ops)]
pub const fn col_major_to_row_major(rank: u32, rows: u32, cols: u32) -> u32 {
    if rows == 0 {
        0
    } else {
        (rank % rows) * cols + rank / rows
    }
}

/// Read slot for a scan step and unit.
pub const fn ping_pong_src(step: u32, unit: u32) -> u32 {
    step % 2 * 64 + unit
}

/// Write slot in the other half of the workgroup buffer.
pub const fn ping_pong_dst(step: u32, unit: u32) -> u32 {
    (1 - step % 2) * 64 + unit
}

/// X slot when added is below both budget and cell count. Y follows immediately.
pub const fn selected_xy_slots_in_bounds(added: u32, _budget: u32, _cells: u32) -> u32 {
    1 + added * 2
}

/// Exclusive end of the next eight-input deinterleaving load.
pub const fn neon_pyr_next_load_end(c: u32) -> u32 {
    2 * c + 14
}

/// Exclusive end of the four-output pyramid store.
pub const fn neon_pyr_out_end(c: u32) -> u32 {
    c + 4
}

/// Exclusive end of a block whose cumulative width fits in u32.
pub const fn window_block_end(offset: u32, block_size: u32) -> u32 {
    offset + block_size
}

/// Combined width of the kept and removed columns. The total must fit in u32.
pub const fn marg_split_conservation(
    poses_keep: u32,
    poses_drop: u32,
    states_keep: u32,
    states_vel_only: u32,
    states_drop_all: u32,
) -> u32 {
    6 * (poses_keep + states_vel_only)
        + 15 * states_keep
        + 6 * poses_drop
        + 9 * states_vel_only
        + 15 * states_drop_all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_visits_each_rank_once_in_order() {
        for cells in 1..=1024 {
            let chunk = scan_chunk_size(cells);
            assert_eq!(chunk, cells.div_ceil(64));
            let mut next = 0;
            for unit in 0..64 {
                let start = scan_range_start(unit, chunk);
                let end = scan_range_end(start, chunk, cells);
                assert!(end <= cells);
                if unit == 63 {
                    assert_eq!(end, cells);
                }
                for rank in start..end {
                    assert_eq!(rank, next);
                    next += 1;
                }
            }
            assert_eq!(next, cells);
        }
    }

    #[test]
    fn onewait_permutation_round_trips_every_grid() {
        for rows in 1..=1024 {
            for cols in 1..=1024 / rows {
                for col in 0..cols {
                    for row in 0..rows {
                        let rank = col * rows + row;
                        let index = col_major_to_row_major(rank, rows, cols);
                        assert_eq!(index, rank % rows * cols + rank / rows);
                        assert_eq!(index, row * cols + col);
                        assert_eq!(col_major_to_row_major(index, cols, rows), rank);
                    }
                }
            }
        }
    }

    #[test]
    fn barriers_alternate_disjoint_halves() {
        for unit in 0..64 {
            let mut slot = unit;
            for step in 0..6 {
                assert_eq!(ping_pong_src(step, unit), slot);
                let offset = 1 << step;
                if unit >= offset {
                    assert_eq!(slot - offset, ping_pong_src(step, unit - offset));
                    assert_ne!((slot - offset) / 64, ping_pong_dst(step, unit) / 64);
                }
                slot = ping_pong_dst(step, unit);
                assert_eq!(slot, (if step % 2 == 0 { 64 } else { 0 }) + unit);
            }
            assert_eq!(slot, unit);
        }
    }

    #[test]
    fn selection_reserves_count_and_fits_last_pair() {
        assert_eq!(selected_xy_slots_in_bounds(1023, u32::MAX, 1024), 2047);
        for cells in 1..=1024 {
            for budget in 1..=cells {
                let x = selected_xy_slots_in_bounds(budget - 1, budget, cells);
                assert_eq!(x, 2 * budget - 1);
                assert!(x < 2 * cells);
            }
        }
    }

    #[test]
    fn pyramid_load_and_store_fit_at_the_guard() {
        for c in 1..=32761 {
            let x = 2 * c + 14;
            assert_eq!(neon_pyr_next_load_end(c), x);
            assert_eq!(neon_pyr_out_end(c), x / 2 - 3);
        }
    }

    #[test]
    fn marginalization_accounts_for_every_column() {
        assert_eq!(window_block_end(0, 0), 0);
        assert_eq!(window_block_end(u32::MAX - 15, 15), u32::MAX);
        assert_eq!(marg_split_conservation(0, 0, 0, 0, 0), 0);
        assert_eq!(marg_split_conservation(0, 0, 0, 1, 0), 15);
        assert_eq!(marg_split_conservation(1, 2, 3, 4, 5), 198);
        assert_eq!(marg_split_conservation(0, 0, 0, u32::MAX / 15, 0), u32::MAX);
    }
}
