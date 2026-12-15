//! Gaussian image pyramids.
pub mod anneal_geom;
mod plan;
mod u16;
pub use plan::{check_u16_geometry, BuildGeneration, PyramidPlanError, PyramidPlanU16};
pub use u16::pyrdown_floor_u16;

#[cfg(test)]
mod geometry_tests {
    use super::anneal_geom::*;

    #[test]
    fn centered_last_pixel() {
        assert_eq!(cell_grid_cells(27, 8), 3);
        assert_eq!(cell_grid_x_start(27, 8), 1);
        assert!(cell_pixel_in_bounds(27, 8, 2, 7));
        assert!(!cell_pixel_in_bounds(27, 8, 3, 0));
        assert!(!cell_pixel_in_bounds(27, 0, 0, 0));
    }

    #[test]
    fn odd_strip_with_filter_halo() {
        assert_eq!(fast_cell_strip_rows(48), 42);
        assert_eq!(fast_cell_strip_rows(49), 22);
        assert_eq!(fast_cell_score_buf_rows(49), 23);
        assert_eq!(fast_cell_score_slot(22, 45, 44), 1034);
    }

    #[test]
    fn overfull_selection_is_closed() {
        assert_eq!(onewait_budget_safe(1, 2), 0);
        assert_eq!(onewait_budget_safe(3, 1), 2);
    }

    #[test]
    fn last_source_must_fit() {
        assert_eq!(pyramid_next_dim(7), 3);
        assert!(pyramid_level_fits(6, 7, 2));
        assert!(!pyramid_level_fits(5, 7, 2));
        assert!(!pyramid_level_fits(usize::MAX, usize::MAX, 64));
        assert!(pyramid_level_fits(1, 1, 0));
    }

    #[test]
    fn shifted_five_tap_rows() {
        assert_eq!(reflect101_low(0, 2), 2);
        assert_eq!(reflect101_high(6, 4), 0);
        assert_eq!(
            (0..=6)
                .map(|r| reflect101_composed(r, 4))
                .collect::<Vec<_>>(),
            [2, 1, 0, 1, 2, 3, 2]
        );
        assert_eq!(reflect101_composed(4, 3), 2);
    }

    #[test]
    fn ring_wraps_before_overflow() {
        assert_eq!(ring_next_index(0, 2), 1);
        assert_eq!(ring_next_index(1, 2), 0);
        assert_eq!(ring_next_index(usize::MAX, usize::MAX), 0);
    }
}
