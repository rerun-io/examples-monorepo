//! Gaussian image pyramids.
pub mod geometry;
mod plan;
mod u16;
pub use plan::{check_u16_geometry, BuildGeneration, PyramidPlanError, PyramidPlanU16};
pub use u16::pyrdown_floor_u16;

#[cfg(test)]
mod geometry_tests {
    use super::geometry::*;

    #[test]
    fn last_source_must_fit() {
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
}
