//! Scalar 3x3 non-maximum suppression and 16-lane horizontal filtering.

/// Strict maximum after replacing out-of-cell neighbors with zero.
pub const fn nms_3x3_strict(c: u32, neighbors: [u32; 8]) -> bool {
    (c > neighbors[0])
        & (c > neighbors[1])
        & (c > neighbors[2])
        & (c > neighbors[3])
        & (c > neighbors[4])
        & (c > neighbors[5])
        & (c > neighbors[6])
        & (c > neighbors[7])
}

/// Horizontal suppression within a filtered 16-lane block. Lane is relative to the FAST border.
pub const fn kept_score_lane(score: u32, left: u32, right: u32, lane: u32) -> u32 {
    let keep = ((lane == 0) | (score > left)) & ((lane == 15) | (score > right));
    if keep {
        score
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_neighbours_and_lane_edges() {
        for c in [0, 1, 32, 33, 254, 255] {
            for i in 0..8 {
                for other in [0, c, c + 1] {
                    let mut ns = [0; 8];
                    ns[i] = other;
                    assert_eq!(nms_3x3_strict(c, ns), c > other);
                }
            }
            for lane in 0..16 {
                assert_eq!(
                    kept_score_lane(c, c, 0, lane),
                    if lane == 0 { c } else { 0 }
                );
                assert_eq!(
                    kept_score_lane(c, 0, c, lane),
                    if lane == 15 { c } else { 0 }
                );
                assert_eq!(kept_score_lane(c, 0, 0, lane), c);
            }
        }
    }
}
