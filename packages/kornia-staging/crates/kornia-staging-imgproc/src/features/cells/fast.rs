//! Scalar FAST-9 cardinal prefilter and raw contrast scoring.
//! Scores here are raw contrasts, before conversion to an OpenCV corner response.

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

/// Maximum raw contrast of any cyclic FAST-9 arc above the threshold.
/// `ring` starts at the right cardinal and advances clockwise in image coordinates.
pub const fn fast9_score_scalar(center: u8, ring: [u8; 16], threshold: u8) -> u8 {
    let mut best = 0u8;
    let mut start = 0usize;
    while start < 16 {
        let mut low = u8::MAX;
        let mut high = 0u8;
        let mut step = 0usize;
        while step < 9 {
            let v = ring[(start + step) & 15];
            if v < low {
                low = v;
            }
            if v > high {
                high = v;
            }
            step += 1;
        }
        // The weakest bright sample is the minimum intensity; the weakest dark sample is the maximum.
        let bright = low.saturating_sub(center);
        let dark = center.saturating_sub(high);
        let contrast = if bright > dark { bright } else { dark };
        if contrast > best {
            best = contrast;
        }
        start += 1;
    }
    if best > threshold {
        best
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyclic_nine_point_arcs() {
        for start in 0..16 {
            for (center, pixel) in [
                (0u8, 255u8),
                (255, 0),
                (128, 160),
                (128, 95),
                (1, 255),
                (250, 249),
            ] {
                let score = center.abs_diff(pixel);
                for len in [8, 9, 16] {
                    let mut ring = [center; 16];
                    for j in 0..len {
                        ring[(start + j) % 16] = pixel;
                    }
                    for t in [0, 1, 32, 33, 254, 255, score - 1, score] {
                        let expected = if len >= 9 && score > t { score } else { 0 };
                        assert_eq!(fast9_score_scalar(center, ring, t), expected);
                        if expected > 0 {
                            assert!(fast9_cardinal_prefilter(
                                center, ring[0], ring[4], ring[8], ring[12], t
                            ));
                        }
                    }
                }
            }
        }
        assert!(!fast9_cardinal_prefilter(128, 255, 0, 255, 0, 32));
        assert!(!fast9_cardinal_prefilter(0, 255, 0, 255, 0, 1));
        assert!(!fast9_cardinal_prefilter(255, 0, 0, 0, 0, 255));
    }

    proptest::proptest! {
        #[test]
        fn uneven_rings_match_signed_contrasts(center: u8, ring: [u8; 16], threshold: u8) {
            // Independent oracle: test each cyclic window in both polarities.
            let mut best = 0i16;
            for start in 0..16 {
                for sign in [-1, 1] {
                    let mut weakest = 255;
                    for step in 0..9 {
                        let pixel = ring[(start + step) % 16];
                        weakest = weakest.min(sign * (i16::from(pixel) - i16::from(center)));
                    }
                    best = best.max(weakest);
                }
            }
            let score = fast9_score_scalar(center, ring, threshold);
            let pass = fast9_cardinal_prefilter(center, ring[0], ring[4], ring[8], ring[12], threshold);
            let expected = if best > i16::from(threshold) { best } else { 0 };
            proptest::prop_assert_eq!(i16::from(score), expected);
            proptest::prop_assert!(expected == 0 || pass);
        }
    }
}
