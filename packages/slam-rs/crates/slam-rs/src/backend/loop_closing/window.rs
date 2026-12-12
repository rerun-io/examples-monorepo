//! The reprojection pass's search (`searchInWindow`, `loop_closing.cpp:643-694`):
//! FAST-9 corners with OpenCV's scores and 3x3 non-maximum suppression in a
//! small window of the current keyframe's image, then the corner whose BRIEF
//! descriptor matches the landmark's.
//!
//! The image is only read: a redetected corner becomes a match of the caller's
//! local copy, never a keypoint of the keyframe (B8).

use super::BoxSumsRef;
use crate::estimator::KeyframeImageRef;
use kornia_staging_imgproc::features::{
    BriefConfig, Descriptor256, MatchConfig, describe_keypoints_u16, describe_keypoints_u8,
    describe_keypoints_u8_with_box_sum, describe_keypoints_with_box_sum, match_mutual,
};
use kornia_staging_imgproc::interpolation::in_bounds_u16;
use nalgebra::Vector2;

#[cfg(test)]
const ARC: usize = 9;

/// FAST-9 Bresenham circle offsets `(dx, dy)` in circular order.
const FAST_RING: [(isize, isize); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// FAST-9 corners of an 8-bit `side` x `side` patch, at least 3 pixels from
/// its edge, row-major, with OpenCV's scores and 3x3 non-maximum suppression.
/// Direct inline implementation avoids per-window `Image<u8, 1>` and `Vec<f32>` heap allocations.
pub(crate) fn fast_corners(patch: &[u8], side: usize, threshold: u8) -> Vec<[usize; 2]> {
    if side < 7 || patch.len() < side * side {
        return Vec::new();
    }
    let t = i32::from(threshold);
    let s = side as isize;
    let ring_off: [isize; 16] = FAST_RING.map(|(dx, dy)| dy * s + dx);
    let mut stack_scores = [0u8; 256];
    let mut heap_scores;
    let scores: &mut [u8] = if side * side <= stack_scores.len() {
        &mut stack_scores[..side * side]
    } else {
        heap_scores = vec![0u8; side * side];
        &mut heap_scores
    };
    let mut candidates: Vec<[usize; 2]> = Vec::new();
    for y in 3..(side - 3) {
        let row_base = y * side;
        for x in 3..(side - 3) {
            let idx = row_base + x;
            let c = i32::from(patch[idx]);
            // 4-point cardinal quick rejection: every 9-pixel arc hits at least one of (N,S) and (E,W).
            let up = i32::from(patch[idx - 3 * side]) - c;
            let down = i32::from(patch[idx + 3 * side]) - c;
            let right = i32::from(patch[idx + 3]) - c;
            let left = i32::from(patch[idx - 3]) - c;
            let bright = right.max(left) > t && down.max(up) > t;
            let dark = right.min(left) < -t && down.min(up) < -t;
            if !(bright || dark) {
                continue;
            }
            let mut diff = [0i32; 16];
            let base = idx as isize;
            for k in 0..16 {
                diff[k] = i32::from(patch[(base + ring_off[k]) as usize]) - c;
            }
            // OpenCV cornerScore<16>: largest threshold for which a 9-arc stays strictly > score or < -score.
            let mut low4 = [0i32; 16];
            let mut high4 = [0i32; 16];
            for k in 0..16 {
                let d0 = diff[k];
                let d1 = diff[(k + 1) & 15];
                let d2 = diff[(k + 2) & 15];
                let d3 = diff[(k + 3) & 15];
                low4[k] = d0.min(d1).min(d2.min(d3));
                high4[k] = d0.max(d1).max(d2.max(d3));
            }
            let mut best = 0i32;
            for k in 0..16 {
                let low9 = low4[k].min(low4[(k + 4) & 15]).min(diff[(k + 8) & 15]);
                let high9 = high4[k].max(high4[(k + 4) & 15]).max(diff[(k + 8) & 15]);
                best = best.max(low9.max(-high9));
            }
            if best > t {
                // OpenCV cornerScore returns (best - 1), matching `opencv_corner_score`.
                scores[idx] = (best - 1).min(255) as u8;
                candidates.push([x, y]);
            }
        }
    }
    candidates.retain(|&[x, y]| {
        let sc = scores[y * side + x];
        let r0 = (y - 1) * side;
        let r1 = y * side;
        let r2 = (y + 1) * side;
        sc > scores[r0 + x - 1]
            && sc > scores[r0 + x]
            && sc > scores[r0 + x + 1]
            && sc > scores[r1 + x - 1]
            && sc > scores[r1 + x + 1]
            && sc > scores[r2 + x - 1]
            && sc > scores[r2 + x]
            && sc > scores[r2 + x + 1]
    });
    candidates
}

/// What the window search needs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WindowSearch {
    /// Side of the window in pixels.
    pub side: u32,
    /// FAST threshold on 8-bit intensities.
    pub fast_threshold: u8,
    /// The descriptor test reading.
    pub brief: BriefConfig,
    /// Acceptance of the descriptor match.
    pub matching: MatchConfig,
}

/// The pixel near `center` whose descriptor matches `target`, if any.
///
/// The `side` x `side` window starts at `center - side / 2` (truncated to whole
/// pixels; RootSLAM adds the fractional part to every corner, a sub-pixel shift
/// this does not copy). FAST runs on the window's 8-bit intensities (`u16 >>
/// 8`, as Basalt's `detectKeypointsFAST`); corners closer than the BRIEF border
/// to the image edge get no descriptor. The best corner must pass `matching`
/// both ways.
pub(crate) fn search_window_with_box_sum(
    image: KeyframeImageRef<'_>,
    box_sums: Option<BoxSumsRef<'_>>,
    center: Vector2<f64>,
    target: &Descriptor256,
    search: &WindowSearch,
) -> Option<Vector2<f32>> {
    let half = f64::from(search.side) / 2.0;
    let width = image.width();
    let height = image.height();
    let cx = center.x as f32;
    let cy = center.y as f32;
    let half_f = half as f32;
    let in_bounds = match image {
        KeyframeImageRef::U16(img) => in_bounds_u16(img, cx, cy, half_f),
        KeyframeImageRef::U8 { .. } => {
            half_f <= cx
                && cx < (width as f32 - half_f - 1.0)
                && half_f <= cy
                && cy < (height as f32 - half_f - 1.0)
        }
    };
    if !in_bounds {
        return None;
    }
    let (x0, y0) = ((center.x - half) as usize, (center.y - half) as usize);
    let side = search.side as usize;
    let mut stack_patch = [0u8; 256];
    let mut heap_patch;
    let patch: &mut [u8] = if side * side <= stack_patch.len() {
        &mut stack_patch[..side * side]
    } else {
        heap_patch = vec![0u8; side * side];
        &mut heap_patch
    };
    match image {
        KeyframeImageRef::U16(img) => {
            let pixels = img.as_slice();
            for y in 0..side {
                let row = &pixels[(y0 + y) * width + x0..(y0 + y) * width + x0 + side];
                let dst = &mut patch[y * side..(y + 1) * side];
                for (d, &p) in dst.iter_mut().zip(row) {
                    *d = (p >> 8) as u8;
                }
            }
        }
        KeyframeImageRef::U8 { pixels, .. } => {
            for y in 0..side {
                let start = (y0 + y) * width + x0;
                patch[y * side..(y + 1) * side].copy_from_slice(&pixels[start..start + side]);
            }
        }
    }
    let corners: Vec<[f32; 2]> = fast_corners(patch, side, search.fast_threshold)
        .into_iter()
        .map(|[x, y]| [(x0 + x) as f32, (y0 + y) as f32])
        .collect();
    if corners.is_empty() {
        return None;
    }
    let oriented = match (image, box_sums) {
        (KeyframeImageRef::U16(img), Some(BoxSumsRef::U32(sums))) => {
            describe_keypoints_with_box_sum(img, sums, &corners, search.brief.border())
        }
        (KeyframeImageRef::U16(img), _) => describe_keypoints_u16(img, &corners, search.brief),
        (KeyframeImageRef::U8 { pixels, .. }, Some(BoxSumsRef::U16(sums))) => {
            describe_keypoints_u8_with_box_sum(
                pixels,
                width,
                height,
                sums,
                &corners,
                search.brief.border(),
            )
        }
        (KeyframeImageRef::U8 { pixels, .. }, _) => {
            describe_keypoints_u8(pixels, width, height, &corners, search.brief)
        }
    };
    let described: Vec<([f32; 2], Descriptor256)> = corners
        .iter()
        .zip(oriented)
        .filter_map(|(&corner, described)| Some((corner, described?.descriptor)))
        .collect();
    let descriptors: Vec<Descriptor256> = described.iter().map(|(_, d)| *d).collect();
    let (_, index) =
        *match_mutual(std::slice::from_ref(target), &descriptors, search.matching).first()?;
    let [x, y] = described[index].0;
    Some(Vector2::new(x, y))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// OpenCV's 16-pixel Bresenham ring of radius 3, `(dx, dy)`, in circular order.
    const RING: [(i32, i32); 16] = [
        (0, -3),
        (1, -3),
        (2, -2),
        (3, -1),
        (3, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (0, 3),
        (-1, 3),
        (-2, 2),
        (-3, 1),
        (-3, 0),
        (-3, -1),
        (-2, -2),
        (-1, -3),
    ];

    /// The OpenCV FAST score of the pixel at `(x, y)` of an 8-bit `side`-wide
    /// patch, or `None` when it is no corner at `threshold`. A corner has nine
    /// contiguous ring pixels all brighter than `centre + threshold` or all darker
    /// than `centre - threshold`; its score is the largest threshold it would still
    /// pass (`cv::FAST`'s `cornerScore<16>`).
    fn corner_score(patch: &[u8], side: usize, x: usize, y: usize, threshold: u8) -> Option<u32> {
        let centre = i32::from(patch[y * side + x]);
        let diff: [i32; 16] = RING.map(|(dx, dy)| {
            centre - i32::from(patch[(y as i32 + dy) as usize * side + (x as i32 + dx) as usize])
        });
        // Largest min over any arc of nine, darker ring (diff > 0) or brighter (diff < 0).
        let mut best: i32 = 0;
        for start in 0..16 {
            let arc = (0..ARC).map(|k| diff[(start + k) % 16]);
            let darker = arc.clone().min().unwrap_or(0);
            let brighter = arc.map(|d| -d).min().unwrap_or(0);
            best = best.max(darker).max(brighter);
        }
        (best > i32::from(threshold)).then_some((best - 1) as u32)
    }

    /// The oracle: `cv::FAST` on the patch, written out (ring, arc of nine,
    /// `cornerScore<16>`, strict 3x3 suppression).
    fn opencv_fast_corners(patch: &[u8], side: usize, threshold: u8) -> Vec<[usize; 2]> {
        if side < 7 {
            return Vec::new();
        }
        let mut scores: Vec<Option<u32>> = vec![None; side * side];
        for y in 3..side - 3 {
            for x in 3..side - 3 {
                scores[y * side + x] = corner_score(patch, side, x, y, threshold);
            }
        }
        let mut corners: Vec<[usize; 2]> = Vec::new();
        for y in 3..side - 3 {
            for x in 3..side - 3 {
                let Some(score) = scores[y * side + x] else {
                    continue;
                };
                let peak = (y - 1..=y + 1)
                    .flat_map(|ny| (x - 1..=x + 1).map(move |nx| (nx, ny)))
                    .filter(|&(nx, ny)| (nx, ny) != (x, y))
                    .all(|(nx, ny)| score > scores[ny * side + nx].unwrap_or(0));
                if peak {
                    corners.push([x, y]);
                }
            }
        }
        corners
    }

    /// A flat patch of `background` with one pixel of `dot` at (8, 8).
    fn dot_patch(background: u8, dot: u8) -> Vec<u8> {
        let mut patch = vec![background; 256];
        patch[8 * 16 + 8] = dot;
        patch
    }

    #[test]
    fn a_flat_patch_has_no_corner_and_a_dot_is_one() {
        assert!(fast_corners(&[50u8; 256], 16, 15).is_empty());
        assert_eq!(fast_corners(&dot_patch(20, 200), 16, 15), vec![[8, 8]]);
        assert_eq!(
            fast_corners(&dot_patch(200, 20), 16, 15),
            vec![[8, 8]],
            "a dark dot too"
        );
    }

    #[test]
    fn the_threshold_and_the_contrast_decide() {
        // Contrast 15 is not above threshold 15 (OpenCV's strict test).
        assert!(fast_corners(&dot_patch(30, 45), 16, 15).is_empty());
        assert_eq!(fast_corners(&dot_patch(30, 46), 16, 15), vec![[8, 8]]);
        assert_eq!(fast_corners(&dot_patch(30, 40), 16, 5), vec![[8, 8]]);
    }

    #[test]
    fn suppression_keeps_one_of_two_neighbouring_corners() {
        // A single bright pixel scores at its centre only; its 8 neighbours see
        // it on their ring at most three times, so they are not corners.
        let mut patch = vec![10u8; 256];
        patch[8 * 16 + 8] = 250;
        assert_eq!(fast_corners(&patch, 16, 15), vec![[8, 8]]);
        // Two equal peaks side by side both die (strictly greater, OpenCV).
        patch[8 * 16 + 9] = 250;
        let corners = fast_corners(&patch, 16, 15);
        assert!(
            !corners.contains(&[8, 8]) && !corners.contains(&[9, 8]),
            "{corners:?}"
        );
    }

    /// The staged FAST path gives `cv::FAST`'s corners, on random patches
    /// (noise, blocks and dots) at thresholds 5..=40.
    #[test]
    fn the_staged_fast_path_finds_opencvs_corners() {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut corners_seen = 0;
        for case in 0..3000 {
            let side: usize = [16, 16, 16, 20, 32][case % 5];
            let patch: Vec<u8> = match case % 3 {
                0 => (0..side * side).map(|_| next() as u8).collect(),
                1 => {
                    let (a, b) = (next() as u8, next() as u8);
                    (0..side * side)
                        .map(|i| {
                            if (i / side / 4 + i % side / 3).is_multiple_of(2) {
                                a
                            } else {
                                b
                            }
                        })
                        .collect()
                }
                _ => {
                    let mut patch = vec![next() as u8; side * side];
                    for _ in 0..4 {
                        patch[(next() as usize) % (side * side)] = next() as u8;
                    }
                    patch
                }
            };
            let threshold: u8 = 5 + (next() % 36) as u8;
            let expected = opencv_fast_corners(&patch, side, threshold);
            corners_seen += expected.len();
            assert_eq!(
                fast_corners(&patch, side, threshold),
                expected,
                "case {case}, side {side}, threshold {threshold}"
            );
        }
        assert!(corners_seen > 1000, "{corners_seen}");
    }
}
