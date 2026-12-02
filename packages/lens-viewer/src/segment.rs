//! The image of a straight 3D segment through a lens: a curve, cut to the camera's image.

use glam::{DVec2, DVec3};

use crate::contract::Lens;

/// Longest straight piece of a drawn curve, in pixels.
const MAX_PIECE_PX: f64 = 2.0;
/// Largest distance between a piece's midpoint and the curve's, in pixels, for a piece to be drawn straight.
const MAX_SAG_PX: f64 = 0.1;
/// Halvings of one of the 64 starting pieces. A work limit, not a guarantee: a piece longer than `MAX_PIECE_PX` is
/// drawn only where this many halvings (a 64 * 2^14 th of the segment) do not reach it.
const MAX_DEPTH: u32 = 14;
/// Widest angle, seen from the camera, of a piece whose two ends are outside the lens's domain (no pixel). A wider
/// piece is halved, since the segment may enter the domain between its ends; a straight line sweeps at most 180
/// degrees, so this adds at most 1,800 pieces to a segment that stays outside.
const MAX_BLIND_PIECE_RAD: f64 = 0.1 * std::f64::consts::PI / 180.0;

/// Whether a point's pixel is in the image: the half-open texel area `[0, W) x [0, H)` (Rerun image coordinates), as
/// a pixel at `W` has no texel.
pub fn in_image([u, v]: [f64; 2], [w, h]: [f64; 2]) -> bool {
    (0.0..w).contains(&u) && (0.0..h).contains(&v)
}

/// The pixels of `a -> b` (camera frame, x right, y down, z forward) on the image `[0, W] x [0, H]`.
///
/// Rerun image coordinates, as runs of a polyline: the curve leaves the image or the lens's domain between runs. Each
/// drawn piece is at most `MAX_PIECE_PX` long and within `MAX_SAG_PX` of the curve at its midpoint, and runs end on the
/// image's border where the curve crosses it.
pub fn project_segment(
    lens: &Lens,
    a: [f64; 3],
    b: [f64; 3],
    size: [f64; 2],
) -> Vec<Vec<[f64; 2]>> {
    re_tracing::profile_function!();
    let curve = Curve {
        lens,
        a: DVec3::from(a),
        b: DVec3::from(b),
        image: (DVec2::ZERO, DVec2::from(size)),
    };
    // 64 even seeds, plus the point nearest the optical axis: every contract model's field is a cone around +z, so
    // if any part of the segment is in the field, that point is (a field narrower than the blind-piece angle included).
    let mut seeds: Vec<f64> = (0..=64).map(|i| f64::from(i) / 64.0).collect();
    seeds.push(curve.nearest_axis());
    seeds.sort_by(f64::total_cmp);
    seeds.dedup();
    let mut pieces: Vec<(DVec2, DVec2)> = Vec::new();
    let mut previous = (0.0, curve.at(0.0));
    for &t in &seeds[1..] {
        let next = (t, curve.at(t));
        curve.refine(previous, next, 0, &mut pieces);
        previous = next;
    }
    // Clip each piece to the image; consecutive pieces that meet stay one run.
    let mut runs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut last_end: Option<DVec2> = None;
    for (p, q) in pieces {
        let Some((p, q)) = clip(p, q, curve.image) else {
            last_end = None;
            continue;
        };
        if let (Some(end), Some(run)) = (last_end, runs.last_mut())
            && end.distance(p) < 1e-9
        {
            run.push(q.to_array());
        } else {
            runs.push(vec![p.to_array(), q.to_array()]);
        }
        last_end = Some(q);
    }
    runs
}

struct Curve<'a> {
    lens: &'a Lens,
    a: DVec3,
    b: DVec3,
    /// The image's corners, min and max.
    image: (DVec2, DVec2),
}

impl Curve<'_> {
    fn point(&self, t: f64) -> DVec3 {
        self.a.lerp(self.b, t)
    }

    /// The `t` whose point is closest in angle to the optical axis: the angle to +z along a line has one minimum, found
    /// by golden-section search to 1e-12.
    fn nearest_axis(&self) -> f64 {
        let angle = |t: f64| self.point(t).angle_between(DVec3::Z);
        let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
        let (mut lo, mut hi) = (0.0, 1.0);
        while hi - lo > 1e-12 {
            let (a, b) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
            if angle(a) < angle(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        f64::midpoint(lo, hi)
    }

    /// The pixel of the point at `t`, outside the image too; `None` outside the lens's domain.
    fn at(&self, t: f64) -> Option<DVec2> {
        self.lens.project(self.point(t).to_array()).map(DVec2::from)
    }

    /// Append the drawn pieces of `(t0, p0) -> (t1, p1)`: a straight piece where it is short and flat, halves
    /// otherwise; nothing where it misses the image or the lens's domain.
    fn refine(
        &self,
        (t0, p0): (f64, Option<DVec2>),
        (t1, p1): (f64, Option<DVec2>),
        depth: u32,
        pieces: &mut Vec<(DVec2, DVec2)>,
    ) {
        let tm = f64::midpoint(t0, t1);
        let pm = self.at(tm);
        let done = depth >= MAX_DEPTH;
        match (p0, pm, p1) {
            (Some(p0), Some(pm), Some(p1)) => {
                let sag = pm.distance(p0.midpoint(p1));
                // A piece that bends less than a quarter of its length stays within twice its sag of its points'
                // box: if that widened box misses the image, so does the piece.
                let margin = 2.0 * sag;
                let (lo, hi) = (p0.min(pm).min(p1) - margin, p0.max(pm).max(p1) + margin);
                let misses = hi.x < self.image.0.x
                    || hi.y < self.image.0.y
                    || lo.x > self.image.1.x
                    || lo.y > self.image.1.y;
                if misses {
                    if done || sag < 0.25 * p0.distance(p1) {
                        return;
                    }
                } else if done || (p0.distance(p1) <= MAX_PIECE_PX && sag <= MAX_SAG_PX) {
                    pieces.push((p0, p1));
                    return;
                }
            }
            (None, None, None) => {
                if done || self.point(t0).angle_between(self.point(t1)) <= MAX_BLIND_PIECE_RAD {
                    return;
                }
            }
            // The curve leaves the lens's domain in between: halve until the depth limit, then stop at the last pixel.
            _ if done => return,
            _ => {}
        }
        self.refine((t0, p0), (tm, pm), depth + 1, pieces);
        self.refine((tm, pm), (t1, p1), depth + 1, pieces);
    }
}

/// The part of `p -> q` inside the rectangle `(min, max)` (Liang-Barsky).
fn clip(p: DVec2, q: DVec2, (min, max): (DVec2, DVec2)) -> Option<(DVec2, DVec2)> {
    let d = q - p;
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for (denominator, numerator) in [
        (-d.x, p.x - min.x),
        (d.x, max.x - p.x),
        (-d.y, p.y - min.y),
        (d.y, max.y - p.y),
    ] {
        if denominator == 0.0 {
            if numerator < 0.0 {
                return None;
            }
        } else {
            let t = numerator / denominator;
            if denominator < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    (t0 <= t1).then(|| (p + d * t0, p + d * t1))
}

#[cfg(test)]
mod tests {
    use super::{MAX_PIECE_PX, in_image, project_segment};
    use crate::contract::Lens;

    fn piece_lengths(runs: &[Vec<[f64; 2]>]) -> impl Iterator<Item = f64> + '_ {
        runs.iter()
            .flat_map(|run| run.windows(2))
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
    }

    /// A long segment whose ends both lie far outside the image, but which crosses it.
    #[test]
    fn a_segment_that_crosses_the_image_between_seed_samples_is_drawn() {
        let lens = Lens::new([100.0, 100.0, 50.0, 50.0], "brown_conrady", &[0.0; 4]).unwrap();
        let runs = project_segment(
            &lens,
            [-1000.0, 0.0, 1.0],
            [990.0, 0.0, 1.0],
            [100.0, 100.0],
        );
        // A pinhole images y = 0, z = 1 as the row through the principal point: v = 50.5 in Rerun coordinates.
        assert_eq!(runs.len(), 1, "{runs:?}");
        let (first, last) = (runs[0][0], *runs[0].last().unwrap());
        assert!(
            first[0].abs() < 1e-9 && (last[0] - 100.0).abs() < 1e-9,
            "{first:?} .. {last:?}"
        );
        assert!(runs[0].iter().all(|[_, v]| (v - 50.5).abs() < 1e-9));
    }

    /// A telephoto (f = 500,000 px) sees the 1 m long segment over 0.0002 rad: two ends 53 degrees apart, both far
    /// outside the image, and the whole row in between.
    #[test]
    fn a_narrow_field_still_finds_the_crossing_and_ends_it_on_the_border() {
        let lens = Lens::new(
            [500_000.0, 500_000.0, 50.0, 50.0],
            "brown_conrady",
            &[0.0; 4],
        )
        .unwrap();
        let runs = project_segment(&lens, [-0.51, 0.0, 1.0], [0.49, 0.0, 1.0], [100.0, 100.0]);
        assert_eq!(runs.len(), 1, "{runs:?}");
        let (first, last) = (runs[0][0], *runs[0].last().unwrap());
        assert!(
            first[0].abs() < 1e-6 && (last[0] - 100.0).abs() < 1e-6,
            "{first:?} .. {last:?}"
        );
        assert!(piece_lengths(&runs).all(|l| l <= MAX_PIECE_PX + 1e-9));
    }

    /// A lens with a 57-degree half field: both ends are in front of it but outside its field (no pixel), and the
    /// 3 m of the 2 km segment inside the field lie between two of the 64 seed samples.
    #[test]
    fn a_segment_whose_ends_have_no_pixel_is_drawn_where_it_enters_the_field() {
        let lens = Lens::new(
            [200.0, 200.0, 299.5, 299.5],
            "mei_v3_unified",
            &[200.0, 200.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let (a, b) = ([-1000.0, 0.0, 1.0], [1000.0, 0.0, 1.0]);
        assert!(lens.project(a).is_none() && lens.project(b).is_none());
        let runs = project_segment(&lens, a, b, [600.0, 600.0]);
        assert_eq!(runs.len(), 1, "{runs:?}");
        // The run spans the field: from the pixel of the field's edge on one side to the other.
        let edge = |x: f64| lens.project([x, 0.0, 1.0]).unwrap()[0];
        let (first, last) = (runs[0][0][0], runs[0].last().unwrap()[0]);
        let field = 1.0_f64.tan();
        assert!(
            (first - edge(-field * 0.99999)).abs() < 0.5
                && (last - edge(field * 0.99999)).abs() < 0.5,
            "{first} .. {last}"
        );
        assert!(piece_lengths(&runs).all(|l| l <= MAX_PIECE_PX + 1e-9));
    }

    /// A field 2e-5 rad across (Mei, xi = 0, half field 1e-5): the 0.1 m segment crosses it over 0.02 mm, far below
    /// the angular step between two blind samples; only the point nearest the axis sees it.
    #[test]
    fn a_segment_through_a_needle_field_is_found() {
        let lens = Lens::new(
            [500_000.0, 500_000.0, 49.5, 49.5],
            "mei_v3",
            &[0.0, 0.00001, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let runs = project_segment(
            &lens,
            [-0.00031, 0.0, 1.0],
            [0.09969, 0.0, 1.0],
            [100.0, 100.0],
        );
        let drawn: f64 = piece_lengths(&runs).sum();
        assert!(drawn > 5.0, "{drawn} px drawn: {runs:?}");
    }

    #[test]
    fn a_pixel_on_the_far_edge_has_no_texel() {
        let size = [636.0, 480.0];
        assert!(in_image([0.0, 0.0], size));
        assert!(in_image([635.999, 479.999], size));
        assert!(!in_image([636.0, 10.0], size));
        assert!(!in_image([10.0, 480.0], size));
        assert!(!in_image([-1e-9, 10.0], size));
    }
}
