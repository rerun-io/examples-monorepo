//! The image of a straight 3D segment through a lens: a curve, cut to the camera's image.

use kornia_staging_3d::camera::CameraModelKind;

/// Longest straight piece of a drawn curve, in pixels: the drawn polyline stays well under a pixel from the true
/// curve (a 2 px chord of an arc whose radius is the image's is off by far less).
const MAX_PIECE_PX: f64 = 2.0;
/// Halvings of one of the 64 starting pieces; the shortest piece is a 64 * 2^12 th of the segment.
const MAX_DEPTH: u32 = 12;
/// Widest angle, seen from the camera, of a piece whose two ends both miss the image. A wider piece is halved, since
/// the segment may cross the image between its ends; a straight line sweeps at most 180 degrees, so this adds at most
/// about 180 pieces to a segment.
const MAX_MISSING_PIECE_RAD: f64 = 1.0_f64.to_radians();

/// The pixels of `a -> b` (camera frame, x right, y down, z forward) that land inside `[0, width] x [0, height]`, as
/// runs of a polyline: the segment leaves the image or the lens's valid region between runs.
pub fn project_segment(
    lens: &CameraModelKind<f64>,
    a: [f64; 3],
    b: [f64; 3],
    size: [f64; 2],
) -> Vec<Vec<[f64; 2]>> {
    let point = |t: f64| {
        [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ]
    };
    let at = |t: f64| {
        lens.project(point(t))
            .ok()
            .filter(|[u, v]| (0.0..=size[0]).contains(u) && (0.0..=size[1]).contains(v))
    };
    // Angle between the camera's rays to the points at `t0` and `t1`.
    let angle = |t0: f64, t1: f64| {
        let (p, q) = (point(t0), point(t1));
        let cross = [
            p[1] * q[2] - p[2] * q[1],
            p[2] * q[0] - p[0] * q[2],
            p[0] * q[1] - p[1] * q[0],
        ];
        let dot = p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        cross[0].hypot(cross[1]).hypot(cross[2]).atan2(dot)
    };
    let mut samples: Vec<Option<[f64; 2]>> = vec![at(0.0)];
    for piece in 0..64 {
        let (t0, t1) = (f64::from(piece) / 64.0, f64::from(piece + 1) / 64.0);
        refine(&at, &angle, t0, at(t0), t1, at(t1), 0, &mut samples);
    }
    let mut runs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut run: Vec<[f64; 2]> = Vec::new();
    for sample in samples {
        match sample {
            Some(pixel) => run.push(pixel),
            None => {
                if run.len() > 1 {
                    runs.push(std::mem::take(&mut run));
                }
                run.clear();
            }
        }
    }
    if run.len() > 1 {
        runs.push(run);
    }
    runs
}

/// Append the samples after `t0` up to and including `t1`, halving any piece longer than `MAX_PIECE_PX`, with one end
/// outside the image (so a run ends close to where the curve leaves it), or with both ends outside and wider than
/// `MAX_MISSING_PIECE_RAD` (so a crossing between them is found).
#[allow(clippy::too_many_arguments)]
fn refine(
    at: &impl Fn(f64) -> Option<[f64; 2]>,
    angle: &impl Fn(f64, f64) -> f64,
    t0: f64,
    p0: Option<[f64; 2]>,
    t1: f64,
    p1: Option<[f64; 2]>,
    depth: u32,
    samples: &mut Vec<Option<[f64; 2]>>,
) {
    let short = match (p0, p1) {
        (Some([u0, v0]), Some([u1, v1])) => (u1 - u0).hypot(v1 - v0) <= MAX_PIECE_PX,
        (None, None) => angle(t0, t1) <= MAX_MISSING_PIECE_RAD,
        _ => false,
    };
    if short || depth >= MAX_DEPTH {
        samples.push(p1);
        return;
    }
    let tm = 0.5 * (t0 + t1);
    let pm = at(tm);
    refine(at, angle, t0, p0, tm, pm, depth + 1, samples);
    refine(at, angle, tm, pm, t1, p1, depth + 1, samples);
}

#[cfg(test)]
mod tests {
    use super::project_segment;
    use crate::contract::camera_model;

    /// A long segment whose ends both lie far outside the image, but which crosses it: no seed sample lands
    /// inside, so only the crossing itself shows that the segment is in view.
    #[test]
    fn a_segment_that_crosses_the_image_between_seed_samples_is_drawn() {
        let lens = camera_model([100.0, 100.0, 50.0, 50.0], "brown_conrady", &[0.0; 14]).unwrap();
        let runs = project_segment(
            &lens,
            [-1000.0, 0.0, 1.0],
            [990.0, 0.0, 1.0],
            [100.0, 100.0],
        );
        // A pinhole images the line y = 0, z = 1 as the row v = 50, from u = 0 to u = 100.
        assert_eq!(runs.len(), 1, "{runs:?}");
        let (first, last) = (runs[0][0], *runs[0].last().unwrap());
        assert!(first[0] < 1.0 && last[0] > 99.0, "{first:?} .. {last:?}");
        assert!(runs[0].iter().all(|[_, v]| (v - 50.0).abs() < 1e-9));
    }
}
