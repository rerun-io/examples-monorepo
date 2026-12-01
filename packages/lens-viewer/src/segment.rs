//! The image of a straight 3D segment through a lens: a curve, cut to the camera's image.

use kornia_staging_3d::camera::CameraModelKind;

/// Longest straight piece of a drawn curve, in pixels: the drawn polyline stays well under a pixel from the true
/// curve (a 2 px chord of an arc whose radius is the image's is off by far less).
const MAX_PIECE_PX: f64 = 2.0;
/// Halvings of one of the 64 starting pieces; the shortest piece is a 64 * 2^12 th of the segment.
const MAX_DEPTH: u32 = 12;

/// The pixels of `a -> b` (camera frame, x right, y down, z forward) that land inside `[0, width] x [0, height]`, as
/// runs of a polyline: the segment leaves the image or the lens's valid region between runs.
pub fn project_segment(
    lens: &CameraModelKind<f64>,
    a: [f64; 3],
    b: [f64; 3],
    size: [f64; 2],
) -> Vec<Vec<[f64; 2]>> {
    let at = |t: f64| {
        let point = [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ];
        lens.project(point)
            .ok()
            .filter(|[u, v]| (0.0..=size[0]).contains(u) && (0.0..=size[1]).contains(v))
    };
    let mut samples: Vec<Option<[f64; 2]>> = vec![at(0.0)];
    for piece in 0..64 {
        let (t0, t1) = (f64::from(piece) / 64.0, f64::from(piece + 1) / 64.0);
        refine(&at, t0, at(t0), t1, at(t1), 0, &mut samples);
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

/// Append the samples after `t0` up to and including `t1`, halving any piece longer than `MAX_PIECE_PX` or with one
/// end outside the image, so a run ends close to where the curve leaves it.
fn refine(
    at: &impl Fn(f64) -> Option<[f64; 2]>,
    t0: f64,
    p0: Option<[f64; 2]>,
    t1: f64,
    p1: Option<[f64; 2]>,
    depth: u32,
    samples: &mut Vec<Option<[f64; 2]>>,
) {
    let short = match (p0, p1) {
        (Some([u0, v0]), Some([u1, v1])) => (u1 - u0).hypot(v1 - v0) <= MAX_PIECE_PX,
        (None, None) => true,
        _ => false,
    };
    if short || depth >= MAX_DEPTH {
        samples.push(p1);
        return;
    }
    let tm = 0.5 * (t0 + t1);
    let pm = at(tm);
    refine(at, t0, p0, tm, pm, depth + 1, samples);
    refine(at, tm, pm, t1, p1, depth + 1, samples);
}
