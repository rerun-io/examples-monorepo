//! Writer parity: the viewer projects every logged camera, and bends every straight line, like the writer's own
//! Python code.
//!
//! `pixi run -e canonical-viewer lens-viewer-writer-parity` writes the cases first (`lens-viewer-writer-cases` in the
//! dataforge environment, from real recordings on the NAS) and passes their path in `LENS_WRITER_CASES`: for each of
//! four real cameras a fan of points, and a 2 m grid room whose lines are sampled densely, through the writer's model.

use std::collections::BTreeSet;

use lens_viewer::contract::{Lens, PIXEL_CENTER_OFFSET, camera_model};
use lens_viewer::segment::project_segment;

#[derive(serde::Deserialize)]
struct SegmentCase {
    a: [f64; 3],
    b: [f64; 3],
    /// The writer's pixels along the segment (its own convention), `None` outside the image.
    pixels: Vec<Option<[f64; 2]>>,
}

#[derive(serde::Deserialize)]
struct WriterCase {
    source: String,
    model: String,
    coefficients: Vec<f64>,
    focal_and_principal_point: [f64; 4],
    points: Vec<[f64; 3]>,
    pixels: Vec<[f64; 2]>,
    width: f64,
    height: f64,
    segments: Vec<SegmentCase>,
}

fn cases() -> Vec<WriterCase> {
    let path = std::env::var("LENS_WRITER_CASES")
        .expect("LENS_WRITER_CASES: run the lens-viewer-writer-parity task");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{path}: {err}"));
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("{path}: {err}"))
}

#[test]
#[ignore = "needs LENS_WRITER_CASES from the lens-viewer-writer-parity pixi task (NAS recordings)"]
fn every_logged_lens_projects_like_its_writer() {
    let cases = cases();
    let models: BTreeSet<&str> = cases.iter().map(|case| case.model.as_str()).collect();
    for name in [
        "brown_conrady",
        "double_sphere",
        "kannala_brandt",
        "mei_v6_unified",
    ] {
        assert!(models.contains(name), "no case logs {name}: {models:?}");
    }
    for case in &cases {
        let camera = camera_model(
            case.focal_and_principal_point,
            &case.model,
            &case.coefficients,
        )
        .unwrap_or_else(|err| panic!("{}: {} rejected: {err}", case.source, case.model));
        assert!(
            case.points.len() >= 50,
            "{}: only {} points",
            case.source,
            case.points.len()
        );
        assert_eq!(
            case.points.len(),
            case.pixels.len(),
            "{}: one writer pixel per point",
            case.source
        );
        for (point, pixel) in case.points.iter().zip(&case.pixels) {
            let projected = camera.project(*point).unwrap_or_else(|err| {
                panic!(
                    "{} {}: {point:?} rejected ({err:?}), writer: {pixel:?}",
                    case.source, case.model
                )
            });
            let error = (projected[0] - pixel[0]).hypot(projected[1] - pixel[1]);
            assert!(
                error < 1e-6,
                "{} {}: {point:?} -> {projected:?}, writer {pixel:?} ({error} px)",
                case.source,
                case.model
            );
        }
    }
}

/// Distance from `p` to the nearest piece of any of `runs`.
fn distance(p: [f64; 2], runs: &[Vec<[f64; 2]>]) -> f64 {
    runs.iter()
        .flat_map(|run| run.windows(2))
        .map(|piece| {
            let ([ax, ay], [bx, by]) = (piece[0], piece[1]);
            let (dx, dy) = (bx - ax, by - ay);
            let t = (((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy).max(1e-12))
                .clamp(0.0, 1.0);
            (p[0] - ax - t * dx).hypot(p[1] - ay - t * dy)
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "needs LENS_WRITER_CASES from the lens-viewer-writer-parity pixi task (NAS recordings)"]
fn every_grid_line_bends_like_its_writer_and_stays_in_the_image() {
    for case in &cases() {
        let lens = Lens::new(
            case.focal_and_principal_point,
            &case.model,
            &case.coefficients,
        )
        .unwrap();
        let size = [case.width, case.height];
        assert!(
            case.segments.len() >= 10,
            "{}: only {} grid lines in the image",
            case.source,
            case.segments.len()
        );
        // Within 3 px of the image's border the writer's samples (their own bounds, half a pixel off Rerun's) and the
        // drawn curve (cut exactly at the border) may differ in where they stop.
        let inner = |[u, v]: [f64; 2]| u.min(size[0] - u).min(v).min(size[1] - v) >= 3.0;
        for segment in &case.segments {
            let drawn = project_segment(&lens, segment.a, segment.b, size);
            // The writer's curve in Rerun image coordinates, cut where it leaves the image, as runs of a polyline.
            let writer: Vec<Vec<[f64; 2]>> = segment
                .pixels
                .split(Option::is_none)
                .map(|run| {
                    run.iter()
                        .flatten()
                        .map(|[u, v]| [u + PIXEL_CENTER_OFFSET, v + PIXEL_CENTER_OFFSET])
                        .collect::<Vec<_>>()
                })
                .filter(|run| run.len() > 1)
                .collect();
            let label = format!(
                "{} {}: {:?} -> {:?}",
                case.source, case.model, segment.a, segment.b
            );
            for p in writer.iter().flatten().filter(|p| inner(**p)) {
                let d = distance(*p, &drawn);
                assert!(
                    d < 1.0,
                    "{label}: writer pixel {p:?} is {d:.2} px from the drawn curve"
                );
            }
            for p in drawn.iter().flatten() {
                assert!(
                    (0.0..=size[0]).contains(&p[0]) && (0.0..=size[1]).contains(&p[1]),
                    "{label}: drawn {p:?} is outside the image"
                );
                let d = distance(*p, &writer);
                assert!(
                    !inner(*p) || d < 1.0,
                    "{label}: drawn pixel {p:?} is {d:.2} px from the writer's curve"
                );
            }
        }
    }
}
