//! Straight lines through each logged lens: the viewer's curve of a 3D segment against the writer's.
//!
//! The cases come from `lens-viewer-writer-parity` (`LENS_WRITER_CASES`): a 2 m grid room around each of four real
//! cameras, every grid line sampled densely and projected by the writer's own Python model, inside the image only.

#[derive(serde::Deserialize)]
struct SegmentCase {
    a: [f64; 3],
    b: [f64; 3],
    pixels: Vec<Option<[f64; 2]>>,
}

#[derive(serde::Deserialize)]
struct WriterCase {
    source: String,
    model: String,
    coefficients: Vec<f64>,
    focal_and_principal_point: [f64; 4],
    width: f64,
    height: f64,
    segments: Vec<SegmentCase>,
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
    let path = std::env::var("LENS_WRITER_CASES")
        .expect("LENS_WRITER_CASES: run the lens-viewer-writer-parity task");
    let cases: Vec<WriterCase> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in &cases {
        let camera = lens_viewer::contract::camera_model(
            case.focal_and_principal_point,
            &case.model,
            &case.coefficients,
        )
        .unwrap();
        assert!(
            case.segments.len() >= 10,
            "{}: only {} grid lines in the image",
            case.source,
            case.segments.len()
        );
        for segment in &case.segments {
            let drawn = lens_viewer::segment::project_segment(
                &camera,
                segment.a,
                segment.b,
                [case.width, case.height],
            );
            // The writer's curve, cut where it leaves the image, as runs of a polyline.
            let writer: Vec<Vec<[f64; 2]>> = segment
                .pixels
                .split(Option::is_none)
                .map(|run| run.iter().flatten().copied().collect::<Vec<_>>())
                .filter(|run| run.len() > 1)
                .collect();
            let label = format!(
                "{} {}: {:?} -> {:?}",
                case.source, case.model, segment.a, segment.b
            );
            for p in writer.iter().flatten() {
                let d = distance(*p, &drawn);
                assert!(
                    d < 1.0,
                    "{label}: writer pixel {p:?} is {d:.2} px from the drawn curve"
                );
            }
            for p in drawn.iter().flatten() {
                assert!(
                    (0.0..=case.width).contains(&p[0]) && (0.0..=case.height).contains(&p[1]),
                    "{label}: drawn {p:?} is outside the image"
                );
                // The writer's samples stop a sample short of the border; the drawn curve runs on to it.
                let near_border = p[0]
                    .min(case.width - p[0])
                    .min(p[1])
                    .min(case.height - p[1])
                    < 3.0;
                let d = distance(*p, &writer);
                assert!(
                    near_border || d < 1.0,
                    "{label}: drawn pixel {p:?} is {d:.2} px from the writer's curve"
                );
            }
        }
    }
}
