//! Writer parity: the viewer projects every logged camera like the writer's own Python code.
//!
//! `pixi run -e canonical-viewer lens-viewer-writer-parity` writes the cases first (`lens-viewer-writer-cases` in the
//! dataforge environment, from real recordings on the NAS) and passes their path in `LENS_WRITER_CASES`: for each of
//! four real cameras a fan of points through the writer's model.

use std::collections::BTreeSet;

use lens_viewer::contract::camera_model;

#[derive(serde::Deserialize)]
struct WriterCase {
    source: String,
    model: String,
    coefficients: Vec<f64>,
    focal_and_principal_point: [f64; 4],
    points: Vec<[f64; 3]>,
    pixels: Vec<[f64; 2]>,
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
