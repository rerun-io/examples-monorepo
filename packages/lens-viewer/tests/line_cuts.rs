//! The CPU line cuts of a lens batch (`lens_viewer::line_cuts`, behind the Rerun lens patch's `LineCuts` hook): the cut
//! points a 2D lens view adds between a segment's ends so the GPU can bend it.

use lens_viewer::line_cuts::LensSubdivision;
use re_viewer::external::re_renderer::LineCuts as _;

fn cuts(l: &LensSubdivision, a: glam::Vec3, b: glam::Vec3) -> Vec<f32> {
    let mut out = Vec::new();
    l.push_cuts(a, b, &mut out);
    out
}

/// A 1000 x 1000 camera with f = 1000 px: the 2D view's world is `x2d = 500 + 2 X`, `z2d = 2 Z - 1000`.
fn lens(limit_deg: Option<f32>) -> LensSubdivision {
    LensSubdivision::for_lens(
        glam::vec2(500.0, 500.0),
        1000.0,
        1000.0,
        limit_deg.map(f32::to_radians),
    )
}

/// A camera-frame point (metres) in the 2D view's world.
fn world(p: glam::Vec3) -> glam::Vec3 {
    glam::vec3(500.0 + 2.0 * p.x, 500.0 + 2.0 * p.y, 2.0 * p.z - 1000.0)
}

#[test]
fn counted_cuts_are_the_cuts_made() {
    let l = lens(Some(0.1));
    for (a, b) in [
        (glam::vec3(-1.0, 0.0, 1.0), glam::vec3(1.0, 0.2, 1.0)),
        (glam::vec3(-0.007, 0.0, 1.0), glam::vec3(0.007, 0.0, 1.0)),
        (glam::vec3(0.0, 0.0, 1.0), glam::vec3(0.0, 0.0, 1.0)),
    ] {
        let (a, b) = (world(a), world(b));
        assert_eq!(l.num_cuts(a, b), cuts(&l, a, b).len());
        let cuts: Vec<f32> = cuts(&l, a, b);
        assert!(
            cuts.windows(2).all(|w| w[0] <= w[1]),
            "cuts in order: {cuts:?}"
        );
        assert!(cuts.iter().all(|t| *t > 0.0 && *t < 1.0));
    }
}

/// The review's case: ends 0.4 degrees either side of the axis at constant depth, a 0.1 degree field. Both ends are
/// outside the field and the equal-angle rule makes no interior cut, so without a cut near the axis the whole
/// segment would be dropped although its middle is inside.
#[test]
fn a_segment_crossing_a_narrow_field_gets_a_cut_inside_it() {
    let off = 0.4_f32.to_radians().tan();
    let (a, b) = (
        world(glam::vec3(-off, 0.0, 1.0)),
        world(glam::vec3(off, 0.0, 1.0)),
    );
    assert_eq!(
        lens(None).num_cuts(a, b),
        0,
        "no field limit: nothing to add"
    );
    let cuts: Vec<f32> = cuts(&lens(Some(0.1)), a, b);
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert!(
        (cuts[0] - 0.5).abs() < 1e-3,
        "the cut is the point nearest the axis: {cuts:?}"
    );
    // A segment that misses the field gets no extra cut.
    let (c, d) = (
        world(glam::vec3(-off, 0.1, 1.0)),
        world(glam::vec3(off, 0.1, 1.0)),
    );
    assert_eq!(lens(Some(0.1)).num_cuts(c, d), 0);
}
