//! Tests of the lens image surface (`surface.rs`): coverage and accuracy on real lenses, domain cuts, the cache.

use glam::{DVec2, DVec3};

use super::{RIM_CELL_PX, Surface, TOLERANCE_PX, build};

/// Largest radial depth error of the drawn surface, as a fraction of the image-plane distance: between its vertices a
/// triangle lies inside the sphere of rays (0.5 mm at 1 m). Only a viewer away from the camera's centre sees it; the
/// refinement for `TOLERANCE_PX` keeps it under this on the real lenses.
const DEPTH_TOLERANCE: f64 = 5e-4;

use crate::calibrations::{EUROC, GENROBOT, INSTA360_X5, INSTA360_X5_NON_UNIFIED, UMETRACK};
use crate::contract::{Lens, camera_model};

/// What a camera's image looks like on its surface, texel by texel (centre `(i + 0.5, j + 0.5)` in Rerun
/// coordinates).
struct Coverage {
    /// Texels the lens unprojects that no triangle covers.
    valid_missed: usize,
    /// Of those, the ones more than 0.01 px from the lens's rim (a polygon cannot hold the sliver between a rim
    /// chord and its arc, about 1e-3 px deep on the real lenses).
    missed_inside: usize,
    /// Texels the lens does not unproject that a triangle covers.
    invalid_covered: usize,
    valid: usize,
    /// Largest distance between a covered texel's centre and the lens's pixel of the 3D point the mesh draws there.
    worst_px: f64,
    /// Largest radial depth error of a drawn texel: how far inside the sphere of the image-plane distance it lies,
    /// as a fraction of that distance (what a viewer off the camera's centre sees).
    worst_depth: f64,
}

/// Rasterize every triangle over the texel grid (texture space) and compare with the lens texel by texel.
fn coverage(lens: &Lens, surface: &Surface, size: [f64; 2]) -> Coverage {
    let [w, h] = size.map(|s| s as usize);
    let mut drawn: Vec<Option<DVec3>> = vec![None; w * h];
    for t in &surface.triangles {
        let [a, b, c] = [t.x, t.y, t.z].map(|i| i as usize);
        let (pa, pb, pc) = (surface.pixels[a], surface.pixels[b], surface.pixels[c]);
        let area = (pb - pa).perp_dot(pc - pa);
        if area.abs() < 1e-18 {
            continue;
        }
        let lo = pa.min(pb).min(pc).floor().max(DVec2::ZERO);
        let hi = pa.max(pb).max(pc).ceil();
        for j in lo.y as usize..(hi.y as usize).min(h) {
            for i in lo.x as usize..(hi.x as usize).min(w) {
                let p = DVec2::new(i as f64 + 0.5, j as f64 + 0.5);
                let (wa, wb) = (
                    (pb - p).perp_dot(pc - p) / area,
                    (pc - p).perp_dot(pa - p) / area,
                );
                let wc = 1.0 - wa - wb;
                let eps = -1e-9;
                if wa >= eps && wb >= eps && wc >= eps {
                    let ray = surface.rays[a].as_dvec3() * wa
                        + surface.rays[b].as_dvec3() * wb
                        + surface.rays[c].as_dvec3() * wc;
                    drawn[j * w + i] = Some(ray);
                }
            }
        }
    }
    let mut result = Coverage {
        valid_missed: 0,
        missed_inside: 0,
        invalid_covered: 0,
        valid: 0,
        worst_px: 0.0,
        worst_depth: 0.0,
    };
    for j in 0..h {
        for i in 0..w {
            let p = [i as f64 + 0.5, j as f64 + 0.5];
            let valid = lens.unproject(p).is_some();
            result.valid += usize::from(valid);
            match (valid, drawn[j * w + i]) {
                (true, None) => {
                    result.valid_missed += 1;
                    let near_rim = [[0.01, 0.0], [-0.01, 0.0], [0.0, 0.01], [0.0, -0.01]]
                        .iter()
                        .any(|[dx, dy]| lens.unproject([p[0] + dx, p[1] + dy]).is_none());
                    result.missed_inside += usize::from(!near_rim);
                }
                (false, Some(_)) => result.invalid_covered += 1,
                (true, Some(ray)) => {
                    let shown = lens
                        .project(ray.to_array())
                        .map_or(f64::INFINITY, |q| DVec2::from(q).distance(DVec2::from(p)));
                    result.worst_px = result.worst_px.max(shown);
                    result.worst_depth = result.worst_depth.max(1.0 - ray.length());
                }
                (false, None) => {}
            }
        }
    }
    result
}

fn check(name: &str, lens: &Lens, size: [f64; 2]) -> Coverage {
    let surface = build(lens, size);
    let c = coverage(lens, &surface, size);
    // Texel centres on the hull's border lie on it: only the hull's interior and border may count as valid.
    assert_eq!(
        c.invalid_covered, 0,
        "{name}: {} texels drawn outside the lens",
        c.invalid_covered
    );
    assert_eq!(
        c.missed_inside, 0,
        "{name}: {} of {} valid texels missing",
        c.missed_inside, c.valid
    );

    assert!(
        c.worst_px <= TOLERANCE_PX,
        "{name}: {} px between shown and true pixel",
        c.worst_px
    );
    c
}

#[test]
fn every_real_lens_covers_each_valid_texel_and_shows_it_within_tolerance() {
    // GenRobot at half size and the X5 at a quarter (focal and principal point scaled), to fit a debug build.
    let x5 = INSTA360_X5;
    let mut x5_coefficients = x5.coefficients.to_vec();
    x5_coefficients[0] /= 4.0;
    x5_coefficients[1] /= 4.0;
    let cases = [
        (
            GENROBOT.name,
            GENROBOT.halved_k(1),
            GENROBOT.model,
            GENROBOT.coefficients.to_vec(),
            [800.0, 650.0],
        ),
        (
            UMETRACK.name,
            UMETRACK.k,
            UMETRACK.model,
            UMETRACK.coefficients.to_vec(),
            UMETRACK.size,
        ),
        (
            EUROC.name,
            EUROC.k,
            EUROC.model,
            EUROC.coefficients.to_vec(),
            EUROC.size,
        ),
        (
            x5.name,
            x5.halved_k(2),
            x5.model,
            x5_coefficients,
            [960.0, 960.0],
        ),
    ];
    for (name, k, model, coefficients, size) in cases {
        let lens = Lens::new(k, model, &coefficients).unwrap();
        let c = check(name, &lens, size);
        assert!(c.valid > 1000, "{name}: {} valid texels", c.valid);
        assert!(
            c.worst_depth < DEPTH_TOLERANCE,
            "{name}: depth {}",
            c.worst_depth
        );
    }
}

#[test]
fn an_image_circle_inside_the_sensor_is_covered_to_its_rim_and_has_one_round_border() {
    // Equidistant with a tiny tangential term (Fisheye62, which stops at 90 degrees), f = 100 on 400 x 400: the
    // 90-degree circle (r = 157 px) lies inside the sensor.
    let lens = Lens::new(
        [100.0, 100.0, 199.5, 199.5],
        "kannala_brandt",
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-9, 0.0],
    )
    .unwrap();
    check("circle inside the sensor", &lens, [400.0, 400.0]);
    let surface = build(&lens, [400.0, 400.0]);
    assert_eq!(surface.rims.len(), 1, "{} rims", surface.rims.len());
    let radius = 100.0 * std::f64::consts::FRAC_PI_2;
    for &v in &surface.rims[0] {
        let r = surface.pixels[v as usize].distance(DVec2::splat(200.0));
        assert!(
            (r - radius).abs() < RIM_CELL_PX,
            "rim vertex at r = {r}, circle {radius}"
        );
    }
}

#[test]
fn a_lens_wider_than_180_degrees_is_covered_past_90_degrees() {
    // TartanAir's fisheye: KB4 with zeros, a 195-degree circle on 1000 x 1000 (the corners see 138 degrees).
    let f = 1000.0 / 195_f64.to_radians();
    let lens = Lens::new([f, f, 499.5, 499.5], "kannala_brandt", &[0.0; 8]).unwrap();
    check("TartanAir 195-degree fisheye", &lens, [1000.0, 1000.0]);
}

#[test]
fn an_image_circle_smaller_than_a_cell_is_still_drawn() {
    // Equidistant with f = 1 px: the 180-degree circle is 3.1 px across, inside one 16 px base cell of a 1024 px
    // image, and no cell corner, edge midpoint or centre (8 px apart) lies in it.
    let lens = Lens::new([1.0, 1.0, 20.0, 20.0], "kannala_brandt", &[0.0; 4]).unwrap();
    let surface = build(&lens, [1024.0, 1024.0]);
    assert!(!surface.triangles.is_empty());
    check("circle of 3.1 px", &lens, [1024.0, 1024.0]);
}

#[test]
fn an_image_circle_smaller_than_a_pixel_still_holds_its_centre_texel() {
    // f = 0.05 px: the 180-degree circle is 0.16 px across, around the centre of texel (1000, 1000) of a 4096 px
    // image; no lattice sample, not even a finest cell's centre, lies in it (Codex's probe).
    let lens = Lens::new([0.05, 0.05, 1000.0, 1000.0], "kannala_brandt", &[0.0; 4]).unwrap();
    let surface = build(&lens, [4096.0, 4096.0]);
    let texel = DVec2::new(1000.5, 1000.5);
    assert!(lens.unproject(texel.to_array()).is_some());
    let holds = surface.triangles.iter().any(|t| {
        let [a, b, c] = [t.x, t.y, t.z].map(|i| surface.pixels[i as usize]);
        let area = (b - a).perp_dot(c - a);
        let (wa, wb) = (
            (b - texel).perp_dot(c - texel) / area,
            (c - texel).perp_dot(a - texel) / area,
        );
        wa >= -1e-12 && wb >= -1e-12 && 1.0 - wa - wb >= -1e-12
    });
    assert!(
        holds,
        "{} triangles, none over the texel",
        surface.triangles.len()
    );
}

#[test]
fn an_image_one_pixel_across_has_a_surface() {
    let lens = Lens::new([100.0, 100.0, 0.0, 24.5], "brown_conrady", &[0.0; 4]).unwrap();
    assert!(!build(&lens, [1.0, 50.0]).triangles.is_empty());
}

#[test]
fn a_surface_is_built_once_per_calibration_and_the_cache_keeps_to_its_budget() {
    let mut cache = super::SurfaceCache::default();
    let lens = |f: f64| Lens::new([f, f, 99.5, 99.5], "kannala_brandt", &[0.0; 4]).unwrap();
    for _ in 0..3 {
        cache.get(&lens(50.0), [200.0, 200.0]);
    }
    assert_eq!(cache.builds, 1);
    cache.get(&lens(50.0), [100.0, 200.0]);
    assert_eq!(cache.builds, 2, "another image size is another surface");
    // A calibration changing every frame: the cache stays within its budget.
    cache.budget = 4 * super::surface_bytes(&build(&lens(50.0), [200.0, 200.0]));
    for i in 0..20 {
        cache.get(&lens(50.0 + f64::from(i)), [200.0, 200.0]);
    }
    assert!(
        cache.heap_bytes() <= cache.budget,
        "{} > {}",
        cache.heap_bytes(),
        cache.budget
    );
    assert!(cache.surfaces.len() <= 5, "{}", cache.surfaces.len());
}

#[test]
fn a_corrupt_resolution_is_refused_not_meshed() {
    let lens = Lens::new([100.0, 100.0, 50.0, 50.0], "brown_conrady", &[0.0; 4]).unwrap();
    for size in [
        [2f64.powi(40), 2f64.powi(40)],
        [f64::NAN, 10.0],
        [0.0, 10.0],
        [-5.0, 10.0],
    ] {
        assert!(super::check_size(size).is_err(), "{size:?}");
        assert!(build(&lens, size).triangles.is_empty(), "{size:?}");
    }
    assert!(super::check_size([3840.0, 3840.0]).is_ok());
}

#[test]
fn a_lens_whose_corners_do_not_unproject_has_one_border_along_the_cut() {
    // The real X5 (quarter size): its 200-degree circle cuts all four corners off the square image.
    let x5 = INSTA360_X5_NON_UNIFIED;
    let lens = Lens::new(x5.halved_k(2), x5.model, x5.coefficients).unwrap();
    let surface = build(&lens, [960.0, 960.0]);
    assert_eq!(surface.rims.len(), 1);
    // Every rim vertex is on the hull's border or at the lens's last pixel: one step out of it does not unproject.
    for &v in &surface.rims[0] {
        let p = surface.pixels[v as usize];
        let on_hull =
            p.x <= 0.5 + 1e-9 || p.y <= 0.5 + 1e-9 || p.x >= 959.5 - 1e-9 || p.y >= 959.5 - 1e-9;
        let out = p + (p - DVec2::splat(480.0)).normalize() * 1e-3;
        assert!(
            on_hull || lens.unproject(out.to_array()).is_none(),
            "rim vertex {p} inside the domain"
        );
    }
}

#[test]
fn each_texel_is_drawn_on_the_ray_its_calibration_gives_its_centre() {
    // A one-texel target in a 7 x 5 image: texel (5, 1) of the writer's image sits at its calibration coordinate
    // (5, 1), the pixel-centre convention of every writer. The mesh must show it on that pixel's ray.
    let (k, model, coefficients) = ([4.0, 4.0, 3.0, 2.0], "double_sphere", [0.1, 0.6]);
    let lens = Lens::new(k, model, &coefficients).unwrap();
    let surface = build(&lens, [7.0, 5.0]);
    let calibration = camera_model(k, model, &coefficients).unwrap();
    // The texel's centre in texture space is ((5 + 0.5) / 7, (1 + 0.5) / 5): find the triangle that holds it.
    let target = DVec2::new(5.5, 1.5);
    let ray = surface
        .triangles
        .iter()
        .find_map(|t| {
            let [a, b, c] = [t.x, t.y, t.z].map(|i| i as usize);
            let (pa, pb, pc) = (surface.pixels[a], surface.pixels[b], surface.pixels[c]);
            let area = (pb - pa).perp_dot(pc - pa);
            let (wa, wb) = (
                (pb - target).perp_dot(pc - target) / area,
                (pc - target).perp_dot(pa - target) / area,
            );
            let wc = 1.0 - wa - wb;
            (wa >= -1e-12 && wb >= -1e-12 && wc >= -1e-12).then(|| {
                surface.rays[a].as_dvec3() * wa
                    + surface.rays[b].as_dvec3() * wb
                    + surface.rays[c].as_dvec3() * wc
            })
        })
        .unwrap();
    let [u, v] = calibration.project(ray.to_array()).unwrap();
    assert!(
        (u - 5.0).abs() <= TOLERANCE_PX && (v - 1.0).abs() <= TOLERANCE_PX,
        "texel (5, 1) shown at ({u}, {v})"
    );
}
