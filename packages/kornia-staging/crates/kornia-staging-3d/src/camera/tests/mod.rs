use super::*;
use approx::assert_relative_eq;

#[derive(serde::Deserialize)]
struct ProjectionFixture {
    intrinsics: [f64; 4],
    distortion: Vec<f64>,
    points: Vec<[f64; 3]>,
    pixels: Vec<[f64; 2]>,
}

// Public derivative and round-trip seams from slam-rs/tests/camera_jacobians.rs.
fn sweep<
    S: Scalar,
    M: CameraModel<S, IntrinsicJacobian = [[S; N]; 2], UnprojectIntrinsicJacobian = [[S; N]; 3]>,
    const N: usize,
>(
    params: [S; N],
    build: impl Fn([S; N]) -> M,
    step: f64,
    tolerance: f64,
) {
    let camera = build(params);
    let h = c::<S>(step);
    for x in -3..=3 {
        for y in -3..=3 {
            for z in [0.5, 1.0, 4.0] {
                let point = [c::<S>(x as f64 * 0.3), c::<S>(y as f64 * 0.3), c::<S>(z)];
                let Ok(pixel) = camera.project(point) else {
                    continue;
                };
                let mut jp = [[S::zero(); 3]; 2];
                let mut ji = [[S::zero(); N]; 2];
                camera.project_unchecked_with_jacobians(point, Some(&mut jp), Some(&mut ji));
                for i in 0..3 {
                    let mut a = point;
                    let mut b = point;
                    a[i] += h;
                    b[i] -= h;
                    let pa = camera.project_unchecked(a);
                    let pb = camera.project_unchecked(b);
                    for r in 0..2 {
                        let numerical = (pa[r] - pb[r]) / (h + h);
                        let actual = jp[r][i];
                        assert!(
                            (actual - numerical).abs().to_f64()
                                < tolerance * (1.0 + actual.abs().to_f64()),
                            "JP {r},{i}: {} vs {}",
                            actual.to_f64(),
                            numerical.to_f64()
                        );
                    }
                }
                for i in 0..N {
                    let mut a = params;
                    let mut b = params;
                    a[i] += h;
                    b[i] -= h;
                    let pa = build(a).project_unchecked(point);
                    let pb = build(b).project_unchecked(point);
                    for r in 0..2 {
                        let numerical = (pa[r] - pb[r]) / (h + h);
                        let actual = ji[r][i];
                        assert!(
                            (actual - numerical).abs().to_f64()
                                < tolerance * (1.0 + actual.abs().to_f64()),
                            "JI {r},{i}"
                        );
                    }
                }
                let ray = camera.unproject(pixel).unwrap();
                let norm = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
                for i in 0..3 {
                    assert!((ray[i] - point[i] / norm).abs().to_f64() < tolerance);
                }
                let mut up = [[S::zero(); 2]; 3];
                let mut ui = [[S::zero(); N]; 3];
                camera
                    .unproject_with_jacobians(pixel, Some(&mut up), Some(&mut ui))
                    .unwrap();
                for i in 0..2 {
                    let mut a = pixel;
                    let mut b = pixel;
                    a[i] += h;
                    b[i] -= h;
                    let pa = camera.unproject(a).unwrap();
                    let pb = camera.unproject(b).unwrap();
                    for r in 0..3 {
                        let numerical = (pa[r] - pb[r]) / (h + h);
                        assert!((up[r][i] - numerical).abs().to_f64() < tolerance);
                    }
                }
                for i in 0..N {
                    let mut a = params;
                    let mut b = params;
                    a[i] += h;
                    b[i] -= h;
                    let pa = build(a).unproject(pixel).unwrap();
                    let pb = build(b).unproject(pixel).unwrap();
                    for r in 0..3 {
                        let numerical = (pa[r] - pb[r]) / (h + h);
                        assert!(
                            (ui[r][i] - numerical).abs().to_f64()
                                < tolerance * (1.0 + ui[r][i].abs().to_f64()),
                            "JU {r},{i}: {} vs {}, point {:?}, step {step}",
                            ui[r][i].to_f64(),
                            numerical.to_f64(),
                            point.map(|v| v.to_f64())
                        );
                    }
                }
            }
        }
    }
}

fn right_front() -> KannalaBrandt4<f64> {
    KannalaBrandt4::new([
        630.6917724609375,
        628.777587890625,
        946.6721801757812,
        539.53125,
        0.07725944370031357,
        -0.06258341670036316,
        0.08006518334150314,
        -0.02879575826227665,
    ])
    .expect("valid camera calibration")
}

mod brown;
mod double_sphere;
mod equirectangular;
mod eucm;
mod fisheye624;
#[cfg(feature = "serde")]
mod formats;
#[cfg(feature = "serde")]
mod insta360;
mod kb4;
mod mei;
mod pinhole;
mod regressions;

#[test]
fn inverse_stops_backtracking_when_the_candidate_cannot_move() {
    let calls = std::cell::Cell::new(0usize);
    let result = super::newton2([1.0f32, 0.0], |_, jacobian| {
        calls.set(calls.get() + 1);
        *jacobian = [[1e20, 0.0], [0.0, 1e10]];
        [1.001, 0.0]
    });
    assert_eq!(result, Err(super::UnprojectError::NoConvergence));
    assert!(
        calls.get() <= 2,
        "{} identical candidates evaluated",
        calls.get()
    );
}

#[cfg(feature = "serde")]
mod basalt;

#[test]
fn to_f32_narrows_every_parameter_and_refuses_an_invalid_narrowed_model() {
    let kb4 = [400.0, 400.0, 320.0, 240.0, 0.01, -0.002, 0.0003, 0.0];
    let mut fisheye = [0.0; 16];
    fisheye[..4].copy_from_slice(&[400.0, 400.0, 320.0, 240.0]);
    let models = [
        CameraModelKind::Pinhole(Pinhole::new([400.1, 410.2, 320.3, 240.4]).unwrap()),
        CameraModelKind::Kb4(KannalaBrandt4::new(kb4).unwrap()),
        CameraModelKind::BrownConrady(BrownConrady::new([1.0; 18], Some(0.7)).unwrap()),
        CameraModelKind::Fisheye624(Fisheye624::new(fisheye).unwrap()),
        CameraModelKind::DoubleSphere(
            DoubleSphere::new([400.1, 410.2, 320.3, 240.4, -0.2, 0.6]).unwrap(),
        ),
        CameraModelKind::Eucm(Eucm::new([400.1, 410.2, 320.3, 240.4, 0.6, 1.1]).unwrap()),
        CameraModelKind::Equirectangular(
            Equirectangular::new([305.6, 305.6, 959.5, 479.5, 3.0]).unwrap(),
        ),
        CameraModelKind::Mei(
            Mei::new(
                [400.1, 410.2, 320.3, 240.4, 2.3],
                1.75,
                MeiDistortion::V3 {
                    k: [0.1, 0.0, 0.0],
                    p: [1e-4, 0.0],
                },
            )
            .unwrap(),
        ),
        CameraModelKind::Mei(
            Mei::new(
                [400.1, 410.2, 320.3, 240.4, 2.3],
                1.75,
                MeiDistortion::V6 { d: [1e-3; 13] },
            )
            .unwrap(),
        ),
    ];
    for model in models {
        let narrowed = model.to_f32().unwrap();
        let expected = match model {
            CameraModelKind::Pinhole(m) => {
                CameraModelKind::Pinhole(Pinhole::new(m.params().map(|v| v as f32)).unwrap())
            }
            CameraModelKind::Kb4(m) => {
                CameraModelKind::Kb4(KannalaBrandt4::new(m.params().map(|v| v as f32)).unwrap())
            }
            CameraModelKind::BrownConrady(m) => CameraModelKind::BrownConrady(
                BrownConrady::new(
                    m.params().map(|v| v as f32),
                    m.valid_radius().map(|v| v as f32),
                )
                .unwrap(),
            ),
            CameraModelKind::Fisheye624(m) => {
                CameraModelKind::Fisheye624(Fisheye624::new(m.params().map(|v| v as f32)).unwrap())
            }
            CameraModelKind::DoubleSphere(m) => CameraModelKind::DoubleSphere(
                DoubleSphere::new(m.params().map(|v| v as f32)).unwrap(),
            ),
            CameraModelKind::Eucm(m) => {
                CameraModelKind::Eucm(Eucm::new(m.params().map(|v| v as f32)).unwrap())
            }
            CameraModelKind::Equirectangular(m) => CameraModelKind::Equirectangular(
                Equirectangular::new(m.params().map(|v| v as f32)).unwrap(),
            ),
            CameraModelKind::Mei(m) => {
                let distortion = match m.distortion() {
                    MeiDistortion::V3 { k, p } => MeiDistortion::V3 {
                        k: k.map(|v| v as f32),
                        p: p.map(|v| v as f32),
                    },
                    MeiDistortion::V6 { d } => MeiDistortion::V6 {
                        d: d.map(|v| v as f32),
                    },
                };
                CameraModelKind::Mei(
                    Mei::new(
                        m.params().map(|v| v as f32),
                        m.half_field_rad() as f32,
                        distortion,
                    )
                    .unwrap(),
                )
            }
        };
        assert_eq!(narrowed, expected);
    }
    // A focal length past f32's range narrows to infinity: no camera.
    let huge = CameraModelKind::Pinhole(Pinhole::new([1e300, 400.0, 320.0, 240.0]).unwrap());
    assert!(huge.to_f32().is_none());
}

#[test]
fn four_projections_preserve_scalar_pixels_and_rejections() {
    fn check(model: impl CameraModel<f32>) {
        let mut points = [
            [0.1, -0.4, 0.9],
            [-0.2, 0.3, 0.6],
            [0.05, 0.2, 0.4],
            [-0.3, -0.1, 1.0],
        ];
        for p in [
            points[1],
            [0.0, 0.0, 1.0],
            [0.0; 3],
            [1.0, 1.0, -1.0],
            [f32::NAN, 1.0, 0.5],
            [f32::MAX, 2.0, 1.0],
        ] {
            points[1] = p;
            assert_eq!(
                model.project_four(points),
                points.map(|point| model.project(point))
            );
        }
    }
    let mut params = [0.0; 18];
    params[..8].copy_from_slice(&[320.0, 318.0, 240.0, 210.0, -0.1, 0.03, 0.001, -0.001]);
    check(BrownConrady::new(params, Some(1.0)).unwrap());
    check(KannalaBrandt4::new([320.0, 318.0, 240.0, 210.0, -0.1, 0.03, 0.001, -0.001]).unwrap());
    check(DoubleSphere::new([320.0, 318.0, 240.0, 210.0, 0.4, 0.55]).unwrap());
}
