//! Camera arithmetic against the pinned Brush oracle.
use brush_render::kernels::camera_model::{
    CameraModel as BrushModel, kannala_brandt_4::KannalaBrandt4Params,
    radial_tangential_8::RadialTangential8Params,
};
use glam::{Vec2, Vec4};
use gsplat_core::{Camera, CameraModel};

#[test]
fn world_to_camera_matches_brush_for_oblique_poses() {
    for angle in [0.1, 0.37, 0.81, 1.43] {
        let camera = Camera {
            position: glam::Vec3::new(1.234, -2.567, 0.392),
            rotation: glam::Quat::from_euler(glam::EulerRot::XYZ, angle, -0.71, 1.2),
            fov_x: 0.8,
            fov_y: 0.6,
            center_uv: Vec2::new(0.48, 0.52),
            size: glam::uvec2(1280, 720),
            model: CameraModel::Pinhole,
        };
        let brush = brush_render::camera::Camera::new(
            camera.position,
            camera.rotation,
            camera.fov_x,
            camera.fov_y,
            camera.center_uv,
            BrushModel::Pinhole,
        );
        assert_eq!(
            camera.view_from_world(),
            glam::Mat4::from(brush.world_to_local())
        );
    }
}

#[test]
fn fold_culling_matches_brush_for_phone_ultrawide() {
    let [k1, k2, k3, k4] = [0.278781, 0.464781, -0.148871, -0.150010];
    let ours = CameraModel::KannalaBrandt4 { k1, k2, k3, k4 };
    let brush = BrushModel::KannalaBrandt4(KannalaBrandt4Params { k1, k2, k3, k4 });
    assert!((ours.max_render_theta().to_degrees() - 65.0).abs() < 0.1);
    assert!(
        (ours.max_render_theta() - brush_render::camera::max_render_theta(&brush)).abs() < 1e-12
    );
    for fov in [0.5, 1.0, 1.8, 2.1] {
        assert_eq!(
            ours.fov_to_focal(fov, 1280),
            brush_render::camera::fov_to_focal(fov, 1280, &brush)
        );
    }
}

#[test]
fn off_center_radial_jacobian_clamp_matches_brush() {
    let [k1, k2, k3, k4, k5, k6, p1, p2] = [0.15, 0.08, 0.02, 0.03, 0.0, 0.0, 0.001, -0.002];
    let model = BrushModel::RadialTangential8(RadialTangential8Params {
        k1,
        k2,
        k3,
        k4,
        k5,
        k6,
        p1,
        p2,
    });
    let ours = Camera {
        model: CameraModel::RadialTangential8 {
            k1,
            k2,
            k3,
            k4,
            k5,
            k6,
            p1,
            p2,
        },
        size: glam::uvec2(1920, 1080),
        position: glam::Vec3::ZERO,
        rotation: glam::Quat::IDENTITY,
        fov_x: 1.8,
        fov_y: 1.2,
        center_uv: Vec2::new(0.48, 0.52),
    };
    let brush = brush_render::camera::Camera::new(
        ours.position,
        ours.rotation,
        ours.fov_x,
        ours.fov_y,
        ours.center_uv,
        model,
    );
    let reference = brush_render::camera::calculate_jacobian_clamp_limits(
        ours.size,
        brush.build_pinhole_params(ours.size),
        model,
    );
    let limits = ours.clamp_limits();
    assert_eq!(
        limits.clamps,
        Vec4::new(
            reference.lim_neg_x,
            reference.lim_neg_y,
            reference.lim_pos_x,
            reference.lim_pos_y
        )
    );
    assert_eq!(limits.radial_limit, reference.lim_r);
    assert_eq!(
        limits.half_max_render_fov,
        brush_render::camera::half_max_render_fov(&brush, ours.size)
    );
}

#[test]
fn half_max_render_fov_matches_brush_across_models() {
    let cases: [(&str, glam::UVec2, f64, f64, CameraModel, BrushModel); 5] = [
        (
            "pinhole",
            glam::uvec2(1280, 720),
            1.1,
            0.7,
            CameraModel::Pinhole,
            BrushModel::Pinhole,
        ),
        (
            "kb4-phone",
            glam::uvec2(1280, 720),
            1.8,
            1.4,
            CameraModel::KannalaBrandt4 {
                k1: 0.278781,
                k2: 0.464781,
                k3: -0.148871,
                k4: -0.150010,
            },
            BrushModel::KannalaBrandt4(KannalaBrandt4Params {
                k1: 0.278781,
                k2: 0.464781,
                k3: -0.148871,
                k4: -0.150010,
            }),
        ),
        (
            "garden-rt8",
            glam::uvec2(1280, 720),
            1.6,
            1.1,
            CameraModel::RadialTangential8 {
                k1: -0.12,
                k2: 0.025,
                k3: -0.001,
                k4: 0.001,
                k5: -0.0002,
                k6: 0.00001,
                p1: 0.0008,
                p2: -0.0005,
            },
            BrushModel::RadialTangential8(RadialTangential8Params {
                k1: -0.12,
                k2: 0.025,
                k3: -0.001,
                k4: 0.001,
                k5: -0.0002,
                k6: 0.00001,
                p1: 0.0008,
                p2: -0.0005,
            }),
        ),
        (
            "booster-x5-rt8",
            glam::uvec2(1280, 1088),
            1.97,
            1.73,
            CameraModel::RadialTangential8 {
                k1: 3.856_483_2,
                k2: 1.491_885,
                k3: 0.030_165_09,
                k4: 4.219_401_4,
                k5: 2.761_453,
                k6: 0.263_771_24,
                p1: -0.000_219_69,
                p2: -0.000_163_07,
            },
            BrushModel::RadialTangential8(RadialTangential8Params {
                k1: 3.856_483_2,
                k2: 1.491_885,
                k3: 0.030_165_09,
                k4: 4.219_401_4,
                k5: 2.761_453,
                k6: 0.263_771_24,
                p1: -0.000_219_69,
                p2: -0.000_163_07,
            }),
        ),
        (
            "folding-rt8-b2",
            glam::uvec2(1280, 720),
            1.6,
            1.2,
            CameraModel::RadialTangential8 {
                k1: -0.2,
                k2: 0.012,
                k3: 0.0,
                k4: 0.0,
                k5: 0.0,
                k6: 0.0,
                p1: 0.0,
                p2: 0.0,
            },
            BrushModel::RadialTangential8(RadialTangential8Params {
                k1: -0.2,
                k2: 0.012,
                k3: 0.0,
                k4: 0.0,
                k5: 0.0,
                k6: 0.0,
                p1: 0.0,
                p2: 0.0,
            }),
        ),
    ];

    for (name, size, fov_x, fov_y, ours_model, brush_model) in cases {
        let ours = Camera {
            position: glam::Vec3::ZERO,
            rotation: glam::Quat::IDENTITY,
            fov_x,
            fov_y,
            center_uv: Vec2::new(0.49, 0.51),
            size,
            model: ours_model,
        };
        let brush = brush_render::camera::Camera::new(
            ours.position,
            ours.rotation,
            ours.fov_x,
            ours.fov_y,
            ours.center_uv,
            brush_model,
        );
        assert!(
            (ours_model.max_render_theta() - brush_render::camera::max_render_theta(&brush_model))
                .abs()
                < 1e-12,
            "{name}: max_render_theta mismatch"
        );
        let ours_limits = ours.clamp_limits();
        let brush_fov = brush_render::camera::half_max_render_fov(&brush, size);
        assert_eq!(
            ours_limits.half_max_render_fov, brush_fov,
            "{name}: half_max_render_fov mismatch"
        );
    }
}
