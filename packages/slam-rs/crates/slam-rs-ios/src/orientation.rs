//! The upright rule of dataforge's rotated-sensor releases (ARKitScenes' `capture:orientation_quarter_turns_ccw`): a
//! run is recorded turned upright by `q` quarter turns counter-clockwise, set from gravity at Start. The image, its K
//! and every pose turn together; `rig_T_imu = Rz((3 - q) * 90 deg) * Rx(180 deg)`. Live tracking keeps the sensor
//! frames (q = 0) and its own calibration; only what is recorded and shown is turned.

use nalgebra::{Isometry3, Rotation3, UnitQuaternion, Vector3};

/// `rig_R_cam0`: the upright rig's axes from the sensor camera's (`Rz(-90 q)`, x right, y down, z forward).
pub fn rig_from_sensor_camera(q: u8) -> UnitQuaternion<f64> {
    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -f64::from(q % 4) * std::f64::consts::FRAC_PI_2)
}

/// `rig_T_imu` of a run turned by `q` (ARKitScenes' rule; at q = 0 it is the sensor camera's `cam_T_imu`).
pub fn rig_from_imu(q: u8) -> UnitQuaternion<f64> {
    let rule = Rotation3::from_axis_angle(&Vector3::z_axis(), f64::from(3 - i32::from(q % 4)) * std::f64::consts::FRAC_PI_2)
        * Rotation3::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
    UnitQuaternion::from_rotation_matrix(&rule)
}

/// The quarter turns that make the sensor image upright, from the specific force in the device (CoreMotion) frame: the
/// one that brings gravity's "up" closest to image up.
pub fn quarter_turns_from_gravity(specific_force_device: [f64; 3]) -> u8 {
    let up = Vector3::from(specific_force_device);
    // The sensor camera's axes in device coordinates are the columns of imu_R_cam0, which at q = 0 is rig_from_imu(0)'s
    // inverse; up in the sensor camera frame is cam0_R_imu * up.
    let up_cam = rig_from_imu(0) * up;
    (0..4u8)
        .max_by(|&a, &b| {
            let ya = -(rig_from_sensor_camera(a) * up_cam).y;
            let yb = -(rig_from_sensor_camera(b) * up_cam).y;
            ya.total_cmp(&yb)
        })
        .unwrap_or(0)
}

/// Pinhole intrinsics `[fx, fy, cx, cy]` and resolution after turning the image `q` quarter turns counter-clockwise
/// (pixel centres: a `w`-wide row maps x to `w - 1 - x`).
pub fn upright_intrinsics(k: [f64; 4], resolution: [usize; 2], q: u8) -> ([f64; 4], [usize; 2]) {
    let [fx, fy, cx, cy] = k;
    let [w, h] = resolution;
    let (wf, hf) = (w as f64, h as f64);
    match q % 4 {
        1 => ([fy, fx, cy, wf - 1.0 - cx], [h, w]),
        2 => ([fx, fy, wf - 1.0 - cx, hf - 1.0 - cy], [w, h]),
        3 => ([fy, fx, hf - 1.0 - cy, cx], [h, w]),
        _ => (k, resolution),
    }
}

/// `world_T_cam` of the estimator's `world_T_imu` and its `imu_T_cam`: the pose of the camera, not of the IMU.
pub fn world_from_camera(world_from_imu: &Isometry3<f64>, imu_from_camera: &Isometry3<f64>) -> Isometry3<f64> {
    world_from_imu * imu_from_camera
}

/// `world_T_rig` of a sensor camera pose in a run turned by `q`.
pub fn world_from_rig(world_from_sensor_camera: &Isometry3<f64>, q: u8) -> Isometry3<f64> {
    let mut pose = *world_from_sensor_camera;
    pose.rotation *= rig_from_sensor_camera(q).inverse();
    pose
}

/// The run's orientation in words, for the top bar.
pub fn describe(q: u8) -> &'static str {
    match q % 4 {
        0 => "landscape, USB-C right",
        1 => "portrait, upside down",
        2 => "landscape, USB-C left",
        _ => "portrait",
    }
}

/// How the recorded image was turned, as ARKitScenes' `image_rotation_cw_deg` states it.
pub fn image_rotation_cw_deg(q: u8) -> f64 {
    f64::from((4 - q % 4) % 4) * 90.0
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Point3, Translation3};

    fn matrix(q: &UnitQuaternion<f64>) -> Matrix3<f64> {
        *q.to_rotation_matrix().matrix()
    }

    fn close(a: &Matrix3<f64>, b: &Matrix3<f64>) -> bool {
        (a - b).abs().max() < 1e-9
    }

    #[test]
    fn at_q0_the_rule_is_the_clips_imu_from_camera() {
        // The 41126458 clip's T_imu_cam: 180 deg about (1, -1, 0) / sqrt 2 (symmetric, so also cam_T_imu).
        let clip = Matrix3::new(0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0);
        assert!(close(&matrix(&rig_from_imu(0)), &clip));
    }

    #[test]
    fn the_rule_at_q_is_the_sensor_rule_turned_by_q() {
        for q in 0..4 {
            let turned = rig_from_sensor_camera(q) * rig_from_imu(0);
            assert!(close(&matrix(&turned), &matrix(&rig_from_imu(q))), "q {q}");
        }
    }

    #[test]
    fn gravity_gives_the_quarter_turns_of_each_way_to_hold_the_ipad() {
        // Specific force points up: device +x up = landscape, USB-C right (the sensor's own orientation).
        assert_eq!(quarter_turns_from_gravity([9.8, 0.0, 0.0]), 0);
        assert_eq!(quarter_turns_from_gravity([0.0, 9.8, 0.0]), 3, "portrait, top edge up");
        assert_eq!(quarter_turns_from_gravity([-9.8, 0.0, 0.0]), 2, "landscape, USB-C left");
        assert_eq!(quarter_turns_from_gravity([0.0, -9.8, 0.0]), 1, "portrait upside down");
        // Tilted back 31 deg in landscape (walk-0's upright run: +8.4 x, +5.1 z) is still q 0.
        assert_eq!(quarter_turns_from_gravity([8.4, 0.1, 5.1]), 0);
    }

    #[test]
    fn upright_gravity_points_up_in_the_turned_image() {
        for (force, q) in [([9.8, 0.0, 0.0], 0u8), ([0.0, 9.8, 0.0], 3), ([-9.8, 0.0, 0.0], 2), ([0.0, -9.8, 0.0], 1)] {
            let up_rig = rig_from_imu(q) * Vector3::from(force).normalize();
            assert!((up_rig - Vector3::new(0.0, -1.0, 0.0)).norm() < 1e-9, "q {q}: up {up_rig}");
        }
    }

    #[test]
    fn intrinsics_turn_with_the_image() {
        let k = [500.0, 510.0, 300.0, 200.0];
        let ([fx, fy, cx, cy], res) = upright_intrinsics(k, [640, 480], 1);
        assert_eq!((fx, fy, cx, cy, res), (510.0, 500.0, 200.0, 339.0, [480, 640]));
        // A point projected before turning lands where the turned image puts that pixel.
        let p = Vector3::new(0.3, -0.2, 2.0);
        let project = |k: [f64; 4], v: Vector3<f64>| (k[0] * v.x / v.z + k[2], k[1] * v.y / v.z + k[3]);
        let (u0, v0) = project(k, p);
        for q in 0..4u8 {
            let (kq, _) = upright_intrinsics(k, [640, 480], q);
            let (u, v) = project(kq, rig_from_sensor_camera(q) * p);
            let expected = match q {
                1 => (v0, 639.0 - u0),
                2 => (639.0 - u0, 479.0 - v0),
                3 => (479.0 - v0, u0),
                _ => (u0, v0),
            };
            assert!((u - expected.0).abs() < 1e-9 && (v - expected.1).abs() < 1e-9, "q {q}");
        }
    }

    #[test]
    fn the_logged_pose_is_the_cameras_not_the_imus() {
        let world_from_imu = Isometry3::from_parts(
            Translation3::new(1.0, 2.0, 3.0),
            UnitQuaternion::from_euler_angles(0.1, -0.4, 1.2),
        );
        let imu_from_camera = Isometry3::from_parts(Translation3::new(0.07, 0.05, 0.005), rig_from_imu(0).inverse());
        let pose = world_from_camera(&world_from_imu, &imu_from_camera);
        let expected = world_from_imu.rotation * imu_from_camera.rotation;
        assert!(pose.rotation.angle_to(&expected) < 1e-12);
        assert!((pose.translation.vector - (world_from_imu * Point3::new(0.07, 0.05, 0.005)).coords).norm() < 1e-12);
        // walk-1's bug: the IMU rotation is 180 deg off the camera's.
        assert!((pose.rotation.angle_to(&world_from_imu.rotation) - std::f64::consts::PI).abs() < 1e-9);
    }

    #[test]
    fn a_turned_rig_keeps_the_cameras_position_and_turns_its_axes() {
        let camera = Isometry3::from_parts(Translation3::new(1.0, 0.0, 0.0), UnitQuaternion::identity());
        let rig = world_from_rig(&camera, 1);
        assert_eq!(rig.translation, camera.translation);
        // Turned a quarter counter-clockwise, the old bottom edge is on the right: the rig's x is the sensor camera's +y.
        assert!((rig.rotation * Vector3::x() - Vector3::new(0.0, 1.0, 0.0)).norm() < 1e-9);
        assert_eq!(image_rotation_cw_deg(1), 270.0);
        assert_eq!(describe(3), "portrait");
    }
}
