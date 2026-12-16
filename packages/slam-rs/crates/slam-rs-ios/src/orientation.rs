//! Upright orientation helpers following dataforge's rotated-sensor rule (`capture:orientation_quarter_turns_ccw`).
//! A run is recorded turned upright by `q` quarter turns counter-clockwise, chosen from gravity at Start; live
//! tracking stays on raw sensor frames (`q = 0`).

use nalgebra::{Isometry3, Rotation3, UnitQuaternion, Vector3};

/// `rig_R_cam0`: the upright rig's axes from the sensor camera's (`Rz(-90 * q)`, x right, y down, z forward).
pub fn rig_from_sensor_camera(q: u8) -> UnitQuaternion<f64> {
    UnitQuaternion::from_axis_angle(
        &Vector3::z_axis(),
        -f64::from(q % 4) * std::f64::consts::FRAC_PI_2,
    )
}

/// `rig_T_imu` of a run turned by `q` (ARKitScenes' rule; at `q = 0` it is the sensor camera's `cam_T_imu`).
pub fn rig_from_imu(q: u8) -> UnitQuaternion<f64> {
    let rule = Rotation3::from_axis_angle(
        &Vector3::z_axis(),
        f64::from(3 - i32::from(q % 4)) * std::f64::consts::FRAC_PI_2,
    ) * Rotation3::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
    UnitQuaternion::from_rotation_matrix(&rule)
}

/// Quarter turns counter-clockwise that make the sensor image upright from specific force in device coordinates.
pub fn quarter_turns_from_gravity(specific_force_device: [f64; 3]) -> u8 {
    let up = Vector3::from(specific_force_device);
    let up_cam = rig_from_imu(0) * up;
    (0..4u8)
        .max_by(|&a, &b| {
            let ya = -(rig_from_sensor_camera(a) * up_cam).y;
            let yb = -(rig_from_sensor_camera(b) * up_cam).y;
            ya.total_cmp(&yb)
        })
        .unwrap_or(0)
}

/// Pinhole intrinsics `[fx, fy, cx, cy]` and resolution after turning the image `q` quarter turns counter-clockwise.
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

/// Map a 2D pixel coordinate `(u, v)` from sensor frame (`w x h`) into the upright image turned `q` quarter turns CCW.
pub fn upright_pixel(uv: [f32; 2], resolution: [usize; 2], q: u8) -> [f32; 2] {
    let [u, v] = uv;
    let (w, h) = (resolution[0] as f32, resolution[1] as f32);
    match q % 4 {
        1 => [v, (w - 1.0) - u],
        2 => [(w - 1.0) - u, (h - 1.0) - v],
        3 => [(h - 1.0) - v, u],
        _ => [u, v],
    }
}

/// `world_T_cam` from `world_T_imu` and `imu_T_cam`.
pub fn world_from_camera(
    world_from_imu: &Isometry3<f64>,
    imu_from_camera: &Isometry3<f64>,
) -> Isometry3<f64> {
    world_from_imu * imu_from_camera
}

/// `world_T_rig` of a sensor camera pose in a run turned by `q`.
pub fn world_from_rig(world_from_sensor_camera: &Isometry3<f64>, q: u8) -> Isometry3<f64> {
    let mut pose = *world_from_sensor_camera;
    pose.rotation *= rig_from_sensor_camera(q).inverse();
    pose
}

/// Human-readable orientation label for the top control bar.
pub fn describe(q: u8) -> &'static str {
    match q % 4 {
        0 => "landscape, USB-C right",
        1 => "portrait, upside down",
        2 => "landscape, USB-C left",
        _ => "portrait",
    }
}

/// Recorded image clockwise rotation in degrees, matching ARKitScenes' `image_rotation_cw_deg`.
pub fn image_rotation_cw_deg(q: u8) -> f64 {
    f64::from((4 - q % 4) % 4) * 90.0
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn gravity_selects_each_upright_quarter_turn() {
        // CoreMotion accel at rest is -g along up; specific force is +9.81 along device up.
        assert_eq!(quarter_turns_from_gravity([9.81, 0.0, 0.0]), 0);
        assert_eq!(quarter_turns_from_gravity([0.0, -9.81, 0.0]), 1);
        assert_eq!(quarter_turns_from_gravity([-9.81, 0.0, 0.0]), 2);
        assert_eq!(quarter_turns_from_gravity([0.0, 9.81, 0.0]), 3);
    }

    #[test]
    fn upright_intrinsics_and_pixels_rotate_consistently() {
        let (k, res) = upright_intrinsics([1000.0, 1000.0, 100.0, 200.0], [1920, 1440], 3);
        assert_eq!(res, [1440, 1920]);
        assert_eq!(k, [1000.0, 1000.0, 1239.0, 100.0]);
        assert_eq!(
            upright_pixel([100.0, 200.0], [1920, 1440], 3),
            [1239.0, 100.0]
        );
    }
}
