//! Python adapters for the catalog rules owned by slam-rs.
use crate::value_error;
use numpy::{PyArray1, PyArray2, PyArrayMethods, ToPyArray};
use pyo3::prelude::*;
use slam_rs::calib::{
    CameraParts, ImuParts,
    catalog::{CameraStatics, ImuStatics},
};
use slam_rs::catalog;

#[pyfunction]
#[pyo3(signature = (index, statics, downscale, imu_t_rig=None))]
fn catalog_camera_calib<'py>(
    py: Python<'py>,
    index: usize,
    statics: &Bound<'py, PyAny>,
    downscale: i64,
    imu_t_rig: Option<[f64; 16]>,
) -> PyResult<Bound<'py, PyAny>> {
    let raw = CameraStatics {
        distortion_model: statics.getattr("distortion_model")?.extract()?,
        distortion_coefficients: statics.getattr("distortion_coefficients")?.extract()?,
        image_from_camera: statics.getattr("image_from_camera")?.extract()?,
        resolution_wh: statics.getattr("resolution_wh")?.extract()?,
        transform_mat3x3: statics.getattr("transform_mat3x3")?.extract()?,
        transform_translation: statics.getattr("transform_translation")?.extract()?,
        transform_relation: statics.getattr("transform_relation")?.extract()?,
        distortion_valid_radius: statics.getattr("distortion_valid_radius")?.extract()?,
        rolling_shutter_readout_s: statics.getattr("rolling_shutter_readout_s")?.extract()?,
    };
    let mut cam = CameraParts::from_catalog_statics(index, &raw, downscale).map_err(value_error)?;
    if let Some(imu_t_rig) = imu_t_rig {
        cam.imu_t_cam_row_major = catalog::imu_t_cam(&imu_t_rig, &cam.imu_t_cam_row_major);
    }
    let pose = PyArray1::from_slice(py, &cam.imu_t_cam_row_major).reshape([4, 4])?;
    py.import("slam_rs.rig")?.getattr("CameraCalib")?.call1((
        index,
        cam.width,
        cam.height,
        cam.fx,
        cam.fy,
        cam.cx,
        cam.cy,
        cam.model,
        cam.distortion.to_pyarray(py),
        cam.distortion_valid_radius,
        cam.readout_s,
        pose,
    ))
}

#[pyfunction]
fn catalog_imu_calib<'py>(
    py: Python<'py>,
    calibration: &Bound<'py, PyAny>,
    imu_t_body: &Bound<'py, PyAny>,
    applied_time_shift_ns: i64,
    gravity_ms2: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let raw = ImuStatics {
        rate_hz: calibration.getattr("rate_hz")?.extract()?,
        gyro_noise_density: calibration.getattr("gyro_noise_density")?.extract()?,
        accel_noise_density: calibration.getattr("accel_noise_density")?.extract()?,
        gyro_bias_random_walk: calibration.getattr("gyro_bias_random_walk")?.extract()?,
        accel_bias_random_walk: calibration.getattr("accel_bias_random_walk")?.extract()?,
        applied_time_shift_ns,
        gravity_ms2,
    };
    let imu = ImuParts::from_catalog_statics(&raw).map_err(value_error)?;
    py.import("slam_rs.rig")?.getattr("ImuCalib")?.call1((
        imu.frequency_hz,
        imu.gyro_noise_std,
        imu.accel_noise_std,
        imu.gyro_bias_std,
        imu.accel_bias_std,
        imu.cam_time_offset_ns,
        imu.gravity_ms2,
        imu_t_body,
    ))
}

#[pyfunction]
fn catalog_frame_nearest_anchor(
    times: Vec<i64>,
    cursor: usize,
    anchor_t_ns: i64,
    tolerance_ns: i64,
) -> (Option<usize>, usize) {
    catalog::frame_nearest_anchor(&times, cursor, anchor_t_ns, tolerance_ns)
}

type FrameMatches<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<i64>>);
#[pyfunction]
fn catalog_match_framesets(
    py: Python<'_>,
    camera_t_ns: Vec<Vec<i64>>,
    tolerance_ns: i64,
) -> PyResult<FrameMatches<'_>> {
    let cameras: Vec<&[i64]> = camera_t_ns.iter().map(Vec::as_slice).collect();
    let sets = catalog::match_framesets(&cameras, tolerance_ns).map_err(value_error)?;
    if sets.is_empty() {
        return Err(value_error(format!(
            "no frameset has all {} cameras within {tolerance_ns} ns of camera 0",
            cameras.len()
        )));
    }
    let times: Vec<i64> = sets.iter().map(|s| s.0).collect();
    let indices: Vec<Vec<i64>> = sets
        .iter()
        .map(|s| s.1.iter().map(|&i| i as i64).collect())
        .collect();
    Ok((times.to_pyarray(py), PyArray2::from_vec2(py, &indices)?))
}

#[pyfunction]
fn catalog_pair_imu<'py>(
    py: Python<'py>,
    gyro_t_ns: Vec<i64>,
    gyro_rad_s: Vec<[f64; 3]>,
    accel_t_ns: Vec<i64>,
    accel_m_s2: Vec<[f64; 3]>,
) -> PyResult<Bound<'py, PyAny>> {
    if gyro_t_ns.len() != gyro_rad_s.len() || accel_t_ns.len() != accel_m_s2.len() {
        return Err(value_error("IMU timestamp and measurement counts differ"));
    }
    let rows = catalog::pair_imu(
        gyro_t_ns.into_iter().zip(gyro_rad_s).collect(),
        accel_t_ns.into_iter().zip(accel_m_s2).collect(),
    )
    .map_err(value_error)?;
    let times: Vec<i64> = rows.iter().map(|r| r.t_ns).collect();
    // Empty synchronized streams still have shape (0, 3).
    let flat_axis = |f: fn(&catalog::ImuRow) -> [f64; 3]| -> PyResult<Bound<'py, PyArray2<f64>>> {
        let data: Vec<f64> = rows.iter().flat_map(f).collect();
        PyArray1::from_vec(py, data).reshape([rows.len(), 3])
    };
    py.import("slam_rs.catalog_timing")?
        .getattr("ImuStream")?
        .call1((
            times.to_pyarray(py),
            flat_axis(|r| r.gyro)?,
            flat_axis(|r| r.accel)?,
        ))
}

#[pyfunction]
#[pyo3(signature = (columns, rig=None, imu=None))]
fn catalog_rig_layout(
    columns: Vec<(String, String)>,
    rig: Option<&str>,
    imu: Option<&str>,
) -> PyResult<(String, Vec<String>, String)> {
    let columns: Vec<catalog::LayoutColumn<'_>> = columns
        .iter()
        .map(|(entity, component)| catalog::LayoutColumn { entity, component })
        .collect();
    let layout = catalog::rig_layout(&columns, rig, imu).map_err(value_error)?;
    Ok((layout.rig, layout.cameras, layout.imu))
}

#[pyfunction]
#[pyo3(signature = (cameras, names, wanted=None))]
fn catalog_select_cameras(
    cameras: Vec<String>,
    names: Vec<Option<String>>,
    wanted: Option<Vec<String>>,
) -> PyResult<Vec<usize>> {
    catalog::select_cameras(&cameras, &names, wanted.as_deref()).map_err(value_error)
}

#[pyfunction]
fn catalog_frameset_tolerance(camera_t_ns: Vec<Vec<i64>>) -> PyResult<i64> {
    let cameras: Vec<&[i64]> = camera_t_ns.iter().map(Vec::as_slice).collect();
    catalog::frameset_tolerance_ns(&cameras).map_err(value_error)
}

#[pyfunction]
#[pyo3(signature = (first_video_ns, capture_start_ns=None))]
fn catalog_video_time_offset(first_video_ns: i64, capture_start_ns: Option<i64>) -> PyResult<i64> {
    catalog::video_time_offset_ns(first_video_ns, capture_start_ns).map_err(value_error)
}

fn stored_transform(
    translation: [f64; 3],
    mat3x3: Option<[f64; 9]>,
    quaternion_xyzw: Option<[f64; 4]>,
    relation: Option<i64>,
) -> catalog::StoredTransform {
    catalog::StoredTransform {
        mat3x3,
        quaternion_xyzw,
        translation,
        relation,
    }
}

#[pyfunction]
#[pyo3(signature = (translation, mat3x3=None, quaternion_xyzw=None, relation=None))]
fn catalog_imu_t_rig(
    translation: [f64; 3],
    mat3x3: Option<[f64; 9]>,
    quaternion_xyzw: Option<[f64; 4]>,
    relation: Option<i64>,
) -> PyResult<[f64; 16]> {
    stored_transform(translation, mat3x3, quaternion_xyzw, relation)
        .sensor_t_rig()
        .map_err(value_error)
}

#[pyfunction]
#[pyo3(signature = (translation, mat3x3=None, quaternion_xyzw=None, relation=None))]
fn catalog_child_from_parent(
    translation: [f64; 3],
    mat3x3: Option<[f64; 9]>,
    quaternion_xyzw: Option<[f64; 4]>,
    relation: Option<i64>,
) -> PyResult<([f64; 9], [f64; 3])> {
    stored_transform(translation, mat3x3, quaternion_xyzw, relation)
        .child_from_parent()
        .map_err(value_error)
}

#[pyfunction]
fn catalog_median_rows(rows: Vec<Vec<f64>>) -> PyResult<(Vec<f64>, f64)> {
    catalog::median_rows(&rows).map_err(value_error)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(catalog_rig_layout, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_select_cameras, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_frameset_tolerance, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_video_time_offset, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_imu_t_rig, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_median_rows, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_child_from_parent, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_camera_calib, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_imu_calib, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_frame_nearest_anchor, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_match_framesets, module)?)?;
    module.add_function(wrap_pyfunction!(catalog_pair_imu, module)?)?;
    Ok(())
}
