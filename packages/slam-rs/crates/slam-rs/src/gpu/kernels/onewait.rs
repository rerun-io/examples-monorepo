//! Exact cell order and bounded stereo input preparation on the device.
//!
//! Parameters: depth, survivor ratio, last detection count, point capacity,
//! reprojection flag, camera-zero device-camera parameters, then each
//! destination's quaternion xyzw, translation xyz and its device-camera parameters.
//! Every camera of a rig has the same model, a comptime tag (`camera::MODEL_*`),
//! so each model compiles its own kernel and the Brown8 one keeps its source.
//! Selected points: live count followed by interleaved x,y in column-major
//! cell order. Stereo slots retain the fused kernel's ten-float point layout.
use kornia_staging_gpu::{
    camera::{brown8, dispatch, parameter_count},
    optical_flow::{
        FUSED_RUNS, RUN_CAMERA, RUN_SOURCE_X, RUN_SOURCE_Y, RUN_TARGET_X, RUN_TARGET_Y, RUN_VALID,
        RUN_WARP,
    },
};
use kornia_staging_imgproc::features::backend::NO_CELL_WINNER;

const KEY_ROW_SHIFT: u32 = kornia_staging_imgproc::features::backend::KEY_ROW_SHIFT;
const KEY_FIELD_MASK: u32 = kornia_staging_imgproc::features::backend::KEY_FIELD_MASK;

pub(crate) const PARAM_HEADER: usize = 5;

/// Values per destination camera: pose then the model's parameters.
pub(crate) const fn per_camera_params(model: u32) -> usize {
    7 + parameter_count(model)
}

/// Offset of the first destination camera's record.
pub(crate) const fn camera_params_start(model: u32) -> usize {
    PARAM_HEADER + parameter_count(model)
}

use cubecl::prelude::*;
use kornia_staging_gpu::kernels::finite::is_finite;

// 1024 cells = 4 KiB shared mem (<= 16 KiB WebGPU minimum), covering up to 1920x1080/50 and 1920x1920/64.
pub(crate) const FUSED_SELECT_MAX_CELLS: usize = 1024;
const WINNER_BITS: usize = FUSED_SELECT_MAX_CELLS.ilog2() as usize + 1;
const WINNER_MASK: usize = (1 << WINNER_BITS) - 1;

#[cube]
#[allow(clippy::too_many_arguments)]
fn occupancy_and_select(
    temporal: &[f32],
    keys: &[u32],
    params: &[f32],
    selected: &mut [f32],
    count: usize,
    columns: usize,
    rows: usize,
    x_start: usize,
    y_start: usize,
    cell: usize,
) {
    let unit = usize::cast_from(UNIT_POS_X);
    let cells = columns * rows;
    // Plain shared storage (no workgroup atomics: Adreno 740's LLVM backend aborts on OpAtomicStore
    // to Workgroup memory). Tracks are binned in 64-wide waves and each lane marks only `c % 64 == unit`.
    let mut occ = Shared::<[u32]>::new_slice(FUSED_SELECT_MAX_CELLS);
    let mut batch_cell = Shared::<[u32]>::new_slice(64usize);

    for i in range_stepped(unit, cells, 64usize) {
        occ[i] = 0u32;
    }
    sync_cube();

    let mut local_survivors = 0usize;
    let x_lo = f32::cast_from(x_start);
    let y_lo = f32::cast_from(y_start);
    let x_hi = f32::cast_from(x_start + columns * cell);
    let y_hi = f32::cast_from(y_start + rows * cell);
    let no_cell = u32::cast_from(FUSED_SELECT_MAX_CELLS);
    for wave in range_stepped(0usize, count, 64usize) {
        let point = wave + unit;
        let mut cell_slot = no_cell;
        if point < count {
            let base = point * FUSED_RUNS;
            if temporal[base + RUN_VALID] != 0.0f32 {
                local_survivors += 1usize;
                let x = temporal[base + RUN_TARGET_X];
                let y = temporal[base + RUN_TARGET_Y];
                if x >= x_lo && y >= y_lo && x < x_hi && y < y_hi {
                    // Integer floor division matches IEEE-754 host `cell_of` without GPU `fdiv` 1-ULP drift on non-power-of-2 cells.
                    let px = usize::cast_from(x - x_lo) / cell;
                    let py = usize::cast_from(y - y_lo) / cell;
                    if px < columns && py < rows {
                        cell_slot = u32::cast_from(py * columns + px);
                    }
                }
            }
        }
        batch_cell[unit] = cell_slot;
        sync_cube();
        for k in 0..64usize {
            let c = usize::cast_from(batch_cell[k]);
            if c < cells && (c & 63usize) == unit {
                occ[c] = 1u32;
            }
        }
        sync_cube();
    }

    // Contiguous column-major ranges keep the host's tie order even when
    // the budget cuts through the middle of a range.
    let chunk = cells.div_ceil(64usize);
    let start = unit * chunk;
    let end = min(start + chunk, cells);
    let mut count_local = 0usize;
    for rank in start..end {
        let index = rank % rows * columns + rank / rows;
        let key = select(occ[index] == 0u32, keys[index], NO_CELL_WINNER);
        occ[index] = key;
        if key != NO_CELL_WINNER {
            count_local += 1usize;
        }
    }
    // Scan both counts together. At most 1024 winners fit in the low 11 bits,
    // so no prefix carries into the survivor count (at most 262140 KLT tracks).
    let half = 64usize;
    let mut prefix = Shared::<[usize]>::new_slice(128usize);
    prefix[unit] = (local_survivors << WINNER_BITS) | count_local;
    sync_cube();
    for step in 0..6usize {
        let offset = 1usize << step;
        let src = step % 2usize * half;
        let mut sum = prefix[src + unit];
        if unit >= offset {
            sum += prefix[src + unit - offset];
        }
        prefix[half - src + unit] = sum;
        sync_cube();
    }
    let total = prefix[63usize];
    let survivors = total >> WINNER_BITS;
    let ratio = params[1usize];
    let skip = is_finite(ratio)
        && ratio > 0.0f32
        && params[2usize] != 0.0f32
        && f32::cast_from(survivors) >= ratio * params[2usize];
    let cap = usize::cast_from(params[3usize]);
    let mut budget = 0usize;
    if !skip && survivors < cap {
        budget = cap - survivors;
    }
    if unit == 0usize {
        selected[0usize] = f32::cast_from(min(total & WINNER_MASK, budget));
    }
    let mut added = (prefix[unit] & WINNER_MASK) - count_local;
    for rank in start..end {
        let index = rank % rows * columns + rank / rows;
        let key = occ[index];
        if added < budget && key != NO_CELL_WINNER {
            selected[1usize + added * 2usize] = f32::cast_from(key & KEY_FIELD_MASK);
            selected[2usize + added * 2usize] =
                f32::cast_from((key >> KEY_ROW_SHIFT) & KEY_FIELD_MASK);
            added += 1usize;
        }
    }
}

// Count + XY slots, occupancy and scan together fit in the 16 KiB minimum.
const MAX_SELECTED: usize = 1 + 2 * FUSED_SELECT_MAX_CELLS;

/// One workgroup produces all camera records. Redistribute the compacted
/// points after the scan so a sparse range cannot serialize the projections.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_stereo(
    temporal: &[f32],
    keys: &[u32],
    params: &[f32],
    io: &mut [f32],
    count: usize,
    columns: usize,
    rows: usize,
    x_start: usize,
    y_start: usize,
    cell: usize,
    capacity: usize,
    #[comptime] model: u32,
) {
    // Uniform exit before any shared-memory barrier. Check the product by division
    // so an invalid grid cannot wrap the index or overrun `occ`, and mark every output invalid.
    if cell == 0usize
        || columns == 0usize
        || rows == 0usize
        || columns > FUSED_SELECT_MAX_CELLS / max(rows, 1usize)
    {
        for point in range_stepped(usize::cast_from(UNIT_POS_X), capacity, 64usize) {
            io[point * FUSED_RUNS + RUN_VALID] = 0.0f32;
        }
        terminate!();
    }
    let mut selected = Shared::<[f32]>::new_slice(MAX_SELECTED);
    occupancy_and_select(
        temporal,
        keys,
        params,
        &mut selected,
        count,
        columns,
        rows,
        x_start,
        y_start,
        cell,
    );
    sync_cube();
    let cells = columns * rows;
    let live = usize::cast_from(selected[0usize]);
    for point in range_stepped(usize::cast_from(UNIT_POS_X), capacity, 64usize) {
        let camera = point / cells;
        let index = point % cells;
        let base = point * FUSED_RUNS;
        io[base + RUN_VALID] = 0.0f32;
        io[base + RUN_CAMERA] = f32::cast_from(camera);
        if index < live {
            let sx = selected[1usize + 2usize * index];
            let sy = selected[2usize + 2usize * index];
            write_stereo(params, io, base, camera, sx, sy, model);
        }
    }
}

#[cube]
fn write_stereo(
    params: &[f32],
    io: &mut [f32],
    base: usize,
    camera: usize,
    sx: f32,
    sy: f32,
    #[comptime] model: u32,
) {
    // Source coordinates identify every record, including rejected candidates.
    io[base + RUN_SOURCE_X] = sx;
    io[base + RUN_SOURCE_Y] = sy;
    let mut guess_x = sx;
    let mut guess_y = sy;
    let mut valid = params[4usize] == 0.0f32;
    if !valid {
        let mut bearing = Array::<f32>::new(3usize);
        if dispatch::unproject(params, PARAM_HEADER, sx, sy, &mut bearing, model) == brown8::VALID {
            let px = bearing[0usize] * params[0usize];
            let py = bearing[1usize] * params[0usize];
            let pz = bearing[2usize] * params[0usize];
            let c = comptime!(camera_params_start(model))
                + camera * comptime!(per_camera_params(model));
            let qx = params[c];
            let qy = params[c + 1usize];
            let qz = params[c + 2usize];
            let qw = params[c + 3usize];
            let b2 = (qx * qx + qy * qy) + qz * qz;
            let dot = (px * qx + py * qy) + pz * qz;
            let a = qw * qw - b2;
            let b = dot * 2.0f32;
            let w = qw * 2.0f32;
            let vx = (px * a + qx * b) + (qy * pz - qz * py) * w + params[c + 4usize];
            let vy = (py * a + qy * b) + (qz * px - qx * pz) * w + params[c + 5usize];
            let vz = (pz * a + qz * b) + (qx * py - qy * px) * w + params[c + 6usize];
            let mut pixel = Array::<f32>::new(2usize);
            if dispatch::project(params, c + 7usize, vx, vy, vz, &mut pixel, model) == brown8::VALID
            {
                guess_x = pixel[0usize];
                guess_y = pixel[1usize];
                valid = true;
            }
        }
    }
    if valid {
        io[base + RUN_WARP] = 1.0f32;
        io[base + RUN_WARP + 1usize] = 0.0f32;
        io[base + RUN_WARP + 2usize] = 0.0f32;
        io[base + RUN_WARP + 3usize] = 1.0f32;
        io[base + RUN_TARGET_X] = guess_x;
        io[base + RUN_TARGET_Y] = guess_y;
        io[base + RUN_VALID] = 1.0f32;
    }
}

#[cfg(all(test, feature = "gpu-wgpu"))]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use kornia_staging_3d::camera::{
        CameraModelKind, DoubleSphere, Equirectangular, Eucm, KannalaBrandt4,
    };
    use kornia_staging_gpu::{
        camera::{DeviceCamera, MODEL_BROWN8},
        runtime::{GpuError, gpu_client},
        transfer::{read_buffers, upload},
    };

    #[test]
    fn selection_preserves_column_order_across_sparse_ranges_and_budget_cutoff()
    -> Result<(), GpuError> {
        let client = gpu_client()?;
        let (columns, rows) = (31usize, 33usize);
        let cells = columns * rows;
        let mut keys = vec![NO_CELL_WINNER; cells];
        for (x, y) in [(0, 32), (1, 1), (15, 32), (30, 0), (30, 31), (30, 32)] {
            keys[y * columns + x] = (y as u32) << KEY_ROW_SHIFT | x as u32;
        }
        let mut track = [0.0f32; FUSED_RUNS];
        track[RUN_VALID] = 1.0;
        track[RUN_TARGET_X] = 1.0;
        track[RUN_TARGET_Y] = 1.0;
        let temporal = upload(&client, f32::as_bytes(&track))?;
        let keys = upload(&client, u32::as_bytes(&keys))?;
        let params = upload(&client, f32::as_bytes(&[0., 0., 0., 5., 0.]))?;
        let io = upload(&client, f32::as_bytes(&vec![-1.; FUSED_RUNS * cells * 2]))?;
        // SAFETY: One complete track, one key and two stereo records per cell, and a valid grid.
        unsafe {
            select_stereo::launch_unchecked::<kornia_staging_gpu::GpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(temporal, FUSED_RUNS),
                BufferArg::from_raw_parts(keys, cells),
                BufferArg::from_raw_parts(params, 5),
                BufferArg::from_raw_parts(io.clone(), FUSED_RUNS * cells * 2),
                1,
                columns,
                rows,
                0,
                0,
                1,
                cells * 2,
                MODEL_BROWN8,
            );
        }
        let read = read_buffers(&client, vec![io], "sparse selection")?;
        let values = f32::from_bytes(&read[0]);
        let expected = [[0., 32.], [15., 32.], [30., 0.], [30., 31.]];
        for (i, point) in values.as_chunks::<FUSED_RUNS>().0.iter().enumerate() {
            assert_eq!(point[RUN_CAMERA], (i / cells) as f32);
            if let Some(&xy) = expected.get(i % cells) {
                assert_eq!(point[RUN_VALID], 1.);
                assert_eq!([point[RUN_SOURCE_X], point[RUN_SOURCE_Y]], xy);
                assert_eq!([point[RUN_TARGET_X], point[RUN_TARGET_Y]], xy);
            } else {
                assert_eq!(point[RUN_VALID], 0.);
            }
        }
        Ok(())
    }

    /// Run the production `select_stereo` kernel for `pixels` into `destinations` cameras.
    fn launch(
        model: u32,
        params: &[f32],
        pixels: &[[u32; 2]],
        destinations: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let client = gpu_client()?;
        let cells = pixels.len();
        let count = cells * destinations;
        let keys: Vec<u32> = pixels
            .iter()
            .map(|&[x, y]| (y << KEY_ROW_SHIFT) | x)
            .collect();
        let mut params_buf = params.to_vec();
        params_buf[3] = cells as f32;
        let temporal = upload(&client, f32::as_bytes(&[0.0f32; FUSED_RUNS]))?;
        let keys_handle = upload(&client, u32::as_bytes(&keys))?;
        let params_handle = upload(&client, f32::as_bytes(&params_buf))?;
        let io = upload(&client, f32::as_bytes(&vec![0.0; FUSED_RUNS * count]))?;
        // SAFETY: `cells` packed keys, complete parameter/output records, and valid grid.
        unsafe {
            select_stereo::launch_unchecked::<kornia_staging_gpu::GpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(temporal, FUSED_RUNS),
                BufferArg::from_raw_parts(keys_handle, cells),
                BufferArg::from_raw_parts(params_handle, params_buf.len()),
                BufferArg::from_raw_parts(io.clone(), FUSED_RUNS * count),
                0,
                cells,
                1,
                0,
                0,
                1,
                count,
                model,
            );
        }
        let read = read_buffers(&client, vec![io], "select_stereo")?;
        Ok(f32::from_bytes(&read[0]).to_vec())
    }

    /// Header, camera zero and one destination per `(quaternion xyzw, translation)`.
    fn pack(camera: &DeviceCamera, depth: f32, poses: &[([f32; 4], [f32; 3])]) -> Vec<f32> {
        let mut params = vec![depth, 0.0, 0.0, 0.0, 1.0];
        params.extend(camera.device_parameters());
        for (rotation, translation) in poses {
            params.extend(rotation);
            params.extend(translation);
            params.extend(camera.device_parameters());
        }
        assert_eq!(
            params.len(),
            camera_params_start(camera.model_id())
                + poses.len() * per_camera_params(camera.model_id())
        );
        params
    }

    #[test]
    fn stereo_inputs_reject_invalid_camera_rays_before_tracking() -> Result<(), GpuError> {
        let start = camera_params_start(MODEL_BROWN8);
        // fx = fy = 10 so integer pixel 5 maps to 0.5 normalized and 20 maps to 2.0.
        for (depth, k1, pixel, source_radius, target_radius, valid) in [
            (0.001, 0.0, 0u32, 0.0, 0.0, false),
            (1.0, -1.0, 10, 0.0, 0.0, false),
            (f32::NAN, 0.0, 5, 1.0, 1.0, false),
            (1.0, 0.0, 20, 1.0, 0.0, false),
            (1.0, 0.0, 20, 0.0, 1.0, false),
            (1.0, 0.0, 5, 1.0, 1.0, true),
        ] {
            let mut params = vec![0.0f32; start + per_camera_params(MODEL_BROWN8)];
            params[0] = depth;
            params[4] = 1.0;
            params[PARAM_HEADER] = 10.0;
            params[PARAM_HEADER + 1] = 10.0;
            params[PARAM_HEADER + 4] = k1;
            params[PARAM_HEADER + 12] = source_radius;
            params[start + 3] = 1.0;
            params[start + 7] = 10.0;
            params[start + 8] = 10.0;
            params[start + 19] = target_radius;
            let values = launch(MODEL_BROWN8, &params, &[[pixel, 0]], 1)?;
            assert_eq!(
                values[RUN_VALID],
                if valid { 1.0 } else { 0.0 },
                "depth={depth}, k1={k1}, pixel={pixel}"
            );
            if valid {
                approx::assert_abs_diff_eq!(values[RUN_TARGET_X], pixel as f32, epsilon = 1e-3);
            }
            assert!(values[..7].iter().all(|value| value.is_finite()));
            assert_eq!(
                values[RUN_SOURCE_X].to_bits(),
                (pixel as f32).to_bits(),
                "refused records must preserve source order"
            );
            assert_eq!(values[RUN_SOURCE_Y], 0.0);
        }
        Ok(())
    }

    /// Per model: a centre pixel maps to itself through the identity pose; a non-finite
    /// depth, a pixel outside the source domain and a point pushed behind the target
    /// (outside its domain) are refused with complete, ordered records.
    #[test]
    fn stereo_inputs_accept_and_refuse_per_fisheye_model() -> Result<(), GpuError> {
        let models = [
            (
                CameraModelKind::Kb4(
                    KannalaBrandt4::new([
                        212.1, 211.6, 318.4, 174.8, 0.0617, -0.0211, 0.0372, -0.0135,
                    ])
                    .unwrap(),
                ),
                [900u32, 175],
            ),
            (
                CameraModelKind::DoubleSphere(
                    DoubleSphere::new([158.3, 158.3, 255.0, 256.9, -0.172, 0.593]).unwrap(),
                ),
                [900, 257],
            ),
            (
                CameraModelKind::Eucm(
                    Eucm::new([191.1, 191.1, 255.0, 256.9, 0.629, 1.042]).unwrap(),
                ),
                [900, 257],
            ),
            (
                CameraModelKind::Equirectangular(
                    Equirectangular::hemisphere_tile(1088, 960, 305.6, 102f32.to_radians())
                        .unwrap(),
                ),
                [1088, 480],
            ),
        ];
        for (cpu, outside) in models {
            let camera = DeviceCamera::from_model(&cpu).unwrap();
            let p = camera.device_parameters();
            let centre = [(p[2] + 10.0).round() as u32, (p[3] - 7.0).round() as u32];
            let pixels = [centre, outside];
            let identity = ([0.0, 0.0, 0.0, 1.0], [0.0; 3]);
            let behind = ([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -5.0]);
            let values = launch(
                camera.model_id(),
                &pack(&camera, 1.0, &[identity, behind]),
                &pixels,
                2,
            )?;
            let valid: Vec<f32> = values
                .chunks(FUSED_RUNS)
                .map(|record| record[RUN_VALID])
                .collect();
            assert_eq!(valid, [1.0, 0.0, 0.0, 0.0], "{cpu:?}");
            approx::assert_abs_diff_eq!(values[RUN_TARGET_X], centre[0] as f32, epsilon = 1e-3);
            approx::assert_abs_diff_eq!(values[RUN_TARGET_Y], centre[1] as f32, epsilon = 1e-3);
            for (index, record) in values.chunks(FUSED_RUNS).enumerate() {
                assert_eq!(
                    record[RUN_SOURCE_X].to_bits(),
                    (pixels[index % 2][0] as f32).to_bits(),
                    "source order"
                );
                assert_eq!(record[RUN_CAMERA], (index / 2) as f32);
            }
            let zero_depth = launch(
                camera.model_id(),
                &pack(&camera, 0.0, &[identity]),
                &[centre],
                1,
            )?;
            assert_eq!(zero_depth[RUN_VALID], 0.0, "zero depth {cpu:?}");
        }
        Ok(())
    }

    /// RoboCap (4 x KB4 640x360): device stereo guesses equal the host's
    /// `project_between_cams` with the same refusals: 95 % within 1e-3 px, all within 1e-2 px.
    /// The excess sits at the cam-0 image corners near KB4's `r_max`, where the radial slope
    /// tends to zero and f32 bearings differ by up to 5e-3 px (kornia-staging camera parity).
    #[test]
    fn kb4_rig_stereo_guesses_match_the_host() -> Result<(), GpuError> {
        use crate::calib::Calibration;
        use crate::camera::RigCamera;
        use crate::frontend::flow::project_between_cams;
        let calib = Calibration::<f64>::from_json_str(include_str!(
            "../../../../../configs/robocap_calib_downscale3.json"
        ))
        .unwrap()
        .cast::<f32>();
        let cameras = RigCamera::from_calibration(&calib).unwrap();
        let devices: Vec<_> = cameras
            .iter()
            .map(|camera| DeviceCamera::from_model(&camera.model.inner).unwrap())
            .collect();
        let mut pixels = Vec::new();
        for row in 0..12u32 {
            for column in 0..20u32 {
                pixels.push([column * 33 + 3, row * 31 + 2]);
            }
        }
        for depth in [0.5f32, 2.0] {
            let mut params = vec![depth, 0.0, 0.0, 0.0, 1.0];
            params.extend(devices[0].device_parameters());
            for (t_i_c, device) in calib.t_i_c.iter().zip(&devices).skip(1) {
                let transform = (calib.t_i_c[0].inverse() * *t_i_c).inverse();
                params.extend(transform.rotation.quaternion_xyzw());
                params.extend(transform.translation.iter());
                params.extend(device.device_parameters());
            }
            let values = launch(devices[0].model_id(), &params, &pixels, cameras.len() - 1)?;
            let (mut worst, mut within, mut accepted) = (0f32, 0, 0);
            for camera in 1..cameras.len() {
                let t_c0_ci = calib.t_i_c[0].inverse() * calib.t_i_c[camera];
                for (index, pixel) in pixels.iter().enumerate() {
                    let record = &values[FUSED_RUNS * ((camera - 1) * pixels.len() + index)..];
                    let pixel_f32 = [pixel[0] as f32, pixel[1] as f32];
                    let (valid, guess) = project_between_cams(
                        &cameras,
                        &nalgebra::Vector2::from(pixel_f32),
                        depth,
                        &t_c0_ci,
                        0,
                        camera,
                    );
                    assert_eq!(
                        record[RUN_VALID] == 1.0,
                        valid,
                        "camera {camera}, pixel {pixel:?}"
                    );
                    if valid {
                        accepted += 1;
                        let error = (record[RUN_TARGET_X] - guess.x)
                            .abs()
                            .max((record[RUN_TARGET_Y] - guess.y).abs());
                        worst = worst.max(error);
                        within += usize::from(error <= 1e-3);
                        assert!(
                            error <= 1e-2,
                            "camera {camera}, pixel {pixel:?}: {error} px"
                        );
                    }
                }
            }
            println!(
                "RoboCap KB4 depth {depth} m: {accepted} guesses, {within} within 1e-3 px, worst {worst:e} px"
            );
            assert!(
                accepted > 0 && within * 100 >= accepted * 95,
                "{within} of {accepted} within 1e-3 px"
            );
        }
        Ok(())
    }

    /// Rectified pinhole stereo rig (K1 intrinsics 544x448, 7 cm baseline): device stereo guesses
    /// match host `project_between_cams` with identical validity and <= 1e-4 px max error.
    #[test]
    fn pinhole_rig_stereo_guesses_match_the_host() -> Result<(), GpuError> {
        use crate::camera::{RigCamera, SlamCamera};
        use crate::frontend::flow::project_between_cams;
        use kornia_staging_3d::camera::{CameraModelKind, Pinhole};
        use crate::lie::{Se3, So3};

        let pinhole = Pinhole::new([207.54301f32, 207.54301, 232.89363, 228.92879]).unwrap();
        let model = SlamCamera {
            inner: CameraModelKind::Pinhole(pinhole),
        };
        let cameras = [
            RigCamera {
                model,
                resolution: [544, 448],
            },
            RigCamera {
                model,
                resolution: [544, 448],
            },
        ];
        let device = DeviceCamera::from_model(&model.inner).unwrap();
        let t_c0_c1 = Se3::new(So3::identity(), [0.06982421f32, 0.0, 0.0].into());
        let transform = t_c0_c1.inverse();
        let mut pixels = Vec::new();
        for row in 0..12u32 {
            for column in 0..16u32 {
                pixels.push([column * 33 + 8, row * 35 + 8]);
            }
        }
        for depth in [0.5f32, 2.0, 5.0] {
            let mut params = vec![depth, 0.0, 0.0, 0.0, 1.0];
            params.extend(device.device_parameters());
            params.extend(transform.rotation.quaternion_xyzw());
            params.extend(transform.translation.iter());
            params.extend(device.device_parameters());
            let values = launch(device.model_id(), &params, &pixels, 1)?;
            let (mut worst, mut accepted) = (0f32, 0usize);
            for (index, pixel) in pixels.iter().enumerate() {
                let record = &values[FUSED_RUNS * index..];
                let (valid, guess) = project_between_cams(
                    &cameras,
                    &nalgebra::Vector2::from([pixel[0] as f32, pixel[1] as f32]),
                    depth,
                    &t_c0_c1,
                    0,
                    1,
                );
                assert_eq!(record[RUN_VALID] == 1.0, valid, "pixel {pixel:?}");
                if valid {
                    accepted += 1;
                    let error = (record[RUN_TARGET_X] - guess.x)
                        .abs()
                        .max((record[RUN_TARGET_Y] - guess.y).abs());
                    worst = worst.max(error);
                    assert!(error <= 1e-4, "pixel {pixel:?}: {error} px");
                }
            }
            println!(
                "Pinhole stereo depth {depth} m: {accepted} guesses, worst {worst:e} px"
            );
            assert!(accepted > 150, "accepted {accepted}");
        }
        Ok(())
    }

    #[test]
    #[allow(unsafe_code)]
    fn onewait_saturates_the_budget_when_survivors_exceed_capacity() {
        use kornia_staging_gpu::GpuRuntime;

        let client = gpu_client().unwrap();
        // Cross a workgroup stride. All survivors occupy cell zero, leaving cell one free.
        let survivors = 65;
        let mut tracks = vec![0.0f32; survivors * FUSED_RUNS];
        for track in tracks.as_chunks_mut::<FUSED_RUNS>().0 {
            track[RUN_VALID] = 1.0;
        }
        let temporal = upload(&client, f32::as_bytes(&tracks)).unwrap();
        let oversized = FUSED_SELECT_MAX_CELLS + 1;
        for (capacity, cells) in [(64, 2), (65, 2), (66, 2), (66, oversized)] {
            let mut keys = vec![50; cells];
            keys[0] = 1;
            let keys = upload(&client, u32::as_bytes(&keys)).unwrap();
            let params =
                upload(&client, f32::as_bytes(&[0., 0., 0., capacity as f32, 0.])).unwrap();
            let io = upload(&client, f32::as_bytes(&vec![-1.; FUSED_RUNS * cells])).unwrap();
            // SAFETY: One 64-thread group, full tracks and header, one key and output record per cell.
            unsafe {
                select_stereo::launch_unchecked::<GpuRuntime>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(64),
                    BufferArg::from_raw_parts(temporal.clone(), tracks.len()),
                    BufferArg::from_raw_parts(keys, cells),
                    BufferArg::from_raw_parts(params, 5),
                    BufferArg::from_raw_parts(io.clone(), FUSED_RUNS * cells),
                    survivors,
                    cells,
                    1,
                    0,
                    0,
                    50,
                    cells,
                    MODEL_BROWN8,
                );
            }
            let read = read_buffers(&client, vec![io], "one-wait budget").unwrap();
            let actual = f32::from_bytes(&read[0]);
            let budget = if cells == oversized {
                0
            } else {
                usize::saturating_sub(capacity, survivors)
            };
            let valid_count = actual
                .as_chunks::<FUSED_RUNS>()
                .0
                .iter()
                .filter(|r| r[RUN_VALID] != 0.0)
                .count();
            assert_eq!(valid_count, budget, "capacity {capacity} cells {cells}");
            if budget > 0 {
                assert_eq!(actual[RUN_SOURCE_X], 50.0);
            }
        }
    }
}
