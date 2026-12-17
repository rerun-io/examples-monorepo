use super::{cell_select, finite, trig};
use crate::{runtime::gpu_client, GpuRuntime};
use cubecl::frontend::CompilationArg;
#[cubecl::prelude::cube(launch_unchecked)]
fn finite_probe(input: &[f32], output: &mut [u32]) {
    use cubecl::prelude::*;
    let i = ABSOLUTE_POS;
    if i < 12 {
        let mut value = input[i];
        if i >= 9 {
            value = input[i] / input[4];
        }
        output[i] = u32::cast_from(finite::is_finite(value));
    }
}

#[test]
// The production helper must classify uploaded values and runtime device division.
fn finite_predicates_match_ieee_classification() {
    use cubecl::prelude::*;
    let values = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        1.0,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        0.0,
        1.0,
        -1.0,
    ];
    let client = gpu_client().unwrap();
    let input = client.create_from_slice(f32::as_bytes(&values));
    let output = client.empty(12 * size_of::<u32>());
    unsafe {
        finite_probe::launch_unchecked::<GpuRuntime>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            BufferArg::from_raw_parts(input, 12),
            BufferArg::from_raw_parts(output.clone(), 12),
        );
    }
    let bytes = client.read_one(output).unwrap();
    let classifications = u32::from_bytes(&bytes);
    for (i, classification) in classifications.iter().enumerate() {
        let expected = (3..9).contains(&i);
        assert_eq!(
            *classification,
            u32::from(expected),
            "production bit classification at {i}"
        );
    }
}

#[cubecl::prelude::cube(launch_unchecked)]
fn small_angle_probe(input: &[f32], output: &mut [f32]) {
    use cubecl::prelude::*;
    let i = ABSOLUTE_POS;
    if i < input.len() {
        output[2 * i] = trig::sin(input[i]);
        output[2 * i + 1] = f32::cos(input[i]); // Native cosine is what ships.
    }
}

/// SE(2) divides sin(theta) by theta: absolute-error-only trig is insufficient.
#[test]
fn small_angle_trig_stays_within_two_ulps_of_the_cpu() {
    use cubecl::prelude::*;
    let mut values = Vec::new();
    for extent in [0.001f32, 0.5] {
        for i in 0..=1024 {
            values.push((i as f32 / 512.0 - 1.0) * extent);
        }
    }
    let client = gpu_client().unwrap();
    let input = client.create_from_slice(f32::as_bytes(&values));
    let output = client.empty(values.len() * 2 * size_of::<f32>());
    unsafe {
        small_angle_probe::launch_unchecked::<GpuRuntime>(
            &client,
            CubeCount::Static(values.len().div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(input, values.len()),
            BufferArg::from_raw_parts(output.clone(), values.len() * 2),
        );
    }
    let bytes = client.read_one(output).unwrap();
    let actual = f32::from_bytes(&bytes);
    let mut worst = [0u32; 2];
    for (i, theta) in values.iter().enumerate() {
        for (operation, expected) in [theta.sin(), theta.cos()].iter().enumerate() {
            let measured = actual[2 * i + operation];
            assert!(measured.is_finite());
            // Same-sign floats have monotonic bit patterns. Zero signs are equivalent.
            let ulps = if measured == *expected {
                0
            } else {
                assert_eq!(measured.is_sign_negative(), expected.is_sign_negative());
                measured.to_bits().abs_diff(expected.to_bits())
            };
            worst[operation] = worst[operation].max(ulps);
            assert!(
                ulps <= 2,
                "theta={theta:e}, operation={operation}, GPU={measured:e}, CPU={expected:e}, ulps={ulps}"
            );
        }
    }
    println!("small-angle sin/cos maximum ULP errors: {worst:?}");
}

#[cubecl::prelude::cube(launch_unchecked)]
fn inverse_trig_probe(input: &[f32], output: &mut [f32]) {
    use cubecl::prelude::*;
    let i = ABSOLUTE_POS;
    if i * 2 < input.len() {
        output[2 * i] = f32::atan2(input[2 * i], input[2 * i + 1]);
        output[2 * i + 1] = f32::acos(f32::clamp(input[2 * i + 1], -1.0f32, 1.0f32));
    }
}

/// Native atan2/acos accuracy on this device against f64, the evidence behind the
/// camera models' choice of a native `atan2` (see `camera/kb4.rs`).
#[test]
fn native_inverse_trig_error_against_f64() {
    use cubecl::prelude::*;
    let mut pairs = Vec::new();
    for i in 0..=4096 {
        // Directions over the whole circle, at several magnitudes.
        let angle = (i as f64 / 4096.0 * 2.0 - 1.0) * std::f64::consts::PI;
        for scale in [1e-3f64, 1.0, 640.0] {
            pairs.push([(angle.sin() * scale) as f32, (angle.cos() * scale) as f32]);
        }
    }
    let values = pairs.as_flattened();
    let client = gpu_client().unwrap();
    let input = client.create_from_slice(f32::as_bytes(values));
    let output = client.empty(std::mem::size_of_val(values));
    unsafe {
        inverse_trig_probe::launch_unchecked::<GpuRuntime>(
            &client,
            CubeCount::Static(pairs.len().div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(input, values.len()),
            BufferArg::from_raw_parts(output.clone(), values.len()),
        );
    }
    let bytes = client.read_one(output).unwrap();
    let actual = f32::from_bytes(&bytes);
    let (mut atan2_worst, mut acos_worst) = (0f64, 0f64);
    for (i, [y, x]) in pairs.iter().enumerate() {
        let atan2 = f64::from(*y).atan2(f64::from(*x));
        atan2_worst = atan2_worst.max((f64::from(actual[2 * i]) - atan2).abs());
        let cosine = f64::from(x.clamp(-1.0, 1.0));
        acos_worst = acos_worst.max((f64::from(actual[2 * i + 1]) - cosine.acos()).abs());
    }
    println!("native f32 atan2 worst |error| = {atan2_worst:e} rad, acos = {acos_worst:e} rad");
    // 1e-3 px at 1000 px/rad needs 1e-6 rad; the camera parity tests hold the tighter per-model bound.
    assert!(atan2_worst < 1e-6, "atan2 error {atan2_worst:e} rad");
}

#[cubecl::prelude::cube(launch_unchecked)]
fn key_limit_probe(output: &mut [u32]) {
    use cubecl::prelude::*;
    let i = usize::cast_from(ABSOLUTE_POS);
    let x = 4095usize - (i % 2usize);
    let y = 4095usize - (i / 2usize);
    output[i] = cell_select::cell_key(x, y, 1u32, 4096.0f32, 4096.0f32, 0.0f32, 0.0f32, 0.0f32);
}

/// The image edge mask normally excludes the last 20 pixels. Probe the full
/// 12-bit fields directly, including the lowest positive score next to NO_WINNER.
#[test]
fn cell_key_preserves_both_full_coordinate_fields() {
    use cubecl::prelude::*;
    let client = gpu_client().unwrap();
    let output = client.empty(4 * size_of::<u32>());
    // SAFETY: Each of four threads writes exactly its own output word.
    unsafe {
        key_limit_probe::launch_unchecked::<GpuRuntime>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(4),
            BufferArg::from_raw_parts(output.clone(), 4),
        );
    }
    let bytes = client.read_one(output).unwrap();
    assert_eq!(
        u32::from_bytes(&bytes),
        [0xfeff_ffff, 0xfeff_fffe, 0xfeff_efff, 0xfeff_effe]
    );
}
