//! Exercise the packed camera arena used by the one-wait frontend.
#![cfg(feature = "wgpu")]

use kornia_staging_gpu::{
    optical_flow::FusedKltPlan, pyramid::GpuPyramidBuilder, runtime::gpu_client,
};
use kornia_staging_imgproc::{
    optical_flow::{
        patch_se2::Pattern51,
        patch_tracker::{FlowResult, PatchSoA, PatchTrackerPlan},
    },
    pyramid::PyramidPlanU16,
    test_fixtures::{
        grid_positions, guesses_at, textured_image, LEVELS, MAX_ITERATIONS, MAX_RECOVERED_DIST2,
    },
};

#[test]
fn packed_temporal_and_stereo_warps_match_cpu() {
    const SIDE: usize = 512;
    let client = gpu_client().unwrap();
    let mut builder = GpuPyramidBuilder::new(client.clone());
    let mut positions = grid_positions(SIDE);
    for x in [0.25, 4.37, 18.37, 44.37, 467.63, 493.63, 507.63, 510.75] {
        positions.push([x, 167.79]);
        positions.push([238.37, x]);
    }
    let n = positions.len();
    let mut cpu = PatchTrackerPlan::<Pattern51>::new(
        n,
        LEVELS + 1,
        MAX_ITERATIONS,
        MAX_RECOVERED_DIST2,
        None,
    )
    .unwrap();
    let mut gpu = FusedKltPlan::<Pattern51, _>::new(
        client.clone(),
        n,
        LEVELS + 1,
        MAX_ITERATIONS,
        MAX_RECOVERED_DIST2,
    )
    .unwrap();

    // Temporal motion starts at zero displacement. Stereo starts with an
    // approximate disparity and reads camera one at a nonzero arena offset.
    for (dx, dy, disparity) in [(2.75, -1.5, 0.0), (-6.75, 0.0, -6.0)] {
        let mut images = [
            textured_image(SIDE, SIDE, 0.0, 0.0),
            textured_image(SIDE, SIDE, dx, dy),
        ];
        let mut bytes = Vec::new();
        for image in &mut images {
            for pixel in image.as_slice_mut() {
                *pixel &= 0xff00;
                bytes.push((*pixel >> 8) as u8);
            }
        }
        let [prev, next] = images.each_ref().map(|image| {
            let mut pyramid = PyramidPlanU16::new(image.size(), LEVELS).unwrap();
            pyramid.run(image).unwrap();
            pyramid
        });
        let mut guesses = guesses_at(&positions);
        for i in 0..n {
            let mut guess = guesses.get(i);
            guess.translation[0] += disparity;
            guesses.set(i, &guess);
        }
        let mut patches = PatchSoA::<Pattern51>::new(n, LEVELS + 1).unwrap();
        patches.build(&prev, &positions, None).unwrap();
        let mut expected = FlowResult::with_capacity(n);
        cpu.track(&prev, &next, &patches, &guesses, &mut expected)
            .unwrap();
        assert!(!expected.is_empty() && expected.len() < n);

        let bytes = bytes::Bytes::from(bytes);
        let mut pyramids = images
            .each_ref()
            .map(|_| builder.allocate(SIDE, SIDE, LEVELS).unwrap());
        let mut packed_result: Option<FlowResult> = None;
        for widen in [false, true] {
            builder.set_widen_level0(widen);
            // Temporal frames have separate arenas. Stereo shares both buffers.
            let cameras = if disparity == 0.0 { 1 } else { 2 };
            let stride = cameras * SIDE * SIDE;
            for (index, batch) in pyramids.chunks_mut(cameras).enumerate() {
                let launch = builder
                    .prepare_packed(
                        &bytes.slice(index * stride..(index + 1) * stride),
                        std::iter::repeat_n(images[0].size(), cameras),
                        batch,
                    )
                    .unwrap()
                    .unwrap();
                // SAFETY: The builder and both live pyramids use this same client.
                #[allow(unsafe_code)]
                unsafe {
                    launch.run(&client);
                }
            }
            let mut result = FlowResult::with_capacity(n);
            gpu.track(
                &pyramids[0],
                &pyramids[1],
                &positions,
                &guesses,
                None,
                &mut result,
            )
            .unwrap();
            for i in 0..n {
                assert_eq!(
                    result.is_valid(i),
                    expected.is_valid(i),
                    "widen={widen} dx={dx} point={i}"
                );
                if expected.is_valid(i) {
                    let [x, y] = result.transform(i).translation;
                    let [u, v] = expected.transform(i).translation;
                    assert!(
                        (x - u).hypot(y - v) < 1e-3,
                        "widen={widen} dx={dx} point={i}: ({x},{y}) vs ({u},{v})"
                    );
                }
            }
            // Both GPU layouts represent the identical u8 << 8 pixels. On Apple Metal,
            // MSL FMA contraction differs by 1 ULP (~8e-8) between interp and interp_packed_u8.
            if let Some(packed) = &packed_result {
                for i in 0..n {
                    if result.is_valid(i) {
                        if cfg!(target_vendor = "apple") {
                            let a = result.transform(i).coefficients();
                            let b = packed.transform(i).coefficients();
                            for (u, v) in a.into_iter().zip(b) {
                                assert!(
                                    (u - v).abs() <= 1e-5,
                                    "dx={dx} point={i}: {a:?} vs {b:?}"
                                );
                            }
                        } else {
                            assert_eq!(
                                result.transform(i),
                                packed.transform(i),
                                "dx={dx} point={i}"
                            );
                        }
                    }
                }
            } else {
                packed_result = Some(result);
            }
        }
    }
}
