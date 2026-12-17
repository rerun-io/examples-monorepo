//! Exercise the packed camera arena used by the one-wait frontend.
#![cfg(feature = "wgpu")]

use kornia_staging_gpu::{
    optical_flow::FusedKltPlan,
    pyramid::GpuPyramidBuilder,
    runtime::{default_adapter_name, gpu_client},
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

fn hash_flow_result(result: &FlowResult, n: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |word: u32| {
        for b in word.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for i in 0..n {
        let valid = result.is_valid(i);
        feed(u32::from(valid));
        if valid {
            let t = result.transform(i);
            for v in [
                t.linear[0][0],
                t.linear[0][1],
                t.linear[1][0],
                t.linear[1][1],
                t.translation[0],
                t.translation[1],
            ] {
                feed(v.to_bits());
            }
        }
    }
    h
}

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

    let mut case_hashes: [u64; 2] = [0; 2];
    // Temporal motion starts at zero displacement. Stereo starts with an
    // approximate disparity and reads camera one at a nonzero arena offset.
    for (case_idx, (dx, dy, disparity)) in [(2.75, -1.5, 0.0), (-6.75, 0.0, -6.0)]
        .into_iter()
        .enumerate()
    {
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
                "dx={dx} point={i}"
            );
            if expected.is_valid(i) {
                let [x, y] = result.transform(i).translation;
                let [u, v] = expected.transform(i).translation;
                assert!(
                    (x - u).hypot(y - v) < 1e-3,
                    "dx={dx} point={i}: ({x},{y}) vs ({u},{v})"
                );
            }
        }
        case_hashes[case_idx] = hash_flow_result(&result, n);
    }
    // Pin exact raw f32 result bits per validated GPU backend so even a 1-ULP
    // shader compiler or FMA contraction change (like BUG-005 on Metal) fails here.
    let adapter = default_adapter_name().unwrap_or("unknown");
    let expected_golden: Option<(&str, [u64; 2])> =
        if adapter.contains("(metal)") && adapter.contains("Apple") {
            Some((
                "Apple Metal",
                [0xad1a_e6d9_c47f_5a46, 0xadf6_8200_982d_62f3],
            ))
        } else if adapter.contains("(vulkan)") && adapter.contains("NVIDIA") {
            Some((
                "Vulkan-NVIDIA",
                [0xddd5_56c3_56fd_eb99, 0xa7a7_2f3d_2be3_817c],
            ))
        } else {
            None
        };
    if let Some((backend_label, expected_hashes)) = expected_golden {
        assert_eq!(
            case_hashes, expected_hashes,
            "{backend_label} ({adapter}) bit-exact KLT golden mismatch: \
             expected temporal={:#018x} stereo={:#018x}, got temporal={:#018x} stereo={:#018x}",
            expected_hashes[0], expected_hashes[1], case_hashes[0], case_hashes[1]
        );
    }
}
