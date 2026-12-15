//! Compare actual device words before decoding, then check the CPU scanner's answer.
#![cfg(feature = "wgpu")]
#![allow(unsafe_code)]

use cubecl::prelude::CubeElement;
use kornia_image::{Image, ImageSize};
use kornia_staging_gpu::{
    features::{GpuCornerScan, ScanInput},
    pyramid::GpuPyramidBuilder,
    runtime::gpu_client,
    transfer::read_buffers,
};
use kornia_staging_imgproc::{
    features::{
        backend::{
            block_filter_end, decode_cell_key, FAST_RING_COLUMN, FAST_RING_ROW, NO_CELL_WINNER,
        },
        CellGrid, CellSelect, CornerScan, CpuCornerScan, SelectionStatus, FAST_BORDER,
    },
    pyramid::{anneal_geom as geom, PyramidPlanU16},
};

// The proof input is standalone Rust under imgproc's private cells module.
#[path = "../../kornia-staging-imgproc/src/features/cells/anneal_core.rs"]
mod anneal_core;
use anneal_core as scalar;

fn blank(width: usize, height: usize, gray: u8) -> Image<u16, 1> {
    Image::from_size_val(ImageSize { width, height }, u16::from(gray) << 8).unwrap()
}

fn put(image: &mut Image<u16, 1>, x: usize, y: usize, gray: u8) {
    let index = y * image.width() + x;
    image.as_slice_mut()[index] = u16::from(gray) << 8;
}

fn keys(image: &Image<u16, 1>, cell: usize, threshold: u8) -> Vec<u32> {
    let client = gpu_client().unwrap();
    let mut gpu = GpuCornerScan::new(client.clone()).unwrap();
    let grid = CellGrid::new(image.width(), image.height(), cell).unwrap();
    let select = CellSelect {
        grid,
        threshold: threshold.into(),
        safe_radius: 0.,
    };
    gpu.begin_cells(1).unwrap();
    gpu.submit_input(0, ScanInput::Dense(image), &select)
        .unwrap();
    let handles = gpu.staged_handles().unwrap();
    assert_eq!(handles.len(), 1);
    let read = read_buffers(&client, handles.to_vec(), "FAST keys").unwrap();
    let words = u32::from_bytes(&read[0]);
    let mut cpu = CpuCornerScan::with_cell_selection(true);
    let mut expected = Vec::new();
    assert_eq!(
        cpu.select_cells(0, image, &select, None, &mut expected)
            .unwrap(),
        SelectionStatus::Selected
    );
    assert_eq!(words.len(), expected.len());
    for (index, (&word, corner)) in words.iter().zip(expected).enumerate() {
        assert_eq!(
            decode_cell_key(word),
            corner,
            "{grid:?}, cell {index}, t={threshold}"
        );
    }
    words.to_vec()
}

fn ring_case(center: u8, ring: [u8; 16], background: u8, t: u8) {
    let mut image = blank(64, 64, background);
    // The last admitted center keeps isolated right/down prefilter probes
    // outside the set of eligible winners.
    put(&mut image, 43, 43, center);
    for (k, &gray) in ring.iter().enumerate() {
        put(
            &mut image,
            (43 + FAST_RING_COLUMN[k]) as usize,
            (43 + FAST_RING_ROW[k]) as usize,
            gray,
        );
    }
    let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = ring;
    let score =
        scalar::fast9_score_scalar(center, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, t);
    let expected = if score == 0 {
        NO_CELL_WINNER
    } else {
        assert!(scalar::fast9_cardinal_prefilter(center, a, e, i, m, t));
        scalar::pack_cell_key(43, 43, score.into())
    };
    assert_eq!(
        keys(&image, 64, t),
        [expected],
        "center={center}, ring={ring:?}, t={t}"
    );
}

#[test]
fn cyclic_fast9_and_cardinal_rejection() {
    // Midway background keeps all other contrasts below threshold.
    for (center, tip) in [(0, 255), (1, 255), (254, 0), (255, 0)] {
        for start in 0..16 {
            let mut ring = [128; 16];
            for k in start..start + 9 {
                ring[k % 16] = tip;
            }
            ring_case(center, ring, 128, 129);
        }
    }
    // Opposite polarities on the two diameters, and two same-sign
    // cardinal hits with no nine-sample arc.
    for down in [96, 160] {
        let mut ring = [128; 16];
        ring[0] = 160;
        ring[4] = down;
        assert_eq!(
            scalar::fast9_cardinal_prefilter(128, 160, down, 128, 128, 31),
            down == 160
        );
        ring_case(128, ring, 128, 31);
    }
}

#[test]
fn strict_threshold_and_two_tier_cutoff() {
    for score in [31, 32, 33] {
        for t in [5, score - 1, score] {
            ring_case(0, [score; 16], score, t);
        }
    }
    let mut image = blank(64, 64, 0);
    put(&mut image, 23, 23, 32);
    put(&mut image, 40, 40, 33);
    assert!(scalar::two_tier_dominance(33, 32, 32));
    assert_eq!(keys(&image, 64, 5), [scalar::pack_cell_key(40, 40, 33)]);
}

#[test]
fn strict_nms_across_strips_and_at_window_edges() {
    for cell in [48, 49, 50, 64] {
        let first = cell + FAST_BORDER;
        let last = 2 * cell - FAST_BORDER - 1;
        let mid = cell + cell / 2;
        let split = first + geom::fast_cell_strip_rows(cell);
        let mut rows = vec![first, mid, last];
        if split <= last {
            rows.extend([split - 1, split]);
        }
        for y in rows {
            for x in [first, mid, last] {
                let mut image = blank(3 * cell, 3 * cell, 0);
                put(&mut image, x, y, 80);
                assert_eq!(
                    keys(&image, cell, 5)[4],
                    scalar::pack_cell_key(x as u32, y as u32, 80)
                );
            }
        }
        let y = if split <= last { split } else { mid };
        for (w, h) in [(2, 1), (1, 2), (3, 3)] {
            let mut image = blank(3 * cell, 3 * cell, 0);
            for dy in 0..h {
                for dx in 0..w {
                    put(&mut image, mid + dx, y - 1 + dy, 80);
                }
            }
            assert!(keys(&image, cell, 5)
                .iter()
                .all(|&word| word == NO_CELL_WINNER));
        }
        if split <= last {
            for (a, b) in [(80, 79), (79, 80)] {
                let mut image = blank(3 * cell, 3 * cell, 0);
                put(&mut image, mid, split - 1, a);
                put(&mut image, mid, split, b);
                let top = scalar::nms_3x3_strict(a.into(), 0, 0, 0, 0, 0, 0, b.into(), 0);
                let row = split - usize::from(top);
                assert_eq!(
                    keys(&image, cell, 5)[4],
                    scalar::pack_cell_key(mid as u32, row as u32, 80)
                );
            }
        }
    }
}

#[test]
fn horizontal_lane_boundaries_change_vertical_suppression() {
    for width in [640, 799, 800, 801, 1024] {
        let (end, filter) = block_filter_end(width);
        let grid = CellGrid::new(width, 128, 64).unwrap();
        for lane in [0, 1, 14, 15] {
            // Place the pair inside one cell. When both equal scores are
            // filtered out, the weaker pixel immediately below wins.
            let x = (80..160)
                .find(|&x| {
                    (x - FAST_BORDER) % 16 == lane && (6..58).contains(&((x - grid.x_start) % 64))
                })
                .unwrap();
            let left = lane <= 1;
            let other = if left { x - 1 } else { x + 1 };
            let mut image = blank(width, 128, 0);
            put(&mut image, x, 32, 80);
            put(&mut image, other, 32, 80);
            put(&mut image, x, 33, 70);
            let kept = scalar::kept_score_lane(
                80,
                if left { 80 } else { 0 },
                if left { 0 } else { 80 },
                lane as u32,
                filter,
                x < end,
            );
            let expected = if kept == 0 {
                scalar::pack_cell_key(x as u32, 33, 70)
            } else {
                NO_CELL_WINNER
            };
            assert_eq!(
                keys(&image, 64, 5)[(x - grid.x_start) / 64],
                expected,
                "width={width}, lane={lane}"
            );
        }
    }
}

#[test]
fn packed_keys_break_ties_in_row_major_order() {
    // At the largest accepted size the last admitted pixel is 4095 - 21.
    // Cell 49 leaves a margin of 14 and includes that pixel.
    let cell = 49;
    let mut image = blank(4095, 4095, 0);
    let x = 4074;
    let y = 4074;
    put(&mut image, x, y, 255);
    put(&mut image, x - 10, y, 255);
    let same = *keys(&image, cell, 5).last().unwrap();
    assert_eq!(same, scalar::pack_cell_key(4064, 4074, 255));
    put(&mut image, x, y - 10, 255);
    let earlier = *keys(&image, cell, 5).last().unwrap();
    assert_eq!(earlier, scalar::pack_cell_key(4074, 4064, 255));
    assert_eq!(scalar::unpack_cell_key_x(earlier), 4074);
    assert_eq!(scalar::unpack_cell_key_y(earlier), 4064);
    assert_eq!(scalar::unpack_cell_key_score(earlier), 255);
}

// Recompute the four extreme outputs with the proof's reflection functions.
// The full-image reference below uses PyramidPlanU16's separable filter.
fn reflected_corner(src: &Image<u16, 1>, x: usize, y: usize) -> u16 {
    let weights = [1u32, 4, 6, 4, 1];
    let mut sum = 0;
    for (j, wy) in weights.iter().enumerate() {
        let sy = geom::reflect101_composed(2 * y + j, src.height());
        for (i, wx) in weights.iter().enumerate() {
            let sx = geom::reflect101_high(geom::reflect101_low(2 * x + i, 2), src.width());
            sum += wx * wy * u32::from(src.as_slice()[sy * src.width() + sx]);
        }
    }
    ((sum + 128) >> 8) as u16
}

#[test]
fn ingest_and_subsample_match_every_pyramid_pixel() {
    let client = gpu_client().unwrap();
    let mut builder = GpuPyramidBuilder::new(client.clone());
    let mut state = 42;
    for (width, height) in [
        (3, 3),
        (5, 7),
        (9, 9),
        (640, 480),
        (752, 480),
        (799, 501),
        (1024, 1024),
    ] {
        let reductions = (1..=4)
            .rev()
            .find(|&n| geom::pyramid_level_fits(width, height, n))
            .unwrap();
        let size = ImageSize { width, height };
        let mut bytes = vec![0; width * height];
        kornia_staging_imgproc::test_fixtures::lcg_bytes(&mut state, &mut bytes);
        let image = Image::new(size, bytes.iter().map(|&v| u16::from(v) << 8).collect()).unwrap();
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        let bytes = bytes::Bytes::from(bytes);
        let mut cpu = PyramidPlanU16::new(size, reductions).unwrap();
        cpu.run(&image).unwrap();
        let mut gpu = builder.allocate(width, height, reductions).unwrap();
        for packed in [false, true] {
            if packed {
                let work = builder
                    .prepare_packed(
                        &bytes,
                        std::iter::once(size),
                        std::slice::from_mut(&mut gpu),
                    )
                    .unwrap()
                    .unwrap();
                // SAFETY: Preparation and execution use the same client and buffers.
                unsafe {
                    work.run(&client);
                }
            } else {
                builder.build(0, &image, &mut gpu).unwrap();
            }
            assert_eq!(gpu.num_levels(), cpu.levels().len());
            let mut actual = blank(1, 1, 0);
            for (level, expected) in cpu.levels().iter().enumerate() {
                gpu.read_level_into(level, &mut actual).unwrap();
                assert_eq!(actual.size(), expected.size());
                if level > 0 {
                    let src = &cpu.levels()[level - 1];
                    for y in [0, actual.height() - 1] {
                        for x in [0, actual.width() - 1] {
                            assert_eq!(
                                actual.as_slice()[y * actual.width() + x],
                                reflected_corner(src, x, y),
                                "{size:?}, level {level}, ({x},{y}), packed={packed}"
                            );
                        }
                    }
                }
                if let Some(i) = actual
                    .as_slice()
                    .iter()
                    .zip(expected.as_slice())
                    .position(|(a, b)| a != b)
                {
                    panic!(
                        "{size:?} packed={packed} level={level} pixel={i}: {} != {}",
                        actual.as_slice()[i],
                        expected.as_slice()[i]
                    );
                }
            }
        }
    }
}
