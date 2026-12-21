use super::pose6::is_pose6_blocked;
use super::*;

#[test]
fn dense_rejects_wrong_output_shape_or_width() {
    let qr = LandmarkQr::<f64>::new(2, 2, vec![0, 1]).unwrap();
    let data = vec![0.0; qr.rows() * qr.columns()];
    let block = DenseBlock::new(&qr, &data);
    assert!(DenseHbWorkspace::default()
        .reduce_into([block], &mut DMatrix::zeros(1, 1), &mut DVector::zeros(2))
        .is_err());
    assert!(DenseHbWorkspace::default()
        .reduce_into([block], &mut DMatrix::zeros(1, 1), &mut DVector::zeros(1))
        .is_err());
}

fn compare<S: Scalar>(nan: bool, width: usize) {
    let qr = LandmarkQr::<S>::new(4, width, vec![0, 2, width - 1]).unwrap();
    let mut data = vec![S::zero(); qr.rows() * qr.columns()];
    for col in [0, 2, width - 1, qr.residual_column()] {
        for r in 3..qr.rows() {
            data[r + col * qr.rows()] = S::from_literal(((r * 13 + col * 7) as f64).sin());
        }
    }
    // Inactive signed zero is safe, but nonfinite residuals require every column.
    data[3 + qr.rows()] = -S::zero();
    let first_data = data.clone();
    let first = DenseBlock::new(&qr, &first_data);
    if nan {
        data[3 + qr.residual_column() * qr.rows()] = S::from_literal(f64::NAN);
    }
    let block = DenseBlock::new(&qr, &data);
    assert_eq!(block.active_writeback_is_exact(), !nan);
    let mut actual_h = DMatrix::repeat(width, width, S::one());
    let mut actual_b = DVector::repeat(width, S::one());
    DenseHbWorkspace::default()
        .reduce_into([first, block], &mut actual_h, &mut actual_b)
        .unwrap();
    let mut h = vec![S::zero(); width * width];
    let mut b = vec![S::zero(); width];
    for data in [&first_data, &data] {
        for i in 0..width {
            for j in 0..width {
                let mut sum = S::zero();
                for r in 3..qr.rows() {
                    sum += data[r + i * qr.rows()] * data[r + j * qr.rows()];
                }
                h[i + j * width] += sum;
            }
            let mut sum = S::zero();
            for r in 3..qr.rows() {
                sum += data[r + i * qr.rows()] * data[r + qr.residual_column() * qr.rows()];
            }
            b[i] += sum;
        }
    }
    for (actual, expected) in actual_h.iter().chain(&actual_b).zip(h.iter().chain(&b)) {
        assert_eq!(actual.to_f64().to_bits(), expected.to_f64().to_bits());
    }
}

#[test]
fn row_fold_and_full_width_nan_bits_are_preserved() {
    for width in [6, 17] {
        compare::<f32>(false, width);
        compare::<f64>(false, width);
        compare::<f32>(true, width);
        compare::<f64>(true, width);
    }
}

fn check_reduce_blocks(width: usize, blocks: &[DenseBlock<'_, f32>]) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let (mut ser_h, mut ser_b) = (DMatrix::zeros(width, width), DVector::zeros(width));
    let (mut par_h, mut par_b) = (DMatrix::zeros(width, width), DVector::zeros(width));
    let (mut ref_h, mut ref_b) = (DMatrix::zeros(width, width), DVector::zeros(width));
    DenseHbWorkspace::default()
        .reduce_blocks_into(blocks, &mut ser_h, &mut ser_b, None)
        .unwrap();
    DenseHbWorkspace::default()
        .reduce_blocks_into(blocks, &mut par_h, &mut par_b, Some(&pool))
        .unwrap();
    DenseHbWorkspace::default()
        .reduce_into(blocks.iter().copied(), &mut ref_h, &mut ref_b)
        .unwrap();
    for (a, b) in par_h.iter().chain(&par_b).zip(ser_h.iter().chain(&ser_b)) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in par_h.iter().chain(&par_b).zip(ref_h.iter().chain(&ref_b)) {
        assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "got {a}, want {b}");
    }
}

#[test]
fn reduce_blocks_into_matches_serial_bit_exact() {
    let (width, mut qrs, mut datas) = (36usize, Vec::new(), Vec::new());
    for idx in 0..48usize {
        let active: Vec<usize> = (0..12)
            .map(|k| (idx * 3 + k) % 30)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let qr = LandmarkQr::<f32>::new(3 + (idx % 3), width, active.clone()).unwrap();
        let mut data = vec![0.0f32; qr.rows() * qr.columns()];
        for r in 3..qr.rows() {
            for &col in active.iter().chain(&[qr.residual_column()]) {
                data[r + col * qr.rows()] =
                    (((idx * 31 + r * 17 + col * 13) % 97) as f32 - 48.0) * 0.05;
            }
        }
        qrs.push(qr);
        datas.push(data);
    }
    let blocks: Vec<_> = qrs
        .iter()
        .zip(&datas)
        .map(|(q, d)| DenseBlock::new(q, d))
        .collect();
    check_reduce_blocks(width, &blocks);
}

#[test]
fn reduce_blocks_into_pose6_matches_reference() {
    let (width, mut qrs, mut datas) = (48usize, Vec::new(), Vec::new());
    for idx in 0..48usize {
        let mut active: Vec<usize> = (0..3)
            .flat_map(|p| {
                let pose = ((idx + p * 2) % 8) * 6;
                pose..pose + 6
            })
            .collect();
        active.sort_unstable();
        active.dedup();
        assert!(is_pose6_blocked(&active));
        let qr = LandmarkQr::<f32>::new(3 + (idx % 4), width, active.clone()).unwrap();
        let mut data = vec![0.0f32; qr.rows() * qr.compact_columns()];
        // Leave the final three damping rows zero so undamped packed blocks match full-row reduction.
        for r in 3..qr.rows() - 3 {
            for slot in 0..active.len() {
                data[r + slot * qr.rows()] =
                    (((idx * 29 + r * 17 + slot * 11) % 97) as f32 - 48.0) * 0.05;
            }
            data[r + qr.compact_residual_column() * qr.rows()] =
                ((idx * 13 + r * 7) % 41) as f32 * 0.02;
        }
        qrs.push(qr);
        datas.push(data);
    }
    let blocks: Vec<_> = qrs
        .iter()
        .zip(&datas)
        .map(|(q, d)| DenseBlock::new_compact(q, d).undamped())
        .collect();
    check_reduce_blocks(width, &blocks);
    let mut packed = vec![Vec::new(); blocks.len()];
    let cached: Vec<_> = blocks
        .iter()
        .copied()
        .zip(&mut packed)
        .map(|(b, rows)| {
            b.pack_rows(rows);
            DenseBlock::packed(
                b.qr,
                b.storage,
                (!rows.is_empty()).then_some(rows.as_slice()),
            )
        })
        .collect();
    check_reduce_blocks(width, &cached);
    let large: Vec<_> = cached.iter().copied().cycle().take(208).collect();
    check_reduce_blocks(width, &large);
    // Windows below the four-chunk boundary must preserve the single left fold across every SIMD tier.
    use kornia_staging_algebra::linalg::simd::{supported_simd_tiers, with_simd_tier_cap};
    let repeated: Vec<_> = blocks.iter().copied().cycle().take(199).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for tier in supported_simd_tiers() {
        with_simd_tier_cap(tier, || {
            check_reduce_blocks(width, &cached);
            check_reduce_blocks(width, &large);
            for size in [17, 31, 32, 199] {
                let (mut h, mut b) = (DMatrix::zeros(width, width), DVector::zeros(width));
                let (mut expected_h, mut expected_b) = (h.clone(), b.clone());
                let mut workspace = DenseHbWorkspace::default();
                workspace
                    .reduce_into(
                        repeated[..size].iter().copied(),
                        &mut expected_h,
                        &mut expected_b,
                    )
                    .unwrap();
                workspace
                    .reduce_blocks_into(&repeated[..size], &mut h, &mut b, Some(&pool))
                    .unwrap();
                for (v, expected) in h.iter().chain(&b).zip(expected_h.iter().chain(&expected_b)) {
                    assert_eq!(v.to_bits(), expected.to_bits(), "tier={tier:?} size={size}");
                }
            }
        });
    }
}

#[test]
fn reduce_blocks_pose6_all_arities_noncontiguous_bit_exact() {
    use kornia_staging_algebra::linalg::simd::{supported_simd_tiers, with_simd_tier_cap};
    // Stride-15 layout mimics VIO pose+vel+bias blocks (6 pose cols separated by 9 vel/bias cols).
    let width = 6 * 15;
    let mut qrs = Vec::new();
    let mut datas = Vec::new();
    for num_poses in 1..=6usize {
        let active: Vec<usize> = (0..num_poses)
            .flat_map(|p| {
                let base = p * 15;
                base..base + 6
            })
            .collect();
        assert!(is_pose6_blocked(&active));
        let qr = LandmarkQr::<f32>::new(4 + num_poses, width, active.clone()).unwrap();
        let mut data = vec![0.0f32; qr.rows() * qr.compact_columns()];
        for r in 3..qr.rows() {
            for slot in 0..active.len() {
                data[r + slot * qr.rows()] =
                    (((num_poses * 37 + r * 19 + slot * 13) % 101) as f32 - 50.0) * 0.03;
            }
            data[r + qr.compact_residual_column() * qr.rows()] =
                (((num_poses * 11 + r * 7) % 53) as f32 - 26.0) * 0.04;
        }
        qrs.push(qr);
        datas.push(data);
    }
    let blocks: Vec<_> = qrs
        .iter()
        .zip(&datas)
        .map(|(q, d)| DenseBlock::new_compact(q, d))
        .collect();
    let mut expected_h = DMatrix::zeros(width, width);
    let mut expected_b = DVector::zeros(width);
    DenseHbWorkspace::default()
        .reduce_into(blocks.iter().copied(), &mut expected_h, &mut expected_b)
        .unwrap();
    for tier in supported_simd_tiers() {
        with_simd_tier_cap(tier, || {
            let mut h = DMatrix::zeros(width, width);
            let mut b = DVector::zeros(width);
            DenseHbWorkspace::default()
                .reduce_blocks_into(&blocks, &mut h, &mut b, None)
                .unwrap();
            for (v, expected) in h.iter().chain(&b).zip(expected_h.iter().chain(&expected_b)) {
                assert_eq!(v.to_bits(), expected.to_bits(), "tier={tier:?}");
            }
        });
    }
}
