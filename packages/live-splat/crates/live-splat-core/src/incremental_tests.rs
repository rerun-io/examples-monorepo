use super::*;
use crate::fast_train::FastTrainPreset;

#[test]
fn anchors_span_batch() {
    let points: Vec<_> = (0..8).map(|i| Vec3::new(i as f32, 0., 0.)).collect();
    assert_eq!(anchors(&points, 4), vec![0, 7, 4, 2]);
}

#[test]
fn live_replay_covers_trajectory_quarters() {
    for start in [0, 37, 110, 1500] {
        let mut quarters = [false; 4];
        for step in start..start + 8 {
            let index = live_replay_index(step, 120);
            quarters[index / 30] = true;
        }
        assert_eq!(quarters, [true; 4]);
    }
}

#[test]
fn preset_defaults() {
    let balanced = IncrementalConfig::for_preset(Some(FastTrainPreset::Balanced));
    assert_eq!(
        (
            balanced.sh_degree,
            balanced.pixel_density,
            balanced.use_morton,
            balanced.use_pyramid
        ),
        (1, 0.5, true, true)
    );
    let mobile = IncrementalConfig::for_preset(Some(FastTrainPreset::Mobile));
    assert_eq!(
        (
            mobile.sh_degree,
            mobile.pixel_density,
            mobile.use_morton,
            mobile.use_pyramid
        ),
        (0, 0.25, true, true)
    );
}

#[test]
fn targets_record_only_the_first_crossing() {
    let mut progress = Progress {
        time_to_target_psnr: targets(&[20.0, 25.0]),
        ..Default::default()
    };
    let eval = |psnr| crate::metrics::Evaluation {
        mean_psnr_db: psnr,
        mean_ssim: 0.8,
        mean_lpips: None,
        frames: vec![],
    };
    progress.record(10, 1.0, 100, &eval(21.0));
    progress.record(20, 2.0, 200, &eval(26.0));
    assert_eq!(progress.time_to_target_psnr[0].step, Some(10));
    assert_eq!(progress.time_to_target_psnr[1].step, Some(20));
}
