"""Any ``exoego:v2`` segment is read with rules taken from the segment itself, through the Rust core's one rule set."""

from pathlib import Path

import numpy as np
import pytest
from simplecv.catalog_rig_layout import CatalogComponent, parse_rig_layout
from synthetic_segment import CAMERA_OFFSET_NS, CAPTURE_START_NS, FRAME_PERIOD_NS, FRAMES, NOISE, PER_FRAME_K1, write_segment

from slam_rs import _core
from slam_rs.catalog_feed import FeedOptions, LocalSegment, _select_vio_rig, _video_time_offset_ns, open_segment


def test_the_layout_is_found_from_the_schema_alone() -> None:
    columns = [
        CatalogComponent.parse(entity, comp, False)
        for entity, comp in [
            ("/world/rig_00/cam_01/pinhole/video", "VideoStream:sample"),
            ("/world/rig_00/cam_00/pinhole/video", "VideoStream:sample"),
            ("/world/rig_00/imu_00/gyro", "Scalars:scalars"),
            ("/world/rig_00/imu_00/accel", "Scalars:scalars"),
            ("/preview/world/rig_00/cam_07/pinhole/video", "VideoStream:sample"),
        ]
    ]
    assert _select_vio_rig(parse_rig_layout(columns)) == ("/world/rig_00", ["/world/rig_00/cam_00", "/world/rig_00/cam_01"], "/world/rig_00/imu_00")
    with pytest.raises(ValueError, match="no rig has both a video camera"):
        _select_vio_rig(parse_rig_layout(columns[:2]))


def test_the_frameset_tolerance_comes_from_the_stamps() -> None:
    shared = np.arange(5, dtype=np.int64) * 100
    assert _core.catalog_frameset_tolerance([shared, shared]) == 0
    assert _core.catalog_frameset_tolerance([shared, shared + 3]) == 49


def test_the_video_time_origin_comes_from_the_capture_start() -> None:
    # MSD counts from its capture start; RoboCap and EuRoC record the device clock itself.
    assert _video_time_offset_ns(0, 5_422_527_461_389) == 5_422_527_461_389
    assert _video_time_offset_ns(113_616_973_168, 113_677_029_000) == 0
    with pytest.raises(ValueError, match="start_time_ns"):
        _video_time_offset_ns(0, None)


def test_a_capture_start_of_zero_needs_no_offset_either_way() -> None:
    # TartanAir states start_time_ns = 0: "on the capture clock" and "counts from zero" both mean offset 0, so the
    # equal distances are no ambiguity (it was an error, and the Python replay refused every TartanAir segment).
    assert _video_time_offset_ns(100_000_000, 0) == 0
    with pytest.raises(ValueError, match="as far from 0"):
        _video_time_offset_ns(50, 100)


def test_channels_on_one_clock_pair_as_stored_and_others_are_interpolated() -> None:
    gyro_t = np.array([10, 20, 30], dtype=np.int64)
    same = _core.catalog_pair_imu(gyro_t, np.ones((3, 3)), gyro_t, np.full((3, 3), 2.0))
    np.testing.assert_array_equal(same.accel_m_s2, np.full((3, 3), 2.0))
    shifted = _core.catalog_pair_imu(gyro_t, np.ones((3, 3)), gyro_t - 5, np.array([[0.0] * 3, [1.0] * 3, [2.0] * 3]))
    np.testing.assert_allclose(shifted.accel_m_s2[:, 0], [0.5, 1.5])


@pytest.mark.integration
def test_a_synthetic_segment_feeds_with_rules_from_its_own_data(tmp_path: Path) -> None:
    rrd: Path = write_segment(tmp_path / "base.rrd")
    with open_segment(LocalSegment(rrd), FeedOptions(), include_ground_truth=False) as feed:
        assert feed.rig_cameras == 2
        assert feed.imu_entity == "/world/rig_00/imu_00"
        # Framesets matched 1 ms apart, at the integer median of the two cameras' stamps.
        assert len(feed.frame_t_ns) == FRAMES
        assert int(feed.frame_t_ns[1]) == FRAME_PERIOD_NS + CAMERA_OFFSET_NS // 2
        # video_time starts at zero, so it counts from the capture start.
        assert feed.export_offset_ns == CAPTURE_START_NS
        assert feed.imu.gyro_noise_std == NOISE[0]
        # The IMU is the rig's reference: the stored cam_T_rig is inverted as is.
        np.testing.assert_allclose(np.asarray(feed.cameras[1].imu_T_cam)[:3, 3], [-0.05, 0.0, 0.0], atol=1e-7)
        # cam_01 ships its intrinsics per frame: the median focal over the replayed frames, its coefficient as is.
        assert feed.cameras[1].fx == 21.0
        assert feed.cameras[1].distortion[0] == pytest.approx(PER_FRAME_K1)
        imu = feed.imu_between(int(feed.frame_t_ns[0]), int(feed.frame_t_ns[5]))
        # The accel is off the gyro clock by half a period: interpolated onto every gyro stamp.
        assert np.all(imu.t_ns % 5_000_000 == 0)
        first = next(iter(feed.framesets()))
        assert [image.shape for image in first.images] == [(16, 16), (16, 16)]


def test_a_missing_noise_model_takes_the_callers_values_field_by_field() -> None:
    """As the Rust reader's ``--imu-noise``: the segment's stated fields win, the caller's fill the rest."""
    from simplecv.imu_calibration import ImuCalibration

    from slam_rs.catalog_feed import _noise_or

    stated = ImuCalibration(gyro_noise_density=1e-3, rate_hz=200.0)
    filled = _noise_or(stated, (1.0, 2.0, 3.0, 4.0))
    assert (filled.gyro_noise_density, filled.accel_noise_density, filled.gyro_bias_random_walk, filled.accel_bias_random_walk) == (1e-3, 2.0, 3.0, 4.0)
    assert filled.rate_hz == 200.0
    assert _noise_or(stated, None) is stated


def test_an_imu_without_a_stated_rate_is_measured_like_the_rust_reader() -> None:
    """ARKitScenes states no ``rate_hz``: the feed measures it from the gyro samples, (samples - 1) / span, as the Rust
    reader does, instead of refusing the segment."""
    import pyarrow as pa

    from slam_rs.catalog_feed import TIMELINE, _gyro_rate_hz

    t_ns = [0, 10_000_000, 20_000_000, 30_000_000, 40_000_000]
    gyro = pa.array([[0.0, 0.0, 0.0]] * 4 + [None], type=pa.list_(pa.float64()))
    table = pa.table({TIMELINE: pa.array(t_ns, type=pa.int64()), "/world/rig_00/imu_00/gyro:Scalars:scalars": gyro})

    assert _gyro_rate_hz(table, "/world/rig_00/imu_00") == 3 * 1e9 / 30_000_000


def test_a_gt_layer_without_a_rig_trajectory_is_no_ground_truth(tmp_path: Path) -> None:
    """ARKitScenes' ``gt`` layer is its static 3D boxes: the segment replays unscored instead of failing on a ground
    truth read that has no ``video_time``."""
    import rerun as rr
    from synthetic_segment import SEGMENT_ID

    gt: Path = tmp_path / "gt.rrd"
    rec = rr.RecordingStream("slam-rs-synthetic", recording_id=SEGMENT_ID)
    rec.save(gt)
    rec.log("/world/gt/boxes", rr.Boxes3D(half_sizes=[[1.0, 1.0, 1.0]]), static=True)
    rec.flush()
    with open_segment(LocalSegment(write_segment(tmp_path / "base.rrd"), gt), FeedOptions()) as feed:
        assert not feed.has_ground_truth
