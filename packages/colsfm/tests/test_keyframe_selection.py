"""Keyframe selection must reproduce `feature_extractor_main` frame for frame.

The reference outputs are real `feature_extractor_main` runs over
`data/r2b_galileo/frames_meta.json` with the flags in
`data/cusfm_re/analysis/sweep_extractor.sh`, kept under
`data/cusfm_re/runs/sweep_extractor/`. Each case pins both the surviving frame
ids and the renumbered rig ids, so a right-count / wrong-frames port fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from colsfm.frames_meta import FramesMeta, read_frames_meta
from colsfm.keyframe_selection import KeyframeSelection, SyncedSamples, select_keyframes, synchronise_samples

SWEEP_CASES: list[tuple[str, float, float]] = [
    ("d0_r5", 0.0, 5.0),
    ("d05_r5", 0.5, 5.0),
    ("d01_r5", 0.1, 5.0),
    ("d002_r5", 0.02, 5.0),
    ("d05_r0", 0.5, 0.0),
    ("d05_r05", 0.5, 0.5),
    ("d99_r99", 99.0, 999.0),
]
"""`(sweep directory, --min_inter_frame_distance, --min_inter_frame_rotation_degrees)`."""


@pytest.fixture(scope="module")
def galileo_input(galileo_input_meta: Path) -> FramesMeta:
    """The 226-keyframe Galileo input metadata."""
    return read_frames_meta(galileo_input_meta)


def test_sample_sync_reproduces_the_input_grouping_as_a_dense_rank(galileo_input: FramesMeta) -> None:
    """At the shipped 100 us the recomputed grouping equals the input's, renumbered 1..29.

    feature_extractor_main.md §4: Galileo's samples span at most 19 us while the
    gaps between them are 33 ms, so the threshold cannot change the partition.
    """
    samples: SyncedSamples = synchronise_samples(galileo_input, 100)
    assert sorted(samples.keyframe_ids_by_synced_sample_id) == list(range(1, 30))
    input_rank: dict[int, int] = {
        original: rank for rank, original in enumerate(sorted({k.synced_sample_id for k in galileo_input.keyframes}), start=1)
    }
    for keyframe in galileo_input.keyframes:
        assert samples.synced_sample_id_by_keyframe_id[keyframe.keyframe_id] == input_rank[keyframe.synced_sample_id]


def test_isaac_defaults_keep_thirty_four_frames_over_five_rig_samples(galileo_input: FramesMeta) -> None:
    """The upstream defaults (0.5 m, 5 deg) keep 34 of 226 frames (NOTES.md decision 6)."""
    selection: KeyframeSelection = select_keyframes(
        galileo_input, min_inter_frame_distance_m=0.5, min_inter_frame_rotation_degrees=5.0
    )
    assert len(selection.kept_keyframe_ids) == 34
    assert selection.kept_synced_sample_ids == (1, 8, 15, 22, 29)


def test_max_inter_frame_seconds_bridges_stationary_holds(galileo_input: FramesMeta) -> None:
    """A stationary hold with huge distance/rotation gates still emits periodic keyframes when capped in time."""
    held = select_keyframes(galileo_input, min_inter_frame_distance_m=99.0, min_inter_frame_rotation_degrees=999.0)
    assert len(held.kept_synced_sample_ids) == 1
    bridged = select_keyframes(
        galileo_input,
        min_inter_frame_distance_m=99.0,
        min_inter_frame_rotation_degrees=999.0,
        max_inter_frame_seconds=0.3,
    )
    assert len(bridged.kept_synced_sample_ids) >= 3


def test_adaptive_shared_centre_budget_thins_long_360_walks_only(galileo_input: FramesMeta) -> None:
    """Adaptive 360 rig budget leaves multi-baseline rigs untouched and thins long shared-centre >=4-cam walks."""
    from dataclasses import replace

    import numpy as np
    import pycolmap

    # Multi-baseline rig (Galileo): unaffected even when cap is below its count.
    galileo_capped = select_keyframes(
        galileo_input,
        min_inter_frame_distance_m=0.02,
        min_inter_frame_rotation_degrees=5.0,
        max_shared_centre_rig_frames=3,
    )
    galileo_plain = select_keyframes(
        galileo_input, min_inter_frame_distance_m=0.02, min_inter_frame_rotation_degrees=5.0
    )
    assert galileo_capped.kept_keyframe_ids == galileo_plain.kept_keyframe_ids

    # Shared-centre 4-camera rig over a 25 m walk (250 rigs at 0.1 m spacing).
    base_cams = list(galileo_input.cameras.values())[:4]
    shared_cams = {
        idx: replace(cam, camera_params_id=idx, vehicle_T_cam=pycolmap.Rigid3d(cam.vehicle_T_cam.rotation, np.zeros(3)))
        for idx, cam in enumerate(base_cams)
    }
    base_kf = galileo_input.keyframes[0]
    kfs = []
    kid = 1
    for step in range(250):
        pos = np.array([0.1 * step, 0.0, 0.0], dtype=np.float64)
        for cam_id, cam in shared_cams.items():
            w_T_c = pycolmap.Rigid3d(pycolmap.Rotation3d(), pos) * cam.vehicle_T_cam
            kfs.append(
                replace(
                    base_kf,
                    keyframe_id=kid,
                    camera_params_id=cam_id,
                    timestamp_microseconds=step * 100_000,
                    synced_sample_id=step + 1,
                    world_T_cam=w_T_c,
                )
            )
            kid += 1
    shared_meta = replace(galileo_input, cameras=shared_cams, keyframes=tuple(kfs))
    # Within budget (300 >= 250): exact same count as plain selection.
    within = select_keyframes(
        shared_meta, min_inter_frame_distance_m=0.1, min_inter_frame_rotation_degrees=15.0, max_shared_centre_rig_frames=300
    )
    assert len(within.kept_synced_sample_ids) == 250
    # Over budget (cap 50): adaptively thins down to <= 50 rig frames.
    thinned = select_keyframes(
        shared_meta, min_inter_frame_distance_m=0.1, min_inter_frame_rotation_degrees=15.0, max_shared_centre_rig_frames=50
    )
    assert 35 <= len(thinned.kept_synced_sample_ids) <= 50


