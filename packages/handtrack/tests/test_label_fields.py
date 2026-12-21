"""Label ``Field`` values and the curation file name: the two places a silent mistake would train on wrong or stale labels."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("rerun.experimental.dataloader", reason="rerun.experimental.dataloader is required by this test module")

from rerun.experimental.dataloader import DecodeRequest, FieldBatch  # noqa: E402


def test_row_values_follow_the_rows_of_a_sliced_column_and_keep_null_and_empty_rows_as_empty() -> None:
    """A fetch block's column is usually a slice of a larger Arrow buffer; a null row (a mesh Clear) must not skip the sample."""
    from handtrack.data.label_fields import RowValues

    points = pa.array([[[9.0, 9.0]], [[1.0, 2.0], [3.0, 4.0]], None, [], [[5.0, 6.0]], [[7.0, 8.0]]], type=pa.list_(pa.list_(pa.float32(), 2)))
    column = points.slice(1)  # rows 0..4 of the batch = rows 1..5 of the buffer
    requests = [
        DecodeRequest(0, "s", np.int64(10), (0,), (0,), False),
        DecodeRequest(1, "s", np.int64(13), (1, 2, 3), (1, 2, 3), False),  # a window over the null, the empty and a full row
    ]
    decoded = RowValues().decode(FieldBatch(column=column, is_windowed=True), requests)
    assert [row.tolist() for row in decoded[0]] == [[1.0, 2.0, 3.0, 4.0]]
    assert [row.tolist() for row in decoded[1]] == [[], [], [5.0, 6.0]]


def test_a_changed_seed_reach_or_span_rule_names_another_curation_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """A curation is reused when its file exists, so every setting that changes its frames must change its name."""
    import handtrack.data.rerun_source as rerun_source

    segments = ["a", "b"]
    base: Path = rerun_source.curation_path(Path("/m"), "d", segments, seed=0, reach=0)
    assert base == rerun_source.curation_path(Path("/m"), "d", list(segments), seed=0, reach=0)
    changed: set[Path] = {rerun_source.curation_path(Path("/m"), "d", segments, seed=1, reach=0),
                          rerun_source.curation_path(Path("/m"), "d", segments, seed=0, reach=20),
                          rerun_source.curation_path(Path("/m"), "d", ["a"], seed=0, reach=0)}
    for setting in ("SPAN_FRAMES", "SPAN_EVERY", "MAX_SPANS"):
        monkeypatch.setattr(rerun_source, setting, getattr(rerun_source, setting) + 1)
        changed.add(rerun_source.curation_path(Path("/m"), "d", segments, seed=0, reach=0))
        monkeypatch.undo()
    assert base not in changed and len(changed) == 6


def test_a_group_without_any_mesh_reads_as_meshless_from_producer_shaped_samples() -> None:
    """A group of samples whose meshes are all Clear/empty must not read as finite zero-vertex meshes (the topology fixes the vertex
    count), and the producers' samples carry camera frames beside the label columns."""
    from handtrack.data.label_fields import rows_from_samples

    mesh = "/world/gt/hands/left/mesh:Mesh3D:vertex_positions"
    confidence = "/world/gt/hands/left/confidence:Scalars:scalars"
    samples = [{"cam0": object(), mesh: (np.zeros(0, dtype=np.float32),), confidence: (np.ones(1, dtype=np.float32),)} for _ in range(2)]
    rows = rows_from_samples([10, 11], samples, [mesh, confidence], {}, mesh_vertices=778)
    assert rows.values(mesh).shape == (2, 778, 3) and np.isnan(rows.values(mesh)).all()
    assert not rows.has(mesh).any()
    assert rows.has(confidence).all()


def test_a_table_without_any_mesh_reads_as_meshless_at_the_topology_size() -> None:
    # coco3d_truth reads a segment's rows with rows_from_table: all-null (Clear) or absent mesh columns must keep the dataset's
    # vertex count, as rows_from_samples does, not infer 0 vertices from the rows.
    from handtrack.data.label_fields import rows_from_table

    mesh: str = "/world/gt/hands/left/mesh:Mesh3D:vertex_positions"
    absent: str = "/world/gt/hands/right/mesh:Mesh3D:vertex_positions"
    table = pa.table({"frame_index": pa.array([0, 1, 2], pa.int64()), mesh: pa.array([None] * 3, type=pa.list_(pa.list_(pa.float32(), 3)))})
    rows = rows_from_table(table, [mesh, absent], mesh_vertices=4)
    for column in (mesh, absent):
        values, ok = rows.columns[column]
        assert values.shape == (3, 4, 3) and np.isnan(values).all() and not ok.any()


def test_keynet_windows_scale_with_the_tracker_step() -> None:
    from handtrack.data.label_fields import keynet_window, window_reach

    assert keynet_window("dataforge.full.umetrack") == keynet_window("gsi-six-view") == (-20, -2, -1, 0)
    assert keynet_window("dataforge.full.show3d") == (-40, -4, -2, 0)  # SHOW3D runs at 60 Hz: a 30 Hz tracker step is 2 frames
    assert (window_reach("dataforge.full.umetrack"), window_reach("dataforge.full.show3d"), window_reach("gsi-six-view")) == (20, 40, 20)


def _show3d_sample(frame: int, rows: dict[int, float | None]) -> dict:
    """A SHOW3D sample at ``frame`` as the dataloader hands it over: the headset pose at the frame, the hand columns on the window
    (-40, -4, -2, 0). ``rows``: window frame -> the left wrist's x (None: no row there); the right hand never has a pose."""
    from handtrack.data.catalog import SHOW3D_LAYOUT, hand_columns

    columns = hand_columns(SHOW3D_LAYOUT)
    empty = np.zeros(0, dtype=np.float32)
    window = [frame - 40, frame - 4, frame - 2, frame]
    left: dict[str, list[np.ndarray]] = {c: [] for c in columns.keynet_windowed()}
    for at in window:
        x = rows.get(at)
        values = (np.ones(1), np.zeros(22), np.array([0.0, 0.0, 0.0, 1.0]), np.array([x if x is not None else 0.0, 0.0, 0.4]))
        for side in range(2):
            for column, value in zip((columns.confidence[side], columns.joint_angles[side], columns.wrist_rotation[side], columns.wrist_translation[side]), values, strict=True):
                left[column].append(value.astype(np.float32) if side == 0 and x is not None else empty)
    return {columns.rig_rotation: (np.eye(3, dtype=np.float32).reshape(-1),), columns.rig_translation: (np.zeros(3, dtype=np.float32),),
            **{column: tuple(values) for column, values in left.items()}}


def test_show3d_priors_read_the_frames_two_four_and_forty_back_from_the_fetched_rows() -> None:
    import torch

    from handtrack.data.catalog import SHOW3D_LAYOUT, hand_columns
    from handtrack.data.keynet_rerun import hand_model_sample_truth
    from handtrack.data.label_fields import HandStatics
    from handtrack.geometry.camera import CameraRig
    from handtrack.geometry.letterbox import letterbox_for
    from handtrack.hand.pose import generic_hand_model

    rig = CameraRig(names=("/world/rig_01/cam_00",), image_size=torch.tensor([[640.0, 480.0]]), cam_from_rig=torch.eye(4)[None],
                    focal=torch.tensor([[300.0, 300.0]]), principal=torch.tensor([[320.0, 240.0]]), fisheye62=None)
    statics = HandStatics(rig, (letterbox_for(640, 480),), (0.0,), generic_hand_model())
    columns = hand_columns(SHOW3D_LAYOUT)

    def truth(rows: dict[int, float | None], frame: int = 100):
        return hand_model_sample_truth("dataforge.full.show3d", columns, statics, [frame], [_show3d_sample(frame, rows)])

    # The wrist moves 1 mm per frame: extrapolating from frames 98 and 96 lands on frame 100 exactly; the stale prior is frame 60.
    moving = {at: 0.001 * at - 0.1 for at in (60, 96, 98, 100)}
    full = truth(moving)
    assert full.priors.extrapolated_valid[0, 0] and full.priors.stale_valid[0, 0] and not full.priors.extrapolated_valid[0, 1]
    torch.testing.assert_close(full.priors.extrapolated.points_cam[0, :, 0], full.truth.points_cam[0, :, 0], atol=1e-6, rtol=0)
    sixty = truth({at: 0.001 * 60 - 0.1 for at in (20, 56, 58, 60)}, frame=60)  # frame 60's own projection
    torch.testing.assert_close(full.priors.stale.points_cam[0, :, 0], sixty.truth.points_cam[0, :, 0], atol=1e-6, rtol=0)
    # Rows the window did not fetch are absent, not NaN: without frame 96 the prior is frame 98 as it is; without 98 or 60 there is none.
    from handtrack.data.catalog import hand_rows
    from handtrack.data.segment_labels import keypoint_priors

    def priors(frames: list[int]):
        k: int = len(frames)
        values = {columns.rig_rotation: np.tile(np.eye(3, dtype=np.float32).reshape(-1), (k, 1)), columns.rig_translation: np.zeros((k, 3), dtype=np.float32)}
        for side in range(2):
            values[columns.confidence[side]] = np.full((k, 1), 1.0 if side == 0 else np.nan, dtype=np.float32)
            values[columns.joint_angles[side]] = np.full((k, 22), 0.0 if side == 0 else np.nan, dtype=np.float32)
            values[columns.wrist_rotation[side]] = np.tile(np.array([0.0, 0.0, 0.0, 1.0 if side == 0 else np.nan], dtype=np.float32), (k, 1))
            values[columns.wrist_translation[side]] = np.array([[0.001 * at - 0.1, 0.0, 0.4] if side == 0 else [np.nan] * 3 for at in frames], dtype=np.float32)
        hands = hand_rows(values, columns, statics.model)
        return keypoint_priors(hands, rig, statics.letterboxes, np.array([len(frames) - 1]), 2, np.asarray(frames, dtype=np.int64))

    without_96 = priors([60, 98, 100])
    assert without_96.extrapolated_valid[0, 0]
    assert not torch.allclose(without_96.extrapolated.points_cam[0, :, 0], full.truth.points_cam[0, :, 0], atol=1e-4)
    assert not priors([60, 96, 100]).extrapolated_valid[0, 0]
    assert not priors([96, 98, 100]).stale_valid[0, 0] and priors([60, 96, 98, 100]).stale_valid[0, 0]
