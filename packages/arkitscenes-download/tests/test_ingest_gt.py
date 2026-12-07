"""Ground-truth logging regression tests.

Every box of a capture lives on the one ``/world/gt_boxes`` entity. Entity paths become
dataset schema columns in the catalog, and per-box paths made registration cost grow with
the box count (docs/full-run-runbook.md §8). The uid survives per box as a component.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import trimesh
from rerun.chunk import RrdReader
from scipy.spatial.transform import Rotation

from arkitscenes_download.ingest.gt import ArkitMeshSummary, load_ground_truth_boxes, log_arkit_mesh, log_gt_boxes


def write_sequence(sequence_dir: Path, video_id: str, boxes: Sequence[dict] = ()) -> None:
    (sequence_dir / f"{video_id}_3dod_annotation.json").write_text(json.dumps({"data": list(boxes)}))
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], vertex_colors=[[255, 0, 0, 255]] * 3)
    mesh.export(sequence_dir / f"{video_id}_3dod_mesh.ply")


def logged_box_columns(tmp_path: Path, video_id: str, boxes: list[dict]) -> tuple[set[str], dict[str, list]]:
    """Log a synthetic sequence's boxes and read back (entity paths, component name -> per-box values)."""
    sequence_dir = tmp_path / video_id
    sequence_dir.mkdir()
    write_sequence(sequence_dir, video_id, boxes)
    rrd_path = tmp_path / f"{video_id}.rrd"
    with rr.RecordingStream("gt_test", recording_id=video_id, send_properties=False) as recording:
        recording.save(str(rrd_path))
        log_gt_boxes(sequence_dir, video_id, recording)
    paths: set[str] = set()
    columns: dict[str, list] = {}
    for chunk in RrdReader(rrd_path).stream():
        paths.add(str(chunk.entity_path))
        batch = chunk.to_record_batch()
        for name in batch.schema.names:
            if name != "rerun.controls.RowId":
                columns[name] = batch.column(name).to_pylist()[0]
    return paths, columns


def box(uid: str, centroid: list[float], axes_lengths: list[float], normalized_axes_33: np.ndarray, label: str = "chair") -> dict:
    return {
        "label": label,
        "uid": uid,
        "segments": {"obbAligned": {"centroid": centroid, "axesLengths": axes_lengths, "normalizedAxes": list(normalized_axes_33.ravel())}},
    }


def test_all_boxes_share_one_entity_and_keep_their_uids(tmp_path: Path) -> None:
    paths_a, columns_a = logged_box_columns(tmp_path, "0001", [box("AAAA1111", [0.0] * 3, [1.0] * 3, np.eye(3)), box("BBBB2222", [1.0] * 3, [1.0] * 3, np.eye(3))])
    paths_b, columns_b = logged_box_columns(tmp_path, "0002", [box(f"C{i}", [float(i)] * 3, [1.0] * 3, np.eye(3)) for i in range(5)])
    # Two boxes or five: the schema sees the same single entity.
    assert paths_a == paths_b == {"/world/gt_boxes"}
    assert columns_a["uid"] == ["AAAA1111", "BBBB2222"]
    assert columns_b["Boxes3D:labels"] == ["chair"] * 5
    assert len(columns_b["Boxes3D:centers"]) == 5


def test_rotated_boxes_keep_apples_corners(tmp_path: Path) -> None:
    """Centre + quaternion reproduce Apple's corners (world = axes.T @ local + centre), also for a mirrored axis set."""
    rotated_33: np.ndarray = Rotation.from_euler("z", 90.0, degrees=True).as_matrix().T
    mirrored_33: np.ndarray = np.diag([1.0, -1.0, 1.0]) @ Rotation.from_euler("xz", [30.0, 140.0], degrees=True).as_matrix().T
    boxes = [box("R", [2.0, -1.0, 0.5], [0.4, 1.2, 0.8], rotated_33), box("M", [0.0, 3.0, 1.0], [0.6, 0.2, 1.0], mirrored_33)]
    _, columns = logged_box_columns(tmp_path, "0003", boxes)

    signs_83: np.ndarray = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    for index, source in enumerate(boxes):
        obb = source["segments"]["obbAligned"]
        axes_33 = np.asarray(obb["normalizedAxes"]).reshape(3, 3)
        expected_83 = np.asarray(obb["centroid"]) + (signs_83 * np.asarray(obb["axesLengths"]) / 2.0) @ axes_33
        rotation_33 = Rotation.from_quat(columns["Boxes3D:quaternions"][index]).as_matrix()
        logged_83 = np.asarray(columns["Boxes3D:centers"][index]) + (signs_83 * np.asarray(columns["Boxes3D:half_sizes"][index])) @ rotation_33.T
        assert sorted(map(tuple, np.round(logged_83, 5))) == sorted(map(tuple, np.round(expected_83, 5)))


def test_arkit_mesh_logger_returns_framing_geometry(tmp_path: Path) -> None:
    """The ARKit mesh recording carries only its renamed mesh entity and returns framing data."""
    video_id: str = "0001"
    sequence_dir: Path = tmp_path / video_id
    sequence_dir.mkdir()
    write_sequence(sequence_dir, video_id)
    rrd_path: Path = tmp_path / "arkit_mesh.rrd"
    recording = rr.RecordingStream("mesh_test", recording_id=video_id)
    recording.save(rrd_path)
    summary: ArkitMeshSummary = log_arkit_mesh(sequence_dir, video_id, recording)
    recording.flush(timeout_sec=10.0)

    reader = RrdReader(rrd_path)
    chunks = list(reader.stream(store=reader.recordings()[0]).to_chunks())
    assert "/world/arkit_mesh" in {str(chunk.entity_path) for chunk in chunks}
    np.testing.assert_allclose(summary.mesh_center_xyz, [0.5, 0.5, 0.0])
    assert summary.bounding_radius_m > 0.0


def test_zero_box_capture_still_publishes_a_registerable_layer(tmp_path: Path) -> None:
    """An empty annotation list must not produce a chunkless (unregisterable) RRD."""
    sequence_dir = tmp_path / "seq"
    sequence_dir.mkdir()
    write_sequence(sequence_dir, "vid0")
    rrd_path = tmp_path / "gt_boxes.rrd"
    with rr.RecordingStream(application_id="arkitscenes", recording_id="vid0", send_properties=False) as recording:
        recording.save(rrd_path)
        box_count = log_gt_boxes(sequence_dir, "vid0", recording)

    assert box_count == 0
    chunks = list(RrdReader(rrd_path).stream())
    assert chunks, "zero-box gt_boxes.rrd must carry the box_count marker chunk"
    assert {str(chunk.entity_path) for chunk in chunks} == {"/world/gt_boxes"}


@pytest.mark.parametrize(
    ("field", "value"),
    [("uid", None), ("centroid", [0.0, 0.0])],
)
def test_malformed_annotation_names_its_file(tmp_path: Path, field: str, value: object) -> None:
    """A null uid or a wrong-length vector fails at the door with the annotation file in the message."""
    record = box("U1", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], np.eye(3))
    if field == "uid":
        record["uid"] = value
    else:
        record["segments"]["obbAligned"]["centroid"] = value
    write_sequence(tmp_path, "vid0", [record])
    with pytest.raises(ValueError, match="vid0_3dod_annotation.json"):
        load_ground_truth_boxes(tmp_path, "vid0")
