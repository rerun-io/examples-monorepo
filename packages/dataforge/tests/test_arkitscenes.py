"""ARKitScenes without the raw release: download planning, discovery, the ground-truth readers, depth codes and layouts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from conftest import assert_raw_root_guarded
from rerun.chunk import RrdReader
from scipy.spatial.transform import Rotation


def write_ply(path: Path, vertices: np.ndarray, colors: np.ndarray, triangles: np.ndarray) -> None:
    """A VCGLIB-style binary PLY, the way every ARKit mesh ships."""
    header: str = (
        "ply\nformat binary_little_endian 1.0\ncomment VCGLIB generated\n"
        f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
        f"element face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    vertex_rows = np.zeros(len(vertices), dtype=[("xyz", "<f4", 3), ("rgba", "u1", 4)])
    vertex_rows["xyz"], vertex_rows["rgba"] = vertices, colors
    face_rows = np.zeros(len(triangles), dtype=[("count", "u1"), ("indices", "<i4", 3)])
    face_rows["count"], face_rows["indices"] = 3, triangles
    path.write_bytes(header.encode() + vertex_rows.tobytes() + face_rows.tobytes())


def write_sequence(sequence_dir: Path, video_id: str, boxes: Sequence[dict] = ()) -> None:
    (sequence_dir / f"{video_id}_3dod_annotation.json").write_text(json.dumps({"data": list(boxes)}))
    write_ply(
        sequence_dir / f"{video_id}_3dod_mesh.ply",
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.array([[255, 0, 0, 255]] * 3, dtype=np.uint8),
        np.array([[0, 1, 2]], dtype=np.int32),
    )


def box(uid: str, centroid: list[float], axes_lengths: list[float], normalized_axes_33: np.ndarray, label: str = "chair") -> dict:
    return {
        "label": label,
        "uid": uid,
        "segments": {"obbAligned": {"centroid": centroid, "axesLengths": axes_lengths, "normalizedAxes": list(normalized_axes_33.ravel())}},
    }


def logged_columns(tmp_path: Path, video_id: str, boxes: list[dict]) -> tuple[set[str], dict[str, list]]:
    """Log a synthetic capture's ground truth and read back (entity paths, component -> values of the boxes entity)."""
    from dataforge.datasets.arkitscenes_gt import log_boxes, log_env_mesh

    sequence_dir: Path = tmp_path / video_id
    sequence_dir.mkdir()
    write_sequence(sequence_dir, video_id, boxes)
    rrd_path: Path = tmp_path / f"{video_id}.rrd"
    with rr.RecordingStream("gt_test", recording_id=video_id, send_properties=False) as recording:
        recording.save(str(rrd_path))
        assert log_env_mesh(recording, sequence_dir, video_id) == 3
        assert log_boxes(recording, sequence_dir, video_id) == len(boxes)
    entities: set[str] = set()
    columns: dict[str, list] = {}
    for chunk in RrdReader(rrd_path).stream():
        entities.add(str(chunk.entity_path))
        if str(chunk.entity_path) == "/world/gt/boxes":
            batch = chunk.to_record_batch()
            columns.update({name: batch.column(name).to_pylist()[0] for name in batch.schema.names if name != "rerun.controls.RowId"})
    return entities, columns


def test_all_boxes_share_one_entity_under_world_gt_and_keep_their_instance_ids(tmp_path: Path) -> None:
    entities_a, columns_a = logged_columns(tmp_path, "0001", [box("AAAA1111", [0.0] * 3, [1.0] * 3, np.eye(3)), box("BBBB2222", [1.0] * 3, [1.0] * 3, np.eye(3))])
    entities_b, columns_b = logged_columns(tmp_path, "0002", [box(f"C{i}", [float(i)] * 3, [1.0] * 3, np.eye(3)) for i in range(5)])
    # Two boxes or five: the schema sees the same two entities (exoego §17).
    assert entities_a == entities_b == {"/world/gt/boxes", "/world/gt/env_mesh"}
    assert columns_a["instance_id"] == ["AAAA1111", "BBBB2222"]
    assert columns_b["Boxes3D:labels"] == ["chair"] * 5
    assert len(columns_b["Boxes3D:centers"]) == 5


def test_rotated_boxes_keep_apples_corners(tmp_path: Path) -> None:
    """Centre + quaternion reproduce Apple's corners (world = axes.T @ local + centre), also for a mirrored axis set."""
    rotated_33: np.ndarray = Rotation.from_euler("z", 90.0, degrees=True).as_matrix().T
    mirrored_33: np.ndarray = np.diag([1.0, -1.0, 1.0]) @ Rotation.from_euler("xz", [30.0, 140.0], degrees=True).as_matrix().T
    boxes = [box("R", [2.0, -1.0, 0.5], [0.4, 1.2, 0.8], rotated_33), box("M", [0.0, 3.0, 1.0], [0.6, 0.2, 1.0], mirrored_33)]
    _, columns = logged_columns(tmp_path, "0003", boxes)
    signs_83: np.ndarray = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    for index, source in enumerate(boxes):
        obb = source["segments"]["obbAligned"]
        axes_33 = np.asarray(obb["normalizedAxes"]).reshape(3, 3)
        expected_83 = np.asarray(obb["centroid"]) + (signs_83 * np.asarray(obb["axesLengths"]) / 2.0) @ axes_33
        rotation_33 = Rotation.from_quat(columns["Boxes3D:quaternions"][index]).as_matrix()
        logged_83 = np.asarray(columns["Boxes3D:centers"][index]) + (signs_83 * np.asarray(columns["Boxes3D:half_sizes"][index])) @ rotation_33.T
        assert sorted(map(tuple, np.round(logged_83, 5))) == sorted(map(tuple, np.round(expected_83, 5)))


def test_a_capture_without_boxes_gets_an_empty_batch(tmp_path: Path) -> None:
    """exoego §17: no annotations is an empty static batch, not a missing entity."""
    entities, columns = logged_columns(tmp_path, "0004", [])
    assert "/world/gt/boxes" in entities
    assert columns["instance_id"] == [] or columns["instance_id"] is None


def test_the_mesh_reader_keeps_vertices_colours_and_triangles(tmp_path: Path) -> None:
    from dataforge.datasets.arkitscenes_gt import read_ply_mesh

    vertices = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)
    colors = np.arange(20, dtype=np.uint8).reshape(5, 4)
    triangles = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32)
    write_ply(tmp_path / "mesh.ply", vertices, colors, triangles)
    mesh = read_ply_mesh(tmp_path / "mesh.ply")
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.colors, colors)
    np.testing.assert_array_equal(mesh.triangles, triangles)


def test_the_mesh_reader_refuses_a_truncated_file(tmp_path: Path) -> None:
    from dataforge.datasets.arkitscenes_gt import read_ply_mesh

    write_ply(tmp_path / "mesh.ply", np.zeros((3, 3), np.float32), np.zeros((3, 4), np.uint8), np.array([[0, 1, 2]], np.int32))
    (tmp_path / "mesh.ply").write_bytes((tmp_path / "mesh.ply").read_bytes()[:-2])
    with pytest.raises(ValueError, match="mesh.ply"):
        read_ply_mesh(tmp_path / "mesh.ply")


@pytest.mark.parametrize(
    "header",
    [
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float128 x\nend_header\n",
        b"ply\nformat binary_little_endian 1.0\n\nelement vertex 1\nend_header\n",
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n\xff\xfe\x00\n",
    ],
    ids=["unknown scalar type", "blank line", "no end_header"],
)
def test_a_malformed_mesh_header_names_its_file(tmp_path: Path, header: bytes) -> None:
    from dataforge.datasets.arkitscenes_gt import read_ply_mesh

    (tmp_path / "mesh.ply").write_bytes(header)
    with pytest.raises(ValueError, match="mesh.ply"):
        read_ply_mesh(tmp_path / "mesh.ply")


@pytest.mark.parametrize(("field", "value"), [("uid", None), ("centroid", [0.0, 0.0])])
def test_malformed_annotation_names_its_file(tmp_path: Path, field: str, value: object) -> None:
    """A null uid or a wrong-length vector fails at the door with the annotation file in the message."""
    from dataforge.datasets.arkitscenes_gt import load_ground_truth_boxes

    record = box("U1", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], np.eye(3))
    if field == "uid":
        record["uid"] = value
    else:
        record["segments"]["obbAligned"]["centroid"] = value
    write_sequence(tmp_path, "vid0", [record])
    with pytest.raises(ValueError, match="vid0_3dod_annotation.json"):
        load_ground_truth_boxes(tmp_path, "vid0")


def test_depth_codes_are_six_millimetres_and_clamp_instead_of_leaving_holes() -> None:
    """catches: a changed depth scale in the shared contract (every stored ARKit depth would read off), or far depth
    encoded as a hole instead of the last code."""
    from arkitscenes_download.paths import DEPTH_METER, DEPTH_RANGE_CODES

    from dataforge.datasets.arkitscenes_source import depth_codes

    depth_mm = np.array([[0, 6, 9, 4000], [6138, 6141, 7000, 65535]], dtype=np.uint16)
    np.testing.assert_array_equal(depth_codes(depth_mm), [[0, 1, 2, 667], [1023, 1023, 1023, 1023]])
    assert pytest.approx(1000.0 / 6.0) == DEPTH_METER
    assert (0.0, pytest.approx(666.667, abs=1e-3)) == DEPTH_RANGE_CODES


def test_times_are_nanoseconds_from_the_epoch() -> None:
    from dataforge.datasets.arkitscenes_source import times_ns

    np.testing.assert_array_equal(times_ns(np.array([100.0, 100.5, 101.25]), 100.0), [0, 500_000_000, 1_250_000_000])


def test_the_plan_skips_present_and_gated_assets(tmp_path: Path) -> None:
    from dataforge.datasets.arkitscenes_cdn import VideoMetadata, plan_video_downloads

    metadata = VideoMetadata("123", "7", "Training", "Up", False, False, True)
    video_dir: Path = tmp_path / "Training" / "123"
    (video_dir / "lowres_depth").mkdir(parents=True)
    (video_dir / "123.mov").touch()
    plans = plan_video_downloads(metadata, ("mov", "lowres_depth", "confidence", "confidence", "highres_depth", "annotation"), tmp_path)
    assert [plan.asset for plan in plans] == ["confidence", "annotation"]
    assert plans[0].dst_path == video_dir / "confidence.zip"
    assert plans[0].is_zip
    assert plans[0].url.endswith("/raw/Training/123/confidence.zip")


def test_download_skips_plans_already_satisfied_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An asset extracted after planning is not fetched again."""
    from dataforge.datasets import arkitscenes_cdn
    from dataforge.datasets.arkitscenes_cdn import VideoMetadata, download_video, plan_video_downloads

    monkeypatch.setattr(arkitscenes_cdn, "download_file", lambda url, dst_path: pytest.fail(f"fetched {url}"))
    metadata = VideoMetadata("123", "7", "Training", "Up", False, False, True)
    plans = plan_video_downloads(metadata, ("confidence",), tmp_path)
    (tmp_path / "Training" / "123" / "confidence").mkdir(parents=True)
    assert download_video(metadata, plans, tmp_path) == []


def test_download_fails_when_a_transfer_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed asset is reported per capture and the run raises (non-zero exit) once every capture was tried."""
    import dataforge.datasets.arkitscenes as arkitscenes
    from dataforge.datasets import arkitscenes_cdn

    csv_path: Path = tmp_path / "metadata.csv"
    csv_path.write_text("video_id,visit_id,fold,sky_direction,has_laser_scanner_point_clouds,is_in_upsampling,is_in_threedod\n123,7,Training,Up,0,0,1\n")
    monkeypatch.setattr(arkitscenes, "fetch_metadata", lambda root: csv_path)
    monkeypatch.setattr(arkitscenes_cdn, "download_file", lambda url, dst_path: None)
    with pytest.raises(RuntimeError, match=r"1 capture.*'123': \['mov'"):
        arkitscenes.ArkitscenesConfig(root=tmp_path, sequences=("123",)).setup().download()


def make_capture(root: Path, fold: str, video_id: str, *, skip: str | None = None) -> Path:
    """A capture folder holding every file ``convert`` reads (empty stand-ins), less ``skip``."""
    from dataforge.datasets.arkitscenes import required_files

    folder: Path = root / fold / video_id
    folder.mkdir(parents=True)
    for name in required_files(video_id):
        if name == skip:
            continue
        if "." in name:
            (folder / name).touch()
        else:
            (folder / name).mkdir()
            (folder / name / "1.0.png").touch()
    return folder


def test_discover_finds_complete_captures_in_both_folds(tmp_path: Path) -> None:
    from dataforge.datasets.arkitscenes import ArkitscenesConfig

    make_capture(tmp_path, "Training", "111")
    make_capture(tmp_path, "Validation", "222")
    make_capture(tmp_path, "Training", "333", skip="lowres_wide.traj")
    found = ArkitscenesConfig(root=tmp_path).setup().discover()
    assert [identity.recording_id for identity, _ in found] == ["arkitscenes__111", "arkitscenes__222"]
    assert [source for _, source in found] == [tmp_path / "Training" / "111", tmp_path / "Validation" / "222"]


def test_raw_files_are_the_captures_own(tmp_path: Path) -> None:
    from dataforge.datasets.arkitscenes import ArkitscenesConfig

    folder: Path = make_capture(tmp_path, "Training", "111")
    (tmp_path / "metadata.csv").touch()
    dataset = ArkitscenesConfig(root=tmp_path).setup()
    identity, source = dataset.discover()[0]
    files = dataset.raw_files(identity, source)
    assert tmp_path / "metadata.csv" not in files
    assert folder / "111.mov" in files
    assert all(path.is_relative_to(folder) and path.is_file() for path in files)


def test_cleanup_deletes_what_convert_read_and_keeps_optional_assets(tmp_path: Path) -> None:
    """A full Apple download also holds ``highres_depth``/``wide`` PNGs that no layer contains: they survive the cleanup."""
    from dataforge.apis.convert import RawCleanup
    from dataforge.datasets.arkitscenes import ArkitscenesConfig
    from dataforge.timing import ConvertRecord

    folder: Path = make_capture(tmp_path, "Training", "111")
    consumed: Path = folder / "lowres_depth" / "1.0.png"
    optional: list[Path] = [folder / "highres_depth" / "1.0.png", folder / "wide" / "1.0.png", folder / "lowres_depth" / "notes.txt", folder / "mine.txt"]
    for path in optional:
        path.parent.mkdir(exist_ok=True)
        path.touch()
    dataset = ArkitscenesConfig(root=tmp_path).setup()
    selected = dataset.discover()
    cleanup = RawCleanup(dataset, selected, keep=False)
    cleanup.converted(ConvertRecord("arkitscenes", selected[0][0].recording_id, "v", "t", {}, 0.0, None, {}, "host", skipped=False))
    assert not consumed.exists()
    assert not (folder / "111.mov").exists()
    assert all(path.is_file() for path in optional)


def test_convert_refuses_an_output_root_beneath_the_raw_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert_raw_root_guarded("arkitscenes", tmp_path / "raw" / "Training" / "111", tmp_path, monkeypatch)


def test_layouts_name_the_layers_other_packages_stack_on() -> None:
    from dataforge.datasets.arkitscenes import ArkitscenesConfig
    from dataforge.writing import blueprint_views

    dataset = ArkitscenesConfig().setup()
    extras: dict[str, rrb.Blueprint] = dict(dataset.extra_blueprints())
    assert list(extras) == ["with CA-1M", "with PromptDA", "with gauss-surf"]

    def origins(layout: rrb.Blueprint) -> list[str]:
        return [str(view.origin) for view in blueprint_views(layout) if isinstance(view, rrb.Spatial2DView)]

    assert origins(dataset.default_blueprint()) == [
        "/world/rig_00/cam_00/pinhole",
        "/world/rig_00/cam_01/pinhole",
        "/world/rig_00/cam_02/pinhole",
        "/world/rig_00/cam_02/pinhole",
    ]
    assert "/world/gt/laser/rig_00/cam_00/pinhole" in origins(extras["with CA-1M"])
    promptda_panes = [view for view in blueprint_views(extras["with PromptDA"]) if isinstance(view, rrb.Spatial2DView) and view.name == "depth PromptDA"]
    assert len(promptda_panes) == 1


def test_depth_panes_frame_themselves() -> None:
    """The depth video reports its frame's 2D bounds (rerun-canonical with PR #960), as a depth image does: no layout pins a
    depth pane to a fixed rectangle, which would crop one of the two orientations or letterbox both."""
    from dataforge.datasets.arkitscenes import ArkitscenesConfig
    from dataforge.writing import blueprint_views

    dataset = ArkitscenesConfig().setup()
    layouts: dict[str, rrb.Blueprint] = {"default": dataset.default_blueprint(), **dict(dataset.extra_blueprints())}
    for name, layout in layouts.items():
        for view in blueprint_views(layout):
            if isinstance(view, rrb.Spatial2DView) and str(view.name).startswith("depth"):
                assert view.properties.get("VisualBounds2D") is None, (name, view.name)


SEGMENT_WITH_EVERY_LAYER: tuple[str, ...] = (
    "/world/gt/boxes", "/world/gt/env_mesh", "/world/gt/laser", "/world/gt/laser/rig_00", "/world/gt/laser/rig_00/cam_00/pinhole",
    "/world/gt/laser/rig_00/cam_00/pinhole/depth", "/world/pred/promptda/mesh", "/world/rig_00", "/world/rig_00/cam_00",
    "/world/rig_00/cam_00/pinhole", "/world/rig_00/cam_00/pinhole/pred/frame_selection/chosen",
    "/world/rig_00/cam_00/pinhole/pred/frame_selection/sharpness", "/world/rig_00/cam_00/pinhole/pred/promptda/depth",
    "/world/rig_00/cam_00/pinhole/sky_angle_rad", "/world/rig_00/cam_00/pinhole/video", "/world/rig_00/cam_01", "/world/rig_00/cam_01/pinhole",
    "/world/rig_00/cam_01/pinhole/pred/frame_selection/chosen", "/world/rig_00/cam_01/pinhole/pred/frame_selection/sharpness",
    "/world/rig_00/cam_01/pinhole/sky_angle_rad", "/world/rig_00/cam_01/pinhole/video", "/world/rig_00/cam_01/pinhole_rect",
    "/world/rig_00/cam_01/pinhole_rect/depth", "/world/rig_00/cam_01/pinhole_rect/rgb", "/world/rig_00/cam_02", "/world/rig_00/cam_02/pinhole",
    "/world/rig_00/cam_02/pinhole/confidence", "/world/rig_00/cam_02/pinhole/depth", "/world/rig_00/imu_00", "/world/rig_00/imu_00/accel",
    "/world/rig_00/imu_00/gyro", "/world/rig_00/imu_00/motion/attitude", "/world/runs/rig_00/trail", "/world/runs/rig_00/trajectory",
)  # fmt: skip
"""Entities of arkitscenes__47670311 with base, depth, gt, trail and every consumer layer (promptda, frame_selection,
ultrawide_depth, CA-1M's gt_poses and gt_depth) registered, 2026-12-07."""


def test_the_card_copies_the_capture_mesh_trail_and_boxes_and_no_method_output() -> None:
    """``dataforge-preview`` copies what the card selects: the ARKit mesh (decimated), never a consumer layer (gauss-surf's
    rectified ultrawide images made a preview 30 MB), the depth cloud, the laser frame or another camera's video."""
    from rerun.chunk import Chunk

    from dataforge import preview
    from dataforge.datasets.arkitscenes import ArkitscenesConfig

    placeholders: list[Chunk] = [Chunk.from_columns(path, indexes=[], columns=rr.AnyValues.columns(placeholder=[0])) for path in SEGMENT_WITH_EVERY_LAYER]
    selected: set[str] = preview.card_entities(placeholders, ArkitscenesConfig().setup().table_blueprint(), preview.PreviewCamera(0, 0))
    assert selected == {
        "/world", "/world/gt/boxes", "/world/gt/env_mesh", "/world/runs/rig_00/trail", "/world/rig_00", "/world/rig_00/cam_00",
        "/world/rig_00/cam_00/pinhole", "/world/rig_00/cam_00/pinhole/sky_angle_rad", "/world/rig_00/cam_01", "/world/rig_00/cam_01/pinhole",
        "/world/rig_00/cam_01/pinhole/sky_angle_rad", "/world/rig_00/cam_02", "/world/rig_00/cam_02/pinhole", "/world/rig_00/imu_00",
        "/world/rig_00/imu_00/accel", "/world/rig_00/imu_00/gyro", "/world/rig_00/imu_00/motion/attitude",
    }  # fmt: skip
