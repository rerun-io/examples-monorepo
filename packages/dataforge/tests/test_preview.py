"""The preview layer: window and camera rules, the card moved under /preview, the copy rules, and one segment end to end."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import pyarrow as pa
import pytest
from jaxtyping import Int64
from numpy import ndarray

pytest.importorskip("rerun.catalog", reason="catalog dependencies are optional outside the dataforge catalog environment")

import rerun as rr  # noqa: E402
import rerun.blueprint as rrb  # noqa: E402
from rerun.chunk import Chunk, RrdReader  # noqa: E402
from rerun.server import Server  # noqa: E402
from simplecv.catalog_rig_layout import clock_component  # noqa: E402
from simplecv.catalog_video import CatalogVideo  # noqa: E402

from dataforge import blueprints, preview, schema  # noqa: E402
from dataforge.logging_toolkit import log_rig_node  # noqa: E402
from dataforge.writing import blueprint_views, recording_to  # noqa: E402

FRAME_NS: int = 100_000_000
"""Ten frames per second."""


def times(count: int) -> rr.TimeColumn:
    return rr.TimeColumn(schema.TIMELINE, duration=(np.arange(count, dtype=np.int64) * FRAME_NS).astype("timedelta64[ns]"))


def test_a_short_segment_is_whole_and_a_long_one_keeps_its_middle() -> None:
    assert preview.window(0, 10_000_000_000) == (0, 10_000_000_001)
    assert preview.window(0, 15_000_000_000) == (0, 15_000_000_001), "a segment of exactly the window keeps its last sample"
    assert preview.window(0, 100_000_000_000) == (42_500_000_000, 57_500_000_000)


def test_the_camera_is_the_reference_of_the_ego_rig_else_of_rig_0_and_rgb_beats_grayscale() -> None:
    videos: set[tuple[int, int]] = {(0, 0), (0, 1), (2, 0), (2, 1)}
    assert preview.choose_camera({0: {"reference": "cam_01"}}, {}, videos) == preview.PreviewCamera(0, 1)
    assert preview.choose_camera({0: {"reference": "cam_01"}, 2: {"kind": "ego", "reference": "cam_00"}}, {}, videos) == preview.PreviewCamera(2, 0)
    gray: dict[tuple[int, int], str] = {(0, 0): "grayscale", (0, 1): "rgb"}
    assert preview.choose_camera({0: {"reference": "cam_00"}}, gray, videos) == preview.PreviewCamera(0, 1)
    assert preview.choose_camera({0: {"reference": "imu_00"}}, {}, videos) == preview.PreviewCamera(0, 0), (
        "a sensor reference falls back to the first video"
    )
    with pytest.raises(ValueError, match="no camera with a video"):
        preview.choose_camera({}, {}, {(1, 0)})


def test_a_camera_keeps_its_own_aspect_in_the_preview_and_its_frustum_its_field_of_view() -> None:
    """The preview image is the source fitted inside PREVIEW_SIZE, unpadded: a 480x270 frame around a portrait camera drew
    its frustum in the card at 94 degrees across instead of 48, most of its image plane black padding (ARKitScenes
    44796691, 2026-12-07). Expected values: the source K of 44796691's wide camera scaled by 270 / 1920 by hand."""
    portrait: preview.ImageMap = preview.ImageMap.fit(1440.0, 1920.0)
    assert portrait.size == (202, 270)
    pinhole: Chunk = Chunk.from_columns(
        "/cam",
        indexes=[],
        columns=rr.Pinhole.columns(image_from_camera=[np.array([[1597.89, 0, 697.16], [0, 1597.89, 952.0], [0, 0, 1]])], resolution=[[1440, 1920]]),
    )
    batch: pa.RecordBatch = preview.scale_pinhole(pinhole.to_record_batch(), portrait)
    assert batch.column("Pinhole:image_from_camera").flatten().flatten().to_pylist() == pytest.approx([224.703, 0, 0, 0, 224.703, 0, 98.038, 133.875, 1], abs=1e-3)
    assert batch.column("Pinhole:resolution").flatten().flatten().to_pylist() == [202.0, 270.0]
    assert preview.ImageMap.fit(512.0, 512.0).size == (270, 270)
    assert preview.ImageMap.fit(1920.0, 1080.0).size == (480, 270)
    keypoints: Chunk = Chunk.from_columns("/cam/kp", indexes=[], columns=rr.Points2D.columns(positions=[[1440.0, 1920.0]], radii=[8.0]))
    scaled: pa.RecordBatch = preview.scale_points_2d(keypoints.to_record_batch(), portrait)
    assert scaled.column("Points2D:positions").flatten().flatten().to_pylist() == pytest.approx([202.5, 270.0])


def card() -> rrb.Blueprint:
    return blueprints.exoego_table_blueprint(
        rrb.Spatial3DView(
            origin="/world/rig_00",
            contents=["+ /world/**", "- /world/rig_00/cam_00/pinhole/video/**"],
            overrides={"/world/trail": rr.LineStrips3D.from_fields(radii=0.01)},
        ),
        blueprints.camera_view("front", 0, 0, contents=[schema.video_path(0, 0), "/world/rig_00/cam_00/pinhole/keypoints", "/world/hands"]),
    )


def test_the_card_moves_under_preview_and_its_pane_plays_the_preview_video() -> None:
    scene, pane = blueprint_views(preview.preview_card(card()))
    assert (str(scene.origin), scene.contents) == (
        "/preview/world/rig_00",
        ["+ /preview/world/**", "- /preview/world/rig_00/cam_00/pinhole/video/**"],
    )
    assert set(scene.visualizer_overrides) == {"/preview/world/trail"}
    assert str(pane.origin) == preview.PINHOLE
    assert pane.contents == [f"{preview.PINHOLE}/keypoints", "/preview/world/hands", f"+ {preview.VIDEO}"], "the source video is not on the card"
    assert str(blueprint_views(card())[0].origin) == "/world/rig_00", "the dataset's own card is untouched"


def test_a_3d_override_of_the_pane_camera_lands_on_the_frustum_that_plays_the_preview_video() -> None:
    """The card's 3D view draws the pane camera's frustum with the video on it; in the preview that video is on the preview
    pinhole, so an override of the source pinhole (a larger image plane) must follow it there."""
    plane: rr.Pinhole = rr.Pinhole.from_fields(image_plane_distance=0.5)
    rig_card: rrb.Blueprint = blueprints.table_blueprint(
        1,
        rig=0,
        run_source="gt",
        chase=blueprints.ChaseEye(world_up="+z", distance_m=3.0),
        front_pane=blueprints.camera_view("cam0", 0, 0),
        overrides={schema.pinhole_path(0, 0): plane, "/world/gt/boxes": rr.Boxes3D.from_fields(fill_mode="solid")},
    )
    scene, _ = blueprint_views(preview.preview_card(rig_card))
    assert scene.visualizer_overrides[preview.PINHOLE] is plane
    assert "/preview/world/gt/boxes" in scene.visualizer_overrides, "other overrides move under /preview as before"


def test_a_chase_card_tracks_the_preview_trail_and_keeps_a_valid_eye() -> None:
    """The rig card's eye tracks the trail: under /preview it must track the copied trail, and the eye's fields must keep the
    non-null encoding the 0.44 viewer validates (a deep copy made them nullable and the viewer dropped the card)."""
    rig_card: rrb.Blueprint = blueprints.table_blueprint(
        1, rig=0, run_source="gt", chase=blueprints.ChaseEye(world_up="+z", distance_m=3.0), front_pane=blueprints.camera_view("cam0", 0, 0)
    )
    scene, _ = blueprint_views(preview.preview_card(rig_card))
    eye: object = scene.properties["EyeControls3D"]
    assert isinstance(eye, rrb.EyeControls3D) and eye.tracking_entity is not None and eye.position is not None
    assert eye.tracking_entity.as_arrow_array().to_pylist() == [preview.preview_path(schema.trail_path("gt"))]
    assert not eye.position.as_arrow_array().type.value_field.nullable
    window = next(o for o in cast("list[object]", scene.visualizer_overrides[preview.preview_path(schema.trail_path("gt"))]) if isinstance(o, rrb.VisibleTimeRanges))
    assert window.ranges is not None
    ranges = {r["timeline"]: r["range"] for r in window.ranges.as_arrow_array().to_pylist()}
    assert ranges[schema.PREVIEW_TIMELINE] == {"start": -4_000_000_000, "end": 0}, "the copy has no video_time: its window holds on preview_time"


def batch_of(chunks: list[Chunk]) -> pa.RecordBatch:
    (chunk,) = chunks
    return chunk.to_record_batch()


def test_the_window_rows_move_to_preview_time_and_frames_follow_their_entities() -> None:
    points: Chunk = Chunk.from_columns("/world/hands", indexes=[times(20)], columns=rr.Points3D.columns(positions=np.zeros((20, 3), np.float32)))
    kept: pa.RecordBatch = batch_of(preview.copy_window(points, "/preview/world/hands", 5 * FRAME_NS, 15 * FRAME_NS))
    assert kept.column(schema.PREVIEW_TIMELINE).cast(pa.int64()).to_pylist() == [i * FRAME_NS for i in range(5, 15)], "every row of the window"
    assert schema.TIMELINE not in kept.schema.names
    pose: Chunk = Chunk.from_columns(
        "/world/rig_01", indexes=[times(20)], columns=rr.Transform3D.columns(translation=np.zeros((20, 3)), parent_frame=["tf#/world/rig_00"] * 20)
    )
    moved: pa.RecordBatch = batch_of(preview.copy_window(pose, "/preview/world/rig_01", 0, 20 * FRAME_NS))
    assert set(moved.column("Transform3D:parent_frame").flatten().to_pylist()) == {"tf#/preview/world/rig_00"}
    seeded: pa.RecordBatch = batch_of(preview.copy_window(pose, "/preview/world/rig_01", 5 * FRAME_NS, 15 * FRAME_NS, seed=2 * FRAME_NS))
    assert seeded.column(schema.PREVIEW_TIMELINE).cast(pa.int64()).to_pylist()[:2] == [5 * FRAME_NS, 5 * FRAME_NS], (
        "the latest row before the window starts it"
    )
    assert preview.window_seeds([pose], 5 * FRAME_NS) == {preview.seed_key(pose): 4 * FRAME_NS}
    static: Chunk = Chunk.from_columns("/world/object", indexes=[], columns=rr.Asset3D.columns(blob=[np.zeros(16, np.uint8)]))
    assert batch_of(preview.copy_window(static, "/preview/world/object", 0, FRAME_NS)).num_rows == 1, "static rows stay static"


def grid_mesh(side: int) -> preview.Mesh:
    """A flat ``side`` x ``side`` vertex grid over the unit square at z = 0.5, two triangles per cell, vertex red alternating
    0 / 200 like a checkerboard (mean 100)."""
    u, v = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side), indexing="ij")
    positions: np.ndarray = np.stack([u.ravel(), v.ravel(), np.full(side * side, 0.5)], axis=1).astype(np.float32)
    corner: np.ndarray = (np.arange(side - 1)[:, None] * side + np.arange(side - 1)[None, :]).ravel()
    triangles: np.ndarray = np.concatenate(
        [np.stack([corner, corner + side, corner + 1], axis=1), np.stack([corner + 1, corner + side, corner + side + 1], axis=1)]
    ).astype(np.uint32)
    red: np.ndarray = np.where((np.arange(side)[:, None] + np.arange(side)[None, :]).ravel() % 2 == 0, 0, 200)
    colors: np.ndarray = np.stack([red, np.full_like(red, 50), np.zeros_like(red), np.full_like(red, 255)], axis=1).astype(np.uint8)
    return preview.Mesh(positions, triangles, colors)


def test_a_mesh_over_budget_is_decimated_to_just_under_it_with_its_colours_averaged() -> None:
    full: preview.Mesh = grid_mesh(201)  # 80,000 triangles
    small: preview.Mesh = preview.decimate_mesh(full, max_triangles=2_000)
    assert 1_000 <= len(small.triangles) <= 2_000, "near the budget, not far below it"
    assert small.colors is not None
    assert np.abs(small.colors[:, 0].astype(np.int64) - 100).max() <= 25, "each vertex is the mean of a checkerboard cell"
    assert (small.colors[:, 1:] == [50, 0, 255]).all(), "a constant channel stays constant"
    assert np.allclose(small.positions[:, 2], 0.5), "averaged vertices stay on the plane"
    assert np.allclose(small.positions.min(axis=0), [0.0, 0.0, 0.5], atol=0.05) and np.allclose(small.positions.max(axis=0), [1.0, 1.0, 0.5], atol=0.05)


def test_a_decimated_mesh_has_no_degenerate_duplicate_or_dangling_parts() -> None:
    small: preview.Mesh = preview.decimate_mesh(grid_mesh(101), max_triangles=500)
    corners: np.ndarray = np.sort(small.triangles, axis=1)
    assert ((corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2])).all(), "no triangle collapsed onto an edge or a point"
    assert len(np.unique(corners, axis=0)) == len(corners), "no triangle twice"
    assert set(np.unique(small.triangles).tolist()) == set(range(len(small.positions))), "every vertex is used, every index valid"


def test_a_mesh_within_budget_is_kept_as_it_is() -> None:
    full: preview.Mesh = grid_mesh(11)
    assert preview.decimate_mesh(full, max_triangles=200) is full


def mesh_chunk(path: str, mesh: preview.Mesh) -> Chunk:
    """``mesh`` as one static Mesh3D row, as a dataset logs its environment mesh."""
    assert mesh.colors is not None
    return Chunk.from_columns(
        path,
        indexes=[],
        columns=[
            *rr.Mesh3D.columns(vertex_positions=mesh.positions, vertex_colors=mesh.colors).partition([len(mesh.positions)]),
            *rr.Mesh3D.columns(triangle_indices=mesh.triangles).partition([len(mesh.triangles)]),
            *rr.Mesh3D.columns(face_rendering=[rr.components.MeshFaceRendering.Front]),
        ],
    )


def test_a_large_static_mesh_chunk_is_replaced_by_its_decimation_and_a_small_one_is_not() -> None:
    small: Chunk = mesh_chunk("/world/object", grid_mesh(11))
    assert preview.decimated_chunk(small) is small
    grid: preview.Mesh = grid_mesh(201)
    teal: preview.Mesh = preview.Mesh(grid.positions, grid.triangles, np.tile(np.array([10, 50, 200, 255], np.uint8), (len(grid.positions), 1)))
    batch: pa.RecordBatch = preview.decimated_chunk(mesh_chunk("/world/env", teal)).to_record_batch()
    assert len(batch.column("Mesh3D:triangle_indices").flatten()) <= preview.MESH_TRIANGLES
    assert set(batch.column("Mesh3D:vertex_colors").flatten().to_pylist()) == {0x0A32C8FF}, "colours stay packed as 0xRRGGBBAA"
    assert batch.column("Mesh3D:face_rendering").to_pylist() == mesh_chunk("/world/env", grid_mesh(3)).to_record_batch().column("Mesh3D:face_rendering").to_pylist()


SAMPLES: int = 40
"""Source frames, 4 s at 10 fps; H.264 with a keyframe every 7."""


def h264_frames(tmp_path: Path) -> list[bytes]:
    """SAMPLES frames of an H.264 test pattern, one Annex B access unit each."""
    source: Path = tmp_path / "source.h264"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10", "-frames:v", str(SAMPLES),
         "-c:v", "libx264", "-g", "7", "-bf", "0", "-pix_fmt", "yuv420p", "-bsf:v", "h264_mp4toannexb", "-f", "h264", str(source)],
        check=True,
    )  # fmt: skip
    data: bytes = source.read_bytes()
    starts: list[int] = [i for i in range(len(data) - 4) if data[i : i + 4] == b"\x00\x00\x00\x01" and data[i + 4] & 0x1F in (7, 1)]
    frames: list[bytes] = [data[a:b] for a, b in zip(starts, [*starts[1:], len(data)], strict=True)]
    assert len(frames) == SAMPLES
    return frames


def write_segment(path: Path, tmp_path: Path) -> None:
    """Two rigs: rig_00 a static exo camera; rig_01 the moving ego rig whose reference is a grayscale cam_00 beside an RGB cam_01."""
    frames: list[bytes] = h264_frames(tmp_path)
    with recording_to(path, recording_id="test__seg") as recording:
        for rig, kind in ((0, "exo"), (1, "ego")):
            log_rig_node(recording, rig, reference=schema.CAM0_REFERENCE, num_cameras=2, kind=kind)
            for cam in (0, 1):
                recording.log(
                    schema.cam_path(rig, cam),
                    rr.AnyValues(kind="grayscale" if cam == 0 else "rgb"),
                    rr.Transform3D(translation=[0.1 * cam, 0, 0]),
                    static=True,
                )
                recording.log(schema.pinhole_path(rig, cam), rr.Pinhole(focal_length=200.0, width=320, height=180), static=True)
                recording.log(schema.video_path(rig, cam), rr.VideoStream(codec=rr.VideoCodec.H264), static=True)
                recording.send_columns(
                    schema.video_path(rig, cam),
                    indexes=[times(SAMPLES)],
                    columns=rr.VideoStream.columns(sample=[np.frombuffer(f, np.uint8) for f in frames], is_keyframe=np.arange(SAMPLES) % 7 == 0),
                )
        recording.send_columns(
            schema.rig_path(1), indexes=[times(SAMPLES)], columns=rr.Transform3D.columns(translation=np.tile([0.0, 0.0, 1.0], (SAMPLES, 1)))
        )
        recording.send_columns("/world/hands", indexes=[times(SAMPLES)], columns=rr.Points3D.columns(positions=np.ones((SAMPLES, 3), np.float32)))
        env: preview.Mesh = grid_mesh(201)
        recording.log("/world/env", rr.Mesh3D(vertex_positions=env.positions, triangle_indices=env.triangles, vertex_colors=env.colors), static=True)
        recording.send_columns(
            f"{schema.pinhole_path(1, 1)}/keypoints",
            indexes=[times(SAMPLES)],
            columns=rr.Points2D.columns(positions=np.full((SAMPLES, 2), 160.0, np.float32)),
        )


@pytest.mark.integration
def test_the_video_is_read_from_the_keyframe_before_the_window_to_its_end(tmp_path: Path) -> None:
    """Only the window and its lead GOP come from the catalog; a lead without a keyframe is widened until it holds one."""
    base: Path = tmp_path / "base.rrd"
    write_segment(base, tmp_path)
    with Server(port=0) as server:
        entry = server.client().create_dataset("test")
        entry.register([base.as_uri()], layer_name="base").wait()
        video: CatalogVideo = preview.window_video(entry, "test__seg", schema.video_path(1, 1), "h264", 20 * FRAME_NS, 25 * FRAME_NS, lead_ns=FRAME_NS // 2)
    # Keyframes every 7 samples: sample 14 is the last one at or before sample 20.
    assert video.t_ns.tolist() == [i * FRAME_NS for i in range(14, 25)]
    assert video.keyframes == [i % 7 == 0 for i in range(14, 25)]
    assert len(video.samples) == 11 and video.codec == "h264"


@pytest.mark.integration
def test_one_segment_end_to_end(tmp_path: Path, nvenc_ffmpeg: Path) -> None:
    base: Path = tmp_path / "base.rrd"
    write_segment(base, tmp_path)
    with Server(port=0) as server:
        entry = server.client().create_dataset("test")
        entry.register([base.as_uri()], layer_name="base").wait()
        target: Path = tmp_path / "preview" / "test__seg.rrd"
        span: tuple[int, int] = (0, (SAMPLES - 1) * FRAME_NS)
        result: preview.PreviewResult = preview.build_preview(entry, "test__seg", span, target, card())
        entry.register([target.as_uri()], layer_name="preview").wait()
        assert preview.has_preview(entry)
        properties: dict = entry.segment_table().to_arrow_table().select(["property:preview:source_camera", "property:preview:width"]).to_pylist()[0]
    assert result.camera == preview.PreviewCamera(1, 1), "the ego rig's RGB camera, its reference being grayscale"
    assert (result.lo_ns, result.hi_ns, result.frames, result.size) == (0, (SAMPLES - 1) * FRAME_NS + 1, SAMPLES, (480, 270))
    assert properties == {"property:preview:source_camera": [schema.video_path(1, 1)], "property:preview:width": [480]}
    reader: RrdReader = RrdReader(target)
    chunks: list[Chunk] = list(reader.stream(store=reader.recordings()[0]).to_chunks())
    paths: set[str] = {str(chunk.entity_path) for chunk in chunks}
    assert all(path.startswith("/preview") or path == "/__properties/preview" for path in paths)
    assert {preview.VIDEO, f"{preview.PINHOLE}/keypoints", "/preview/world/rig_01", "/preview/world/hands"} <= paths
    assert {name for chunk in chunks for name in chunk.timeline_names} == {schema.PREVIEW_TIMELINE}, "only the window, on its own timeline"
    (env,) = [c.to_record_batch() for c in chunks if str(c.entity_path) == "/preview/world/env"]
    assert len(env.column("Mesh3D:triangle_indices").flatten()) <= preview.MESH_TRIANGLES < 80_000, "the environment mesh is decimated"
    pinhole: pa.RecordBatch = next(
        c.to_record_batch() for c in chunks if str(c.entity_path) == preview.PINHOLE and "Pinhole:resolution" in c.to_record_batch().schema.names
    )
    assert pinhole.column("Pinhole:resolution").flatten().flatten().to_pylist() == [480.0, 270.0]
    keypoints: pa.RecordBatch = next(c.to_record_batch() for c in chunks if str(c.entity_path) == f"{preview.PINHOLE}/keypoints")
    assert set(keypoints.column("Points2D:positions").flatten().flatten().to_pylist()) == {240.0}, "2D children scale with the image"
    # The card's 3D view and its 2D pane both select these entities; each row is copied once.
    rows: dict[str, int] = {path: sum(c.num_rows for c in chunks if str(c.entity_path) == path and not c.is_static) for path in (f"{preview.PINHOLE}/keypoints", "/preview/world/hands")}
    assert rows == {f"{preview.PINHOLE}/keypoints": SAMPLES, "/preview/world/hands": SAMPLES}


SOURCE_START_NS: int = 5_000_000_000_000
"""Where the source's own clock starts: far from video_time's 0, so a read on the wrong clock finds nothing."""


def write_pointed_segment(base: Path, source: Path, tmp_path: Path) -> None:
    """``write_segment``'s rigs in place, as GSI's: each camera video path holds a pointer to a stream of another recording (its
    own recording id), whose samples are on that recording's ``capture_time``; our rows carry both clocks."""
    frames: list[bytes] = h264_frames(tmp_path)
    count: np.ndarray = np.arange(SAMPLES, dtype=np.int64)
    capture: rr.TimeColumn = rr.TimeColumn(schema.CAPTURE_TIMELINE, duration=(SOURCE_START_NS + count * FRAME_NS).astype("timedelta64[ns]"))
    with recording_to(source, recording_id="source_episode") as recording:
        for rig, cam in ((0, 0), (0, 1), (1, 0), (1, 1)):
            recording.log(f"/source/rig_{rig}/cam_{cam}", rr.VideoStream(codec=rr.VideoCodec.H264), static=True)
            recording.send_columns(
                f"/source/rig_{rig}/cam_{cam}",
                indexes=[capture],
                columns=rr.VideoStream.columns(sample=[np.frombuffer(f, np.uint8) for f in frames], is_keyframe=count % 7 == 0),
            )
    with recording_to(base, recording_id="test__seg") as recording:
        for rig, kind in ((0, "exo"), (1, "ego")):
            log_rig_node(recording, rig, reference=schema.CAM0_REFERENCE, num_cameras=2, kind=kind)
            for cam in (0, 1):
                recording.log(schema.cam_path(rig, cam), rr.AnyValues(kind="grayscale" if cam == 0 else "rgb"), static=True)
                recording.log(schema.pinhole_path(rig, cam), rr.Pinhole(focal_length=200.0, width=320, height=180), static=True)
                recording.log(
                    schema.video_path(rig, cam),
                    rr.VideoFrameReference.from_fields(video_reference=f"/source/rig_{rig}/cam_{cam}"),
                    rr.AnyValues(**{clock_component(schema.TIMELINE): schema.CAPTURE_TIMELINE}),
                    static=True,
                )
                recording.send_columns(schema.video_path(rig, cam), indexes=[times(SAMPLES), capture], columns=rr.VideoFrameReference.columns_nanos(count * FRAME_NS))
        recording.send_columns("/world/hands", indexes=[times(SAMPLES), capture], columns=rr.Points3D.columns(positions=np.ones((SAMPLES, 3), np.float32)))
        recording.send_columns(
            f"{schema.pinhole_path(1, 1)}/keypoints",
            indexes=[times(SAMPLES), capture],
            columns=rr.Points2D.columns(positions=np.full((SAMPLES, 2), 160.0, np.float32)),
        )


@pytest.mark.integration
def test_a_pointed_video_is_previewed_from_the_stream_it_names_on_that_streams_clock(tmp_path: Path, nvenc_ffmpeg: Path) -> None:
    """GSI in place: the camera path holds only a pointer, so the codec and samples come from the stream it names, on the
    clock the pointer names (the preview failed with "cannot construct ChunkedArray from empty vector", 2026-12-14)."""
    from simplecv.catalog_video_reader import dataset_clock

    base, source = tmp_path / "base.rrd", tmp_path / "source.rrd"
    write_pointed_segment(base, source, tmp_path)
    with Server(port=0) as server:
        entry = server.client().create_dataset("test")
        entry.register([base.as_uri()], layer_name="base").wait()
        entry.register([source.as_uri()], layer_name="gsi", segment_id=["test__seg"]).wait()
        clock: str = dataset_clock(entry, schema.TIMELINE)
        span: tuple[int, int] = (SOURCE_START_NS, SOURCE_START_NS + (SAMPLES - 1) * FRAME_NS)
        with pytest.raises(ValueError, match="is on capture_time, not video_time"):
            preview.build_preview(entry, "test__seg", (0, (SAMPLES - 1) * FRAME_NS), tmp_path / "wrong.rrd", card())
        target: Path = tmp_path / "preview" / "test__seg.rrd"
        result: preview.PreviewResult = preview.build_preview(entry, "test__seg", span, target, card(), clock=clock)
    assert clock == schema.CAPTURE_TIMELINE
    assert result.camera == preview.PreviewCamera(1, 1), "a pointer counts as the camera's video"
    assert (result.lo_ns, result.hi_ns, result.frames, result.size) == (span[0], span[1] + 1, SAMPLES, (480, 270))
    reader: RrdReader = RrdReader(target)
    chunks: list[Chunk] = list(reader.stream(store=reader.recordings()[0]).to_chunks())
    samples: list[pa.RecordBatch] = [b for b in (c.to_record_batch() for c in chunks if str(c.entity_path) == preview.VIDEO) if "VideoStream:sample" in b.schema.names]
    video_times: list[int] = [t for b in samples for t in b.column(schema.PREVIEW_TIMELINE).cast(pa.int64()).to_pylist()]
    assert video_times == [SOURCE_START_NS + i * FRAME_NS for i in range(SAMPLES)], "one frame per source sample, on the source's clock"
    rows: dict[str, int] = {path: sum(c.num_rows for c in chunks if str(c.entity_path) == path and not c.is_static) for path in (f"{preview.PINHOLE}/keypoints", "/preview/world/hands")}
    assert rows == {f"{preview.PINHOLE}/keypoints": SAMPLES, "/preview/world/hands": SAMPLES}, "the card's rows are windowed on the same clock"


@pytest.mark.integration
def test_a_source_video_that_switches_its_sps_mid_window_reencodes_every_sample(nvenc_ffmpeg: Path) -> None:
    """GenRobot's source video switches encoders mid-segment (an SPS with 1 reference frame, then one with 3). NVDEC lost the
    frames after the switch, and the preview failed with "the decoder returned no frame for packet 300 of 340"."""
    from simplecv.catalog_video import CatalogVideo
    from simplecv.testing import encode_h264

    coded: list[tuple[bytes, bool]] = [
        *encode_h264(16, gop=8, seed=1, width=480, height=270, refs=1),
        *encode_h264(16, gop=8, seed=2, width=480, height=270, refs=3),
    ]
    t_ns: Int64[ndarray, "n"] = np.arange(len(coded), dtype=np.int64) * FRAME_NS
    video: CatalogVideo = CatalogVideo(t_ns, [np.frombuffer(sample, np.uint8) for sample, _ in coded], [key for _, key in coded], "h264")
    kept, frames = preview.reencode(video, schema.video_path(0, 0), 0, int(t_ns[-1]) + 1, preview.ImageMap.fit(480.0, 270.0))
    assert np.array_equal(kept, t_ns) and len(frames) == len(coded)


def test_the_preview_plays_the_camera_the_card_pane_shows() -> None:
    """An exo-only dataset (MAMMA) has no rig_00 camera; its card's pane names the camera the preview plays."""
    exo_card: rrb.Blueprint = blueprints.exoego_table_blueprint(rrb.Spatial3DView(origin="/world"), blueprints.camera_view("Camera 1", 1, 0))
    assert preview.pane_camera(exo_card) == preview.PreviewCamera(rig=1, cam=0)


def test_preview_refuses_another_tiers_output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.apis import preview as preview_api

    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "dataforge-rrd" / "robocap"))
    with pytest.raises(ValueError, match="dataforge-rrd"):  # before any catalog call: the URL below has no server
        preview_api.main(preview_api.Config(tier="smoke", catalog_url="rerun+http://127.0.0.1:1"))


def test_a_registered_preview_layer_is_never_copied_into_the_next_preview() -> None:
    """A rebuild reads a segment that already holds a preview layer: a card that selects everything must not pick it up."""
    entities: list[str] = ["/", "/preview", "/preview/camera/pinhole/video", "/world", "/world/hands", schema.video_path(1, 1)]
    whole: rrb.Blueprint = rrb.Blueprint(rrb.Spatial3DView(origin="/"))
    selected: set[str] = preview.card_entities(preview.entity_placeholders(entities), whole, preview.PreviewCamera(1, 1))
    assert not {path for path in selected if path.startswith("/preview")}
    assert "/world/hands" in selected
