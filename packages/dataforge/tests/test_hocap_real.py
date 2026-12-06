"""HO-Cap integration checks; all assets are local and no model download is allowed."""

from pathlib import Path
from zipfile import ZipFile

import av
import numpy as np
import pyarrow as pa
import pytest
from conftest import raw_asset, read_chunks
from simplecv.ops.mano.mano_np import MANOLayerNP

from dataforge import paths, schema
from dataforge.datasets.hocap import HocapConfig
from dataforge.datasets.hocap_source import EGO_RIG, EXO_RIGS, SequenceData, read_labels, read_sequence
from dataforge.video_encoding import FrameSource, encode_frames_to_mp4

KEY: str = "subject_5/20231027_113202"


@pytest.fixture
def hocap_root() -> Path:
    root: Path = paths.raw_root() / "hocap"
    for name in ("calibration", "models", "poses", "labels", "subject_5"):
        raw_asset(f"HOCap asset for {KEY}", root / f"{name}.zip")
    return root


@pytest.fixture
def real_scene(hocap_root: Path) -> SequenceData:
    with (
        ZipFile(hocap_root / "subject_5.zip") as subject,
        ZipFile(hocap_root / "calibration.zip") as calibration,
        ZipFile(hocap_root / "poses.zip") as poses,
    ):
        return read_sequence(subject, calibration, poses, KEY, frame_limit=30, members=frozenset(subject.namelist()))


@pytest.mark.integration
def test_real_sequence_all_layers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hocap_root: Path, nvenc_ffmpeg: Path) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setenv("DATAFORGE_FFMPEG", str(nvenc_ffmpeg))
    dataset = HocapConfig(root=hocap_root, sequences=(KEY,), frame_limit=30).setup()
    identity, source = dataset.discover()[0]
    dataset.convert(identity, source, force=True)
    targets = dataset.targets(identity)
    assert set(targets) == {"base", "hand_pose", "hand_mesh", "object_pose", "object_mesh", "depth", "masks"}
    for layer, target in targets.items():
        chunks = read_chunks(target)
        assert chunks, layer
        temporal = [chunk for chunk in chunks if not chunk.is_static]
        assert temporal, layer
        for chunk in temporal:
            batch = chunk.to_record_batch()
            assert set(chunk.timeline_names) == {"video_time", "frame_index"}
            frames = batch.column("frame_index").to_pylist()
            assert all(0 <= frame < 30 for frame in frames)
            np.testing.assert_array_equal(
                batch.column("video_time").cast(pa.int64()).to_numpy(), np.rint(np.array(frames) / 30 * 1e9).astype(np.int64)
            )
    base = read_chunks(targets["base"])
    for rig in (*EXO_RIGS, EGO_RIG):
        video = [c for c in base if c.entity_path == schema.video_path(rig, 0) and "VideoStream:sample" in c.to_record_batch().schema.names]
        assert sum(c.num_rows for c in video) == 30
    hands = read_chunks(targets["hand_pose"])
    assert not any(f"rig_{EGO_RIG:02}" in chunk.entity_path for chunk in hands)
    assert any(chunk.entity_path == schema.hand_mesh_path("left") for chunk in read_chunks(targets["hand_mesh"]))
    assert any(chunk.entity_path == schema.hand_mesh_path("right") for chunk in read_chunks(targets["hand_mesh"]))
    object_meshes = read_chunks(targets["object_mesh"])
    assert sum("Asset3D:blob" in chunk.to_record_batch().schema.names for chunk in object_meshes) == 4
    # Depth: one AV1 sample per frame on each RealSense camera, coloured by that camera's video.
    depth = read_chunks(targets["depth"])
    for rig in EXO_RIGS:
        entity = schema.depth_path(rig, 0)
        samples = [c for c in depth if c.entity_path == entity and "DepthVideoStream:sample" in c.to_record_batch().schema.names]
        assert sum(c.num_rows for c in samples) == 30, entity
        references = [
            value for c in depth if c.entity_path == entity and "DepthVideoStream:color_reference" in (b := c.to_record_batch()).schema.names
            for value in b.column("DepthVideoStream:color_reference").to_pylist()
        ]  # fmt: skip
        assert references == [[schema.video_path(rig, 0)]], entity
    # Masks: class ids of the base layer's annotation context (objects + hands), transparent background.
    context = [c for c in base if c.entity_path == "/" and "AnnotationContext:context" in c.to_record_batch().schema.names]
    labels = {
        entry["class_description"]["info"]["label"]: entry["class_id"]
        for c in context for row in c.to_record_batch().column("AnnotationContext:context").to_pylist() for batch in row for entry in batch
    }  # fmt: skip
    assert labels["RIGHT_HAND"] == 65 and labels["LEFT_HAND"] == 66 and labels["background"] == 255 and labels["Coco Wholebody"] == 0
    masks = read_chunks(targets["masks"])
    rows = [c for c in masks if c.entity_path == f"{schema.pinhole_path(0, 0)}/segmentation" and "SegmentationImage:buffer" in c.to_record_batch().schema.names]
    assert 0 < sum(c.num_rows for c in rows) <= 30 and max(c.num_rows for c in rows) <= 16  # small chunks: a frame fetches 16 masks
    # Hand meshes: one static triangle list, none on a frame row (the 0.44 viewer warned on per-chunk triangle lists).
    for side in ("left", "right"):
        mesh = [c for c in read_chunks(targets["hand_mesh"]) if c.entity_path == schema.hand_mesh_path(side)]
        triangles = [c.is_static for c in mesh if "Mesh3D:triangle_indices" in c.to_record_batch().schema.names]
        assert triangles == [True], side
    values = {v for c in rows for row in c.to_record_batch().column("SegmentationImage:buffer").to_pylist() for buffer in row for v in set(buffer)}
    assert 255 in values and values - {255} and values - {255} <= set(labels.values())
    stamps = {layer: target.stat().st_mtime_ns for layer, target in targets.items()}
    dataset.convert(identity, source, force=False)
    assert stamps == {layer: target.stat().st_mtime_ns for layer, target in targets.items()}


@pytest.mark.integration
def test_jpeg_nvenc_retains_color_count_and_no_b_frames(tmp_path: Path, hocap_root: Path, nvenc_ffmpeg: Path) -> None:
    output: Path = tmp_path / "jpeg.mp4"
    with ZipFile(hocap_root / "subject_5.zip") as archive:
        count = encode_frames_to_mp4(
            (archive.read(f"{KEY}/hololens_kv5h72/color_{frame:06d}.jpg") for frame in range(30)),
            output,
            source=FrameSource("jpeg"),
            fps=30,
            gop=60,
            cq=36,
            ffmpeg=nvenc_ffmpeg,
        )
    assert count == 30
    with av.open(str(output)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.codec.canonical_name == "av1"
        packets = [packet for packet in container.demux(stream) if packet.pts is not None]
        assert len(packets) == 30
        assert all(packet.pts == packet.dts for packet in packets)
    with av.open(str(output)) as container:
        frames = list(container.decode(video=0))
        assert len(frames) == 30
        assert (frames[0].width, frames[0].height) == (1280, 720)
        rgb = frames[0].to_ndarray(format="rgb24").astype(np.float32)
        assert np.mean(np.abs(rgb[:, :, 0] - rgb[:, :, 2])) > 1.0


@pytest.mark.golden
def test_shipped_pixels_match_world_projection(hocap_root: Path, real_scene: SequenceData) -> None:
    with ZipFile(hocap_root / "labels.zip") as archive:
        labels = read_labels(archive, KEY, real_scene, members=frozenset(archive.namelist()))
    for rig, calibration in ((camera.rig, real_scene.intrinsics[camera.rig]) for camera in real_scene.exo):
        camera_from_world = np.linalg.inv(real_scene.world_T_cam[rig])
        camera = labels.xyz @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
        projected = camera @ calibration.matrix.T
        projected = projected[:, :, :2] / projected[:, :, 2:]
        valid = np.isfinite(labels.uv[rig]).all(axis=-1) & np.isfinite(projected).all(axis=-1)
        errors = np.linalg.norm(projected[valid] - labels.uv[rig][valid], axis=-1)
        assert len(errors) > 100
        assert float(np.median(errors)) <= 1.0, (rig, float(np.median(errors)))


@pytest.mark.golden
def test_mano_joints_agree_with_shipped_world_joints(hocap_root: Path, real_scene: SequenceData) -> None:
    with ZipFile(hocap_root / "labels.zip") as archive:
        labels = read_labels(archive, KEY, real_scene, members=frozenset(archive.namelist()))
    for hand, side, start, tolerance in ((0, "right", 112, 1e-4), (1, "left", 91, 0.005)):
        model = MANOLayerNP(side=side, betas=real_scene.betas, use_pca=True)
        _, joints = model(real_scene.mano[hand, :, :48], real_scene.mano[hand, :, 48:])
        error = np.linalg.norm(joints - labels.xyz[:, start : start + 21], axis=-1)
        # Official MANO v1.2 left labels vs tracked wilor-nano mano_clean left asset: 5 mm band.
        assert float(np.nanmax(error)) <= tolerance
