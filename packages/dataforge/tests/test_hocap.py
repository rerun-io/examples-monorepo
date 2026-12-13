"""HOCap archive discovery and source-to-recording contracts."""

import io
import json
import struct
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import rerun as rr
import yaml
from conftest import assert_raw_root_guarded, read_chunks
from jaxtyping import Float32, Float64, Int64
from numpy import ndarray
from PIL import Image

from dataforge import objects, writing
from dataforge.archives import ParallelZipReader
from dataforge.clocks import frame_times
from dataforge.datasets.hocap import HocapConfig, HocapDataset
from dataforge.datasets.hocap_layers import write_base, write_hands
from dataforge.datasets.hocap_mesh import textured_glb
from dataforge.datasets.hocap_source import (
    EGO_RIG,
    EXO_RIGS,
    FRAME_RATE,
    CalibrationExtrinsics,
    Color,
    HocapCamera,
    HoloLens,
    Metadata,
    RealSense,
    SequenceData,
    pose_matrices,
    read_sequence,
)
from dataforge.hands import coco133_from_coco_hands, confidence_rule
from dataforge.identity import SequenceIdentity
from dataforge.timing import SequenceTimer
from dataforge.writing import blueprint_views


def scene(
    *,
    world_T_cam: Float64[ndarray, "e 4 4"] | None = None,
    mano: Float32[ndarray, "2 n 51"] | None = None,
    pv: Float32[ndarray, "n 7"] | None = None,
    times_ns: Int64[ndarray, "n"] | None = None,
    frame_indices: Int64[ndarray, "n"] | None = None,
) -> SequenceData:
    """Small source scene with explicit keyword overrides."""
    serials = tuple(f"cam{i}" for i in EXO_RIGS)
    return SequenceData(
        meta=Metadata(RealSense(list(serials), 640, 480), HoloLens("pv", 640, 480), "unused", "subject_5", ["a", "b", "c", "d"], ["right"], 2, 1),
        cameras=(*[HocapCamera(serial, rig, "exo") for rig, serial in zip(EXO_RIGS, serials, strict=True)], HocapCamera("pv", EGO_RIG, "ego")),
        intrinsics=(Color(640, 480, 100.0, 100.0, 320.0, 240.0),) * (len(EXO_RIGS) + 1),
        world_T_cam=np.tile(np.eye(4), (len(EXO_RIGS), 1, 1)) if world_T_cam is None else world_T_cam,
        mano=np.zeros((2, 2, 51), dtype=np.float32) if mano is None else mano,
        objects=np.zeros((4, 2, 7), dtype=np.float32),
        pv=np.zeros((2, 7), dtype=np.float32) if pv is None else pv,
        betas=np.zeros(10, dtype=np.float32),
        times_ns=np.array([0, 33333333], dtype=np.int64) if times_ns is None else times_ns,
        frame_indices=np.arange(2, dtype=np.int64) if frame_indices is None else frame_indices,
    )


def test_discovery_uses_poses_and_skips_absent_subject_archives(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with ZipFile(tmp_path / "poses.zip", "w") as archive:
        for key in ("subject_5/b", "subject_1/a", "subject_5/a"):
            archive.writestr(f"{key}/poses_m.npy", b"")
    with ZipFile(tmp_path / "subject_5.zip", "w"):
        pass
    (tmp_path / "subject_1/a").mkdir(parents=True)
    dataset = HocapConfig(root=tmp_path).setup()
    assert [identity.recording_id for identity, _ in dataset.discover()] == ["hocap__subject_5__a", "hocap__subject_5__b"]
    assert f"skip subject_1/a: missing image archive {tmp_path / 'subject_1.zip'}" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="subject_1.zip"):
        HocapConfig(root=tmp_path, sequences=("subject_1/a",)).setup().discover()


def test_clock_and_direct_hand_order() -> None:

    np.testing.assert_array_equal(frame_times(np.arange(4, dtype=np.int64), FRAME_RATE), [0, 33333333, 66666667, 100000000])
    joints = np.full((2, 21, 3), np.nan, dtype=np.float32)
    joints[0] = np.arange(63, dtype=np.float32).reshape(21, 3)
    points, scores = confidence_rule(coco133_from_coco_hands(joints[::-1])[None], None)
    np.testing.assert_array_equal(points[0, 112:133], joints[0])
    assert np.isnan(points[0, :112]).all()
    assert (scores[0, :112] == 0).all()
    assert (scores[0, 112:] == 1).all()


def test_metadata_selects_extrinsics_and_checks_full_counts(tmp_path: Path) -> None:

    serials = [f"cam{i}" for i in reversed(EXO_RIGS)]
    meta = dict(
        realsense=dict(serials=serials, width=640, height=480),
        hololens=dict(serial="pv", pv_width=640, pv_height=480),
        extrinsics="chosen.yaml",
        subject_id="subject_5",
        object_ids=["a", "b", "c", "d"],
        mano_sides=["right"],
        num_frames=2,
        task_id=1,
    )
    with ZipFile(tmp_path / "s.zip", "w") as subject, ZipFile(tmp_path / "c.zip", "w") as calibration, ZipFile(tmp_path / "p.zip", "w") as poses:
        subject.writestr("subject_5/test/meta.yaml", yaml.safe_dump(meta))
        for serial in [*serials, "pv"]:
            for i in range(2):
                subject.writestr(f"subject_5/test/{serial}/color_{i:06d}.jpg", b"unused")
            lens = {} if serial == "pv" else dict(coeffs=[-0.05, 0.06, 0.0005, -0.0001, -0.02])  # the HoloLens ships no lens
            calibration.writestr(
                f"calibration/intrinsics/{serial}.yaml", yaml.safe_dump(dict(color=dict(width=640, height=480, fx=100, fy=100, ppx=320, ppy=240, **lens)))
            )
        calibration.writestr("calibration/mano/subject_5.yaml", yaml.safe_dump(dict(betas=[0.0] * 10)))
        tag = [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3]
        camera = [1, 0, 0, 4, 0, 1, 0, 6, 0, 0, 1, 8]
        calibration.writestr(
            "calibration/extrinsics/chosen.yaml", yaml.safe_dump(dict(extrinsics={"tag_1": tag, **{serial: camera for serial in serials}}))
        )
        for name, shape in (("m", (2, 2, 51)), ("o", (4, 2, 7)), ("pv", (2, 7))):
            buffer = io.BytesIO()
            np.save(buffer, np.zeros(shape, dtype=np.float32))
            poses.writestr(f"subject_5/test/poses_{name}.npy", buffer.getvalue())
        scene = read_sequence(subject, calibration, poses, "subject_5/test", frame_limit=1, members=frozenset(subject.namelist()))
        assert tuple(camera.serial for camera in scene.cameras) == (*sorted(serials), "pv")
        assert scene.count == 1
        assert scene.intrinsics[0].coeffs == (-0.05, 0.06, 0.0005, -0.0001, -0.02) and scene.intrinsics[-1].coeffs == ()
        np.testing.assert_array_equal(scene.world_T_cam[0, :3, 3], [3, 4, 5])
        calibration.writestr("calibration/extrinsics/missing.yaml", yaml.safe_dump(dict(extrinsics={"tag_1": tag})))
        meta["extrinsics"] = "missing.yaml"
        with ZipFile(tmp_path / "missing-subject.zip", "w") as missing_subject:
            missing_subject.writestr("subject_5/test/meta.yaml", yaml.safe_dump(meta))
            with pytest.raises(ValueError, match="subject_5/test: extrinsics missing.yaml lacks cam0"):
                read_sequence(missing_subject, calibration, poses, "subject_5/test", members=frozenset(subject.namelist()))
        subject.writestr("subject_5/test/pv/color_000002.jpg", b"extra")
        with pytest.raises(ValueError, match="color frame indices"):
            read_sequence(subject, calibration, poses, "subject_5/test", frame_limit=1, members=frozenset(subject.namelist()))


def test_invalid_pose_rows_do_not_inherit_a_previous_pose() -> None:

    rows = np.array([[0, 0, 0, 1, 1, 2, 3], [-1] * 7, [np.nan] * 7], dtype=np.float32)
    result = pose_matrices(rows)
    np.testing.assert_array_equal(result[0, :3, 3], [1, 2, 3])
    assert np.isnan(result[1:]).all()
    assert np.isnan(pose_matrices(rows[1:])).all()


def test_missing_camera_labels_remain_missing_but_world_joints_use_another_camera(tmp_path: Path) -> None:

    transforms = np.tile(np.eye(4), (len(EXO_RIGS), 1, 1))
    transforms[1, :3, 3] = [10, 20, 30]
    mano_rows = np.zeros((2, 2, 51), dtype=np.float32)
    mano_rows[:, 1] = -1
    data = scene(world_T_cam=transforms, mano=mano_rows)
    joints = np.full((2, 21, 3), -1, dtype=np.float32)
    joints[0] = [1, 2, 3]
    pixels = np.full((2, 21, 2), -1, dtype=np.int64)
    pixels[0] = [100, 200]
    buffer = io.BytesIO()
    np.savez(buffer, hand_joints_3d=joints, hand_joints_2d=pixels)
    target = tmp_path / "hand.rrd"
    with ZipFile(tmp_path / "labels.zip", "w") as archive:
        archive.writestr("subject_5/test/cam1/label_000000.npz", buffer.getvalue())
        with writing.atomic_recording(target, recording_id="hocap__subject_5__test", send_properties=False) as recording:
            write_hands(recording, data, archive, "subject_5/test", members=frozenset(archive.namelist()))
    chunks = read_chunks(target)
    xyz = next(c.to_record_batch() for c in chunks if c.entity_path == "/world/gt/coco133_xyz" and not c.is_static)
    np.testing.assert_array_equal(xyz.column("Points3D:positions").to_pylist()[0][112], [11, 22, 33])
    assert np.isnan(xyz.column("Points3D:positions").to_pylist()[1]).all()
    assert xyz.column(next(name for name in xyz.schema.names if name.endswith(":confidences"))).to_pylist()[0][112] == 1.0
    assert xyz.column(next(name for name in xyz.schema.names if name.endswith(":confidences"))).to_pylist()[1] == [0.0] * 133
    assert not any(f"rig_{EGO_RIG:02}" in c.entity_path for c in chunks)
    for c in chunks:
        if not c.is_static:
            assert set(c.timeline_names) == {"frame_index", "video_time"}
    uv = next(c.to_record_batch() for c in chunks if "rig_00" in c.entity_path and not c.is_static)
    assert np.isnan(uv.column("Points2D:positions").to_pylist()).all()
    mano = next(c.to_record_batch() for c in chunks if c.entity_path == "/world/gt/hands/right/mano" and not c.is_static)
    assert len(mano.column("pca_coefficients").to_pylist()[0][0]) == 45
    assert np.isnan(mano.column("pca_coefficients").to_pylist()[1]).all()


def test_textured_obj_preserves_uv_seams(tmp_path: Path) -> None:

    texture = io.BytesIO()
    Image.fromarray(np.full((2, 2, 3), [255, 0, 0], dtype=np.uint8)).save(texture, format="PNG")
    with ZipFile(tmp_path / "models.zip", "w") as archive:
        archive.writestr(
            "models/a/textured_mesh.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 2\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/3/1 2/2/1 3/1/1\n"
        )
        archive.writestr("models/a/textured_mesh.mtl", "map_Kd textured_mesh_0.png\n")
        archive.writestr("models/a/textured_mesh_0.png", texture.getvalue())
        glb = textured_glb(archive, "a")
    assert struct.unpack_from("<4sII", glb) == (b"glTF", 2, len(glb))
    size, kind = struct.unpack_from("<I4s", glb, 12)
    assert kind == b"JSON" and size % 4 == 0
    doc = json.loads(glb[20 : 20 + size])
    bin_size, kind = struct.unpack_from("<I4s", glb, 20 + size)
    binary = glb[28 + size :]
    assert kind == b"BIN\0" and bin_size == len(binary) and bin_size % 4 == 0
    arrays = []
    for accessor in doc["accessors"]:
        view = doc["bufferViews"][accessor["bufferView"]]
        assert view["byteOffset"] % 4 == 0
        dtype = "<u4" if accessor["componentType"] == 5125 else "<f4"
        arrays.append(np.frombuffer(binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]], dtype=dtype))
    vertices, normals, uv, indices = arrays
    vertices, normals, uv = vertices.reshape(-1, 3), normals.reshape(-1, 3), uv.reshape(-1, 2)
    assert len(vertices) == 5
    np.testing.assert_array_equal(vertices[:2], [[0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(uv[:2], [[0, 1], [0, 0]])
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert len(indices) == 6 and indices.max() < len(vertices)
    assert doc["accessors"][0]["min"] == [0, 0, 0]
    assert doc["accessors"][0]["max"] == [1, 1, 0]
    view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    assert binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]] == texture.getvalue()
    assert doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] == 0.0
    with writing.atomic_recording(tmp_path / "mesh.rrd", recording_id="test", send_properties=False) as recording:
        objects.log_object_mesh(
            recording,
            "a",
            times_ns=np.array([0], dtype=np.int64),
            frame_indices=np.array([0], dtype=np.int64),
            asset=rr.Asset3D(contents=glb, media_type="model/gltf-binary"),
            confidence=np.ones(1, dtype=np.float32),
            posed=np.ones(1, dtype=bool),
            trust_threshold=0.0,
        )
    batches = [c.to_record_batch() for c in read_chunks(tmp_path / "mesh.rrd")]
    asset = next(b for b in batches if "Asset3D:blob" in b.schema.names)
    assert bytes(asset.column("Asset3D:blob").to_pylist()[0][0]) == glb
    assert asset.column("Asset3D:media_type").to_pylist() == [["model/gltf-binary"]]
    assert any("Scalars:scalars" in b.schema.names for b in batches)


@pytest.mark.parametrize(
    "obj, message",
    [("v 0 0\n", "short OBJ v record"), ("vt 0\n", "short OBJ vt record"), ("f 1/1/1 2/2/2 3/3/3 4/4/4\n", "non-triangular OBJ face")],
)
def test_textured_obj_rejects_short_records_and_polygons(tmp_path: Path, obj: str, message: str) -> None:
    with ZipFile(tmp_path / "models.zip", "w") as archive:
        archive.writestr("models/a/textured_mesh.obj", obj)
        archive.writestr("models/a/textured_mesh.mtl", "map_Kd textured_mesh_0.png\n")
        with pytest.raises(ValueError, match=message):
            textured_glb(archive, "a")


def test_the_table_card_has_the_scene_and_the_hololens_pane() -> None:
    assert len(blueprint_views(HocapConfig().setup().table_blueprint())) == 2


def test_default_layout_puts_each_realsense_strip_in_one_row_under_the_world_and_hololens() -> None:
    import rerun.blueprint as rrb

    blueprint = HocapConfig().setup().default_blueprint()
    names = [str(view.name) for view in blueprint_views(blueprint)]
    assert names[:3] == ["Tag 1 world", "World + depth clouds", "HoloLens"]
    for kind in ("RealSense", "Depth", "Segmentation"):
        assert [name for name in names if name.startswith(f"{kind} ")] == [f"{kind} {rig:02}" for rig in EXO_RIGS]
    root = blueprint.root_container
    strips = list(root.contents)[1]
    assert isinstance(root, rrb.Vertical) and isinstance(strips, rrb.Tabs)
    assert all(isinstance(strip, rrb.Horizontal) and len(list(strip.contents)) == len(EXO_RIGS) for strip in strips.contents)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_shared_coco_adapter_copies_only_shipped_slots(dimensions: int) -> None:
    joints = np.ones((2, 21, dimensions), dtype=np.float32)
    joints[1] = 2.0
    joints[0, 3] = np.nan
    result = coco133_from_coco_hands(joints)
    np.testing.assert_array_equal(result[91:112], joints[0])
    np.testing.assert_array_equal(result[112:], joints[1])
    assert np.isnan(result[:91]).all()


@pytest.mark.parametrize("rows, message", [({}, "tag_1"), ({"tag_1": [0.0]}, "12 floats")])
def test_calibration_rejects_malformed_extrinsics(rows: dict[str, list[float]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CalibrationExtrinsics(rows)


def test_pv_missing_rows_are_dense_nan_quaternions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = np.array([[0, 0, 0, 1, 1, 2, 3], [-1] * 7, [np.nan] * 7, [0] * 7], dtype=np.float32)
    data = scene(pv=rows, times_ns=frame_times(np.arange(4, dtype=np.int64), FRAME_RATE), frame_indices=np.arange(4, dtype=np.int64))
    monkeypatch.setattr("dataforge.datasets.hocap_layers.encode_frames_to_mp4", lambda *_args, **_kwargs: 4)
    monkeypatch.setattr("dataforge.datasets.hocap_layers.log_video_stream", lambda _recording, clip, *_args, **_kwargs: clip.touch())
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    target = tmp_path / "base.rrd"
    with ZipFile(tmp_path / "subject.zip", "w") as archive, writing.atomic_recording(target, recording_id="pv") as recording:
        write_base(recording, data, ParallelZipReader(archive), "subject_5/test", SequenceIdentity("hocap", ("subject_5", "test")), SequenceTimer())
    batch = next(c.to_record_batch() for c in read_chunks(target) if c.entity_path == f"/world/rig_{EGO_RIG:02}" and not c.is_static)
    quaternions = batch.column("Transform3D:quaternion").to_pylist()
    np.testing.assert_array_equal(quaternions[0], [[0, 0, 0, 1]])
    assert np.isnan(quaternions[1:]).all()
    assert np.isnan(batch.column("Transform3D:translation").to_pylist()[1:]).all()
    assert list((tmp_path / "work").iterdir()) == []


def test_a_colour_lens_needs_all_five_terms() -> None:
    with pytest.raises(ValueError, match="five Brown-Conrady terms"):
        Color(640, 480, 100.0, 100.0, 320.0, 240.0, coeffs=(-0.05, 0.06))


def test_each_realsense_colour_lens_reaches_its_pinhole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The colour stream is not rectified (the depth stream is, so its terms are zero): its Brown-Conrady terms are the lens.
    The HoloLens ships none and stays a pinhole."""
    terms = (-0.0565, 0.068, 0.00057, -0.00013, -0.0215)
    exo = Color(640, 480, 100.0, 100.0, 320.0, 240.0, coeffs=terms)
    data = replace(scene(), intrinsics=(*[exo] * len(EXO_RIGS), Color(640, 480, 100.0, 100.0, 320.0, 240.0)))
    monkeypatch.setattr("dataforge.datasets.hocap_layers.encode_frames_to_mp4", lambda *_args, **_kwargs: 2)
    monkeypatch.setattr("dataforge.datasets.hocap_layers.log_video_stream", lambda _recording, clip, *_args, **_kwargs: clip.touch())
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    target = tmp_path / "base.rrd"
    with ZipFile(tmp_path / "subject.zip", "w") as archive, writing.atomic_recording(target, recording_id="lens") as recording:
        write_base(recording, data, ParallelZipReader(archive), "subject_5/test", SequenceIdentity("hocap", ("subject_5", "test")), SequenceTimer())
    static: dict[str, dict[str, list]] = {}  # entity -> component -> its one static cell
    for chunk in read_chunks(target):
        if chunk.is_static and chunk.entity_path.endswith("/pinhole"):
            batch = chunk.to_record_batch()
            static.setdefault(chunk.entity_path, {}).update({name: batch.column(name).to_pylist()[0] for name in batch.schema.names})
    for rig in EXO_RIGS:
        pinhole = static[f"/world/rig_{rig:02}/cam_00/pinhole"]
        assert pinhole["simplecv.components.DistortionModel"] == ["brown_conrady"]
        np.testing.assert_allclose(np.ravel(pinhole["simplecv.components.DistortionCoefficients"]), [*terms, *[0.0] * 9], rtol=1e-6)
    assert "simplecv.components.DistortionModel" not in static[f"/world/rig_{EGO_RIG:02}/cam_00/pinhole"]


def test_archive_handle_and_member_index_are_reused(tmp_path: Path) -> None:
    with ZipFile(tmp_path / "poses.zip", "w") as archive:
        archive.writestr("subject_5/test/poses_m.npy", b"")
    with ZipFile(tmp_path / "subject_5.zip", "w"):
        pass
    dataset = HocapConfig(root=tmp_path).setup()
    assert isinstance(dataset, HocapDataset)
    first = dataset.archive("poses")
    dataset.discover()
    dataset.discover()
    assert dataset.archive("poses") is first
    assert first.members == frozenset({"subject_5/test/poses_m.npy"})


def test_output_beneath_the_raw_root_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert_raw_root_guarded("hocap", "subject_5/test", tmp_path, monkeypatch)


def test_default_root_is_the_dataset_directory_under_the_raw_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAFORGE_RAW_ROOT", "/raw")
    assert HocapConfig().root == Path("/raw/hocap")


def test_the_table_card_leaves_out_hand_meshes_and_object_models(tmp_path: Path) -> None:
    card = HocapConfig(root=tmp_path).setup().table_blueprint()
    for view in writing.blueprint_views(card):
        assert {"- /world/gt/hands/left/mesh", "- /world/gt/hands/right/mesh", "- /world/gt/objects/**"} <= set(view.contents)  # type: ignore[arg-type]


def test_depth_millimetres_become_ten_bit_codes_up_to_the_two_metre_clip() -> None:
    from dataforge.datasets.hocap_source import depth_codes

    depth_mm = np.array([[[0, 1000, 2000, 1]]], dtype=np.uint16)
    np.testing.assert_array_equal(depth_codes(depth_mm), np.array([[[0, 512, 1023, 1]]], dtype=np.uint16))
    with pytest.raises(ValueError, match="2000 mm"):
        depth_codes(np.array([[[2001]]], dtype=np.uint16))


def test_mask_slots_map_to_dataset_wide_classes_and_background_is_transparent() -> None:
    from dataforge.datasets.hocap_source import mask_class_lut, mask_slots, object_names, segmentation_classes

    names = object_names(frozenset({"models/", "models/E/textured_mesh.obj", "models/A/textured_mesh.obj", "models/A/cleaned_mesh_2000.obj"}))
    classes = segmentation_classes([*names, "C", "B", "D"])
    assert classes == ("A", "B", "C", "D", "E", "RIGHT_HAND", "LEFT_HAND")
    slots = mask_slots(["D", "B", "E", "A"])
    assert slots == {1: "D", 2: "B", 3: "E", 4: "A", 5: "RIGHT_HAND", 6: "LEFT_HAND"}
    # Class = 1 + dataset-wide index; background (0) and unused values = 255, transparent.
    assert mask_class_lut(slots, classes)[:8].tolist() == [255, 4, 2, 5, 1, 6, 7, 255]


def test_a_mask_value_outside_its_label_class_list_is_rejected() -> None:
    from dataforge.datasets.hocap_source import mask_class_lut, mask_classes, mask_slots, segmentation_classes

    slots = mask_slots(["A", "B", "C", "D"])
    lut = mask_class_lut(slots, segmentation_classes(["A", "B", "C", "D"]))
    mask = np.array([[0, 1], [5, 0]], dtype=np.uint8)
    assert mask_classes(mask, ["A", "RIGHT_HAND"], slots, lut).tolist() == [[255, 1], [5, 255]]
    with pytest.raises(ValueError, match="RIGHT_HAND"):
        mask_classes(mask, ["A"], slots, lut)
    with pytest.raises(ValueError, match="7"):
        mask_classes(np.array([[7]], dtype=np.uint8), ["A"], slots, lut)


def write_label_masks(tmp_path: Path, frames: dict[int, np.ndarray]) -> Path:
    """The masks layer of a 4-frame scene whose camera 0 has a label file only at ``frames`` (index -> seg_mask)."""
    from dataforge.datasets.hocap_layers import write_masks

    path = tmp_path / "labels.zip"
    with ZipFile(path, "w") as archive:
        for index, mask in frames.items():
            buffer = io.BytesIO()
            np.savez(buffer, seg_mask=mask, obj_class_names=np.array(["a", "b", "c", "d", "RIGHT_HAND", "LEFT_HAND"]))
            archive.writestr(f"subject_5/test/cam0/label_{index:06d}.npz", buffer.getvalue())
    data = scene(times_ns=frame_times(np.arange(4), FRAME_RATE), frame_indices=np.arange(4, dtype=np.int64))
    target = tmp_path / "masks.rrd"
    with writing.recording_to(target, recording_id="t") as recording, ZipFile(path) as archive, ParallelZipReader(archive) as labels:
        write_masks(recording, data, labels, "subject_5/test", members=frozenset(archive.namelist()), classes=MASK_TEST_CLASSES)
    return target


MASK_TEST_CLASSES: tuple[str, ...] = ("a", "b", "c", "d", "RIGHT_HAND", "LEFT_HAND")
SEGMENTATION_00: str = "/world/rig_00/cam_00/pinhole/segmentation"


def slot_masks() -> dict[int, np.ndarray]:
    """Frames 0 and 2 of camera 0: every slot value, a one-pixel detail in the far corner, a different pattern per frame."""
    masks: dict[int, np.ndarray] = {}
    for index in (0, 2):
        mask = np.zeros((480, 640), np.uint8)
        for slot in range(1, 7):
            mask[20 * slot + 5 * index : 20 * slot + 5 * index + 15, 60 * slot : 60 * slot + 40 + index] = slot
        mask[-1, -1] = 6 - index
        masks[index] = mask
    return masks


def test_mask_class_ids_round_trip_with_zero_wrong_pixels(tmp_path: Path) -> None:
    """Bug: the PNG drops or shifts a class id, swaps rows and columns, loses a one-pixel detail, maps a slot to the wrong
    dataset-wide class, or puts a mask on another frame, so the masks tab draws the wrong class or the wrong frame."""
    from simplecv.segmentation_media import decode_segmentation_png

    from dataforge.datasets.hocap_source import mask_class_lut, mask_slots

    masks = slot_masks()
    target = write_label_masks(tmp_path, masks)
    lut = mask_class_lut(mask_slots(["a", "b", "c", "d"]), MASK_TEST_CLASSES)
    entity = SEGMENTATION_00
    decoded: dict[int, np.ndarray] = {}
    for chunk in read_chunks(target):
        batch = chunk.to_record_batch()
        if chunk.entity_path == entity and "EncodedSegmentationImage:blob" in batch.schema.names:
            assert batch.column("EncodedSegmentationImage:media_type").to_pylist() == [["image/png"]] * batch.num_rows
            for frame, blob in zip(batch.column("frame_index").to_pylist(), batch.column("EncodedSegmentationImage:blob").to_pylist(), strict=True):
                decoded[frame] = decode_segmentation_png(bytes(blob[0]))
    assert sorted(decoded) == [0, 2]
    for index, mask in masks.items():
        np.testing.assert_array_equal(decoded[index], lut[mask])  # 0 wrong pixels
    assert not any(c.entity_path.startswith(f"{SEGMENTATION_00}/") for c in read_chunks(target)), "one entity per camera, no child"


def test_masks_clear_a_frame_without_a_label_until_the_next_one(tmp_path: Path) -> None:
    """Bug: latest-at keeps the previous mask over a frame whose label file is missing."""
    target = write_label_masks(tmp_path, slot_masks())
    chunks = [c for c in read_chunks(target) if c.entity_path == SEGMENTATION_00 and not c.is_static]
    frames = lambda column: sorted(f for c in chunks if column in (b := c.to_record_batch()).schema.names for f, v in zip(b.column("frame_index").to_pylist(), b.column(column).to_pylist(), strict=True) if v is not None)  # noqa: E731
    assert frames("EncodedSegmentationImage:blob") == [0, 2]
    assert frames("Clear:is_recursive") == [1, 3], "the mask disappears on a frame without a label, and returns with the next one"


def test_mask_entity_carries_the_dataset_wide_annotation_context(tmp_path: Path) -> None:
    """Bug: hover shows bare numbers, the background draws opaque over the video, or a hand loses its mesh colour."""
    from dataforge.datasets.hocap_layers import segmentation_class_descriptions

    target = write_label_masks(tmp_path, slot_masks())
    entity = SEGMENTATION_00
    statics = [c.to_record_batch() for c in read_chunks(target) if c.entity_path == entity and c.is_static]
    (((rows,),),) = [b.column("AnnotationContext:context").to_pylist() for b in statics if "AnnotationContext:context" in b.schema.names]
    expected = rr.AnnotationContext(segmentation_class_descriptions(MASK_TEST_CLASSES)).context.as_arrow_array().to_pylist()  # pyrefly: ignore[missing-attribute]
    assert [rows] == expected
    infos = {row["class_id"]: row["class_description"]["info"] for row in rows}
    assert [infos[i]["label"] for i in range(1, 7)] == list(MASK_TEST_CLASSES)
    assert infos[255]["label"] == "background" and infos[255]["color"] & 0xFF == 0  # alpha 0: the background is transparent


def test_segmentation_tab_draws_the_mask_entity_and_no_other_view_does() -> None:
    """Bug: the segmentation tab misses the class-id mask, or another view draws it over the colour image or the 3D scene."""
    import rerun.blueprint as rrb

    from dataforge import schema

    blueprint = HocapConfig().setup().default_blueprint()
    strips = list(blueprint.root_container.contents)[1]
    assert isinstance(strips, rrb.Tabs)
    seg_strip = next(strip for strip in strips.contents if getattr(strip, "name", None) == "Segmentation")  # pyrefly: ignore[not-iterable]
    for rig, view in zip(EXO_RIGS, seg_strip.contents, strict=True):  # pyrefly: ignore[missing-attribute]
        assert f"+ {schema.segmentation_path(rig, 0)}" in view.contents
    for view in blueprint_views(blueprint):
        rules: list[str] = list(view.contents)  # pyrefly: ignore[bad-argument-type]
        if str(view.name).startswith("Segmentation ") or "+ /world/**" not in rules:
            continue
        hiding = [
            {
                f"- {schema.segmentation_path(rig, 0)}",
                f"- {schema.segmentation_path(rig, 0)}/**",
                f"- {schema.pinhole_path(rig, 0)}/**",
            }
            & set(rules)
            for rig in EXO_RIGS
        ]
        assert all(hiding), view.name


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([-1], "outside"),
        ([0, 0], "not strictly after"),
        ([2, 1], "not strictly after"),
        ([*range(64), 63], "not strictly after"),
        ([*range(64), 62], "not strictly after"),
        ([65], "outside"),
    ],
)
def test_write_class_id_masks_rejects_invalid_row_offsets(tmp_path: Path, rows: list[int], match: str) -> None:
    """Reject negative, duplicate, descending (including across 64-frame batches), and out-of-range row offsets."""
    from concurrent.futures import ThreadPoolExecutor

    import rerun as rr

    from dataforge.masks import write_class_id_masks

    n: int = 65
    mask = np.zeros((2, 2), dtype=np.uint8)
    times = np.arange(n, dtype=np.int64) * 1_000_000
    indices = np.arange(n, dtype=np.int64)
    ctx = rr.AnnotationContext([rr.AnnotationInfo(id=0, label="bg", color=(0, 0, 0, 0))])
    with rr.RecordingStream("masks-contract") as rec, ThreadPoolExecutor(max_workers=2) as pool:
        rec.save(tmp_path / "bad.rrd")
        with pytest.raises(ValueError, match=match):
            write_class_id_masks(rec, "/mask", ctx, ((r, mask) for r in rows), times_ns=times, frame_indices=indices, pool=pool)


def test_a_resume_opens_only_the_archives_its_pending_layers_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataforge.datasets.hocap as hocap

    for name in ("subject_5", "calibration", "poses"):  # no models.zip or labels.zip on disk
        with ZipFile(tmp_path / f"{name}.zip", "w") as archive:
            archive.writestr("subject_5/test/poses_m.npy" if name == "poses" else f"{name}.txt", b"")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = HocapConfig(root=tmp_path).setup()
    assert isinstance(dataset, HocapDataset)
    identity = SequenceIdentity("hocap", ("subject_5", "test"))
    monkeypatch.setattr(HocapDataset, "pending_layers", lambda self, identity, *, force, roots: (self.targets(identity), ["object_pose"]))
    monkeypatch.setattr(hocap, "read_sequence", lambda *args, **kwargs: scene())
    written: list[list[str]] = []
    monkeypatch.setattr(HocapDataset, "write_layers", lambda self, identity, targets, pending, writers: written.append(list(pending)))
    dataset.convert(identity, "subject_5/test", force=False)
    assert written == [["object_pose"]]
    assert set(dataset.archives) == {"subject_5", "calibration", "poses"}
