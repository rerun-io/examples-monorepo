"""FORM-HOI masks: the two HDF5 masks to one class-id EncodedSegmentationImage per camera and frame."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from conftest import FORM_HOI_PROBE, read_back
from test_form_hoi_source import make_episode

SIZE_HW: tuple[int, int] = (1152, 1536)


def synthetic_masks(frames: int, view: int, kind: str) -> list[np.ndarray]:
    """Bool masks with a per-frame, per-camera pattern, one pixel in the far corner, and a human/object overlap."""
    masks: list[np.ndarray] = []
    for frame in range(frames):
        mask = np.zeros(SIZE_HW, dtype=bool)
        if kind == "human":
            mask[10 * frame : 10 * frame + 40, 100 * view : 100 * view + 50] = True
            mask[-1, -1] = True
        else:
            mask[10 * frame + 20 : 10 * frame + 60, 100 * view + 30 : 100 * view + 90] = True
        masks.append(mask)
    return masks


def write_synthetic_layer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, object, dict[str, np.ndarray]]:
    """The masks layer of a synthetic episode with the HDF5 reader stubbed; returns the rrd, the episode, and the class ids
    expected at each camera's entity, stacked over frames."""
    import rerun as rr

    from dataforge.datasets import form_hoi_layers as fl
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(make_episode(tmp_path))
    sources: dict[Path, list[np.ndarray]] = {}
    expected: dict[str, np.ndarray] = {}
    for view, cam in enumerate(episode.cameras):
        human, obj = synthetic_masks(episode.count, view, "human"), synthetic_masks(episode.count, view, "object")
        sources[episode.human_mask_path(cam.view)], sources[episode.object_mask_path(cam.view)] = human, obj
        expected[fl.masks_entity(cam)] = np.stack([np.where(o, 2, np.where(h, 1, 0)).astype(np.uint8) for h, o in zip(human, obj, strict=True)])

    def fake_mask_frames(path: Path, size_wh: tuple[int, int]) -> Iterator[np.ndarray]:
        assert size_wh == SIZE_HW[::-1]
        yield from sources[path]

    monkeypatch.setattr(fl, "mask_frames", fake_mask_frames)
    rrd: Path = tmp_path / "masks.rrd"
    with rr.RecordingStream("dataforge", recording_id="masks") as recording:
        recording.save(rrd)
        assert fl.write_masks_layer(recording, episode) == len(episode.cameras) * episode.count
    return rrd, episode, expected


def test_class_ids_round_trip_exactly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug: the PNG drops or shifts a class id, swaps rows and columns, loses a one-pixel detail, lets the human win an
    overlap, or puts a mask on another frame's video_time, so the masks tab draws the wrong class or the wrong frame."""
    from simplecv.segmentation_media import decode_segmentation_png

    rrd, episode, expected = write_synthetic_layer(tmp_path, monkeypatch)
    store = read_back(rrd)
    for entity, ids in expected.items():
        table = store.reader(index="frame_index", contents=entity).to_arrow_table()
        assert table.column("frame_index").to_pylist() == episode.frame_indices.tolist()
        assert table.column("video_time").cast("int64").to_pylist() == episode.times_ns.tolist()
        assert table.column(f"{entity}:EncodedSegmentationImage:media_type").to_pylist() == [["image/png"]] * episode.count
        blobs = [bytes(cell[0]) for cell in table.column(f"{entity}:EncodedSegmentationImage:blob").to_pylist()]
        decoded = np.stack([decode_segmentation_png(blob) for blob in blobs])
        assert decoded.shape == ids.shape
        np.testing.assert_array_equal(decoded, ids)
        assert set(np.unique(decoded)) == {0, 1, 2}


def test_annotation_context_names_and_colours_the_classes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug: hover shows bare numbers (no labels), the background draws as an opaque colour over the video, or a camera
    lacks the context, so its classes take the viewer's random colours."""
    from dataforge.datasets.form_hoi_layers import MASK_CLASSES

    rrd, _, expected = write_synthetic_layer(tmp_path, monkeypatch)
    store = read_back(rrd)
    for entity in expected:
        table = store.reader(index=None, contents=entity).to_arrow_table()
        ((cell,),) = table.column(f"{entity}:AnnotationContext:context").to_pylist()
        infos = {row["class_id"]: row["class_description"]["info"] for row in cell}
        assert {class_id: info["label"] for class_id, info in infos.items()} == {0: "background", 1: "human", 2: "object"}
        assert infos[0]["color"] & 0xFF == 0  # alpha 0: the background is transparent
        for kind, (class_id, (r, g, b)) in MASK_CLASSES.items():
            assert infos[class_id]["color"] == (r << 24) | (g << 16) | (b << 8) | 0xFF, kind


def test_colour_masks_tab_draws_the_segmentation_entity() -> None:
    """Bug: the masks tab misses the class-id mask, another tab or the 3D view draws it, or the projected object mesh
    covers the object mask."""
    import rerun.blueprint as rrb

    from dataforge import schema
    from dataforge.datasets.form_hoi import FormHoiConfig

    objects_root = "/world/gt/objects"

    def views_in(item: object, tab: str | None, found: dict[str | None, list[object]]) -> None:
        name = getattr(item, "name", None)
        if isinstance(item, rrb.Horizontal) and isinstance(name, str):
            tab = name
        if isinstance(item, (rrb.Spatial2DView, rrb.Spatial3DView)):
            found.setdefault(tab, []).append(item)
        for child in getattr(item, "contents", None) or []:
            if not isinstance(child, str):
                views_in(child, tab, found)

    blueprint = FormHoiConfig().setup().default_blueprint()
    found: dict[str | None, list[object]] = {}
    views_in(blueprint.root_container, None, found)
    masks_tab = found.pop("Colour + masks")
    assert len(masks_tab) == 4
    for rig, view in enumerate(masks_tab):
        rules: list[str] = list(view.contents)  # pyrefly: ignore[missing-attribute]
        assert "+ /world/**" in rules and f"- {objects_root}/**" in rules
        assert not any(rule.startswith("-") and schema.segmentation_path(rig, 0).startswith(rule[2:].removesuffix("/**")) for rule in rules), rules
    for views in found.values():
        for view in views:
            rules = list(view.contents)  # pyrefly: ignore[missing-attribute]
            assert f"- {objects_root}/**" not in rules
            if "+ /world/**" in rules:
                hiding = [{f"- {schema.segmentation_path(rig, 0)}/**", f"- {schema.cam_path(rig, 0)}/**"} & set(rules) for rig in range(4)]
                assert all(hiding), rules
    assert found


def test_mask_hdf5_shape_rejects_missing_attributes_and_swapped_axes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P1-15: missing width/height properties or equal-area swapped (h, w) mask axes must be rejected."""
    import rerun as rr
    import rerun.chunk as rrc

    from dataforge.datasets import form_hoi_layers

    class FakeReader:
        def __init__(self, chunks: list[rrc.Chunk]) -> None:
            self._chunks = chunks

        def stream(self, **kwargs: object) -> "FakeReader":
            return self

        def filter(self, **kwargs: object) -> "FakeReader":
            return self

        def to_chunks(self) -> list[rrc.Chunk]:
            return self._chunks

    # Missing width/height properties rejected.
    monkeypatch.setattr(form_hoi_layers, "Hdf5Reader", lambda path: FakeReader([]))
    with pytest.raises(ValueError, match="missing width/height"):
        form_hoi_layers._check_mask_hdf5_shape(tmp_path / "m.h5", (1536, 1152))

    # Swapped (1152, 1536) equal-area dimensions rejected.
    swapped = rrc.Chunk.from_columns(
        "/mask/__hdf5_properties",
        indexes=[],
        columns=rr.AnyValues.columns(width=pa.array([[1152]]), height=pa.array([[1536]])),
    )
    monkeypatch.setattr(form_hoi_layers, "Hdf5Reader", lambda path: FakeReader([swapped]))
    with pytest.raises(ValueError, match="disagree with camera"):
        form_hoi_layers._check_mask_hdf5_shape(tmp_path / "m.h5", (1536, 1152))


@pytest.mark.integration
def test_probe_mask_frames_are_the_layers_frames(tmp_path: Path) -> None:
    """Bug: the measurement reader reads the HDF5 properties as a frame, or the layer's class ids differ from the source
    masks it combines, so the alignment numbers measure the bodies against another mask than the one drawn."""
    if not FORM_HOI_PROBE.is_dir():
        pytest.skip(f"probe episode {FORM_HOI_PROBE} is absent")
    import dataclasses

    import rerun as rr
    from simplecv.segmentation_media import decode_segmentation_png

    from dataforge.datasets import form_hoi_layers as fl
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(FORM_HOI_PROBE)
    camera = episode.cameras[1]
    size = (camera.width, camera.height)
    human = list(fl.mask_frames(episode.human_mask_path(camera.view), size))
    obj = list(fl.mask_frames(episode.object_mask_path(camera.view), size))
    assert len(human) == len(obj) == episode.count and human[0].shape == (camera.height, camera.width) and human[0].dtype == bool
    rrd: Path = tmp_path / "masks.rrd"
    with rr.RecordingStream("dataforge", recording_id="probe") as recording:
        recording.save(rrd)
        assert fl.write_masks_layer(recording, dataclasses.replace(episode, cameras=(camera,))) == episode.count
    entity: str = fl.masks_entity(camera)
    table = read_back(rrd).reader(index="frame_index", contents=entity).to_arrow_table()
    blobs = table.column(f"{entity}:EncodedSegmentationImage:blob").to_pylist()
    for frame in (0, episode.count // 2, episode.count - 1):
        np.testing.assert_array_equal(decode_segmentation_png(bytes(blobs[frame][0])), fl.class_ids(human[frame], obj[frame]))


def test_layer_masks_sits_at_each_cameras_segmentation_entity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug: the class ids land beneath the segmentation entity (a second path beside the one the blueprint and the other
    datasets use), or the layer's properties keep another layer's name, so the segment table shows two mask layers."""
    from conftest import read_chunks

    from dataforge import paths, schema
    from dataforge.datasets.form_hoi import FormHoiConfig

    rrd, episode, expected = write_synthetic_layer(tmp_path, monkeypatch)
    assert set(expected) == {schema.segmentation_path(cam.rig, 0) for cam in episode.cameras}
    assert paths.MASKS_LAYER in FormHoiConfig().setup().layers
    properties = {chunk.entity_path for chunk in read_chunks(rrd) if chunk.entity_path.startswith("/__properties/")}
    assert properties == {f"/__properties/{paths.MASKS_LAYER}"}
