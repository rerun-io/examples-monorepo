"""AssemblyHands-X layers from synthetic labels: bit-exact parameters on the exo clock, the mesh rows, the lens, the layouts."""

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
from conftest import column_rows, content_rules, read_back, read_chunks, recording_properties, static_values
from numpy import ndarray
from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Intrinsics, PinholeParameters
from test_assemblyhands_x import label_arrays, write_labels

from dataforge import blueprints, paths, schema, writing
from dataforge.datasets import assemblyhands_x as ahx_dataset
from dataforge.datasets import assemblyhands_x_layers as ahx
from dataforge.datasets.assemblyhands_x import SOMA_PATH, AssemblyhandsXConfig
from dataforge.datasets.assemblyhands_x_body import PosedBody
from dataforge.datasets.assemblyhands_x_source import LABEL_DIR
from dataforge.logging_toolkit import log_camera_node
from dataforge.writing import blueprint_views

if TYPE_CHECKING:
    from dataforge.datasets.assemblyhands_x import AssemblyhandsXDataset
    from dataforge.identity import SequenceIdentity

SEQUENCE: str = AssemblyhandsXConfig().smoke_segments[1]
ROWS: int = 8
FIRST: int = 263
PERSON: str = "/world/gt/people/person_00"
K: ndarray = np.array([[832.0, 0.0, 638.0], [0.0, 831.0, 348.0], [0.0, 0.0, 1.0]])
LENS: tuple[float, ...] = (-0.1265, 0.1193, 0.0002, 0.0005, -0.0196)
"""Camera C10118's shipped Brown-Conrady coefficients (k1, k2, p1, p2, k3): the polynomial folds back from 64 degrees off axis."""


def world_T_cam(rig: int) -> ndarray:
    """A camera 2 m from the origin, looking at it, each rig at its own angle."""
    transform: ndarray = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.2 * rig, 0.1]))[0]
    transform[:3, 3] = transform[:3, :3] @ [0.0, 0.0, -2.0]
    return transform


def write_parent_base(path: Path, recording_id: str, serials: tuple[str, ...] = ahx.EXO_SERIALS) -> None:
    """The parent's calibration as its base layer states it: 8 distorted exo cameras."""
    with writing.atomic_recording(path, recording_id=recording_id) as recording:
        for rig, serial in enumerate(serials):
            pose: ndarray = world_T_cam(rig)
            log_camera_node(
                recording,
                rig,
                0,
                PinholeParameters(
                    serial,
                    Extrinsics(world_R_cam=pose[:3, :3], world_t_cam=pose[:3, 3]),
                    Intrinsics.from_k_matrix(camera_conventions="RDF", k_matrix=K, width=1280, height=720),
                    distortion=BrownConradyDistortion(*LENS),
                ),
                name=serial,
                kind="rgb",
                image_plane_distance=0.05,
                camera_model="OpenCV",
            )


def posed_body(rows: int = ROWS) -> PosedBody:
    """A cloud of keypoints that moves with the row; one point stands far off every camera's axis."""
    rng: np.random.Generator = np.random.default_rng(1)
    coco133: ndarray = (rng.uniform(-0.5, 0.5, (133, 3)) + 0.01 * np.arange(rows)[:, None, None]).astype(np.float32)
    mesh_rows: ndarray = np.arange(0, rows, 3)
    return PosedBody(
        coco133=coco133,
        joints=np.zeros((rows, 144, 3), dtype=np.float32),
        mesh_rows=mesh_rows,
        vertices=rng.normal(size=(len(mesh_rows), 10475, 3)).astype(np.float32),
        faces=rng.integers(0, 10475, (20908, 3)).astype(np.uint32),
    )


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> "AssemblyhandsXDataset":
    """One labelled sequence with a parent base; the body model is replaced by ``posed_body``."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "tier/assemblyhands-x"))
    write_labels(tmp_path / "raw" / LABEL_DIR / f"{SEQUENCE}.npz", label_arrays(ROWS, FIRST))
    write_parent_base(tmp_path / f"tier/assembly101/base/assembly101__{SEQUENCE}.rrd", f"assembly101__{SEQUENCE}")
    monkeypatch.setattr(ahx_dataset, "pose_body", lambda labels, model_root: posed_body(len(labels.frames)))
    return AssemblyhandsXConfig(root=tmp_path / "raw").setup()  # pyrefly: ignore[bad-return]


def converted(dataset: "AssemblyhandsXDataset") -> tuple["SequenceIdentity", dict[str, Path]]:
    ((identity, source),) = dataset.selected()
    dataset.convert(identity, source, force=False)
    return identity, dataset.targets(identity)


def vectors(rrd: Path, column: str, width: int) -> ndarray:
    """One vector component's rows in time order."""
    values: pa.ChunkedArray = column_rows(read_back(rrd), column)[column]
    return values.combine_chunks().flatten().flatten().to_numpy().reshape(-1, width)


def test_convert_writes_our_three_layers_beside_an_untouched_parent(dataset: "AssemblyhandsXDataset") -> None:
    base: Path = dataset.targets(dataset.selected()[0][0])["base"]
    before: bytes = base.read_bytes()
    identity, targets = converted(dataset)
    written: list[str] = sorted(path.relative_to(paths.output_root()).parts[0] for path in paths.output_root().rglob("*.rrd"))
    assert written == sorted([paths.BODY_POSE_LAYER, paths.BODY_MESH_LAYER, paths.PROJECTIONS_LAYER])
    assert base.read_bytes() == before
    assert not targets[ahx.SOMA_LAYER].exists()  # the GPU step's
    for layer in written:
        chunks = read_chunks(targets[layer])
        assert "/" not in {chunk.entity_path for chunk in chunks}  # the root's axes and classes are the parent's
        properties: set[str] = {chunk.entity_path for chunk in chunks if chunk.entity_path.startswith("/__properties")}
        assert properties == {f"/__properties/{layer}", f"/__properties/run_{layer}"}
        assert identity.recording_id == f"assembly101__{SEQUENCE}"


def test_the_shipped_parameters_come_back_bit_for_bit_at_the_frame_ids(dataset: "AssemblyhandsXDataset") -> None:
    arrays = label_arrays(ROWS, FIRST)
    _, targets = converted(dataset)
    layer: Path = targets[paths.BODY_POSE_LAYER]
    path: str = f"{PERSON}/body/smplx"
    for name in ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "transl"):
        shipped: ndarray = arrays[name].reshape(ROWS, -1)
        logged: ndarray = vectors(layer, f"{path}:{name}", shipped.shape[1])
        assert logged.dtype == np.float32
        assert logged.tobytes() == shipped.tobytes(), name
    table: pa.Table = read_back(layer).reader(index=schema.FRAME_INDEX, contents=path).to_arrow_table()
    assert sorted(table[schema.FRAME_INDEX].to_pylist()) == [263, 265, 267, 269, 271, 273, 275, 277]
    seconds: ndarray = column_rows(read_back(layer), f"{path}:transl")[schema.TIMELINE].cast(pa.int64()).to_numpy() / 1e9
    np.testing.assert_allclose(seconds, np.arange(263, 279, 2) / 60, atol=1e-9)

    static: dict[str, object] = static_values(read_back(layer), path)
    betas = read_back(layer).reader(index=None, contents=path).to_arrow_table()[f"{path}:betas"].to_pylist()[0]
    assert np.array(betas, dtype=np.float32).tobytes() == arrays["betas"].tobytes()
    assert static["flat_hand_mean"] is False
    assert static["gender"] == "neutral"
    assert "zero" in str(static["unfitted"])  # jaw, eyes and expression are stated, not logged as rows
    assert not [name for name in table.column_names if "jaw" in name or "eye" in name or "expression" in name]


def test_the_person_names_its_source_and_the_joints_the_views_seldom_see(dataset: "AssemblyhandsXDataset") -> None:
    _, targets = converted(dataset)
    store = read_back(targets[paths.BODY_POSE_LAYER])
    person = store.reader(index=None, contents=PERSON).to_arrow_table().to_pylist()[0]
    assert person[f"{PERSON}:seldom_observed_joints"] == [
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot"
    ]  # fmt: skip
    assert "regularised" in person[f"{PERSON}:lower_body"][0]
    properties = recording_properties(store, paths.BODY_POSE_LAYER)
    assert (properties["num_rows"], properties["first_frame"], properties["last_frame"]) == (ROWS, 263, 277)
    assert "exo" in str(properties["clock"])


def test_the_mesh_keeps_every_third_row_at_its_own_frame(dataset: "AssemblyhandsXDataset") -> None:
    _, targets = converted(dataset)
    path: str = f"{PERSON}/body/mesh"
    store = read_back(targets[paths.BODY_MESH_LAYER])
    rows: pa.Table = store.reader(index=schema.FRAME_INDEX, contents=path).to_arrow_table().sort_by(schema.FRAME_INDEX)
    assert rows[schema.FRAME_INDEX].to_pylist() == [263, 269, 275]
    np.testing.assert_array_equal(vectors(targets[paths.BODY_MESH_LAYER], f"{path}:Mesh3D:vertex_positions", 3), posed_body().vertices.reshape(-1, 3))


def test_the_projection_is_the_parents_lens_and_only_in_the_exo_cameras(dataset: "AssemblyhandsXDataset") -> None:
    _, targets = converted(dataset)
    layer: Path = targets[paths.PROJECTIONS_LAYER]
    entities: set[str] = {chunk.entity_path for chunk in read_chunks(layer) if not chunk.entity_path.startswith("/__properties")}
    assert entities == {schema.person_projection_path(rig, 0, 0) for rig in range(8)}
    points: ndarray = posed_body().coco133.astype(np.float64)
    for rig in range(8):
        cam_T_world: ndarray = np.linalg.inv(world_T_cam(rig))
        expected, _ = cv2.projectPoints(points.reshape(-1, 1, 3), cam_T_world[:3, :3], cam_T_world[:3, 3], K, np.array(LENS))
        expected = expected.reshape(-1, 2)
        outside: ndarray = (expected < 0).any(1) | (expected[:, 0] >= 1280) | (expected[:, 1] >= 720)
        logged: ndarray = vectors(layer, f"{schema.person_projection_path(rig, 0, 0)}:Points2D:positions", 2)
        np.testing.assert_array_equal(np.isnan(logged[:, 0]), outside)
        np.testing.assert_allclose(logged[~outside], expected[~outside], atol=2e-3)  # the base holds the calibration as float32


def test_a_point_past_the_lens_fold_does_not_come_back_into_the_image(tmp_path: Path) -> None:
    """At 68 degrees off axis C10118's polynomial has turned over: the raw equations put the point back inside the image."""
    base: Path = tmp_path / "base.rrd"
    write_parent_base(base, "assembly101__fold")
    camera = ahx.exo_cameras(base)[0]
    far: ndarray = np.array([[2.52, 0.0, 1.0]])
    folded, _ = cv2.projectPoints(far, np.zeros(3), np.zeros(3), K, np.array(LENS))
    assert 0 <= folded[0, 0, 0] < 1280 and 0 <= folded[0, 0, 1] < 720
    assert np.isnan(camera.lens.project_cam(far)).all()


def test_a_base_with_other_cameras_is_refused(tmp_path: Path) -> None:
    base: Path = tmp_path / "base.rrd"
    write_parent_base(base, "assembly101__swapped", serials=(*ahx.EXO_SERIALS[1::-1], *ahx.EXO_SERIALS[2:]))
    with pytest.raises(ValueError, match="C10115"):
        ahx.exo_cameras(base)


def scene(layout: rrb.Blueprint) -> rrb.Spatial3DView:
    (view,) = [view for view in blueprint_views(layout) if isinstance(view, rrb.Spatial3DView)]
    return view


def test_the_default_layout_draws_the_smplx_body_and_no_soma_body() -> None:
    layout: rrb.Blueprint = AssemblyhandsXConfig().setup().default_blueprint()
    rules: list[str] = content_rules(scene(layout))
    assert "+ /world/**" in rules and f"- {SOMA_PATH}/**" in rules
    assert f"- {PERSON}/body/mesh/**" not in rules
    assert [view.name for view in blueprint_views(layout)][-8:] == list(ahx.EXO_SERIALS)


def test_the_soma_x_layout_shows_the_soma_body_in_place_of_the_smplx_mesh() -> None:
    dataset = AssemblyhandsXConfig().setup()
    ((name, layout),) = dataset.extra_blueprints()
    assert name == "SOMA-X"
    rules: list[str] = content_rules(scene(layout))
    assert f"- {SOMA_PATH}/**" not in rules
    assert f"- {PERSON}/body/mesh/**" in rules


def test_the_parents_hands_have_their_own_colour_in_3d_and_start_hidden_in_the_exo_panes() -> None:
    layout: rrb.Blueprint = AssemblyhandsXConfig().setup().default_blueprint()
    colours = (scene(layout).visualizer_overrides or {})[schema.coco133_xyz_path()]
    assert isinstance(colours, rr.Points3D)
    exo: list[rrb.View] = blueprint_views(layout)[-8:]
    for rig, view in enumerate(exo):
        assert list(view.visualizer_overrides or {}) == [schema.coco133_uv_path(rig, 0)]


def test_the_card_draws_the_skeleton_and_one_exo_video_and_no_mesh() -> None:
    layout: rrb.Blueprint = AssemblyhandsXConfig().setup().table_blueprint()
    rules: list[str] = content_rules(scene(layout))
    assert {f"- {PERSON}/body/mesh/**", f"- {SOMA_PATH}/**", *blueprints.video_exclusions([(rig, 0) for rig in range(8)])} <= set(rules)
    (pane,) = [view for view in blueprint_views(layout) if isinstance(view, rrb.Spatial2DView)]
    assert pane.name == "C10118"  # the frontal camera


def test_the_table_shows_the_labels_own_fields() -> None:
    fields = AssemblyhandsXConfig().setup().table_fields()
    assert {field.column for field in fields.table} >= {"property:capture:num_frames", "property:body_pose:num_rows"}
