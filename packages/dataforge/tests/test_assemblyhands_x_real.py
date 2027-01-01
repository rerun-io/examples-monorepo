"""AssemblyHands-X on the real release, beside Assembly101's converted small tree: the clock, the hands and the lens."""

import os
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pytest
import rerun.chunk as rrc
from conftest import column_rows, raw_asset, read_back
from numpy import ndarray
from simplecv.catalog_calibration import read_camera_models_from_store
from simplecv.data.skeleton.coco_133 import LEFT_HAND_IDX, RIGHT_HAND_IDX

from dataforge import paths, projections, schema
from dataforge.datasets import assemblyhands_x_layers as ahx
from dataforge.datasets.assemblyhands_x import AssemblyhandsXConfig
from dataforge.datasets.assemblyhands_x_source import LABEL_DIR
from dataforge.smplx_body import V1_1_NEUTRAL

LABEL_ROOT: Path = Path(os.environ.get("DATAFORGE_ASSEMBLYHANDS_X_ROOT", str(paths.raw_root() / "assemblyhands-x")))
MODEL_ROOT: Path = Path(os.environ.get("DATAFORGE_MAMMA_MODEL_ROOT", str(paths.raw_root() / "mamma-body-models")))
PARENT_TREE: Path = Path(os.environ.get("DATAFORGE_ASSEMBLY101_TREE", "/mnt/nas/ssd-8tb/datasets/dataforge-small/assembly101"))
KEY: str = "nusar-2021_action_both_9081-c11b_9081_user_id_2021-02-12_161433"
"""The smallest small-tier sequence. Its first frame id is odd (505), and its exo clock and Assembly101's pose rows agree
over the whole sequence (lag 0), so the two hand labels can be compared at one frame index."""
RECORDING: str = f"assembly101__{KEY}"
DERIVED_SLOTS: tuple[int, int] = (92, 113)
"""Assembly101's thumb bases are wrist-CMC midpoints, not measured joints."""
HAND_SLOTS: ndarray = np.setdiff1d(np.concatenate([LEFT_HAND_IDX, RIGHT_HAND_IDX]), DERIVED_SLOTS)


@pytest.fixture(scope="module")
def layers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Path]]:
    """The sequence converted from its label file, the model and the parent's base; the parent's own layers beside it."""
    raw_asset("AssemblyHands-X labels (dataforge-download assemblyhands-x)", LABEL_ROOT / LABEL_DIR / f"{KEY}.npz")
    raw_asset("SMPL-X v1.1 neutral (dataforge-download assemblyhands-x)", V1_1_NEUTRAL.local(MODEL_ROOT))
    for layer in (paths.BASE_LAYER, paths.HAND_POSE_LAYER):
        raw_asset("Assembly101 converted layer (dataforge-convert assembly101)", PARENT_TREE / layer / f"{RECORDING}.rrd")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path_factory.mktemp("ahx") / "assemblyhands-x"))
        dataset = AssemblyhandsXConfig(root=LABEL_ROOT, model_root=MODEL_ROOT, parent_root=PARENT_TREE, sequences=(KEY,)).setup()
        ((identity, source),) = dataset.selected()
        dataset.convert(identity, source, force=False)
        yield dataset.targets(identity)


def keypoints(rrd: Path, entity: str, dimension: int) -> tuple[ndarray, ndarray]:
    """``(frame_index [t], positions [t, 133, d])`` of one COCO-133 entity, in frame order."""
    column: str = f"{entity}:Points{dimension}D:positions"
    chunks: list[rrc.Chunk] = rrc.RrdReader(rrd).stream().filter(content=entity, is_static=False).to_chunks()
    table: pa.Table = rrc.ChunkStore.from_chunks(chunks).reader(index=schema.FRAME_INDEX).to_arrow_table().sort_by(schema.FRAME_INDEX)
    table = table.select([schema.FRAME_INDEX, column]).drop_null()
    positions: ndarray = table[column].combine_chunks().flatten().flatten().to_numpy().reshape(-1, 133, dimension)
    return table[schema.FRAME_INDEX].to_numpy(), positions


@pytest.mark.integration
def test_every_shipped_value_sits_at_its_own_frame_id(layers: dict[str, Path]) -> None:
    path: str = schema.person_body_path(ahx.PERSON, "smplx")
    store: rrc.ChunkStore = read_back(layers[paths.BODY_POSE_LAYER])
    with np.load(LABEL_ROOT / LABEL_DIR / f"{KEY}.npz", allow_pickle=False) as shipped:
        ids: list[int] = [int(frame) for frame in shipped["frame_ids"]]
        assert ids[0] == 505  # odd: the row number is no frame index
        for name in ("transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose"):
            rows: pa.Table = column_rows(store, f"{path}:{name}")
            assert rows[f"{path}:{name}"].combine_chunks().flatten().flatten().to_numpy().tobytes() == shipped[name].tobytes(), name
            np.testing.assert_array_equal(rows[schema.TIMELINE].cast(pa.int64()).to_numpy(), np.rint(np.array(ids) / 60 * 1e9).astype(np.int64))
    frames, points = keypoints(layers[paths.BODY_POSE_LAYER], schema.person_coco133_xyz_path(ahx.PERSON), 3)
    assert frames.tolist() == ids
    assert np.isfinite(points).all()


@pytest.mark.golden
def test_the_hands_agree_with_assembly101s_own_at_the_same_frame(layers: dict[str, Path]) -> None:
    """Assembly101's landmarks3D are an independent estimate. The distance is least at equal frame indices, and the row
    number (or 2 x row) as the frame index is off by the whole 505-frame start."""
    frames, ours = keypoints(layers[paths.BODY_POSE_LAYER], schema.person_coco133_xyz_path(ahx.PERSON), 3)
    parent_frames, theirs = keypoints(layers[paths.HAND_POSE_LAYER], schema.coco133_xyz_path(), 3)
    track: ndarray = np.full((max(parent_frames.max(), frames.max()) + 30, len(HAND_SLOTS), 3), np.nan)
    track[parent_frames] = theirs[:, HAND_SLOTS]

    def median_mm(at: ndarray) -> float:
        return float(np.nanmedian(np.linalg.norm(ours[:, HAND_SLOTS] - track[at], axis=-1)) * 1000)

    distances: dict[int, float] = {shift: median_mm(frames + shift) for shift in range(-12, 13, 2)}
    by_row: float = median_mm(2 * np.arange(len(frames)))
    print(f"\nmedian hand distance, mm, by frame shift: { {shift: round(value, 2) for shift, value in distances.items()} }; 2 x row: {by_row:.1f}")
    assert abs(min(distances, key=lambda shift: distances[shift])) <= 2
    assert distances[0] < 25 and by_row > 2 * distances[0]


@pytest.mark.golden
def test_the_lens_puts_assembly101s_3d_hands_on_its_shipped_2d(layers: dict[str, Path]) -> None:
    """The release ships each hand joint in 3D and in every camera's pixels: our cameras must join the two."""
    frames, points = keypoints(layers[paths.HAND_POSE_LAYER], schema.coco133_xyz_path(), 3)
    for rig, camera in enumerate(ahx.exo_cameras(layers[paths.BASE_LAYER])):
        pixel_frames, shipped = keypoints(layers[paths.HAND_POSE_LAYER], schema.coco133_uv_path(rig, 0), 2)
        np.testing.assert_array_equal(pixel_frames, frames)
        projected: ndarray = projections.project_points(camera, points)
        errors: ndarray = np.linalg.norm(projected - shipped, axis=-1)[:, HAND_SLOTS]
        errors = errors[np.isfinite(errors)]
        assert len(errors) > 1000, ahx.EXO_SERIALS[rig]
        assert np.median(errors) < 0.01 and np.percentile(errors, 99) < 0.1, (ahx.EXO_SERIALS[rig], np.percentile(errors, [50, 99, 100]))


@pytest.mark.golden
def test_the_projected_keypoints_are_the_3d_ones_through_opencvs_lens(layers: dict[str, Path]) -> None:
    frames, points = keypoints(layers[paths.BODY_POSE_LAYER], schema.person_coco133_xyz_path(ahx.PERSON), 3)
    nodes: list[str] = [schema.cam_path(rig, 0) for rig in range(8)]
    models = read_camera_models_from_store(rrc.RrdReader(layers[paths.BASE_LAYER]).store(), nodes, "base")
    for rig, node in enumerate(nodes):
        pixel_frames, pixels = keypoints(layers[paths.PROJECTIONS_LAYER], schema.person_projection_path(rig, 0, ahx.PERSON), 2)
        np.testing.assert_array_equal(pixel_frames, frames)
        pinhole, distortion = models[node].pinhole, models[node].distortion
        assert distortion is not None
        cam_T_world: ndarray = pinhole.extrinsics.cam_T_world
        expected, _ = cv2.projectPoints(
            points.reshape(-1, 1, 3).astype(np.float64), cam_T_world[:3, :3], cam_T_world[:3, 3], pinhole.intrinsics.k_matrix, distortion.coefficients[:8]
        )
        seen: ndarray = np.isfinite(pixels).all(axis=-1)
        assert seen.mean() > 0.1, ahx.EXO_SERIALS[rig]
        assert np.abs(expected.reshape(pixels.shape)[seen] - pixels[seen]).max() < 1e-3, ahx.EXO_SERIALS[rig]
