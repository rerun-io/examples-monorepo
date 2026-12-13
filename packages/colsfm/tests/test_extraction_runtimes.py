"""Extraction holds one engine runtime at a time: a rig with several image sizes must not keep every context alive."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

import numpy as np
import pytest
import torch
from mapping_helpers import FixedFrames
from torch import Tensor

from colsfm.catalog import CatalogCameraModel, frames_meta_document
from colsfm.database import create_database, read_keypoints
from colsfm.frames_meta import FRAMES_META_NAME, read_frames_meta

pytest.importorskip("tensorrt", reason="colsfm.features_native imports tensorrt at module scope")
pytest.importorskip("cuda.bindings.runtime", reason="colsfm.features_native allocates through cuda-python")

from colsfm.features_native import ExtractionGroup, ImageTask, image_tasks, run_native_extraction  # noqa: E402
from colsfm.features_raco import RACO_MODEL  # noqa: E402

NUM_KEYPOINTS: int = 3


class _CountingRuntime:
    """A fake engine runtime that records how many instances are open at once; only ``close()`` releases one."""

    alive: int = 0
    most_alive: int = 0
    opened: list[Path] = []

    def __init__(self, path: Path, width: int, height: int) -> None:
        type(self).alive += 1
        type(self).most_alive = max(type(self).most_alive, type(self).alive)
        type(self).opened.append(path)
        self.max_input_shapes: dict[str, tuple[int, ...]] = {"image": (8, 3, height, width)}

    def close(self) -> None:
        type(self).alive -= 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __call__(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        batch: int = int(inputs["image"].shape[0])
        return {
            "keypoints": torch.zeros((batch, NUM_KEYPOINTS, 2)),
            "descriptors": torch.zeros((batch, NUM_KEYPOINTS, 128)),
            "scores": torch.ones((batch, NUM_KEYPOINTS)),
        }


def test_each_size_group_runs_on_its_own_runtime_and_releases_it_before_the_next(tmp_path: Path) -> None:
    k_matrix = np.asarray([[32.0, 0.0, 31.5], [0.0, 32.0, 23.5], [0.0, 0.0, 1.0]])
    shapes: list[tuple[str, int, int]] = [("wide", 64, 32), ("tall", 32, 64), ("square", 64, 64)]
    cameras: list[CatalogCameraModel] = [
        CatalogCameraModel(
            entity=f"/world/rig_00/cam_0{index}",
            name=name,
            rig_T_cam=np.eye(4),
            k_matrix=k_matrix,
            width=width,
            height=height,
            projection="PINHOLE",
            distortion=(),
        )
        for index, (name, width, height) in enumerate(shapes)
    ]
    document = frames_meta_document(cameras, [{name: (1_000, np.eye(4)) for name, _, _ in shapes}], ())
    (tmp_path / FRAMES_META_NAME).write_text(json.dumps(document))
    database_path: Path = tmp_path / "groups.db"
    create_database(database_path, read_frames_meta(tmp_path / FRAMES_META_NAME))
    tasks: list[ImageTask] = image_tasks(database_path, [f"{name}/1000" for name, _, _ in shapes])
    groups: list[ExtractionGroup] = [
        ExtractionGroup(
            engine_path=tmp_path / f"{task.name.split('/')[0]}.engine", tasks=[task], network_height=task.image_height, network_width=task.image_width
        )
        for task in tasks
    ]
    sizes: dict[str, tuple[int, int]] = {task.name: (task.image_width, task.image_height) for task in tasks}
    _CountingRuntime.alive, _CountingRuntime.most_alive, _CountingRuntime.opened = 0, 0, []

    run_native_extraction(
        database_path,
        groups,
        RACO_MODEL,
        FixedFrames(sizes, random=False),
        min_score=0.0,
        max_num_features=0,
        batch_size=8,
        open_runtime=lambda path: _CountingRuntime(path, *sizes[f"{path.stem}/1000"]),
    )

    assert _CountingRuntime.opened == [group.engine_path for group in groups]
    assert _CountingRuntime.most_alive == 1
    assert _CountingRuntime.alive == 0
    assert all(read_keypoints(database_path, task.image_id).shape == (NUM_KEYPOINTS, 2) for task in tasks)


def test_a_lower_pixel_budget_lowers_each_cube_face_engine_batch_and_the_default_is_unchanged() -> None:
    from colsfm.features_raco import ALIKED_IMAGE_BINDING, raco_dynamic_profile, select_raco_engine

    assert [select_raco_engine(size, "dynamic").maximum_batch_size for size in ((800, 800), (480, 800))] == [7, 8]
    assert [select_raco_engine(size, "dynamic", 1_920_000).maximum_batch_size for size in ((800, 800), (480, 800), (800, 480))] == [3, 5, 5]
    engine = select_raco_engine((800, 800), "dynamic", 1_920_000)
    assert raco_dynamic_profile((800, 800), engine.maximum_batch_size)[ALIKED_IMAGE_BINDING][2] == (3, 3, 800, 800)
    assert raco_dynamic_profile((800, 800)) == raco_dynamic_profile((800, 800), 7)


@pytest.mark.parametrize(("skip", "resident"), [(True, False), (False, False), (False, True)])
def test_prefetched_batches_preserve_order_and_copy_reused_bindings(tmp_path: Path, skip: bool, resident: bool) -> None:
    import pycolmap

    from colsfm.database import read_descriptors_from_database
    from colsfm.feature_cache import ResidentFeatureCache

    class ReusingRuntime(_CountingRuntime):
        def __init__(self, path: Path) -> None:
            super().__init__(path, 32, 32)
            self.outputs = super().__call__({"image": torch.zeros((1, 3, 32, 32))})
            self.calls: int = 0

        def __call__(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
            self.calls += 1
            self.outputs["keypoints"].fill_(self.calls / 16)
            self.outputs["descriptors"].fill_(self.calls)
            return self.outputs

    tasks = [ImageTask(i, str(i), 32, 32) for i in range(1, 9)]
    database_path: Path = tmp_path / "ordered.db"
    with pycolmap.Database.open(database_path) as database:
        camera = pycolmap.Camera.create_from_model_name(1, "PINHOLE", 20.0, 32, 32)
        database.write_camera(camera, use_camera_id=True)
        for task in tasks:
            database.write_image(pycolmap.Image(name=task.name, camera_id=1, image_id=task.image_id), use_image_id=True)
    cache = ResidentFeatureCache() if resident else None
    run_native_extraction(
        database_path,
        [ExtractionGroup(tmp_path / "fake", tasks)],
        RACO_MODEL,
        FixedFrames({task.name: (32, 32) for task in tasks}, random=False),
        min_score=0.0,
        max_num_features=2,
        batch_size=1,
        open_runtime=ReusingRuntime,
        skip_descriptor_db_write=skip,
        feature_cache=cache,
    )
    with pycolmap.Database.open(database_path) as database:
        for task in tasks:
            np.testing.assert_array_equal(database.read_keypoints(task.image_id), np.full((2, 2), 15.5 + task.image_id))
            assert database.exists_descriptors(task.image_id) == (not skip and not resident)
            if cache is not None:
                item = cache.images[task.image_id]
                torch.testing.assert_close(item.descriptors_fp16, torch.full((2, 128), task.image_id, dtype=torch.float16))
    if not skip and not resident:
        assert read_descriptors_from_database(database_path, [1])[1][0, 0] == 1


def test_raco_precision_and_descriptor_constraints(tmp_path: Path) -> None:
    from colsfm.run_config import PipelineOptions

    with pytest.raises(ValueError, match="loop"):
        PipelineOptions(tmp_path, tmp_path, skip_descriptor_db_write=True)
    with pytest.raises(ValueError, match="flexglue"):
        PipelineOptions(tmp_path, tmp_path, skip_descriptor_db_write=True, loop_closure=False, matching_backend="raco")
    with pytest.raises(ValueError, match="tensorrt"):
        PipelineOptions(tmp_path, tmp_path, raco_precision="fp16", inference_runtime="onnxruntime")


def test_large_pixel_budget_allows_sixteen_only_when_explicit() -> None:
    from colsfm.features_raco import dynamic_batch_ceiling

    assert dynamic_batch_ceiling((800, 800), 10_240_000) == 16
    assert dynamic_batch_ceiling((256, 256)) == 8
