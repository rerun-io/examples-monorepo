"""Exercise the combined writer with an in-memory catalog and deterministic camera inputs."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pyarrow as pa
import pytest
import torch
from arkitscenes_download.paths import NORMALS_MOGE, TIMELINE
from jaxtyping import Float32, UInt8
from torch import Tensor

pytest.importorskip("rerun.catalog", reason="requires Rerun catalog")
pytest.importorskip("torchcodec", reason="requires the packet decoder")
pytest.importorskip("open3d", reason="requires the raycaster")

from datafusion import SessionContext
from monopriors.models.moge_v2 import MoGeV2NormalOutput, MoGeV2TrtPredictor
from rerun.catalog import DatasetEntry, DatasetSelection
from rerun.chunk import RrdReader
from simplecv.catalog_video_reader import ChunkedVideoDecoder, StreamIndex

from gauss_surf.apis import moge_normals as wide
from gauss_surf.apis import ultrawide_signals as uw
from gauss_surf.catalog import SegmentReader, TimedeltaNs
from gauss_surf.render_io import decode_rgb_image


def test_prep_writes_all_layers_from_one_selection_without_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gauss_surf.apis.prep_segment import Config, prepare_segment

    times: TimedeltaNs = np.array([23], dtype="timedelta64[ns]")
    intrinsics: list[float] = [250.0, 0.0, 0.0, 0.0, 250.0, 0.0, 320.0, 240.0, 1.0]
    table: pa.Table = pa.table(
        {
            TIMELINE: times,
            wide.WIDE_INTRINSICS_COLUMN: [[intrinsics]],
            wide.WIDE_RESOLUTION_COLUMN: [[[640, 480]]],
            uw.UW_K_COLUMN: [[intrinsics]],
            uw.UW_RESOLUTION_COLUMN: [[[640, 480]]],
            uw.DISTORTION_MODEL_COLUMN: [["brown_conrady"]],
            uw.DISTORTION_COEFFICIENTS_COLUMN: [[[0.0] * 14]],
            uw.DISTORTION_CENTER_COLUMN: [[320.0, 240.0]],
            uw.DISTORTION_REFERENCE_COLUMN: [[640, 480]],
            uw.ULTRAWIDE_TRANSLATION_COLUMN: [[[0.0] * 3]],
            uw.ULTRAWIDE_QUATERNION_COLUMN: [[[0.0, 0.0, 0.0, 1.0]]],
            uw.RIG_TRANSLATION_COLUMN: [[[0.0] * 3]],
            uw.RIG_QUATERNION_COLUMN: [[[0.0, 0.0, 0.0, 1.0]]],
            uw.MESH_VERTICES_COLUMN: pa.array([[[-5, -5, 2], [5, -5, 2], [0, 5, 2]]], type=pa.list_(pa.list_(pa.float32(), 3))),
            uw.MESH_TRIANGLES_COLUMN: pa.array([[[0, 1, 2]]], type=pa.list_(pa.list_(pa.uint32(), 3))),
        }
    )
    view: MagicMock = MagicMock(spec=DatasetSelection)
    view.arrow_schema = MagicMock(return_value=table.schema)
    view.filter_contents = MagicMock(return_value=view)
    view.reader = MagicMock(return_value=SessionContext().from_arrow(table))
    dataset: MagicMock = MagicMock(spec=DatasetEntry)
    dataset.filter_segments = MagicMock(return_value=view)
    reader: SegmentReader = SegmentReader.bind(
        dataset,
        {
            "rerun_segment_id": "fixture",
            "rerun_layer_names": ["base", "promptda"],
            "property:capture:orientation_quarter_turns_ccw": [0],
        },
    )
    index: StreamIndex = StreamIndex(entity="/video", times=times, keyframes=np.ones(1, dtype=bool), codec="h264")
    monkeypatch.setattr("gauss_surf.catalog.read_video_index", MagicMock(return_value=(index,)))
    frames: UInt8[Tensor, "1 480 640 3"] = torch.full((1, 480, 640, 3), 70, dtype=torch.uint8)
    decode: MagicMock = MagicMock(return_value=frames.movedim(-1, 1).contiguous())
    monkeypatch.setattr(ChunkedVideoDecoder, "get_frames_at", decode)
    prefetch: MagicMock = MagicMock()
    monkeypatch.setattr("gauss_surf.catalog.PrefetchedChunks", prefetch)

    def predict(rgb: UInt8[Tensor, "b h w 3"]) -> MoGeV2NormalOutput:
        normals: Float32[Tensor, "b h w 3"] = torch.zeros_like(rgb, dtype=torch.float32)
        normals[..., 2] = -1.0
        return MoGeV2NormalOutput(normals, torch.ones_like(normals[..., 0]))

    predictor: MagicMock = MagicMock(spec=MoGeV2TrtPredictor)
    predictor.predict_normals = MagicMock(side_effect=predict)
    paths: dict[str, Path] = prepare_segment(Config("fixture", output_dir=tmp_path, min_chosen=1), reader, predictor, device=torch.device("cpu"))

    assert set(paths) == {"frame_selection", "moge_normals", "ultrawide_depth", "ultrawide_normals"}
    dataset.register.assert_not_called()
    assert decode.call_count == 2
    prefetch.assert_not_called()
    assert [tuple(call.args[0].shape) for call in predictor.predict_normals.call_args_list] == [(1, 756, 1008, 3), (1, 480, 640, 3)]
    images: set[str] = set()
    for path in paths.values():
        for chunk in RrdReader(path).stream():
            batch: pa.RecordBatch = chunk.to_record_batch()
            np.testing.assert_array_equal(batch[TIMELINE].to_numpy(), times)
            if "EncodedImage:blob" in batch.schema.names:
                images.add(str(chunk.entity_path))
                if str(chunk.entity_path).endswith("/normals"):
                    assert batch["EncodedImage:media_type"].to_pylist() == [["image/png"]]
                    blob: bytes = batch["EncodedImage:blob"][0].values[0].values.to_numpy().tobytes()
                    np.testing.assert_array_equal(decode_rgb_image(blob)[0, 0], [128, 128, 255])
            if "EncodedDepthImage:blob" in batch.schema.names:
                images.add(str(chunk.entity_path))
                assert batch["EncodedDepthImage:meter"].to_pylist() == [[1000.0]]
    assert images == {f"/{name}" for name in (NORMALS_MOGE, uw.RGB_ULTRAWIDE_RECT, uw.DEPTH_ULTRAWIDE_RECT, uw.NORMALS_ULTRAWIDE_RECT)}
