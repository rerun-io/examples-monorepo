from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import rerun as rr
from PIL import Image
from simplecv.rerun_log_utils import RerunTyroConfig

pytest.importorskip("memor", reason="Memor is installed only in monoprior environments")

from test_memor_backend import CONFIG, predictor  # noqa: E402, F401

from monopriors.apis.memor_streaming import MemorStreamingConfig, run_memor_streaming  # noqa: E402
from monopriors.models.multiview.multiview_predictor import MemorBackend, MultiviewPredictor  # noqa: E402


def test_streaming_demo(tmp_path: Path, predictor: MultiviewPredictor) -> None:  # noqa: F811
    for index in reversed(range(6)):
        Image.new("RGB", (64, 32), (40 * index, 100, 200)).save(tmp_path / f"{index}.png")
    output: Path = tmp_path / "stream.rrd"
    config = MemorStreamingConfig(
        image_dir=tmp_path,
        initial_chunk=2,
        stream_chunk=2,
        max_frames=5,
        predictor_config=CONFIG,
        rr_config=RerunTyroConfig(headless=True, save=output),
    )
    backend = predictor.backend
    assert isinstance(backend, MemorBackend)
    try:
        with patch.object(backend, "extend_and_decode", wraps=backend.extend_and_decode) as extend:
            assert run_memor_streaming(config, backend=backend) == 5
            assert [len(call.args[1]) for call in extend.call_args_list] == [2, 1]
        config.rr_config.rec_stream.flush()
    finally:
        rr.disconnect()
    assert output.stat().st_size > 0
    frames: dict[str, list[int]] = {"camera": [], "image": [], "rgb": [], "depth": []}
    for chunk in rr.chunk.RrdReader(output).stream():
        batch = chunk.to_record_batch()
        if "frame_index" not in batch.schema.names:
            continue
        entity: str = str(chunk.entity_path).split("/")[-1]
        for row, index in enumerate(batch["frame_index"].to_pylist()):
            frames[entity].append(index)
            if entity == "camera":
                assert batch["Transform3D:translation"][row].as_py() == [[-index, 0, 0]]
            elif entity == "image":
                assert batch["Pinhole:resolution"][row].as_py() == [[512, 256]]
            elif entity == "rgb":
                assert batch["Image:buffer"][row].values[0].values[:3].to_pylist() == [40 * index, 100, 200]
            elif entity == "depth":
                pixels = batch["DepthImage:buffer"][row].values[0].values
                assert np.all(pixels.to_numpy().view(np.float32) == 2.0)
                assert batch["DepthImage:meter"][row].as_py() == [1.0]
    for indices in frames.values():
        assert sorted(indices) == list(range(5))
