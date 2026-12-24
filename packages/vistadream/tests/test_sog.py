"""The splats' way into the recording: SOG updates in order, each at its own time, and a clean end on Stop or a failure."""

import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch
from gsplat_rust_renderer.sog_decode import DecodedSog, decode, read_sog
from rerun.chunk import RrdReader

from vistadream.ops.gs import sog
from vistadream.ops.gs.basic import StoredSplats
from vistadream.ops.gs.sog import SplatRecorder, nvidia_adapter

LISTING: str = """Enumerating available GPU adapters...
[0] AMD Ryzen 9 9950X3D 16-Core Processor (RADV RAPHAEL_MENDOCINO)
[1] NVIDIA GeForce RTX 5090
[2] llvmpipe (LLVM 20.1.2, 256 bits)
"""


def test_the_encoder_runs_on_the_nvidia_gpu_or_the_processor() -> None:
    assert nvidia_adapter(LISTING) == "1"
    assert nvidia_adapter(LISTING.replace("NVIDIA GeForce", "Some other")) == "cpu"


def splats(count: int, depth: float = 2.0) -> StoredSplats:
    generator: torch.Generator = torch.Generator().manual_seed(0)
    means: torch.Tensor = torch.rand(count, 3, generator=generator)
    means[:, 2] += depth
    return StoredSplats(
        means=means,
        log_scales=torch.full((count, 3), -4.0),
        quaternions_wxyz=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(count, 1),
        logit_opacities=torch.full((count,), 1.5),
        rgb=torch.rand(count, 3, generator=generator),
    )


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sog, "encoding_device", lambda: "cpu")


def test_updates_are_logged_in_order_each_at_the_time_it_was_handed_over(tmp_path: Path) -> None:
    rrd: Path = tmp_path / "run.rrd"
    counts: list[int] = [3000, 1000, 2000]
    with rr.RecordingStream("vistadream-test") as recording:
        recording.save(rrd)
        with SplatRecorder("/splats") as recorder:
            for index, count in enumerate(counts[:-1]):
                recorder.log(splats(count), {"elapsed": float(index)})
            recorder.log(splats(counts[-1]), {"elapsed": 2.0, "flight": 0.0}, sog=tmp_path / "scene.sog")
            recorder.finish(lambda: None)
    recording.disconnect()

    seen: list[tuple[float, int]] = []
    on_flight: int = 0
    for chunk in RrdReader(rrd).stream().to_chunks():
        batch = chunk.to_record_batch()
        if "SogSplats3D:meta" in batch.schema.names:
            on_flight += "flight" in batch.schema.names
            for at, meta in zip(batch.column("elapsed").to_pylist(), batch.column("SogSplats3D:meta").to_pylist(), strict=True):
                seen.append((at.total_seconds(), int(meta[0].split('"count":')[1].split(",")[0])))
    assert seen == [(0.0, 3000), (1.0, 1000), (2.0, 2000)]
    assert on_flight == 1  # the finished layout's clock shows the finished scene only

    decoded: DecodedSog = decode(read_sog(tmp_path / "scene.sog"))
    raw: StoredSplats = splats(2000)
    np.testing.assert_allclose(np.sort(decoded.means, axis=0), np.sort(raw.means.numpy(), axis=0), atol=1e-3)


def test_leaving_early_drops_what_is_not_encoded_yet() -> None:
    started: float = time.perf_counter()
    with pytest.raises(KeyboardInterrupt), SplatRecorder("/splats") as recorder:
        for _ in range(20):
            recorder.log(splats(50_000), {"elapsed": 0.0})
        raise KeyboardInterrupt
    assert time.perf_counter() - started < 5.0  # all twenty would take half a minute


def test_waiting_for_the_last_update_can_be_stopped() -> None:
    def stop() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt), SplatRecorder("/splats") as recorder:
        recorder.log(splats(50_000), {"elapsed": 0.0})
        recorder.finish(stop)


def test_an_update_that_cannot_be_encoded_fails_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sog, "encoding_device", lambda: "no-such-adapter")
    with pytest.raises(subprocess.CalledProcessError), SplatRecorder("/splats") as recorder:
        recorder.log(splats(10), {"elapsed": 0.0})
        recorder.finish(lambda: None)
