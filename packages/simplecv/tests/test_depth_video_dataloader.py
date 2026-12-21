"""The Rerun dataloader's DepthVideoStream decoder: random access to any frame returns the codes the encoder wrote."""

import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import torch
from jaxtyping import Int64, UInt16
from numpy import ndarray

pytest.importorskip("rerun.experimental.dataloader", reason="rerun.experimental.dataloader is required by this test module")

from rerun.experimental.dataloader import DecodeRequest, FieldBatch  # noqa: E402
from torch import Tensor  # noqa: E402

from simplecv.depth_video import DepthVideo, iter_depth_codes, read_depth_video  # noqa: E402
from simplecv.depth_video_dataloader import DepthVideoDecoder  # noqa: E402
from simplecv.testing import encode_depth_av1  # noqa: E402

GOP: int = 10
METER: float = 1000.0 / 6.0
ARKIT_DEPTH_AV1: Path = Path("/mnt/nas/datasets/arkitscenes/dataforge.full.arkitscenes.2026.12/depth")
"""dataforge ARKitScenes depth layers (read only); the integration test skips without them."""


def _codes(frames: int = 25, height: int = 48, width: int = 64) -> UInt16[ndarray, "n h w"]:
    codes: UInt16[ndarray, "n h w"] = np.random.default_rng(5).integers(0, 1024, (frames, height, width), dtype=np.uint16)
    codes[:, 0, :3] = [0, 1, 1023]
    return codes


def _request(position: int, frame: int, keyframe: int, *, starts_at_keyframe: bool = True) -> DecodeRequest:
    return DecodeRequest(position, "segment", np.timedelta64(frame, "ns"), tuple(range(keyframe, frame + 1)), (frame,), starts_at_keyframe)


def _batch(samples: list[bytes]) -> FieldBatch:
    return FieldBatch(column=pa.array([[sample] for sample in samples], type=pa.list_(pa.binary())))


def test_random_access_returns_each_frames_codes_also_between_keyframes() -> None:
    codes: UInt16[ndarray, "n h w"] = _codes()
    batch: FieldBatch = _batch([sample for sample, _ in encode_depth_av1(codes, GOP)])
    requests: list[DecodeRequest] = [_request(0, 3, 0), _request(1, 17, 10), _request(2, 24, 20), _request(3, 12, 10, starts_at_keyframe=False)]

    decoded: list[Tensor | None] = list(DepthVideoDecoder().decode(batch, requests))

    for result, frame in zip(decoded[:3], (3, 17, 24), strict=True):
        assert result is not None and result.dtype == torch.uint16 and result.shape == (1, 48, 64)
        np.testing.assert_array_equal(result[0].numpy(), codes[frame])
    assert decoded[3] is None, "a window without its keyframe stays unresolved"


def test_with_a_meter_the_decoder_returns_metres() -> None:
    codes: UInt16[ndarray, "n h w"] = _codes(frames=12)
    batch: FieldBatch = _batch([sample for sample, _ in encode_depth_av1(codes, GOP)])

    decoded: Tensor | None = DepthVideoDecoder(meter=METER).decode(batch, [_request(0, 11, 10)])[0]

    assert decoded is not None and decoded.dtype == torch.float32
    np.testing.assert_allclose(decoded[0].numpy(), codes[11] / np.float32(METER), rtol=1e-6)
    assert float(decoded[0, 0, 0]) == 0.0


def test_the_decoder_pickles_for_worker_processes() -> None:
    decoder: DepthVideoDecoder = pickle.loads(pickle.dumps(DepthVideoDecoder(meter=METER)))

    assert decoder.meter == METER
    assert repr(decoder) == f"DepthVideoDecoder(meter={METER!r})"


def _described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype="rerun.archetypes.DepthVideoStream", component_type=batch.component_type()))


@pytest.mark.integration
def test_the_dataloader_serves_exact_depth_from_a_catalog(tmp_path: Path) -> None:
    """End to end through an in-process catalog: the stream carries ``DepthVideoStream:is_keyframe`` markers, as the
    dataloader needs them to fetch each sample's window from its prior keyframe."""
    from rerun.experimental.dataloader import DataSource, Field, FixedRateSampling, RerunMapDataset

    codes: UInt16[ndarray, "n h w"] = _codes(frames=35)
    encoded: list[tuple[bytes, bool]] = encode_depth_av1(codes, GOP)
    times_ns: Int64[ndarray, "n"] = 33_333_333 * np.arange(len(encoded), dtype=np.int64)
    path: Path = tmp_path / "depth.rrd"
    with rr.RecordingStream("depth-video-test", recording_id="segment") as rec:
        rec.save(path)
        rec.log("/cam/depth", [_described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]), "codec")], static=True)
        rec.send_columns(
            "/cam/depth",
            indexes=[rr.TimeColumn("video_time", duration=times_ns.astype("timedelta64[ns]"))],
            columns=[
                _described(rr.components.VideoSampleBatch([sample for sample, _ in encoded]), "sample").partition(),
                _described(rr.components.IsKeyframeBatch([flag for _, flag in encoded]), "is_keyframe").partition(),
            ],
        )
    with rr.server.Server(datasets={"depth": [path]}) as server:
        dataset = server.client().get_dataset("depth")
        samples: RerunMapDataset = RerunMapDataset(
            DataSource(dataset=dataset),
            index="video_time",
            fields={"depth": Field("/cam/depth:DepthVideoStream:sample", decode=DepthVideoDecoder(meter=METER))},
            timeline_sampling=FixedRateSampling(rate_hz=7.0),  # off the 30 Hz frames: each grid slot reads latest-at
        )
        checked: list[int] = []
        for index in [5, 1, 3, 0, 4, 2]:
            slot_ns: int = int(np.asarray(samples.sample_index.global_to_local(index)[1]).astype("timedelta64[ns]").astype(np.int64))
            frame: int = int(np.searchsorted(times_ns, slot_ns, side="right")) - 1
            depth: Tensor = samples[index]["depth"]
            np.testing.assert_allclose(depth[0].numpy(), codes[frame] / np.float32(METER), rtol=1e-6, err_msg=f"slot {index} -> frame {frame}")
            checked.append(frame)
        assert any(frame % GOP for frame in checked), f"no slot fell between keyframes: {checked}"


def _arkit_depth_file() -> Path:
    files: list[Path] = sorted(ARKIT_DEPTH_AV1.glob("arkitscenes__*.rrd")) if ARKIT_DEPTH_AV1.is_dir() else []
    if not files:
        pytest.skip(f"no dataforge ARKitScenes depth layer under {ARKIT_DEPTH_AV1}")
    return files[0]


@pytest.mark.integration
def test_an_arkitscenes_depth_layer_decodes_alike_in_order_and_at_random() -> None:
    from rerun.experimental.video import detect_gop_start

    video: DepthVideo = read_depth_video(_arkit_depth_file(), "/world/rig_00/cam_02/pinhole/depth")
    samples: list[bytes] = [bytes(sample) for sample in video.samples[:60]]
    in_order: UInt16[ndarray, "n h w"] = np.stack(list(iter_depth_codes(samples)))
    keyframes: list[int] = [index for index, sample in enumerate(samples) if detect_gop_start(sample, rr.components.VideoCodec.AV1)]
    assert keyframes[:3] == [0, GOP, 2 * GOP], "the layers are written with a fixed GOP"
    assert video.meter == pytest.approx(METER)
    assert sorted(in_order.shape[1:]) == [192, 256] and int(in_order.max()) <= 1023  # upright: portrait or landscape

    frames: list[int] = [57, 13, 40, 1]
    requests: list[DecodeRequest] = [_request(position, frame, max(k for k in keyframes if k <= frame)) for position, frame in enumerate(frames)]
    decoded: list[Tensor | None] = list(DepthVideoDecoder().decode(_batch(samples), requests))

    for result, frame in zip(decoded, frames, strict=True):
        assert result is not None
        np.testing.assert_array_equal(result[0].numpy(), in_order[frame], err_msg=f"frame {frame}")
