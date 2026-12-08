"""ARKit and PromptDA depth read from their ``DepthVideoStream`` layers: codes back to uint16 millimetres."""

import numpy as np
import pytest
import torch
from jaxtyping import UInt16
from numpy import ndarray

pytest.importorskip("rerun.catalog", reason="Rerun catalog dependencies live in the zipdepth catalog lane")
pytest.importorskip("rerun.experimental.dataloader", reason="rerun.experimental.dataloader is required by this test module")
pytest.importorskip("arkitscenes_download", reason="ARKitScenes catalog dependencies live in the zipdepth catalog lane")
pa = pytest.importorskip("pyarrow", reason="Arrow catalog dependencies live in the zipdepth catalog lane")

from simplecv.testing import encode_depth_av1  # noqa: E402

from zipdepth.catalog.dataset import decode_uint16_png, iter_strided_depth_mm  # noqa: E402

GOP: int = 10


def _codes(frames: int = 23, height: int = 24, width: int = 32) -> UInt16[ndarray, "n h w"]:
    """A different picture every frame, from code 0 (no depth) to 1023."""
    codes: UInt16[ndarray, "n h w"] = np.random.default_rng(7).integers(0, 1024, (frames, height, width), dtype=np.uint16)
    codes[:, 0, :3] = [0, 1, 1023]
    return codes


@pytest.mark.parametrize("stride", [1, 3])
def test_every_strided_frame_decodes_in_order_to_six_millimetres_per_code(stride: int) -> None:
    """catches: PromptDA targets paired with the wrong frame under a stride, or codes not scaled to uint16 millimetres."""
    codes: UInt16[ndarray, "n h w"] = _codes()
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(codes, GOP)]

    depths_mm: list[UInt16[ndarray, "h w"]] = list(iter_strided_depth_mm(samples, stride, mm_per_code=6))

    assert all(depth.dtype == np.uint16 for depth in depths_mm)
    np.testing.assert_array_equal(np.stack(depths_mm), codes[::stride].astype(np.uint16) * 6)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the depth video decoder copies to CUDA")
def test_the_dataloader_decoder_returns_cuda_int32_millimetres_with_each_rows_metadata() -> None:
    """catches: a decoded depth not scaled by its segment's millimetres per code, left on the CPU, or paired with another
    row's sample metadata."""
    from rerun.experimental.dataloader import DecodeRequest, FieldBatch

    from zipdepth.catalog.dataloader_dataset import CudaDepthVideoDecoder, _SampleMetadata

    codes: UInt16[ndarray, "n h w"] = _codes()
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(codes, GOP)]
    batch: FieldBatch = FieldBatch(column=pa.array([[sample] for sample in samples], type=pa.list_(pa.binary())))
    frames: list[int] = [3, 17, 22]
    requests: list[DecodeRequest] = [
        DecodeRequest(position, "segment", np.timedelta64(frame, "ns"), tuple(range(frame // GOP * GOP, frame + 1)), (frame,), True)
        for position, frame in enumerate(frames)
    ]
    metadata: dict[tuple[str, int], _SampleMetadata] = {
        ("segment", frame): _SampleMetadata(segment_seed_index=0, sample_index=index, quarter_turns=1) for index, frame in enumerate(frames)
    }
    decoder: CudaDepthVideoDecoder = CudaDepthVideoDecoder(torch.device("cuda"), {"segment": 6}, metadata)

    decoded: list[torch.Tensor | None] = list(decoder.decode(batch, requests))

    for index, (frame, depth) in enumerate(zip(frames, decoded, strict=True)):
        assert depth is not None and depth.dtype == torch.int32 and depth.device.type == "cuda"
        np.testing.assert_array_equal(depth.cpu().numpy(), codes[frame].astype(np.int32) * 6)
        assert decoder.take_metadata(depth).sample_index == index


def test_an_ultrawide_target_png_decodes_to_uint16_millimetres_and_an_8_bit_png_is_refused() -> None:
    """The rectified ultrawide depth is still a PNG layer, decoded in the dataset."""
    import depth_png

    depth_mm: UInt16[ndarray, "h w"] = np.random.default_rng(3).integers(0, 65535, (24, 32), dtype=np.uint16)
    np.testing.assert_array_equal(decode_uint16_png(np.frombuffer(depth_png.encode(depth_mm), np.uint8), threads=1), depth_mm)
    with pytest.raises(ValueError, match="uint16"):
        decode_uint16_png(np.frombuffer(depth_png.encode(depth_mm.astype(np.uint8)), np.uint8), threads=1)
