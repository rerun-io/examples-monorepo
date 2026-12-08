"""Selected-frame HEVC decode: the packet rule on synthetic NAL headers, and pixel equality with a full decode."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torchcodec", reason="raw video decode deps live in the prompt-da-stream envs")

from rerun_prompt_da.hevc_selected_decode import PictureLayer, packets_to_decode, picture_layer  # noqa: E402

TRAIL_R, TSA_N, TSA_R, RASL_N, RASL_R, CRA, SEI = 1, 2, 3, 8, 9, 21, 39


def _nal(nal_type: int, temporal_id: int, payload: bytes = b"\x80") -> bytes:
    """One length-prefixed (4-byte) NAL unit with the given header."""
    unit: bytes = bytes([nal_type << 1, temporal_id + 1]) + payload
    return len(unit).to_bytes(4, "big") + unit


def _au(*units: bytes) -> np.ndarray:
    return np.frombuffer(b"".join(units), dtype=np.uint8)


def test_picture_layer_reads_the_slices_past_parameter_sets_and_sei() -> None:
    """catches: the temporal layer read from an SEI or parameter-set NAL instead of the picture's slices."""
    assert picture_layer(_au(_nal(SEI, 0), _nal(TSA_R, 1), _nal(TSA_R, 1)), 4) == PictureLayer(TSA_R, 1)
    assert picture_layer(_au(_nal(SEI, 0)), 4) is None


@pytest.mark.parametrize(
    "access_unit",
    [
        _au(_nal(12, 0)),  # reserved VCL type
        _au(_nal(TSA_R, 1), _nal(TSA_N, 2)),  # slices of one picture disagree
        _au(_nal(TRAIL_R, 0))[:-1],  # length runs past the packet
    ],
)
def test_picture_layer_rejects_what_it_does_not_understand(access_unit: np.ndarray) -> None:
    """catches: a stream outside the rule (reserved NAL type, disagreeing slices, truncated NAL) taking the selected-frame
    path instead of the full-decode fallback."""
    with pytest.raises(ValueError):
        picture_layer(access_unit, 4)


# The capture's structure in decode order (presentation index in the comment): period-4 hierarchy, then a CRA whose
# leading pictures are RASL. Layer 0 TRAIL_R/CRA, layer 1 TSA_R/RASL_R, layer 2 TSA_N/RASL_N.
_GOP: list[tuple[int, PictureLayer]] = [
    (0, PictureLayer(CRA, 0)),
    (4, PictureLayer(TRAIL_R, 0)),
    (2, PictureLayer(TSA_R, 1)),
    (1, PictureLayer(TSA_N, 2)),
    (3, PictureLayer(TSA_N, 2)),
    (8, PictureLayer(TRAIL_R, 0)),
    (6, PictureLayer(TSA_R, 1)),
    (5, PictureLayer(TSA_N, 2)),
    (7, PictureLayer(TSA_N, 2)),
    (12, PictureLayer(CRA, 0)),
    (10, PictureLayer(RASL_R, 1)),
    (9, PictureLayer(RASL_N, 2)),
    (11, PictureLayer(RASL_N, 2)),
]


def _kept(selected: set[int]) -> list[int]:
    keep: list[bool] = packets_to_decode([layer for _, layer in _GOP], [index in selected for index, _ in _GOP])
    return sorted(index for (index, _), kept in zip(_GOP, keep, strict=True) if kept)


def test_layer_one_selection_keeps_the_reference_chain_and_drops_every_other_picture() -> None:
    """Stride 6 from 0 (the conversion's default): layer-0 chain plus the selected TSA_R; nothing from layer 2.

    catches: a layer-0 reference of the production selection dropped (corrupt frames), or layer 2 decoded anyway."""
    assert _kept({0, 6, 12}) == [0, 4, 6, 8, 12]


def test_a_selected_rasl_picture_keeps_the_layer_one_reference_since_the_last_tsa() -> None:
    """RASL_R is not a TSA, so it may reference the TSA_R before it (6) at its own layer; the earlier TSA_R (2) is cut
    off by the TSA at 6.

    catches: a selected RASL_R decoded without its layer-1 reference (treating RASL like a TSA)."""
    assert _kept({10}) == [0, 4, 6, 8, 10, 12]


def test_a_layer_two_selection_keeps_every_lower_layer_picture() -> None:
    """catches: a layer-0 or layer-1 reference of a layer-2 picture dropped (corrupt frames)."""
    assert _kept({5}) == [0, 2, 4, 5, 6, 8, 10, 12]


_CAPTURE_MOV: Path = Path(os.environ.get("PROMPTDA_RAW_TEST_MOV", "/home/pablo/data/arkitscenes/one/raw/Training/47670311/47670311.mov"))
"""A real ARKitScenes wide capture (47670311); override with ``PROMPTDA_RAW_TEST_MOV``."""


@pytest.mark.integration
@pytest.mark.parametrize(("start", "stride"), [(0, 6), (2, 4)], ids=["layers-0-1", "rasl-r"])
def test_selected_frames_are_pixel_identical_to_the_full_decode(start: int, stride: int) -> None:
    """On a real capture the selected-frame decode returns exactly the full decode's frames: the conversion's own
    selection and one that lands on RASL_R pictures, 1200 frames (20 GOPs) each.

    catches: any pixel or frame-order difference from the full decode on real NVDEC output (a missing reference, a pts
    mismatch, the rule disagreeing with the real bitstream)."""
    import torch
    from torchcodec.decoders import VideoDecoder

    from rerun_prompt_da.hevc_selected_decode import SelectedFrameDecoder, open_selected_frame_decoder

    if not _CAPTURE_MOV.is_file():
        pytest.skip(f"capture video not found: {_CAPTURE_MOV}")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    full: VideoDecoder = VideoDecoder(_CAPTURE_MOV, device=device, seek_mode="exact", dimension_order="NHWC")
    frame_count: int = full.metadata.num_frames or 0
    selected: list[int] = list(range(start, min(1200, frame_count), stride))
    filtered = open_selected_frame_decoder(_CAPTURE_MOV, selected, frame_count, device)
    assert isinstance(filtered, SelectedFrameDecoder), "the capture should take the selected-frame path"
    assert len(filtered.keep_pts) < frame_count
    for batch_start in range(0, len(selected), 8):
        batch: list[int] = selected[batch_start : batch_start + 8]
        assert torch.equal(filtered.frames_at(batch), full.get_frames_at(batch).data), batch
