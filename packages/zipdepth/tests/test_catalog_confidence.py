"""Confidence format selection and exact class-ID decoding for both ZipDepth catalog readers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch
from jaxtyping import Int64, UInt8, UInt16
from numpy import ndarray
from numpy.testing import assert_array_equal
from torch import Tensor

pytest.importorskip("rerun.catalog", reason="Rerun catalog dependencies live in the zipdepth catalog lane")
pytest.importorskip("rerun.experimental.dataloader", reason="rerun.experimental.dataloader is required by this test module")
pytest.importorskip("torchcodec", reason="torchcodec is required by this test module")
pytest.importorskip("arkitscenes_download", reason="ARKitScenes catalog dependencies live in the zipdepth catalog lane")
pa = pytest.importorskip("pyarrow", reason="Arrow catalog dependencies live in the zipdepth catalog lane")

from arkitscenes_download.paths import (  # noqa: E402
    CONFIDENCE,
    DEPTH_PROMPTDA,
    DEPTH_ULTRAWIDE_RECT,
    RGB_ULTRAWIDE_RECT,
    TIMELINE,
)
from rerun.catalog import DatasetEntry  # noqa: E402
from rerun.experimental.dataloader import DecodeRequest, Field, FieldBatch, NumericDecoder  # noqa: E402
from simplecv.catalog_video_reader import ChunkedVideoDecoder  # noqa: E402
from simplecv.depth_video import DepthVideo  # noqa: E402
from simplecv.rerun_dataloader import SegmentNvdecDecoder  # noqa: E402
from simplecv.segmentation_media import encode_segmentation_png  # noqa: E402

from zipdepth.catalog import dataloader_dataset  # noqa: E402
from zipdepth.catalog import dataset as catalog_dataset  # noqa: E402
from zipdepth.catalog.builders import CpuSampleBuilder, CudaSampleBuilder  # noqa: E402
from zipdepth.catalog.dataloader_dataset import (  # noqa: E402
    CudaDepthVideoDecoder,
    EncodedSegmentationDecoder,
    RerunPromptDepthDataset,
    _ExactTimestampRerunDataset,
    _SampleMetadata,
)
from zipdepth.catalog.dataset import (  # noqa: E402
    CONFIDENCE_COLUMN,
    CONFIDENCE_ENCODED_COLUMN,
    PROMPTDA_SAMPLE_COLUMN,
    ULTRAWIDE_DEPTH_BLOB_COLUMN,
    ULTRAWIDE_RGB_BLOB_COLUMN,
    CatalogPromptDepthDataset,
)
from zipdepth.catalog.segments import SegmentRow  # noqa: E402
from zipdepth.catalog.stats import CatalogDatasetStats  # noqa: E402
from zipdepth.catalog.targets import build_eval_transform  # noqa: E402


class _FakeReader:
    def __init__(self, table: pa.Table) -> None:
        self._table: pa.Table = table

    def schema(self) -> pa.Schema:
        return self._table.schema

    def filter(self, _predicate: object) -> "_FakeReader":
        return self

    def select(self, *columns: str) -> "_FakeReader":
        return _FakeReader(self._table.select(list(columns)))

    def to_arrow_table(self) -> pa.Table:
        return self._table


class _FakeSelection(DatasetEntry):
    def __new__(cls, tables: dict[tuple[str, ...], pa.Table]) -> "_FakeSelection":
        self = object.__new__(cls)
        self._tables = tables
        return self

    def __init__(self, tables: dict[tuple[str, ...], pa.Table]) -> None:
        self._tables: dict[tuple[str, ...], pa.Table] = tables

    def filter_segments(self, _segment_ids: object) -> "_FakeSelection":  # type: ignore[override]
        return self

    def filter_contents(self, contents: Sequence[str]) -> "_FakeSelection":  # type: ignore[override]
        key: tuple[str, ...] = tuple(contents)
        if key in self._tables:
            return _FakeSelection({(): self._tables[key]})
        for candidate, table in self._tables.items():
            if set(contents) <= set(candidate):
                return _FakeSelection({(): table})
        raise KeyError(f"unexpected filter_contents({contents!r})")

    def reader(self, *, index: str | None = None, fill_latest_at: bool = False) -> _FakeReader:  # type: ignore[override]
        del index, fill_latest_at
        return _FakeReader(self._tables[()])


@dataclass
class _FakeDecoderIndex:
    times: Int64[ndarray, "n"]


class _FakeVideoDecoder(ChunkedVideoDecoder):
    def __init__(self, times_ns: Int64[ndarray, "n"]) -> None:
        self._index: _FakeDecoderIndex = _FakeDecoderIndex(times=times_ns)

    @property
    def index(self) -> Any:  # type: ignore[override]
        return self._index


def _confidence_masks() -> list[UInt8[ndarray, "4 5"]]:
    first: UInt8[ndarray, "4 5"] = np.array(
        [
            [0, 1, 2, 0, 2],
            [2, 1, 0, 1, 2],
            [1, 2, 2, 0, 1],
            [0, 0, 1, 2, 0],
        ],
        dtype=np.uint8,
    )
    second: UInt8[ndarray, "4 5"] = np.array(
        [
            [2, 2, 1, 0, 0],
            [0, 1, 2, 2, 1],
            [2, 0, 1, 1, 2],
            [1, 1, 0, 2, 2],
        ],
        dtype=np.uint8,
    )
    return [first, second]


def _confidence_case(fmt: str) -> tuple[dict[str, pa.Array], list[UInt8[ndarray, "4 5"]]]:
    masks: list[UInt8[ndarray, "4 5"]] = _confidence_masks()
    list_u8 = pa.list_(pa.list_(pa.uint8()))
    if fmt == "encoded":
        return {CONFIDENCE_ENCODED_COLUMN: pa.array([[list(encode_segmentation_png(m))] for m in masks], type=list_u8)}, masks
    if fmt == "legacy":
        return {CONFIDENCE_COLUMN: pa.array([[m.reshape(-1).tolist()] for m in masks], type=list_u8)}, masks
    if fmt == "mixed_encoded":
        return {
            CONFIDENCE_ENCODED_COLUMN: pa.array([[list(encode_segmentation_png(m))] for m in masks], type=list_u8),
            CONFIDENCE_COLUMN: pa.array([None for _ in masks], type=list_u8),
        }, masks
    if fmt == "mixed_legacy":
        return {
            CONFIDENCE_ENCODED_COLUMN: pa.array([None for _ in masks], type=list_u8),
            CONFIDENCE_COLUMN: pa.array([[m.reshape(-1).tolist()] for m in masks], type=list_u8),
        }, masks
    if fmt == "mixed_per_row":
        zeros: UInt8[ndarray, "4 5"] = np.zeros((4, 5), dtype=np.uint8)
        twos: UInt8[ndarray, "4 5"] = np.full((4, 5), 2, dtype=np.uint8)
        return {
            CONFIDENCE_ENCODED_COLUMN: pa.array([None, [list(encode_segmentation_png(twos))]], type=list_u8),
            CONFIDENCE_COLUMN: pa.array([[zeros.reshape(-1).tolist()], [zeros.reshape(-1).tolist()]], type=list_u8),
        }, [zeros, twos]
    raise AssertionError(fmt)


@pytest.mark.parametrize("fmt", ["encoded", "legacy", "mixed_encoded", "mixed_legacy", "mixed_per_row"])
def test_catalog_dataset_reads_wide_and_ultrawide_confidence_in_both_formats(
    fmt: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CatalogPromptDepthDataset decodes exact class IDs for encoded PNG and legacy buffer layers."""
    conf_cols, masks = _confidence_case(fmt)
    times_ns: Int64[ndarray, "2"] = np.array([100, 200], dtype=np.int64)
    list_u8 = pa.list_(pa.list_(pa.uint8()))
    wide_table: pa.Table = pa.table(
        {
            TIMELINE: pa.array(times_ns, type=pa.duration("ns")),
            PROMPTDA_SAMPLE_COLUMN: pa.array([[[1, 2]], [[3, 4]]], type=list_u8),
            **conf_cols,
        }
    )
    ultrawide_table: pa.Table = pa.table(
        {
            TIMELINE: pa.array(times_ns, type=pa.duration("ns")),
            ULTRAWIDE_DEPTH_BLOB_COLUMN: pa.array([[[9, 9]], [[8, 8]]], type=list_u8),
            ULTRAWIDE_RGB_BLOB_COLUMN: pa.array([[[7, 7]], [[6, 6]]], type=list_u8),
            **conf_cols,
        }
    )
    fake_entry: Any = _FakeSelection(
        {
            (f"/{DEPTH_PROMPTDA}", f"/{CONFIDENCE}"): wide_table,
            (f"/{DEPTH_ULTRAWIDE_RECT}", f"/{RGB_ULTRAWIDE_RECT}", f"/{CONFIDENCE}"): ultrawide_table,
        }
    )
    prompt_depth: DepthVideo = DepthVideo(times_ns=times_ns, samples=[np.array([1], dtype=np.uint8)], meter=1000.0)
    prompts_mm: UInt16[ndarray, "2 4 5"] = np.full((2, 4, 5), 1000, dtype=np.uint16)
    monkeypatch.setattr(catalog_dataset, "read_catalog_depth_meters", lambda _sel, _ent, ids: dict.fromkeys(ids, 1000.0))
    monkeypatch.setattr(catalog_dataset, "read_catalog_depth_video", lambda _sel, _ent, _tl: prompt_depth)
    monkeypatch.setattr(catalog_dataset, "open_decoders", lambda *_args: [_FakeVideoDecoder(times_ns)])
    monkeypatch.setattr(CatalogPromptDepthDataset, "_prompts_mm_at", staticmethod(lambda _seg, _d, _q: prompts_mm))

    row_by_id: dict[str, SegmentRow] = {
        "seg-0": SegmentRow(id="seg-0", orientation="landscape", orientation_quarter_turns_ccw=0, layer_names=("promptda",))
    }
    ds: CatalogPromptDepthDataset = CatalogPromptDepthDataset(
        fake_entry,
        ["seg-0"],
        row_by_id,
        device=torch.device("cpu"),
        builder_factory=lambda: CpuSampleBuilder(build_eval_transform(8, 8), min_depth_span=0.0),
        load_confidence=True,
    )

    wide = ds._prepare_wide("seg-0", CatalogDatasetStats())
    ultrawide = ds._prepare_ultrawide("seg-0", CatalogDatasetStats(), frame_limit=None)
    assert wide is not None and ultrawide is not None
    for actual, expected in zip(wide.confidences, masks, strict=True):
        assert actual is not None
        assert_array_equal(actual, expected.reshape(-1), strict=True)
    for actual, expected in zip(ultrawide.confidences, masks, strict=True):
        assert actual is not None
        assert_array_equal(actual, expected.reshape(-1), strict=True)


@pytest.mark.parametrize("arrow_kind", ["list_binary", "list_list_u8"])
def test_encoded_segmentation_decoder_restores_exact_class_ids(arrow_kind: str) -> None:
    """EncodedSegmentationDecoder handles both Arrow blob layouts and null rows with exact IDs."""
    masks: list[UInt8[ndarray, "4 5"]] = _confidence_masks()
    blobs: list[bytes] = [encode_segmentation_png(m) for m in masks]
    column: pa.Array
    if arrow_kind == "list_binary":
        column = pa.array([[blobs[0]], None, [blobs[1]]], type=pa.list_(pa.binary()))
    else:
        column = pa.array([[list(blobs[0])], None, [list(blobs[1])]], type=pa.list_(pa.list_(pa.uint8())))
    requests: list[DecodeRequest] = [
        DecodeRequest(pos, "seg-0", np.timedelta64(pos, "ns"), (pos,), (pos,), True) for pos in range(3)
    ]

    decoded = EncodedSegmentationDecoder().decode(FieldBatch(column=column), requests)

    assert decoded[0] is not None and decoded[0].dtype == torch.uint8
    assert_array_equal(decoded[0].numpy(), masks[0].reshape(-1), strict=True)
    assert decoded[1] is None
    assert decoded[2] is not None and decoded[2].dtype == torch.uint8
    assert_array_equal(decoded[2].numpy(), masks[1].reshape(-1), strict=True)


@pytest.mark.parametrize("fmt", ["encoded", "legacy", "mixed_encoded", "mixed_legacy", "mixed_per_row"])
def test_rerun_dataloader_dataset_selects_and_decodes_both_confidence_formats(
    fmt: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RerunPromptDepthDataset wires the available confidence column(s) and passes exact IDs to the builder."""
    conf_cols, masks = _confidence_case(fmt)
    times_ns: Int64[ndarray, "2"] = np.array([100, 200], dtype=np.int64)
    conf_table: pa.Table = pa.table(conf_cols)
    fake_entry: Any = _FakeSelection({(f"/{CONFIDENCE}",): conf_table})
    row_by_id: dict[str, SegmentRow] = {
        "seg-0": SegmentRow(id="seg-0", orientation="landscape", orientation_quarter_turns_ccw=0, layer_names=("promptda",))
    }
    captured_fields: dict[str, Field] = {}
    captured_confidences: list[UInt8[Tensor, "confidence_n"] | None] = []

    class _FakeBuilder(CudaSampleBuilder):
        def __init__(self) -> None:
            pass

        def build_decoded_batch(  # type: ignore[override]
            self,
            _frames: list[Tensor],
            _targets: list[Tensor],
            _prompts: list[Tensor],
            confidences: list[UInt8[Tensor, "confidence_n"] | None],
            _turns: list[int],
            _seeds: list[int],
        ) -> list[dict[str, Tensor] | None]:
            captured_confidences.extend(confidences)
            return [{"ok": torch.tensor(1)} for _ in confidences]

    class _FakeRerunSamples(_ExactTimestampRerunDataset):
        def __init__(self, _source: Any, fields: dict[str, Field], _index: Any, **_kwargs: Any) -> None:
            captured_fields.update(fields)

        def __len__(self) -> int:
            return len(masks)

    class _FakeTargetDecoder(CudaDepthVideoDecoder):
        def __init__(self, _device: Any, _mm: Any, _meta: Any = None) -> None:
            self._meta: _SampleMetadata = _SampleMetadata(0, 0, 0)

        def take_metadata(self, target_mm: Tensor) -> _SampleMetadata:
            del target_mm
            return self._meta

    class _FakeNvdec(SegmentNvdecDecoder):
        def __init__(self, *_args: Any) -> None:
            pass

    monkeypatch.setattr(
        dataloader_dataset,
        "_load_exact_sample_index",
        lambda *_args: (
            dataloader_dataset._ExactTimestampSampleIndex({"seg-0": times_ns}),
            {("seg-0", int(t)): _SampleMetadata(0, i, 0) for i, t in enumerate(times_ns)},
            dataloader_dataset.ExactIndexQueryStats(0.0, 0.0, 0),
        ),
    )
    monkeypatch.setattr(dataloader_dataset, "SegmentNvdecDecoder", _FakeNvdec)
    monkeypatch.setattr(dataloader_dataset, "read_catalog_depth_meters", lambda _sel, _ent, ids: dict.fromkeys(ids, 1000.0))
    monkeypatch.setattr(dataloader_dataset, "CudaDepthVideoDecoder", _FakeTargetDecoder)
    monkeypatch.setattr(dataloader_dataset, "_ExactTimestampRerunDataset", _FakeRerunSamples)

    ds: RerunPromptDepthDataset = RerunPromptDepthDataset(
        fake_entry,
        ["seg-0"],
        row_by_id,
        device=torch.device("cuda"),
        builder_factory=_FakeBuilder,
        load_confidence=True,
    )

    if fmt in ("encoded", "mixed_encoded", "mixed_legacy", "mixed_per_row"):
        assert "confidence_encoded" in captured_fields
        assert captured_fields["confidence_encoded"].path == CONFIDENCE_ENCODED_COLUMN
        assert isinstance(captured_fields["confidence_encoded"].decode, EncodedSegmentationDecoder)
    if fmt in ("legacy", "mixed_encoded", "mixed_legacy", "mixed_per_row"):
        assert "confidence" in captured_fields
        assert captured_fields["confidence"].path == CONFIDENCE_COLUMN
        assert isinstance(captured_fields["confidence"].decode, NumericDecoder)

    raw_batch: list[dict[str, Any]] = []
    for row_idx in range(len(masks)):
        req = [DecodeRequest(row_idx, "seg-0", np.timedelta64(int(times_ns[row_idx]), "ns"), (row_idx,), (row_idx,), True)]
        item: dict[str, Any] = {
            "video": torch.zeros((3, 4, 5), dtype=torch.uint8),
            "target": torch.zeros((4, 5), dtype=torch.int32),
            "prompt": torch.zeros((4, 5), dtype=torch.int32),
        }
        if "confidence_encoded" in captured_fields:
            col_arr = conf_table.column(CONFIDENCE_ENCODED_COLUMN).combine_chunks()
            item["confidence_encoded"] = captured_fields["confidence_encoded"].decode.decode(FieldBatch(column=col_arr), req)[0]
        if "confidence" in captured_fields:
            col_arr = conf_table.column(CONFIDENCE_COLUMN).combine_chunks()
            item["confidence"] = captured_fields["confidence"].decode.decode(FieldBatch(column=col_arr), req)[0]
        raw_batch.append(item)

    list(ds._build(raw_batch, rank=0))
    assert len(captured_confidences) == len(masks)
    for actual, expected in zip(captured_confidences, masks, strict=True):
        assert actual is not None
        assert_array_equal(actual.numpy(), expected.reshape(-1), strict=True)
