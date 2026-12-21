"""Packet views and single-instance blob views of Rerun Arrow columns."""

import pyarrow as pa
import pytest

from simplecv.catalog_video import component_bytes_views, packet_views


def test_packet_views_follow_chunks_and_slices() -> None:
    packets: list[bytes] = [b"\x00", b"\x01\x02", b"", b"\x03\x04\x05", b"\x06", b"\x07\x08"]
    rows = pa.array([[p] for p in packets], type=pa.list_(pa.list_(pa.uint8())))
    # A sliced first chunk (offsets that do not start at zero) and a second chunk of its own.
    column = pa.chunked_array([rows.slice(1, 3), rows.slice(4)])
    assert [bytes(view) for view in packet_views(column)] == packets[1:4] + packets[4:]


def test_component_bytes_views_handles_list_uint8_and_binary_zero_copy() -> None:
    payloads: list[bytes] = [b"\x89PNG\r\n\x1a\nhello", b"\xff\xd8\xff\xe0jpegdata", b"abc"]
    nested_u8: pa.ChunkedArray = pa.chunked_array(
        [
            pa.array([[list(p)] for p in payloads[:2]], type=pa.list_(pa.list_(pa.uint8()))),
            pa.array([[list(p)] for p in payloads[2:]], type=pa.list_(pa.list_(pa.uint8()))),
        ]
    )
    views_u8 = component_bytes_views(nested_u8, "col_u8")
    assert all(not view.flags.owndata for view in views_u8)
    assert [bytes(view) for view in views_u8] == payloads

    list_bin: pa.ChunkedArray = pa.chunked_array(
        [
            pa.array([[p] for p in payloads[:2]], type=pa.list_(pa.binary())),
            pa.array([[p] for p in payloads[2:]], type=pa.list_(pa.binary())),
        ]
    )
    views_bin = component_bytes_views(list_bin, "col_bin")
    assert all(not view.flags.owndata for view in views_bin)
    assert [bytes(view) for view in views_bin] == payloads


@pytest.mark.parametrize("values", [[[[1]], [[2], [3]]], [[[1]], None], [[[1]], [None]]])
def test_component_bytes_views_rejects_non_singleton_or_null_rows(values: list[object]) -> None:
    column: pa.ChunkedArray = pa.chunked_array([pa.array(values, type=pa.list_(pa.list_(pa.uint8())))])
    with pytest.raises(ValueError, match="blob_col"):
        component_bytes_views(column, "blob_col")

