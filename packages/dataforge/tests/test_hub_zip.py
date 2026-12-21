"""hub_zip: the byte spans of chosen zip members hold exactly what ``zipfile`` reads to extract them."""

from __future__ import annotations

import io
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest


class Unseekable(io.RawIOBase):
    """A write-only stream ``zipfile`` cannot seek back in, so every member gets a data descriptor after its data."""

    def __init__(self) -> None:
        self.buffer: bytearray = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:  # type: ignore[override]
        self.buffer += data
        return len(data)


def test_member_spans_hold_every_byte_the_chosen_members_need_and_no_other_member() -> None:
    from dataforge.hub_zip import Span, member_spans, split_spans

    stream = Unseekable()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        for frame in range(6):
            for number in ("P000", "P001"):  # interleaved, as TartanAir's zips hold their trajectories
                with archive.open(f"Env/Data_easy/{number}/image/{frame:06d}.png", "w") as member:
                    member.write(f"{number}-{frame}".encode() * (50 + 40 * frame))
    data: bytes = bytes(stream.buffer)
    full = ZipFile(io.BytesIO(data))
    chosen = [info for info in full.infolist() if "/P000/" in info.filename]
    others = [info for info in full.infolist() if "/P001/" in info.filename]
    assert all(info.flag_bits & 0x08 for info in chosen)
    spans: list[Span] = member_spans(chosen, sorted(info.header_offset for info in full.infolist()), full.start_dir, gap=0)
    assert len(spans) == len(chosen)
    assert not any(span.start <= info.header_offset < span.stop for span in spans for info in others)
    pieces: list[Span] = split_spans(spans, piece=100)
    assert [(piece.start, piece.stop) for piece in pieces if piece.stop - piece.start > 100] == []
    assert sum(piece.stop - piece.start for piece in pieces) == sum(span.stop - span.start for span in spans)
    sparse = bytearray(len(data))  # zeros, but the pieces and the central directory
    for piece in pieces:
        sparse[piece.start : piece.stop] = data[piece.start : piece.stop]
    sparse[full.start_dir :] = data[full.start_dir :]
    archive = ZipFile(io.BytesIO(bytes(sparse)))
    for info in chosen:
        assert zlib.crc32(archive.read(info.filename)) == info.CRC
    merged: list[Span] = member_spans(chosen, sorted(info.header_offset for info in full.infolist()), full.start_dir)
    assert merged == [Span(chosen[0].header_offset, others[-1].header_offset)]  # the default gap fetches small holes rather than split on them


def test_a_span_inside_a_longer_fetched_span_counts_as_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.hub_zip import HubZip, Span

    monkeypatch.setattr(HubZip, "resolve", lambda self: ("cdn", 1000))
    hub_zip = HubZip(lambda: None, "org/repo", "0" * 40, "a.zip", tmp_path / "a.ranges")  # pyrefly: ignore[bad-argument-type]
    try:
        hub_zip.mark([Span(0, 100)])  # the tail read of a zip smaller than DIRECTORY_READ_BYTES
        hub_zip.mark([Span(10, 20)])  # a member inside it
        assert hub_zip.covered(50, 60) and hub_zip.covered(0, 100) and not hub_zip.covered(90, 110)
        hub_zip.mark([Span(100, 200)])  # touching spans join
        assert hub_zip.covered(90, 110)
    finally:
        hub_zip.close()


def test_no_zips_is_nothing_to_fetch(tmp_path: Path) -> None:
    from dataforge.hub_zip import extract_hub_members
    from dataforge.transports import FetchReport

    extract_hub_members("org/repo", "0" * 40, [], ["Env/"], tmp_path, FetchReport())
