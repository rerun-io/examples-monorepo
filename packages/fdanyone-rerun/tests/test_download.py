"""The manifest download: one readiness test (regular file, size, SHA-256), atomic repair, one fetch across processes."""

import hashlib
import os
import threading
import time
from pathlib import Path

import pytest

from fdanyone.assets import EXAMPLE_CLIPS, MODEL_FILES, UrlFile
from fdanyone_rerun import download
from fdanyone_rerun.assets import EXAMPLE_VIDEO, MODELS_KEY, PACKAGE_ROOT, model_dir

CONTENT: bytes = b"pinned weights\n"


def _file(content: bytes = CONTENT, size: int | None = None) -> UrlFile:
    return UrlFile("weights/a.bin", len(content) if size is None else size, hashlib.sha256(content).hexdigest(), "https://example.invalid/a.bin")


def _serve(monkeypatch: pytest.MonkeyPatch, content: bytes, calls: list[str], delay_s: float = 0.0) -> None:
    def fake_download(file: UrlFile, staging: Path) -> Path:
        calls.append(file.path)
        time.sleep(delay_s)
        target: Path = staging / Path(file.path).name
        target.write_bytes(content)
        return target

    monkeypatch.setattr(download, "_download", fake_download)


def test_an_empty_directory_misses_every_file(tmp_path: Path) -> None:
    assert download.missing(MODEL_FILES, tmp_path) == list(MODEL_FILES)


def test_only_the_manifests_bytes_are_ready(tmp_path: Path) -> None:
    file: UrlFile = _file()
    path: Path = tmp_path / file.path
    path.parent.mkdir()
    path.write_bytes(CONTENT.upper())  # same size, other bytes
    assert not download.ready(file, path)
    path.write_bytes(CONTENT + b"x")
    assert not download.ready(file, path)
    path.write_bytes(CONTENT)
    assert download.ready(file, path)
    path.unlink()
    path.mkdir()  # a directory at the asset path
    assert not download.ready(file, path)


def test_a_fetch_publishes_the_checked_file_and_leaves_no_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _serve(monkeypatch, CONTENT, calls)
    file: UrlFile = _file()
    assert download.fetch(file, tmp_path)
    assert (tmp_path / file.path).read_bytes() == CONTENT
    assert sorted(path.name for path in (tmp_path / "weights").iterdir()) == ["a.bin", "a.bin.lock"]
    assert not download.fetch(file, tmp_path), "a ready file is not fetched again"
    assert calls == [file.path]


def test_the_right_hash_at_the_wrong_size_publishes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, CONTENT, [])
    file: UrlFile = _file(size=len(CONTENT) + 1)  # the manifest's size disagrees with the bytes its hash names
    with pytest.raises(RuntimeError, match="not the manifest's"):
        download.fetch(file, tmp_path)
    assert sorted(path.name for path in (tmp_path / "weights").iterdir()) == ["a.bin.lock"]


def test_concurrent_repairs_download_once_and_never_leave_a_gap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _serve(monkeypatch, CONTENT, calls, delay_s=0.3)
    file: UrlFile = _file()
    target: Path = tmp_path / file.path
    target.parent.mkdir()
    target.write_bytes(CONTENT.upper())  # damaged: same size, other bytes
    gaps: list[float] = []
    done = threading.Event()

    def watch() -> None:
        while not done.is_set():
            if not target.is_file():
                gaps.append(time.perf_counter())

    watcher = threading.Thread(target=watch)
    watcher.start()
    results: list[bool] = []
    workers: list[threading.Thread] = [threading.Thread(target=lambda: results.append(download.fetch(file, tmp_path))) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    done.set()
    watcher.join()
    assert calls == [file.path]
    assert sorted(results) == [False, True]
    assert gaps == [], "the damaged file must be replaced, not deleted first"
    assert target.read_bytes() == CONTENT


def test_a_large_file_is_hashed_again_only_when_its_identity_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download, "ALWAYS_HASH_BYTES", 0)
    hashed: list[Path] = []
    real_sha256 = download.sha256_file

    def counting_sha256(path: Path) -> str:
        hashed.append(path)
        return real_sha256(path)

    monkeypatch.setattr(download, "sha256_file", counting_sha256)
    file: UrlFile = _file()
    path: Path = tmp_path / file.path
    path.parent.mkdir()
    path.write_bytes(CONTENT)
    assert download.ready(file, path) and len(hashed) == 1
    assert (tmp_path / "weights" / "a.bin.verified.json").is_file()
    assert download.ready(file, path) and len(hashed) == 1, "an unchanged file is trusted by its stamp"
    os.utime(path, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert download.ready(file, path) and len(hashed) == 2, "a new modification time means hashing again"
    path.write_bytes(CONTENT.upper())  # same size, other bytes, new mtime
    assert not download.ready(file, path)


def test_the_weights_directory_is_named_after_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from open4dgs.birefnet_snapshot import snapshot_dir

    monkeypatch.setenv("FDANYONE_MODEL_DIR", str(tmp_path))
    assert model_dir() == tmp_path / MODELS_KEY
    assert PACKAGE_ROOT / EXAMPLE_CLIPS[0].path == EXAMPLE_VIDEO
    assert len({file.path for file in MODEL_FILES}) == len(MODEL_FILES)
    roots = download.manifests()
    assert [root for root, _ in roots] == [tmp_path / MODELS_KEY, snapshot_dir(tmp_path), PACKAGE_ROOT]
