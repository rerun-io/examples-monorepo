"""The manifest download: in place means every file at its size; a fetch is hashed, published by rename, once."""

import hashlib
import threading
import time
from pathlib import Path

import pytest

from fdanyone.assets import EXAMPLE_CLIPS, MODEL_FILES, UrlFile
from fdanyone_rerun import download
from fdanyone_rerun.assets import EXAMPLE_VIDEO, MODELS_KEY, PACKAGE_ROOT, model_dir

CONTENT: bytes = b"pinned weights\n"


def _file(path: str = "weights/a.bin", content: bytes = CONTENT) -> UrlFile:
    return UrlFile(path, len(content), hashlib.sha256(content).hexdigest(), "https://example.invalid/a.bin")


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


def test_a_file_of_another_size_is_missing(tmp_path: Path) -> None:
    file: UrlFile = _file()
    (tmp_path / "weights").mkdir()
    (tmp_path / file.path).write_bytes(CONTENT + b"x")
    assert download.missing([file], tmp_path) == [file]
    (tmp_path / file.path).write_bytes(CONTENT)
    assert download.missing([file], tmp_path) == []


def test_a_fetch_publishes_the_checked_file_and_leaves_no_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _serve(monkeypatch, CONTENT, calls)
    file: UrlFile = _file()
    (tmp_path / "weights").mkdir()
    (tmp_path / file.path).write_bytes(b"damaged")  # another size: replaced
    assert download.fetch(file, tmp_path).read_bytes() == CONTENT
    assert sorted(path.name for path in (tmp_path / "weights").iterdir()) == ["a.bin", "a.bin.lock"]
    assert calls == [file.path]


def test_a_wrong_hash_publishes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, b"other contents!", [])  # same size, other bytes
    file: UrlFile = _file()
    with pytest.raises(RuntimeError, match="SHA-256"):
        download.fetch(file, tmp_path)
    assert sorted(path.name for path in (tmp_path / "weights").iterdir()) == ["a.bin.lock"]


def test_concurrent_fetches_download_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _serve(monkeypatch, CONTENT, calls, delay_s=0.2)
    file: UrlFile = _file()
    threads: list[threading.Thread] = [threading.Thread(target=download.fetch, args=(file, tmp_path)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls == [file.path]
    assert (tmp_path / file.path).read_bytes() == CONTENT


def test_the_weights_directory_is_named_after_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FDANYONE_MODEL_DIR", str(tmp_path))
    assert model_dir() == tmp_path / MODELS_KEY
    assert PACKAGE_ROOT / EXAMPLE_CLIPS[0].path == EXAMPLE_VIDEO
    assert len({file.path for file in MODEL_FILES}) == len(MODEL_FILES)
