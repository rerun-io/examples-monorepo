"""The app's folders: results stay and are private; uploads and copies go a day after their last use, and nothing else goes."""

import os
import time
from pathlib import Path

import pytest

from h3_edit.gradio_ui import files as module
from h3_edit.gradio_ui.files import AppFiles, delete_old, private_folder

DAY: float = 24 * 3600.0


def aged(path: Path, hours: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"made up")
    os.utime(path, (time.time() - hours * 3600,) * 2)
    return path


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_a_new_folder_is_private_and_an_old_one_keeps_its_mode(tmp_path: Path) -> None:
    assert mode(private_folder(tmp_path / "new")) == 0o700
    (tmp_path / "old").mkdir(mode=0o755)
    assert mode(private_folder(tmp_path / "old")) == 0o755


def test_files_go_after_a_day_with_their_empty_folders(tmp_path: Path) -> None:
    old, young = aged(tmp_path / "a/old.mp4", 25), aged(tmp_path / "b/young.mp4", 23)
    delete_old(tmp_path, DAY)
    assert not old.parent.exists() and young.is_file() and tmp_path.is_dir()


def test_what_a_link_points_to_stays(tmp_path: Path) -> None:
    """Only the link itself goes, to a file or to a folder."""
    video: Path = aged(tmp_path / "elsewhere/video.mp4", 100)
    cache: Path = private_folder(tmp_path / "cache")
    (cache / "file").symlink_to(video)
    (cache / "folder").symlink_to(video.parent)
    for link in cache.iterdir():
        os.utime(link, (time.time() - 2 * DAY,) * 2, follow_symlinks=False)
    delete_old(cache, DAY)
    assert video.is_file() and not list(cache.iterdir())


def test_the_day_begins_with_the_last_run(tmp_path: Path) -> None:
    files: AppFiles = AppFiles(tmp_path / "results", tmp_path / "cache")
    upload: Path = aged(tmp_path / "cache/x/clip.mp4", 23.9)
    files.used(upload)
    assert time.time() - upload.stat().st_mtime < 60


def test_a_video_that_is_not_an_upload_keeps_its_time(tmp_path: Path) -> None:
    video: Path = aged(tmp_path / "mine/clip.mp4", 50)
    AppFiles(tmp_path / "results", tmp_path / "cache").used(video)
    assert time.time() - video.stat().st_mtime > 49 * 3600


def test_results_may_not_lie_where_files_are_deleted(tmp_path: Path) -> None:
    for results in (tmp_path / "cache", tmp_path / "cache/results", tmp_path / "x/../cache/y"):
        with pytest.raises(ValueError, match="results"):
            AppFiles(results, tmp_path / "cache").prepare()


def test_the_app_cleans_up_what_an_earlier_one_left(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Gradio gets a folder of the app's own, whatever the environment says: others may share that one."""
    shared: Path = aged(tmp_path / "gradio/theirs.mp4", 100)
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(shared.parent))
    left: Path = aged(tmp_path / "cache/a/left.rrd", 30)
    result: Path = aged(tmp_path / "results/run/video.mp4", 1000)
    monkeypatch.setattr(module, "CLEAN_SECONDS", 0.05)
    AppFiles(tmp_path / "results", tmp_path / "cache").prepare()
    assert os.environ["GRADIO_TEMP_DIR"] == str(tmp_path / "cache") and mode(tmp_path / "cache") == 0o700
    later: Path = aged(tmp_path / "cache/b/later.mp4", 30)
    for _ in range(100):
        if not later.exists():
            break
        time.sleep(0.05)
    assert not left.exists() and not later.exists() and result.is_file() and shared.is_file()


def test_the_default_folders_are_in_the_home_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    files: AppFiles = AppFiles()
    assert files.results.expanduser() == tmp_path / "h3-edit-results" and files.cache == tmp_path / ".cache/h3-edit-app"


def test_a_cache_that_is_a_link_is_refused(tmp_path: Path) -> None:
    """Else everything old behind the link would go."""
    theirs: Path = aged(tmp_path / "theirs/video.mp4", 100)
    theirs.parent.chmod(0o755)
    (tmp_path / "cache").symlink_to(theirs.parent)
    with pytest.raises(ValueError, match="link"):
        AppFiles(tmp_path / "results", tmp_path / "cache").prepare()
    assert theirs.is_file() and mode(theirs.parent) == 0o755


def test_an_upload_that_goes_at_the_same_moment_is_no_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    upload: Path = aged(tmp_path / "cache/clip.mp4", 1)
    monkeypatch.setattr(Path, "is_file", lambda _self: True)
    upload.unlink()
    AppFiles(tmp_path / "results", tmp_path / "cache").used(upload)
