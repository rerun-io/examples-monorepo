"""Where the app keeps files: results stay, and what people upload goes a day after its last use.

Gradio's own ``delete_cache`` is not enough. It knows only the files of its own process, so it misses what a stopped app left, and it
counts from the upload, not from the run.
"""

import contextlib
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

RESULTS: Path = Path("~/h3-edit-results")
"""One folder per run. The app never deletes a result."""
KEEP_SECONDS: float = 24 * 3600.0
"""How long uploads, and Gradio's copies of results, stay after their last use."""
CLEAN_SECONDS: float = 600.0
"""How often the app looks for files that are too old."""


def app_cache() -> Path:
    """The folder for uploads and copies. Not an option: everything old in it is deleted, so it must belong to this app alone."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "h3-edit-app"


def private_folder(path: Path) -> Path:
    """Make a folder that only its owner can open; one that exists stays as it is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def delete_old(folder: Path, seconds: float) -> None:
    """Delete the files below ``folder`` that nobody used for ``seconds``, and the folders that are empty then. Links are not followed."""
    limit: float = time.time() - seconds
    for parent, folders, files in os.walk(folder, topdown=False):
        here: Path = Path(parent)
        gone: bool = False
        for path in [here / name for name in files] + [here / name for name in folders if (here / name).is_symlink()]:
            try:
                if path.lstat().st_mtime < limit:
                    path.unlink()
                    gone = True
            except FileNotFoundError:
                continue  # Gradio, or a second app, was faster
        try:
            if here != folder and (gone or here.stat().st_mtime < limit):
                here.rmdir()
        except OSError:
            continue  # not empty


@dataclass(frozen=True, slots=True)
class AppFiles:
    """The two folders of the app."""

    results: Path = RESULTS
    """For finished videos."""
    cache: Path = field(default_factory=app_cache)
    """For uploads and copies."""

    def prepare(self) -> None:
        """Make the folders, give the cache to Gradio, and clean it up now and from then on.

        Call it before the page is built: Gradio reads its folder then.

        Raises:
            ValueError: If the results would lie where files are deleted, or the cache is a link: then other files would go.
        """
        if self.cache.is_symlink():
            raise ValueError(f"{self.cache} is a link. The app deletes old files there, so it must be a folder of its own.")
        results, cache = self.results.expanduser().resolve(), self.cache.resolve()
        if results.is_relative_to(cache):
            raise ValueError(f"The results cannot go to {results}: the app deletes old files in {cache}.")
        private_folder(results)
        private_folder(cache).chmod(0o700)
        os.environ["GRADIO_TEMP_DIR"] = str(self.cache)

        def clean() -> None:
            while True:
                delete_old(cache, KEEP_SECONDS)
                time.sleep(CLEAN_SECONDS)

        threading.Thread(target=clean, name="h3-edit-clean", daemon=True).start()

    def for_page(self, result: Path) -> Path:
        """A copy of a result that Gradio may show. The folder of the results stays closed to the page."""
        copy: Path = private_folder(private_folder(self.cache) / result.parent.name) / result.name
        shutil.copyfile(result, copy)
        return copy

    def used(self, video: Path) -> None:
        """The day of an upload begins again. A video from elsewhere is left alone."""
        if video.is_file() and video.resolve().is_relative_to(self.cache.resolve()):
            with contextlib.suppress(FileNotFoundError):  # the clean-up was faster; the run says so
                os.utime(video)
