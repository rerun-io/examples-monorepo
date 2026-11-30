"""``python -m fdanyone_rerun.download``: every file 4DAnyone needs, from the pins in ``fdanyone.assets`` and
``open4dgs.birefnet_snapshot``.

Each file is pinned to an immutable source with its size and SHA-256. One test, :func:`ready`, says a file is in place:
a regular file of that size and that SHA-256. Files up to :data:`ALWAYS_HASH_BYTES` (code, configs, clips) are hashed
on every check. A larger weight is hashed once, and a stamp beside it (``<name>.verified.json``) records the file's
inode, modification time and size; it is hashed again whenever one of them changes. A file that is not ready is fetched
into a temporary directory beside it, checked against its size and SHA-256, and published with ``os.replace``, which
swaps it in whole: a damaged file is replaced, never deleted first. One process at a time per file:
``trtkit.artifacts.build_once`` asks :func:`ready` before and under its ``flock``, which holds across hosts on our NAS
(NFSv3 forwards it to the server's lock manager).

The store's weights directories were seeded by hard links from an older flat layout that older checkouts may still
write. Those writers publish by rename, which gives the flat path a new inode and leaves ours alone; a write in place
would change the modification time and so fail the stamp.
"""

import os
import shutil
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from open4dgs.birefnet_snapshot import BIREFNET_FILES, BIREFNET_REPO_ID, BIREFNET_REVISION, snapshot_dir
from serde import SerdeError, serde
from serde.json import from_json, to_json

from fdanyone.assets import EXAMPLE_CLIPS, MODEL_FILES, HubFile, UrlFile
from fdanyone.io import sha256_file
from fdanyone_rerun.assets import PACKAGE_ROOT, model_dir, model_store

ALWAYS_HASH_BYTES: int = 64 * 1024 * 1024
"""Files up to this size are hashed on every check: BiRefNet's code and configs, the clips, the small weights."""
BIREFNET_HUB_FILES: tuple[HubFile, ...] = tuple(
    HubFile(file.name, file.size, file.sha256, BIREFNET_REPO_ID, BIREFNET_REVISION, file.name) for file in BIREFNET_FILES
)
"""open4dgs's BiRefNet snapshot as fetchable files, relative to :func:`open4dgs.birefnet_snapshot.snapshot_dir`."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class VerifiedIdentity:
    """A weight file as it was when its SHA-256 last matched: ``<name>.verified.json`` beside it."""

    inode: int
    """``st_ino``."""
    mtime_ns: int
    """``st_mtime_ns``."""
    size: int
    """Bytes."""
    sha256: str
    """The digest that matched (the manifest's)."""


def _stamp(path: Path) -> Path:
    return path.with_name(f"{path.name}.verified.json")


def _identity(path: Path, sha256: str) -> VerifiedIdentity:
    status: os.stat_result = path.stat()
    return VerifiedIdentity(status.st_ino, status.st_mtime_ns, status.st_size, sha256)


def _record(path: Path, sha256: str) -> None:
    """Write the stamp of ``path``, whose contents have just matched ``sha256`` (temp file, then rename)."""
    stamp: Path = _stamp(path)
    staged: Path = stamp.with_name(f".{stamp.name}.{os.getpid()}")
    staged.write_text(to_json(_identity(path, sha256)))
    staged.replace(stamp)


def _recorded(path: Path) -> VerifiedIdentity | None:
    try:
        return from_json(VerifiedIdentity, _stamp(path).read_text())
    except FileNotFoundError:
        return None
    except (SerdeError, ValueError):  # a damaged stamp: hash the file again
        return None


def _matches(file: HubFile | UrlFile, path: Path) -> bool:
    """``path`` has ``file``'s size and SHA-256 (hashes whatever the size)."""
    return path.stat().st_size == file.size and sha256_file(path) == file.sha256


def ready(file: HubFile | UrlFile, path: Path) -> bool:
    """Whether ``path`` is ``file``: a regular file of its size and SHA-256 (a large one: per its stamp, see the module)."""
    if not path.is_file() or path.stat().st_size != file.size:
        return False
    if file.size <= ALWAYS_HASH_BYTES:
        return sha256_file(path) == file.sha256
    if _recorded(path) == _identity(path, file.sha256):
        return True
    if sha256_file(path) != file.sha256:
        return False
    _record(path, file.sha256)
    return True


def missing(files: Sequence[HubFile | UrlFile], root: Path) -> list[HubFile | UrlFile]:
    """The files of ``files`` that are not :func:`ready` under ``root``."""
    return [file for file in files if not ready(file, root / file.path)]


def _download(file: HubFile | UrlFile, staging: Path) -> Path:
    """Fetch ``file`` into the empty directory ``staging``; returns where it landed."""
    if isinstance(file, UrlFile):
        target: Path = staging / Path(file.path).name
        urllib.request.urlretrieve(file.url, target)
        return target
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(file.repo_id, file.remote_path, revision=file.revision, repo_type=file.repo_type, local_dir=staging))


def fetch(file: HubFile | UrlFile, root: Path) -> bool:
    """Make ``root / file.path`` :func:`ready`: download, check size and SHA-256, publish with ``os.replace``, once across
    processes.

    Returns:
        Whether this call published the file (False: it was ready, or another process published it first).

    Raises:
        RuntimeError: When the download is not the manifest's file (nothing is published).
    """
    from trtkit.artifacts import build_once  # trtkit imports torch (0.6 s): only a fetch pays for it

    target: Path = root / file.path
    target.parent.mkdir(parents=True, exist_ok=True)
    published: list[bool] = []

    def build() -> None:
        staging: Path = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
        try:
            downloaded: Path = _download(file, staging)
            if not _matches(file, downloaded):
                raise RuntimeError(f"{file.path}: the download is not the manifest's {file.size} bytes / SHA-256 {file.sha256}; nothing was published")
            downloaded.replace(target)  # one rename: readers see the old file or the new one, never no file
            if file.size > ALWAYS_HASH_BYTES:
                _record(target, file.sha256)
            published.append(True)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    build_once(target, build, ready=lambda path: ready(file, path))
    return bool(published)


def manifests() -> tuple[tuple[Path, Sequence[HubFile | UrlFile]], ...]:
    """Each root and the files that go under it: the weights, BiRefNet's snapshot, the example clips."""
    return ((model_dir(), MODEL_FILES), (snapshot_dir(model_store()), BIREFNET_HUB_FILES), (PACKAGE_ROOT, EXAMPLE_CLIPS))


def ensure_assets(roots: Sequence[tuple[Path, Sequence[HubFile | UrlFile]]]) -> int:
    """Fetch every file that is not :func:`ready` under its root.

    Returns:
        How many files this call published.
    """
    published: int = 0
    for root, files in roots:
        for file in missing(files, root):
            print(f"[fdanyone-rerun] fetching {file.path} ({file.size / 1e9:.2f} GB) into {root}")
            published += int(fetch(file, root))
    return published


def main() -> None:
    roots: tuple[tuple[Path, Sequence[HubFile | UrlFile]], ...] = manifests()
    published: int = ensure_assets(roots)
    total: int = sum(len(files) for _, files in roots)
    print(f"[fdanyone-rerun] {total} files in place ({published} fetched); weights in {model_dir()}")


if __name__ == "__main__":
    main()
