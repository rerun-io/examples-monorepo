"""``python -m fdanyone_rerun.download``: every file 4DAnyone needs, from the one manifest in ``fdanyone.assets``.

Each file is pinned to an immutable source with its size and SHA-256 (``MODEL_FILES``, ``EXAMPLE_CLIPS``). A file is in
place when it exists with that size. A missing one, or one of another size, is fetched into a temporary directory beside
it, checked against its SHA-256 and published by rename, one process at a time per file: ``trtkit.artifacts.build_once``
locks with ``flock``, which holds across hosts on our NAS (NFSv3 forwards it to the server's lock manager). The weights
live under :func:`fdanyone_rerun.assets.model_dir`, whose name carries a digest of the manifest, so checkouts on other
pins never read or replace each other's files.
"""

import shutil
import tempfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from fdanyone.assets import EXAMPLE_CLIPS, MODEL_FILES, HubFile, UrlFile
from fdanyone.io import sha256_file
from fdanyone_rerun.assets import PACKAGE_ROOT, model_dir


def missing(files: Sequence[HubFile | UrlFile], root: Path) -> list[HubFile | UrlFile]:
    """The files of ``files`` that ``root`` does not hold at their size."""
    return [file for file in files if not ((root / file.path).is_file() and (root / file.path).stat().st_size == file.size)]


def _download(file: HubFile | UrlFile, staging: Path) -> Path:
    """Fetch ``file`` into the empty directory ``staging``; returns where it landed."""
    if isinstance(file, UrlFile):
        target: Path = staging / Path(file.path).name
        urllib.request.urlretrieve(file.url, target)
        return target
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(file.repo_id, file.remote_path, revision=file.revision, repo_type=file.repo_type, local_dir=staging))


def fetch(file: HubFile | UrlFile, root: Path) -> Path:
    """Put ``file`` at ``root / file.path``: download, check the SHA-256, publish by rename, once across processes.

    Raises:
        RuntimeError: When the download does not have the manifest's SHA-256 (nothing is published).
    """
    from trtkit.artifacts import build_once  # trtkit imports torch (0.6 s): only a fetch pays for it

    target: Path = root / file.path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size != file.size:
        target.unlink()  # not the manifest's file; published files are complete, so this is damage, not a writer

    def build() -> None:
        staging: Path = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
        try:
            downloaded: Path = _download(file, staging)
            digest: str = sha256_file(downloaded)
            if digest != file.sha256:
                raise RuntimeError(f"{file.path}: SHA-256 {digest}, the manifest pins {file.sha256}; nothing was published")
            downloaded.replace(target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    return build_once(target, build)


def ensure_assets(models: Path, package: Path) -> int:
    """Fetch every manifest file that is not in place: the weights under ``models``, the example clips under ``package``.

    Returns:
        How many files were fetched.
    """
    fetched: int = 0
    for root, files in ((models, MODEL_FILES), (package, EXAMPLE_CLIPS)):
        for file in missing(files, root):
            print(f"[fdanyone-rerun] fetching {file.path} ({file.size / 1e9:.2f} GB) into {root}")
            fetch(file, root)
            fetched += 1
    return fetched


def main() -> None:
    models: Path = model_dir()
    fetched: int = ensure_assets(models, PACKAGE_ROOT)
    print(f"[fdanyone-rerun] {len(MODEL_FILES) + len(EXAMPLE_CLIPS)} files in place ({fetched} fetched); weights in {models}")


if __name__ == "__main__":
    main()
