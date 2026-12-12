"""Prepare ``target/patch/rerun-<tag>/`` for robocap-live: the canonical viewer's pinned Rerun with one of its patches,
``rerun-<tag>-proxy-slow-reader.patch`` (a stalled gRPC reader skips its oldest messages instead of blocking the run's
stream). The tag, the commit and the preparation are canonical-viewer's, so a Rerun bump moves both checkouts.
"""

import os
import sys
from pathlib import Path

PACKAGE_DIR: Path = Path(__file__).resolve().parents[1]
CANONICAL_DIR: Path = PACKAGE_DIR.parent / "canonical-viewer"
sys.path.insert(0, str(CANONICAL_DIR))

from canonical_viewer.apis.prepare_rerun import RERUN_COMMIT, RERUN_TAG, prepare_tree, rerun_archive  # noqa: E402


def main() -> None:
    """Prepare the checkout unless an identical one is already there."""
    cargo_home: Path = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")))
    destination: Path = PACKAGE_DIR / "target" / "patch" / f"rerun-{RERUN_TAG}"
    built: bool = prepare_tree(
        destination,
        lambda: rerun_archive(cargo_home),
        source_id=RERUN_COMMIT,
        patches=[CANONICAL_DIR / f"patches/rerun-{RERUN_TAG}-proxy-slow-reader.patch"],
    )
    print(f"{destination}: {'prepared' if built else 'unchanged'}")


if __name__ == "__main__":
    main()
