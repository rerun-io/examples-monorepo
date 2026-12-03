"""Shared fixtures. No module-level workspace imports: pytest-beartype instruments canonical_viewer after this loads."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def canonical_viewer() -> Path:
    """The built rerun-canonical binary (``CANONICAL_VIEWER_BIN`` names another build); skips when it is missing."""
    import os

    from canonical_viewer import CANONICAL_VIEWER

    binary: Path = Path(os.environ.get("CANONICAL_VIEWER_BIN", CANONICAL_VIEWER))
    if not binary.is_file():
        pytest.skip(f"{binary} is missing: run `pixi run -e canonical-viewer-dev canonical-viewer-build`")
    return binary
