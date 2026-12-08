"""somafit's fixtures. No workspace package at module level (AGENTS.md, Beartype): somafit is imported inside the helpers."""

import pytest


@pytest.fixture(scope="session")
def assets() -> None:
    """Skip without the MANO pickles or the pinned SOMA-X snapshot in the Hugging Face cache: a test never downloads
    (``assets.soma_assets(download=True)`` or the dataforge-soma-x step fetch them)."""
    from assets import missing

    if absent := missing():
        pytest.skip(f"needs local assets: {', '.join(absent)}")
