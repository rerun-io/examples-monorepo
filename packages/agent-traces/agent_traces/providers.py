"""Provider dispatch for multi-provider conversion commands."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from agent_traces import antigravity, claude, codex, opencode
from agent_traces.sources import Discovery, SessionSource


@runtime_checkable
class Provider(Protocol):
    """Provider operations shared by single-file and batch conversion."""

    def is_home(self, home: Path) -> bool: ...
    def matches_file(self, path: Path) -> bool: ...
    def discover(self, home: Path) -> Discovery: ...
    def session_source(self, path: Path) -> SessionSource: ...


PROVIDERS: tuple[Provider, ...] = (claude, codex, antigravity, opencode)
"""Registered providers in home-detection order."""

FILE_PROVIDERS: tuple[Provider, ...] = (opencode, antigravity, codex, claude)
"""Single-file detection order; Claude is the JSONL fallback."""


def provider_for_home(home: Path) -> Provider:
    """Select the provider matching a home directory layout."""
    resolved: Path = home.expanduser()
    for provider in PROVIDERS:
        if provider.is_home(resolved):
            return provider
    raise ValueError(f"{resolved}: no Claude, Codex, Antigravity or opencode home layout found")


def provider_for(path: Path) -> Provider:
    """Detect a home by layout or a transcript by provider-owned file predicates."""
    path = path.expanduser()
    if not path.is_file():
        return provider_for_home(path)
    return next(provider for provider in FILE_PROVIDERS if provider.matches_file(path))


def session_source(path: Path) -> SessionSource:
    """Resolve a single transcript using its detected provider."""
    return provider_for(path).session_source(path)
