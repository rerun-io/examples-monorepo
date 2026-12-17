"""Provider dispatch for multi-provider conversion commands."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from agent_traces import antigravity, claude, codex, opencode
from agent_traces.sources import Discovery, SessionSource, iter_jsonl


@runtime_checkable
class Provider(Protocol):
    """Provider operations shared by single-file and batch conversion."""

    name: str
    """Canonical provider identifier."""

    def is_home(self, home: Path) -> bool: ...
    def matches_path(self, path: Path) -> bool: ...
    def matches_record(self, raw: dict[str, object]) -> bool: ...
    def discover(self, home: Path) -> Discovery: ...
    def session_source(self, path: Path) -> SessionSource: ...


PROVIDERS: tuple[Provider, ...] = (claude, codex, antigravity, opencode)
"""Registered providers in home-detection order."""

FILE_PROVIDERS: tuple[Provider, ...] = (opencode, antigravity, codex, claude)
"""Single-file detection order (specific formats before JSONL fallback)."""


def provider_for_home(home: Path) -> Provider:
    """Select the provider matching a home directory layout."""
    resolved: Path = home.expanduser()
    for provider in PROVIDERS:
        if provider.is_home(resolved):
            return provider
    names: str = ", ".join(provider.name for provider in PROVIDERS)
    raise ValueError(f"{resolved}: no supported home layout found ({names})")


def provider_for(path: Path) -> Provider:
    """Detect a home by layout or a transcript by provider-owned file predicates."""
    path = path.expanduser()
    if not path.is_file():
        return provider_for_home(path)
    for provider in FILE_PROVIDERS:
        if provider.matches_path(path):
            return provider
    for raw in iter_jsonl(path, lambda record, _index: record, skipped=None):
        for provider in FILE_PROVIDERS:
            if provider.matches_record(raw):
                return provider
        raise ValueError(f"{path}: unrecognized transcript format")
    raise ValueError(f"{path}: no decodable records")


def session_source(path: Path) -> SessionSource:
    """Resolve a single transcript using its detected provider."""
    return provider_for(path).session_source(path)
