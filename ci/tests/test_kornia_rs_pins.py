"""kornia-rs pin guard: every Cargo manifest takes the kornia-rs crates from the source packages/kornia-staging uses.

The kornia-staging crates expose kornia-rs types. A package that takes kornia-bow from crates.io and kornia-staging-bow
from here gets two different `BoW` types and does not compile, and CI builds no Rust to notice (dpretrieval, issue #34).
"""

import subprocess
from pathlib import Path
from typing import Any

import tomllib

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEPENDENCY_TABLES: tuple[str, ...] = ("dependencies", "dev-dependencies", "build-dependencies")


def _kornia_rs_sources(manifest: dict[str, Any]) -> dict[str, tuple[str | None, str | None]]:
    """(git, rev) of each kornia-rs crate a manifest declares; (None, None) is crates.io. Skips inherited and path entries."""
    scopes: list[dict[str, Any]] = [manifest, manifest.get("workspace", {}), *manifest.get("target", {}).values()]
    sources: dict[str, tuple[str | None, str | None]] = {}
    for scope in scopes:
        for table in DEPENDENCY_TABLES:
            for name, entry in scope.get(table, {}).items():
                spec: dict[str, Any] = entry if isinstance(entry, dict) else {}
                if name.startswith("kornia-") and not name.startswith("kornia-staging-") and not {"workspace", "path"} & spec.keys():
                    sources[name] = (spec.get("git"), spec.get("rev"))
    return sources


def test_every_kornia_rs_pin_is_kornia_stagings() -> None:
    staging: set[tuple[str | None, str | None]] = set(
        _kornia_rs_sources(tomllib.loads((REPO_ROOT / "packages/kornia-staging/Cargo.toml").read_text())).values()
    )
    assert len(staging) == 1, f"packages/kornia-staging takes kornia-rs from several sources: {staging}"
    listed: str = subprocess.run(["git", "ls-files", "-z", "--", "packages/*Cargo.toml"], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
    offending: list[str] = [
        f"{path}: {name} from {source}"
        for path in listed.split("\0")
        if path
        for name, source in _kornia_rs_sources(tomllib.loads((REPO_ROOT / path).read_text())).items()
        if source not in staging
    ]
    assert not offending, f"kornia-rs crates that do not come from {staging}:\n" + "\n".join(offending)
