"""Rerun pin guards: the Rust crates and the patched Rerun checkout follow the conda rerun-sdk pin.

Every Rust package takes the Rerun crates (`rerun`, `re_*`) from crates.io at the conda pin's release series; the
canonical viewer and depth-video-viewer redirect them through `[patch.crates-io]` to the patched checkout of one exact
tag (`RERUN_TAG` in canonical_viewer/apis/prepare_rerun.py), which the conda package rerun-canonical carries as its
version. A bump that misses one manifest builds a second Rerun or a viewer a release behind, and nothing else in CI
compiles Rust to notice.
"""

import re
import subprocess
from pathlib import Path
from typing import Any

import tomllib

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RERUN_GIT: str = "https://github.com/rerun-io/rerun"
# Crates named re_* that Rerun publishes outside its main repository, or (re_workspace_hack) as an empty crates.io stub.
NOT_IN_RERUN_REPO: frozenset[str] = frozenset({"re_cdr", "re_math", "re_mp4", "re_rav1d", "re_walkers", "re_workspace_hack"})
# Rerun 0.46 builds against released egui, egui_crates and re_mp4; a git patch of them would build a second egui.
EGUI_GIT: tuple[str, ...] = (
    "https://github.com/emilk/egui.git",
    "https://github.com/rerun-io/egui_crates.git",
    "https://github.com/rerun-io/re_mp4.git",
)
CANONICAL_PREPARE: Path = REPO_ROOT / "packages/canonical-viewer/canonical_viewer/apis/prepare_rerun.py"
CANONICAL_RECIPE: Path = REPO_ROOT / "packages/canonical-viewer/recipe/recipe.yaml"
CANONICAL_LOCK: Path = REPO_ROOT / "packages/canonical-viewer/rust/Cargo.lock"


def _cargo_manifests() -> list[Path]:
    """Every tracked Cargo.toml under packages/ (untracked target/ trees hold upstream checkouts)."""
    listed: str = subprocess.run(
        ["git", "ls-files", "-z", "--", "packages/*Cargo.toml"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout
    return [REPO_ROOT / name for name in listed.split("\0") if name.endswith("/Cargo.toml")]


def _is_rerun_crate(name: str) -> bool:
    return name == "rerun" or (name.startswith("re_") and name not in NOT_IN_RERUN_REPO)


def _rerun_dependencies(table: dict[str, Any], where: str) -> list[tuple[str, str | dict[str, Any]]]:
    """(location, spec) for every Rerun crate in a dependency table, at any depth (workspace, target, dev, build)."""
    found: list[tuple[str, str | dict[str, Any]]] = []
    for key, value in table.items():
        if key == "patch":
            continue
        if key.endswith("dependencies") and isinstance(value, dict):
            for name, spec in value.items():
                crate: str = spec.get("package", name) if isinstance(spec, dict) else name
                if _is_rerun_crate(crate):
                    found.append((f"{where}.{key}.{name}", spec))
        elif isinstance(value, dict):
            found += _rerun_dependencies(value, f"{where}.{key}")
    return found


def _conda_rerun_series() -> str:
    pin: dict[str, Any] = tomllib.loads((REPO_ROOT / "pixi.toml").read_text())["feature"]["common"]["dependencies"]["rerun-sdk"]
    match: re.Match[str] | None = re.fullmatch(r"(\d+\.\d+)\.\*", pin["version"])
    assert match is not None, f"[feature.common.dependencies] rerun-sdk: expected an X.Y.* pin, got {pin['version']!r}"
    return match.group(1)


def _constant(script: Path, name: str) -> str:
    match: re.Match[str] | None = re.search(rf'^{name}: str = "([^"]+)"$', script.read_text(), flags=re.MULTILINE)
    assert match is not None, f"{script.relative_to(REPO_ROOT)}: {name} constant not found"
    return match.group(1)


def _rerun_tag() -> str:
    return _constant(CANONICAL_PREPARE, "RERUN_TAG")


def test_patched_rerun_checkout_is_in_the_conda_pin_series() -> None:
    tag: str = _rerun_tag()
    series: str = _conda_rerun_series()
    assert re.fullmatch(rf"{re.escape(series)}\.\d+", tag), (
        f"prepare_rerun.py RERUN_TAG {tag!r} must be a {series}.x release (the conda rerun-sdk pin)"
    )


def test_rust_rerun_crates_use_the_conda_pin_series() -> None:
    series: str = _conda_rerun_series()
    found: dict[str, str] = {}
    for manifest in _cargo_manifests():
        relative: str = str(manifest.relative_to(REPO_ROOT))
        for where, spec in _rerun_dependencies(tomllib.loads(manifest.read_text()), relative):
            if isinstance(spec, dict) and spec.get("workspace") is True:
                continue
            if isinstance(spec, dict) and "git" in spec:
                found[where] = f"git {spec['git']}"
                continue
            version: str = spec if isinstance(spec, str) else str(spec.get("version"))
            found[where] = version
    assert found, "no Cargo.toml depends on a Rerun crate"
    wrong: dict[str, str] = {where: req for where, req in found.items() if not re.fullmatch(rf"[=^~]?{re.escape(series)}(\.\d+)?", req)}
    assert not wrong, f"Rerun crates must come from crates.io at version {series!r} (the conda rerun-sdk pin): {wrong}"


def test_no_manifest_patches_the_egui_family_from_git() -> None:
    stale: list[str] = []
    for manifest in _cargo_manifests():
        relative: str = str(manifest.relative_to(REPO_ROOT))
        for name, spec in tomllib.loads(manifest.read_text()).get("patch", {}).get("crates-io", {}).items():
            if isinstance(spec, dict) and spec.get("git") in EGUI_GIT:
                stale.append(f"{relative}:{name}")
    assert not stale, "Rerun takes egui, egui_crates and re_mp4 from crates.io; remove these git patches: " + ", ".join(stale)


def test_canonical_recipe_version_is_the_rerun_tag() -> None:
    # The conda package's version is the Rerun tag it builds, which the SDK's spawn compares with its own version.
    match: re.Match[str] | None = re.search(r'^  rerun_version: "([^"]+)"$', CANONICAL_RECIPE.read_text(), flags=re.MULTILINE)
    assert match is not None, "packages/canonical-viewer/recipe/recipe.yaml: context.rerun_version not found"
    assert match.group(1) == _rerun_tag(), f"recipe/recipe.yaml rerun_version {match.group(1)!r} must be prepare_rerun.py's RERUN_TAG"


def test_rerun_patch_paths_name_the_rerun_tag() -> None:
    # cargo accepts a path patch of any compatible version, so a stale checkout left on disk would still build.
    checkout: str = f"/rerun-{_rerun_tag()}/"
    paths: dict[str, str] = {}
    for manifest in _cargo_manifests():
        relative: str = str(manifest.relative_to(REPO_ROOT))
        for source, crates in tomllib.loads(manifest.read_text()).get("patch", {}).items():
            paths |= {
                f"{relative}:patch.{source}.{name}": spec.get("path", f"git {spec.get('git')}")
                for name, spec in crates.items()
                if _is_rerun_crate(name)
            }
    assert paths, "no Cargo.toml patches a Rerun crate to a prepared checkout"
    stale: dict[str, str] = {where: path for where, path in paths.items() if checkout not in path}
    assert not stale, f"Rerun crate patches must point into a {checkout} checkout: {stale}"


def test_canonical_viewer_builds_one_patched_rerun() -> None:
    # A Rerun crate an extension names but [patch.crates-io] misses comes from crates.io unpatched: a second Rerun.
    lock: dict[str, Any] = tomllib.loads(CANONICAL_LOCK.read_text())
    unpatched: list[str] = sorted(
        f"{package['name']} {package['version']} ({package['source']})"
        for package in lock["package"]
        if _is_rerun_crate(package["name"]) and "source" in package
    )
    assert not unpatched, (
        "add these to [patch.crates-io] in packages/canonical-viewer/rust/Cargo.toml (or, if Rerun publishes them "
        f"outside its repository, to NOT_IN_RERUN_REPO): {unpatched}"
    )
