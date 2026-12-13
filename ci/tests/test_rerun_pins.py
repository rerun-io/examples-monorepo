"""Rerun pin guards: every rerun-sdk pin, the Rust crates and the patched Rerun checkout follow one Rerun release series.

The conda rerun-sdk pins are `X.Y.*`; the Rust crates come from crates.io at `X.Y`; the canonical viewer patches one
exact tag of that series (`RERUN_TAG`). A bump that misses one pixi lane, recipe or manifest leaves an environment or a
viewer a release behind, and nothing else in CI compiles Rust or solves the macOS lanes to notice.
"""

import re
import subprocess
from pathlib import Path
from typing import Any

import tomllib

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RERUN_GIT: str = "https://github.com/rerun-io/rerun"
PATCHED_GIT: tuple[str, ...] = (
    "https://github.com/emilk/egui.git",
    "https://github.com/rerun-io/egui_crates.git",
    "https://github.com/rerun-io/re_mp4.git",
)
CANONICAL_PREPARE: Path = REPO_ROOT / "packages/canonical-viewer/canonical_viewer/apis/prepare_rerun.py"
CANONICAL_RECIPE: Path = REPO_ROOT / "packages/canonical-viewer/recipe/recipe.yaml"
SDK_RECIPES: tuple[str, ...] = ("packages/slam-rs/recipe.yaml", "packages/insta360-io/recipe.yaml", "recipes/gradio-rerun-src/recipe.yaml")
CRATES_IO: str = "registry+https://github.com/rust-lang/crates.io-index"
DEPENDENCY_TABLES: tuple[str, ...] = ("dependencies", "dev-dependencies", "build-dependencies")
# `re_` crates Rerun publishes outside its release train, with versions of their own.
OWN_VERSIONS: frozenset[str] = frozenset({"re_rav1d", "re_mp4", "re_math"})


def _tracked(pattern: str) -> list[Path]:
    """Every tracked file under packages/ matching `pattern` (untracked target/ trees hold upstream checkouts)."""
    listed: str = subprocess.run(["git", "ls-files", "-z", "--", pattern], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
    return [REPO_ROOT / name for name in listed.split("\0") if name]


def _git_sources(table: dict[str, Any], where: str) -> list[tuple[str, dict[str, Any]]]:
    """(location, entry) for every inline table with a `git` key, at any depth."""
    found: list[tuple[str, dict[str, Any]]] = []
    for key, value in table.items():
        if isinstance(value, dict):
            found += [(f"{where}.{key}", value)] if "git" in value else _git_sources(value, f"{where}.{key}")
    return found


def _conda_rerun_series() -> str:
    """`X.Y` of `[feature.common]`'s `rerun-sdk = { version = "X.Y.*" }`."""
    pin: dict[str, Any] = tomllib.loads((REPO_ROOT / "pixi.toml").read_text())["feature"]["common"]["dependencies"]["rerun-sdk"]
    match: re.Match[str] | None = re.fullmatch(r"(\d+\.\d+)\.\*", pin["version"])
    assert match is not None, f"[feature.common.dependencies] rerun-sdk: expected an X.Y.* pin, got {pin['version']!r}"
    return match.group(1)


def _rerun_tag() -> str:
    match: re.Match[str] | None = re.search(r'^RERUN_TAG: str = "([^"]+)"$', CANONICAL_PREPARE.read_text(), flags=re.MULTILINE)
    assert match is not None, "canonical_viewer/apis/prepare_rerun.py: RERUN_TAG constant not found"
    return match.group(1)


def test_every_pixi_rerun_sdk_pin_is_commons() -> None:
    # The macOS and torch-free lanes restate the pin instead of composing `common`: no linux gate solves them.
    features: dict[str, Any] = tomllib.loads((REPO_ROOT / "pixi.toml").read_text())["feature"]
    common: dict[str, Any] = features["common"]["dependencies"]["rerun-sdk"]
    pins: dict[str, Any] = {}
    for name, feature in features.items():
        tables: dict[str, dict[str, Any]] = {name: feature} | {f"{name}.target.{target}": t for target, t in feature.get("target", {}).items()}
        pins |= {where: table["dependencies"]["rerun-sdk"] for where, table in tables.items() if "rerun-sdk" in table.get("dependencies", {})}
    assert len(pins) > 1, "expected the restated rerun-sdk pins of the macOS and torch-free lanes"
    differing: dict[str, Any] = {where: pin for where, pin in pins.items() if pin != common}
    assert not differing, f"every rerun-sdk pin must equal [feature.common]'s {common}: {differing}"


def test_pixi_exec_task_pins_follow_the_conda_series() -> None:
    # A task that builds its own env with `pixi exec -s 'rerun-sdk ...'` sits outside the lock and the dependency tables.
    expected: str = f"rerun-sdk {_conda_rerun_series()}.*"
    features: dict[str, Any] = tomllib.loads((REPO_ROOT / "pixi.toml").read_text())["feature"]
    commands: dict[str, str] = {}
    for name, feature in features.items():
        for task_name, task in feature.get("tasks", {}).items():
            cmd: str = task if isinstance(task, str) else task.get("cmd", "")
            commands[f"{name}.{task_name}"] = cmd if isinstance(cmd, str) else " ".join(cmd)
    pins: dict[str, list[str]] = {where: re.findall(r"rerun-sdk[ =<>!][^'\"]*", cmd) for where, cmd in commands.items()}
    pins = {where: found for where, found in pins.items() if found}
    assert pins, "expected the lietorch-mojo freeze task's rerun-sdk pin"
    stale: dict[str, list[str]] = {where: found for where, found in pins.items() if any(pin.strip() != expected for pin in found)}
    assert not stale, f"pixi task rerun-sdk pins must be {expected!r}: {stale}"


def test_recipes_pin_the_conda_series() -> None:
    expected: str = f"- rerun-sdk {_conda_rerun_series()}.*"
    for recipe in SDK_RECIPES:
        lines: list[str] = [line.strip() for line in (REPO_ROOT / recipe).read_text().splitlines() if re.match(r"\s*- rerun-sdk\b", line)]
        assert lines, f"{recipe}: no rerun-sdk dependency"
        assert set(lines) == {expected}, f"{recipe}: rerun-sdk dependencies must be {expected!r}: {lines}"


def test_rust_rerun_crates_come_from_crates_io() -> None:
    # Rerun is on crates.io since 0.45; a git dependency on rerun-io/rerun would build a second copy beside it.
    git: list[str] = [
        where
        for manifest in _tracked("packages/*Cargo.toml")
        for where, entry in _git_sources(tomllib.loads(manifest.read_text()), str(manifest.relative_to(REPO_ROOT)))
        if entry["git"].removesuffix(".git") == RERUN_GIT
    ]
    assert not git, f"take the Rerun crates from crates.io, not {RERUN_GIT}: {git}"


def _dependency_tables(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = [manifest.get(table, {}) for table in DEPENDENCY_TABLES]
    tables += [target.get(table, {}) for target in manifest.get("target", {}).values() for table in DEPENDENCY_TABLES]
    return [*tables, manifest.get("workspace", {}).get("dependencies", {})]


def test_rust_rerun_crates_are_the_conda_series() -> None:
    # Third-party crates may lock a Rerun of their own (brush-rerun's 0.36), so this reads what our manifests ask for.
    series: str = _conda_rerun_series()
    stale: list[str] = []
    for manifest in _tracked("packages/*Cargo.toml"):
        for table in _dependency_tables(tomllib.loads(manifest.read_text())):
            for key, entry in table.items():
                spec: dict[str, Any] = entry if isinstance(entry, dict) else {"version": entry}
                crate: str = spec.get("package", key)
                rerun_crate: bool = (crate == "rerun" or crate.startswith("re_")) and crate not in OWN_VERSIONS
                if rerun_crate and "version" in spec and not re.fullmatch(rf"[=^~]?{re.escape(series)}(\.\d+)?", spec["version"]):
                    stale.append(f"{manifest.relative_to(REPO_ROOT)}: {key} = {spec['version']!r}")
    assert not stale, f"Rerun crates must ask for the {series} series of the conda rerun-sdk pin: {stale}"


def test_patched_git_crates_use_one_rev_per_repository() -> None:
    revs: dict[str, dict[str, set[str]]] = {url: {} for url in PATCHED_GIT}
    for manifest in _tracked("packages/*Cargo.toml"):
        relative: str = str(manifest.relative_to(REPO_ROOT))
        for where, entry in _git_sources(tomllib.loads(manifest.read_text()).get("patch", {}).get("crates-io", {}), f"{relative}:patch.crates-io"):
            if entry["git"] in revs:
                revs[entry["git"]].setdefault(str(entry.get("rev")), set()).add(where)
    problems: list[str] = [f"{url}: {by_rev}" for url, by_rev in revs.items() if len(by_rev) > 1 or "None" in by_rev]
    assert not problems, "each patched git repository needs one `rev` across all manifests:\n" + "\n".join(problems)


def test_patched_rerun_checkout_is_the_conda_series() -> None:
    tag: str = _rerun_tag()
    assert tag.startswith(f"{_conda_rerun_series()}."), f"prepare_rerun.py RERUN_TAG {tag!r} must be in the conda rerun-sdk pin's series"


def test_canonical_recipe_version_is_the_checkout_tag() -> None:
    # The conda package's version is the Rerun tag it builds, which the SDK's spawn compares with its own version.
    match: re.Match[str] | None = re.search(r'^  rerun_version: "([^"]+)"$', CANONICAL_RECIPE.read_text(), flags=re.MULTILINE)
    assert match is not None, "packages/canonical-viewer/recipe/recipe.yaml: context.rerun_version not found"
    assert match.group(1) == _rerun_tag(), f"recipe/recipe.yaml rerun_version {match.group(1)!r} must be prepare_rerun.py's RERUN_TAG"


def test_rerun_patch_paths_name_the_checkout_tag() -> None:
    # cargo accepts a path patch of any version, so a stale checkout left on disk would still build.
    checkout: str = f"/rerun-{_rerun_tag()}/"
    paths: dict[str, str] = {}
    for manifest in _tracked("packages/*Cargo.toml"):
        relative: str = str(manifest.relative_to(REPO_ROOT))
        for patches in tomllib.loads(manifest.read_text()).get("patch", {}).values():
            paths |= {f"{relative}:{name}": entry["path"] for name, entry in patches.items() if "/rerun-" in entry.get("path", "")}
    assert paths, "no Cargo.toml patches the Rerun crates to a prepared checkout"
    stale: dict[str, str] = {where: path for where, path in paths.items() if checkout not in path}
    assert not stale, f"[patch] paths must point into a {checkout} checkout: {stale}"


def test_canonical_viewer_builds_one_patched_rerun() -> None:
    # A Rerun crate an extension names but the [patch] list misses comes unpatched from crates.io: a second copy of Rerun,
    # at the checkout's version or any other. Only crates Rerun versions on their own lines may come from the registry.
    independent: frozenset[str] = OWN_VERSIONS | {"re_cdr", "re_walkers", "re_workspace_hack"}
    lock: Path = REPO_ROOT / "packages/canonical-viewer/rust/Cargo.lock"
    unpatched: list[str] = [
        f"{package['name']} {package['version']}"
        for package in tomllib.loads(lock.read_text())["package"]
        if package.get("source") == CRATES_IO
        and (package["name"] == "rerun" or package["name"].startswith("re_"))
        and package["name"] not in independent
    ]
    assert not unpatched, f"add these to [patch.crates-io] in packages/canonical-viewer/rust/Cargo.toml: {unpatched}"
