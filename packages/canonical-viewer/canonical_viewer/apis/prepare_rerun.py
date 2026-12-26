"""Prepare patched Rerun and crates.io trees under ``target/patch/`` for canonical-viewer's Cargo workspace."""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from canonical_viewer import PACKAGE_DIR

RERUN_URL, RERUN_COMMIT = "https://github.com/rerun-io/rerun", "cbc4c16f4af28891557a228e0148ec82b38386c0"
RERUN_TAG: str = "0.46.1"
PROXY_SLOW_READER_PATCH: str = "patches/rerun-0.46.1-proxy-slow-reader.patch"
SDK_PATCHES: tuple[str, ...] = (PROXY_SLOW_READER_PATCH,)
RERUN_PATCHES: tuple[str, ...] = (
    "patches/re_viewer-0.46.1-extension-hooks.patch",
    "patches/re_renderer-0.46.1-remapped-shader-path.patch",  # kache remaps crate root to /proc/self/cwd
    "patches/re_renderer-0.46.1-webkit-webgpu.patch",  # iPadOS/iOS WebKit WebGPU for gsplat compute kernels
    "patches/re_renderer-0.46.1-zero-copy-video-frame.patch",  # WebGPU importExternalTexture avoids WebKit's blocking 3 ms video copy
    PROXY_SLOW_READER_PATCH,  # stalled live-proxy reader skips oldest messages instead of blocking
    "patches/re_chunk_store-0.46.1-time-index-inline-ids.patch",  # catalog index memory: inline single chunk id
    "patches/rerun-0.46.1-footer-manifest-compact.patch",  # catalog index memory: compact footer manifest
    "patches/re_log_encoding-0.46.1-shared-schema-fields.patch",  # catalog index memory: share equal schema Arrow fields
    "patches/rerun-0.46.1-headless-render-every-step.patch",  # headless viewer draws every step so GPU picks never read stale slots
    "patches/re_view_spatial-0.46.1-pickable-rect-exports.patch",  # extension visualizers attach stock pickable rects
    "patches/rerun-0.46.1-ios-build.patch",  # iOS: rfd-ios-stub dep swap, no clipboard/wayland/x11 eframe features, unnamed main thread
    "patches/re_viewer-0.46.1-ios-host-bridge.patch",  # iOS: safe-area insets for a host overlay, narrow top bar when insets set
    "patches/re_video-0.46.1-videotoolbox.patch",  # iOS: external decoder hook + opt-in ApplePixelBuffer handle (decoder lives in rerun-ios + kornia-staging-vt)
    "patches/re_renderer-0.46.1-ios-metal-video.patch",  # iOS: opt-in ApplePixelBuffer NV12 -> wgpu texture via Metal sharing yuv_to_srgb.wgsl
    "patches/re_viewport-0.46.1-hide-if-empty.patch",  # a view can opt in to being hidden while the recording has nothing for it
)
APPROVED_LARGE_PATCHES: tuple[str, ...] = (
    "patches/rerun-0.46.1-proxy-slow-reader.patch",
    "patches/re_chunk_store-0.46.1-time-index-inline-ids.patch",
    "patches/rerun-0.46.1-footer-manifest-compact.patch",
    "patches/re_log_encoding-0.46.1-shared-schema-fields.patch",
    "patches/re_video-0.46.1-videotoolbox.patch",
    "patches/re_renderer-0.46.1-ios-metal-video.patch",
)
FINGERPRINT_FILE: str = ".prepared-sha256"


@dataclass(frozen=True, slots=True)
class PatchedCrate:
    name: str
    version: str
    sha256: str
    patch: str


PATCHED_CRATES: tuple[PatchedCrate, ...] = (
    PatchedCrate("wgpu", "30.0.0", "6d8f4bd44d92da5270f03409dba9f952dab24f128e05d6a554926101d1bf9114", "patches/wgpu-30.0.0-webgpu-subgroups.patch"),
    PatchedCrate("winit", "0.30.13", "a6755fa58a9f8350bd1e472d4c3fcc25f824ec358933bba33306d0b63df5978d", "patches/winit-0.30.13-ios-uiscene.patch"),
    PatchedCrate("re_rav1d", "0.1.3", "e5eb64c43c68024d96d99d52ef0525030d17bdcc6a6b4ddba048ec8f713c91fc", "patches/re_rav1d-0.1.3-wasm-libc.patch"),
)
PatchSet = Literal["viewer", "sdk"]
PATCH_SETS: dict[PatchSet, tuple[tuple[str, ...], tuple[PatchedCrate, ...]]] = {
    "viewer": (RERUN_PATCHES, PATCHED_CRATES),
    "sdk": (SDK_PATCHES, ()),
}


def prepare_tree(destination: Path, archive: Callable[[], bytes], *, source_id: str, patches: list[Path]) -> bool:
    fingerprint: str = "\n".join([source_id, *(hashlib.sha256(p.read_bytes()).hexdigest() for p in patches)]) + "\n"
    marker: Path = destination / FINGERPRINT_FILE
    if marker.is_file() and marker.read_text() == fingerprint:
        return False
    data: bytes = archive()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        staging: Path = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(staging, filter="data")
        tree: Path = staging / destination.name
        # Ceiling keeps git from discovering an enclosing worktree, which would skip paths under ignored target/.
        git_env: dict[str, str] = dict(os.environ, GIT_CEILING_DIRECTORIES=str(staging))
        for patch in patches:
            subprocess.run(["git", "apply", "-p1", str(patch)], cwd=tree, env=git_env, check=True)
        (tree / FINGERPRINT_FILE).write_text(fingerprint)
        if destination.exists():
            destination.rename(staging / "previous")
        tree.rename(destination)
    return True


def rerun_archive(cargo_home: Path) -> bytes:
    with tempfile.TemporaryDirectory(prefix="git-fetch-") as tmp:
        # Rerun keeps test snapshots in LFS; skip smudge so git archive never fetches them.
        env: dict[str, str] = dict(os.environ, GIT_CEILING_DIRECTORIES=tmp, GIT_LFS_SKIP_SMUDGE="1")
        repo: Path | None = None
        for db in sorted((cargo_home / "git/db").glob("rerun-*")):
            probe = subprocess.run(["git", f"--git-dir={db}", "cat-file", "-e", f"{RERUN_COMMIT}^{{commit}}"], capture_output=True)
            if probe.returncode == 0:
                repo = db
                break
        if repo is None:
            repo = Path(tmp) / "repository.git"
            subprocess.run(["git", "init", "-q", "--bare", str(repo)], env=env, check=True)
            subprocess.run(["git", f"--git-dir={repo}", "fetch", "-q", "--depth", "1", RERUN_URL, f"refs/tags/{RERUN_TAG}"], env=env, check=True)
            fetched: str = subprocess.run(["git", f"--git-dir={repo}", "rev-parse", "FETCH_HEAD^{commit}"], env=env, check=True, capture_output=True, text=True).stdout.strip()
            if fetched != RERUN_COMMIT:
                raise ValueError(f"{RERUN_URL} refs/tags/{RERUN_TAG} is {fetched}, expected {RERUN_COMMIT}")
        return subprocess.run(["git", f"--git-dir={repo}", "archive", "--format=tar", f"--prefix=rerun-{RERUN_TAG}/", RERUN_COMMIT], env=env, check=True, capture_output=True).stdout


def crate_archive(crate: PatchedCrate, cargo_home: Path) -> bytes:
    stem: str = f"{crate.name}-{crate.version}"
    if (cached := next((cargo_home / "registry/cache").glob(f"*/{stem}.crate"), None)) is not None:
        archive: bytes = cached.read_bytes()
    else:
        with urllib.request.urlopen(f"https://static.crates.io/crates/{crate.name}/{stem}.crate", timeout=60) as r:
            archive = r.read()
    if hashlib.sha256(archive).hexdigest() != crate.sha256:
        raise ValueError(f"{stem}: archive SHA256 mismatch")
    return archive


@dataclass
class PrepareRerunConfig:
    cargo_home: Path = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")))
    """Cargo home whose git clones may already hold the tag's commit."""
    target_dir: Path = PACKAGE_DIR / "target"
    """Directory that holds ``patch/`` (the paths a workspace's ``[patch]`` sections name)."""
    patch_set: PatchSet = "viewer"
    """Which named patch set to prepare: ``viewer`` (all viewer patches + patched crates) or ``sdk`` (SDK-only patches)."""


def main(config: PrepareRerunConfig) -> None:
    rerun_patch_names, patched_crates = PATCH_SETS[config.patch_set]
    rerun_patches: list[Path] = [PACKAGE_DIR / p for p in rerun_patch_names]
    entries: list[tuple[Path, Callable[[], bytes], str, list[Path]]] = [
        (config.target_dir / "patch" / f"rerun-{RERUN_TAG}", lambda: rerun_archive(config.cargo_home), RERUN_COMMIT, rerun_patches),
        *(
            (config.target_dir / "patch" / f"{c.name}-{c.version}", partial(crate_archive, c, config.cargo_home), c.sha256, [PACKAGE_DIR / c.patch])
            for c in patched_crates
        ),
    ]
    for dest, archive, source_id, patches in entries:
        print(f"{dest}: {'prepared' if prepare_tree(dest, archive, source_id=source_id, patches=patches) else 'unchanged'}")
