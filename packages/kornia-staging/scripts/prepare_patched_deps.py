"""Materialize checksummed Cargo archives and local patches before Cargo runs."""

import fcntl
import hashlib
import io
import os
import subprocess
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PatchedCrate:
    """Pinned archive and its crate-relative patches."""

    name: str
    """Crates.io package name."""
    version: str
    """Exact published version."""
    sha256: str
    """Expected archive digest."""
    patches: tuple[str, ...]
    """Patch paths relative to the staging package, applied in order."""


PATCHED_CRATES: tuple[PatchedCrate, ...] = (
    PatchedCrate(
        'cubecl-common',
        '0.11.0-pre.3',
        '4d40f7451ab096a127c58b03d76b6d30f4fc757ac13d8e2f17ed5bb20ffda4bc',
        ('patches/cubecl-common-0.11.0-pre.3-channel-park.patch',),
    ),
    PatchedCrate(
        'cubecl-spirv',
        '0.11.0-pre.3',
        'a4763912d17cbdd93c63b7e0d5450ffa1881bbcfbba4576adbb94a23854cccaf',
        (
            'patches/cubecl-spirv-0.11.0-pre.3-shared-implicit-pointer.patch',
            # Qualcomm's Adreno compiler rejects compute builtins declared as one Input block.
            # Backport of tracel-ai/cubecl#1872; drop at >= 0.12.0-pre.1.
            'patches/cubecl-spirv-0.11.0-pre.3-separate-builtins.patch',
        ),
    ),
    PatchedCrate(
        'cubecl-wgpu',
        '0.11.0-pre.3',
        '68a70096df8a1a1a327ffcc3327bbc4a9b2ba461c25e0e7863806721f8601664',
        (
            'patches/cubecl-wgpu-0.11.0-pre.3-poll-on-request.patch',
            # Vulkan 1.1 drivers (Adreno 740) lack the core 1.2 buffer-device-address entry point.
            'patches/cubecl-wgpu-0.11.0-pre.3-vk11-bda-khr.patch',
            # Persist Vulkan VkPipelineCache + SPIR-V cache across restarts to avoid cold shader compile stalls.
            'patches/cubecl-wgpu-0.11.0-pre.3-pipeline-cache.patch',
            # Coalesce multi-buffer readbacks into one staging map and poll targeted submissions for lookahead overlap.
            'patches/cubecl-wgpu-0.11.0-pre.3-coalesced-readback.patch',
        ),
    ),
)


# src/device/handle/channel.rs at CubeCL fork commit 93d463c9.
CHANNEL_SHA256: str = '75e4b83cb12ad4bfa07b2e72c8e7fafdb363c00f98682174f03dafc8f5e849d7'


def content_fingerprint(tree: Path, patches: tuple[Path, ...]) -> str:
    """Hash the manifest and every old/new file named by the shipped diffs."""
    paths: set[str] = {'Cargo.toml'}
    for patch in patches:
        for line in patch.read_text().splitlines():
            if line.startswith(('--- a/', '+++ b/')):
                paths.add(line[6:])
    entries: list[str] = []
    for name in sorted(paths):
        path: Path = tree / name
        if not path.resolve().is_relative_to(tree.resolve()):
            raise ValueError(f'patch path escapes prepared tree: {name}')
        digest: str = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else 'missing'
        entries.append(f'{name}: {digest}\n')
    return ''.join(entries)


def prepare(crate: PatchedCrate, package_dir: Path, cargo_home: Path) -> None:
    """Verify, extract and patch one crate; retain a matching prepared tree."""
    package_dir = package_dir.resolve()
    stem: str = f'{crate.name}-{crate.version}'
    destination: Path = package_dir / 'target/patch' / stem
    # POSIX-only: the repository has Linux and macOS lanes, no Windows lane.
    # Keep this inode beside the destination; never unlink a lock with waiters.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f'.{stem}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        patches: tuple[Path, ...] = tuple(package_dir / patch for patch in crate.patches)
        # An opaque fingerprint avoids parsing a marker schema: compare exact bytes.
        fingerprint: str = crate.sha256 + '\n' + ''.join(f'{hashlib.sha256(patch.read_bytes()).hexdigest()}\n' for patch in patches)
        marker: Path = destination / '.prepared-sha256'
        if marker.is_file():
            if marker.read_text() == fingerprint + content_fingerprint(destination, patches):
                print(f'{stem}: unchanged')
                return
            print(f'{stem}: inputs or prepared content mismatch; re-preparing')
        cached: Path | None = next((cargo_home / 'registry/cache').glob(f'*/{stem}.crate'), None)
        archive: bytes
        if cached is not None:
            archive = cached.read_bytes()
        else:
            with urllib.request.urlopen(f'https://static.crates.io/crates/{crate.name}/{stem}.crate', timeout=60) as response:
                archive = response.read()
        if hashlib.sha256(archive).hexdigest() != crate.sha256:
            raise ValueError(f'{stem}: archive SHA256 mismatch')
        with tempfile.TemporaryDirectory(prefix=f'.{stem}-', dir=destination.parent) as temporary:
            staging: Path = Path(temporary)
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(staging, filter='data')
            extracted: Path = staging / stem
            # Do not discover the enclosing worktree: git otherwise skips paths
            # beneath its ignored target directory while returning success.
            for patch in patches:
                subprocess.run(
                    ['git', 'apply', '-p1', f'--directory={stem}', str(patch)],
                    cwd=staging,
                    env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(staging.parent)),
                    check=True,
                )
            (extracted / '.prepared-sha256').write_text(fingerprint + content_fingerprint(extracted, patches))
            if destination.exists():
                destination.rename(staging / "previous")
            extracted.rename(destination)
        print(f'{stem}: prepared ({"cache" if cached is not None else "download"})')


@dataclass(frozen=True, slots=True)
class Config:
    """Locations used to prepare the pinned Cargo dependencies."""

    package_dir: Path = Path(__file__).resolve().parents[1]
    """Staging package containing patches and the target directory."""
    cargo_home: Path = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")))
    """Cargo cache containing the verified source archives."""


def main(config: Config) -> None:
    """Prepare every pinned patch using the configured package and Cargo cache."""
    for crate in PATCHED_CRATES:
        prepare(crate, config.package_dir, config.cargo_home)


if __name__ == "__main__":
    import tyro

    main(tyro.cli(Config))
