"""Preparation works from a Cargo cache without network access."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import urllib.error
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.prepare_patched_deps import (
    CHANNEL_SHA256,
    PATCHED_CRATES,
    PATCHED_GIT_REPOS,
    PatchedCrate,
    PatchedGitRepo,
    prepare,
    prepare_git_repo,
)


@pytest.fixture
def crate(tmp_path: Path) -> PatchedCrate:
    cache: Path = tmp_path / 'cargo/registry/cache/test'
    cache.mkdir(parents=True)
    archive: Path = cache / 'example-1.0.crate'
    with tarfile.open(archive, 'w:gz') as tar:
        for name, content in [('Cargo.toml', '[package]\n'), ('hello.txt', 'before\n')]:
            entry: tarfile.TarInfo = tarfile.TarInfo(f'example-1.0/{name}')
            entry.size = len(content)
            tar.addfile(entry, io.BytesIO(content.encode()))
    patch: Path = tmp_path / 'change.patch'
    patch.write_text('diff --git a/hello.txt b/hello.txt\n--- a/hello.txt\n+++ b/hello.txt\n@@ -1 +1 @@\n-before\n+after\n')
    crate: PatchedCrate = PatchedCrate('example', '1.0', hashlib.sha256(archive.read_bytes()).hexdigest(), ('change.patch',))
    return crate


def test_applies_cached_archive(tmp_path: Path, crate: PatchedCrate) -> None:
    prepare(crate, tmp_path, tmp_path / 'cargo')
    assert (tmp_path / 'target/patch/example-1.0/hello.txt').read_text() == 'after\n'


def test_matching_inputs_are_a_noop(tmp_path: Path, crate: PatchedCrate) -> None:
    prepare(crate, tmp_path, tmp_path / 'cargo')
    output: Path = tmp_path / 'target/patch/example-1.0/hello.txt'
    before: int = output.stat().st_mtime_ns
    prepare(crate, tmp_path, tmp_path / 'cargo')
    assert output.stat().st_mtime_ns == before


def test_patch_change_reextracts_archive(tmp_path: Path, crate: PatchedCrate) -> None:
    prepare(crate, tmp_path, tmp_path / 'cargo')
    patch: Path = tmp_path / crate.patches[0]
    patch.write_text(patch.read_text().replace('+after', '+changed'))
    prepare(crate, tmp_path, tmp_path / 'cargo')
    assert (tmp_path / 'target/patch/example-1.0/hello.txt').read_text() == 'changed\n'


def test_patches_apply_in_order_and_each_is_fingerprinted(tmp_path: Path, crate: PatchedCrate) -> None:
    """A second patch edits the first one's output, and editing it alone re-prepares the crate."""
    second: Path = tmp_path / 'second.patch'
    second.write_text('diff --git a/hello.txt b/hello.txt\n--- a/hello.txt\n+++ b/hello.txt\n@@ -1 +1 @@\n-after\n+second\n')
    crate = replace(crate, patches=(*crate.patches, 'second.patch'))
    prepare(crate, tmp_path, tmp_path / 'cargo')
    output: Path = tmp_path / 'target/patch/example-1.0/hello.txt'
    assert output.read_text() == 'second\n'
    second.write_text(second.read_text().replace('+second', '+third'))
    prepare(crate, tmp_path, tmp_path / 'cargo')
    assert output.read_text() == 'third\n'


def test_bad_archive_digest_is_refused(tmp_path: Path, crate: PatchedCrate) -> None:
    with pytest.raises(ValueError, match='archive SHA256 mismatch'):
        prepare(replace(crate, sha256='0' * 64), tmp_path, tmp_path / 'cargo')
    assert not (tmp_path / 'target/patch/example-1.0').exists()


def test_applies_inside_ignored_git_target(tmp_path: Path, crate: PatchedCrate) -> None:
    subprocess.run(['git', 'init', '-q', str(tmp_path.parent)], check=True)
    (tmp_path / '.gitignore').write_text('target/\n')
    prepare(crate, tmp_path, tmp_path / 'cargo')
    assert (tmp_path / 'target/patch/example-1.0/hello.txt').read_text() == 'after\n'


@pytest.mark.skipif(shutil.which('cargo') is None, reason='real patch smoke test requires cargo on PATH')
@pytest.mark.integration
@pytest.mark.parametrize('crate', PATCHED_CRATES, ids=lambda crate: crate.name)
def test_real_patch_and_locked_cargo_resolution(tmp_path: Path, crate: PatchedCrate) -> None:
    """The shipped patch matches the fork and Cargo uses the prepared crate."""
    package_dir: Path = Path(__file__).resolve().parents[1]
    cargo_home: Path = Path(os.environ.get('CARGO_HOME', str(Path.home() / '.cargo')))
    for name in crate.patches:
        patch: Path = tmp_path / name
        patch.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package_dir / name, patch)
    try:
        # A fresh destination exercises extraction and the real patch even when
        # the checkout already has a matching preparation marker.
        prepare(crate, tmp_path, cargo_home)
        prepare(crate, package_dir, cargo_home)
    except (urllib.error.URLError, TimeoutError) as error:
        pytest.skip(f'pinned crate archive is not cached and download is unavailable: {error}')
    stem: str = f'{crate.name}-{crate.version}'
    if crate.name == 'cubecl-common':
        channel: Path = tmp_path / 'target/patch' / stem / 'src/device/handle/channel.rs'
        assert hashlib.sha256(channel.read_bytes()).hexdigest() == CHANNEL_SHA256
        main_channel: Path = package_dir / 'target/patch' / stem / 'src/device/handle/channel.rs'
        assert hashlib.sha256(main_channel.read_bytes()).hexdigest() == CHANNEL_SHA256
    result: subprocess.CompletedProcess[str] = subprocess.run(
        # CubeCL is optional; select its lane so it appears in the resolved graph.
        ['cargo', 'metadata', '--locked', '--offline', '--format-version', '1', '--features', 'kornia-staging-gpu/wgpu'],
        cwd=package_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    # Raw JSON is intentional here: this is a contract test of Cargo's output.
    packages = [package for package in json.loads(result.stdout)['packages'] if package['name'] == crate.name]
    assert len(packages) == 1
    assert packages[0]['source'] is None
    assert Path(packages[0]['manifest_path']).resolve() == (package_dir / 'target/patch' / stem / 'Cargo.toml').resolve()


def test_concurrent_preparation(tmp_path: Path, crate: PatchedCrate) -> None:
    """All eight callers can use a fresh destination after preparation."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier: Barrier = Barrier(8)

    def caller(number: int) -> str:
        barrier.wait(timeout=10)
        prepare(crate, tmp_path, tmp_path / 'cargo')
        return (tmp_path / 'target/patch/example-1.0/hello.txt').read_text()

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(caller, range(8))) == ['after\n'] * 8


@pytest.mark.parametrize('filename', ['hello.txt', 'Cargo.toml'])
@pytest.mark.parametrize('remove', [False, True])
def test_repairs_prepared_files(tmp_path: Path, crate: PatchedCrate, filename: str, remove: bool, capsys: pytest.CaptureFixture[str]) -> None:
    """An intact input marker must not hide edited or missing prepared files."""
    prepare(crate, tmp_path, tmp_path / 'cargo')
    output: Path = tmp_path / 'target/patch/example-1.0' / filename
    digest: str = hashlib.sha256(output.read_bytes()).hexdigest()
    if remove:
        output.unlink()
    else:
        output.write_text('tampered\n')
    capsys.readouterr()
    prepare(crate, tmp_path, tmp_path / 'cargo')
    assert hashlib.sha256(output.read_bytes()).hexdigest() == digest
    assert 'prepared content mismatch' in capsys.readouterr().out


@pytest.fixture
def git_repo(tmp_path: Path) -> PatchedGitRepo:
    src: Path = tmp_path / 'src-repo'
    src.mkdir()
    (src / 'Cargo.toml').write_text('[workspace]\n')
    (src / 'crates/demo').mkdir(parents=True)
    (src / 'crates/demo/lib.rs').write_text('pub fn v() -> u8 { 1 }\n')
    (src / 'tests').mkdir()
    (src / 'tests/big.bin').write_text('excluded\n')
    git_env: dict[str, str] = {
        **os.environ,
        'GIT_AUTHOR_NAME': 'test',
        'GIT_AUTHOR_EMAIL': 'test@example.com',
        'GIT_COMMITTER_NAME': 'test',
        'GIT_COMMITTER_EMAIL': 'test@example.com',
        'GIT_CEILING_DIRECTORIES': str(tmp_path),
    }
    subprocess.run(['git', 'init', '-q', str(src)], env=git_env, check=True)
    subprocess.run(['git', '-C', str(src), 'add', '.'], env=git_env, check=True)
    subprocess.run(['git', '-C', str(src), 'commit', '-q', '-m', 'init'], env=git_env, check=True)
    commit: str = subprocess.run(['git', '-C', str(src), 'rev-parse', 'HEAD'], env=git_env, check=True, capture_output=True, text=True).stdout.strip()
    db: Path = tmp_path / 'cargo/git/db/demo-0000'
    db.parent.mkdir(parents=True)
    subprocess.run(['git', 'clone', '-q', '--bare', str(src), str(db)], env=git_env, check=True)
    patch: Path = tmp_path / 'demo.patch'
    patch.write_text(
        'diff --git a/crates/demo/lib.rs b/crates/demo/lib.rs\n'
        '--- a/crates/demo/lib.rs\n'
        '+++ b/crates/demo/lib.rs\n'
        '@@ -1 +1 @@\n'
        '-pub fn v() -> u8 { 1 }\n'
        '+pub fn v() -> u8 { 2 }\n'
    )
    return PatchedGitRepo('demo', str(src), commit, ('Cargo.toml', 'crates'), ('demo.patch',))


def test_git_repo_prepares_caches_and_repairs(tmp_path: Path, git_repo: PatchedGitRepo, capsys: pytest.CaptureFixture[str]) -> None:
    prepare_git_repo(git_repo, tmp_path, tmp_path / 'cargo')
    dest: Path = tmp_path / 'target/patch' / git_repo.stem
    target_file: Path = dest / 'crates/demo/lib.rs'
    assert target_file.read_text() == 'pub fn v() -> u8 { 2 }\n'
    assert not (dest / 'tests').exists()
    mtime: int = target_file.stat().st_mtime_ns
    prepare_git_repo(git_repo, tmp_path, tmp_path / 'cargo')
    assert target_file.stat().st_mtime_ns == mtime
    target_file.write_text('tampered\n')
    capsys.readouterr()
    prepare_git_repo(git_repo, tmp_path, tmp_path / 'cargo')
    assert target_file.read_text() == 'pub fn v() -> u8 { 2 }\n'
    assert 'prepared content mismatch' in capsys.readouterr().out


@pytest.mark.skipif(shutil.which('cargo') is None, reason='real patch smoke test requires cargo on PATH')
@pytest.mark.integration
@pytest.mark.parametrize('repo', PATCHED_GIT_REPOS, ids=lambda repo: repo.name)
def test_real_git_repo_patch(tmp_path: Path, repo: PatchedGitRepo) -> None:
    """The shipped kornia-rs patch applies cleanly to the pinned commit."""
    package_dir: Path = Path(__file__).resolve().parents[1]
    cargo_home: Path = Path(os.environ.get('CARGO_HOME', str(Path.home() / '.cargo')))
    for name in repo.patches:
        patch: Path = tmp_path / name
        patch.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package_dir / name, patch)
    prepare_git_repo(repo, tmp_path, cargo_home)
    extractor: Path = tmp_path / 'target/patch' / repo.stem / 'crates/kornia-imgproc/src/features/orb/extractor.rs'
    assert 'pub fn describe_u8_into(' in extractor.read_text()
