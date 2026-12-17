"""The patched-checkout preparation: patches applied in order, the tree reused until the commit or a patch changes."""

import io
import re
import tarfile
from pathlib import Path

from canonical_viewer.apis.prepare_rerun import (
    APPROVED_LARGE_PATCHES,
    PACKAGE_DIR,
    PATCHED_CRATES,
    PROXY_SLOW_READER_PATCH,
    RERUN_PATCHES,
    RERUN_TAG,
    PrepareRerunConfig,
    prepare_tree,
)
from canonical_viewer.apis.prepare_rerun import (
    main as prepare_main,
)


def tar_of(files: dict[str, str]) -> bytes:
    buffer: io.BytesIO = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, text in files.items():
            data: bytes = text.encode()
            info: tarfile.TarInfo = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def write_patch(path: Path, old: str, new: str) -> Path:
    path.write_text(f"diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-{old}\n+{new}\n")
    return path


def test_patches_apply_in_order_and_the_tree_is_reused(tmp_path: Path) -> None:
    fetches: list[int] = []

    def archive() -> bytes:
        fetches.append(1)
        return tar_of({"tree/src/lib.rs": "one\n"})

    destination: Path = tmp_path / "patch" / "tree"
    patches: list[Path] = [write_patch(tmp_path / "1.patch", "one", "two"), write_patch(tmp_path / "2.patch", "two", "three")]
    assert prepare_tree(destination, archive, source_id="commit", patches=patches)
    assert (destination / "src/lib.rs").read_text() == "three\n"
    assert not prepare_tree(destination, archive, source_id="commit", patches=patches)
    assert len(fetches) == 1

    write_patch(patches[1], "two", "four")
    assert prepare_tree(destination, archive, source_id="commit", patches=patches)
    assert (destination / "src/lib.rs").read_text() == "four\n"
    assert prepare_tree(destination, archive, source_id="other-commit", patches=patches)
    assert len(fetches) == 3


def test_patches_name_the_rerun_tag_and_exist() -> None:
    for patch in RERUN_PATCHES:
        assert f"-{RERUN_TAG}-" in patch, f"{patch}: a Rerun patch names the tag it applies to"
        assert (PACKAGE_DIR / patch).is_file()


def test_crate_patches_name_their_crate_version_and_exist() -> None:
    for crate in PATCHED_CRATES:
        assert f"{crate.name}-{crate.version}-" in crate.patch, f"{crate.patch}: a crate patch names the version it applies to"
        assert (PACKAGE_DIR / crate.patch).is_file()


ALL_PATCHES: list[str] = [*RERUN_PATCHES, *(crate.patch for crate in PATCHED_CRATES)]


def test_every_patch_has_one_registry_row() -> None:
    rows: list[str] = re.findall(r"^\| `([^`]+\.patch)`", (PACKAGE_DIR / "README.md").read_text(), flags=re.MULTILINE)
    assert sorted(rows) == sorted(patch.removeprefix("patches/") for patch in ALL_PATCHES), "README 'Rerun patches': one row per patch file"


def test_patches_over_100_added_lines_are_approved() -> None:
    assert set(APPROVED_LARGE_PATCHES) <= set(ALL_PATCHES), "an approved exception names a patch that is not applied"
    for patch in ALL_PATCHES:
        lines: list[str] = (PACKAGE_DIR / patch).read_text().splitlines()
        added: int = sum(line.startswith("+") and not line.startswith("+++") for line in lines)
        assert added <= 100 or patch in APPROVED_LARGE_PATCHES, (
            f"{patch} adds {added} lines: a hook, build fix or dependency swap, or an approved exception"
        )


def test_only_proxy_patch_prepares_just_rerun_with_slow_reader_patch(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[Path, list[Path]]] = []

    def fake_prepare_tree(destination: Path, archive, *, source_id: str, patches: list[Path]) -> bool:
        calls.append((destination, patches))
        return True

    monkeypatch.setattr("canonical_viewer.apis.prepare_rerun.prepare_tree", fake_prepare_tree)
    prepare_main(PrepareRerunConfig(target_dir=tmp_path, only_proxy_patch=True))
    assert calls == [(tmp_path / "patch" / f"rerun-{RERUN_TAG}", [PACKAGE_DIR / PROXY_SLOW_READER_PATCH])]
