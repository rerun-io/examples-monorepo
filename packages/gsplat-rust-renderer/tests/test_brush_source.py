"""The Pixi source package and activation link preserve one patched Brush tree."""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from serde import serde
from serde.yaml import from_yaml


@serde
@dataclass(frozen=True, slots=True)
class Source:
    """Source fields owned by the rattler-build recipe schema."""

    git: str
    rev: str
    patches: list[str]


@serde
@dataclass(frozen=True, slots=True)
class Recipe:
    """The recipe's pinned source; the build backend owns its remaining fields."""

    source: Source


def test_brush_recipe_revision() -> None:
    """The numbered patches are applied to the reviewed upstream revision."""
    source = Path(__file__).resolve().parents[3] / "recipes" / "brush-src"
    recipe = from_yaml(Recipe, (source / "recipe.yaml").read_text())
    assert recipe.source.git == "https://github.com/ArthurBrussee/brush.git"
    assert recipe.source.rev == "94ee1d8fdf540fcb2eae984ac993d9699cf6594b"
    assert recipe.source.patches == [
        "patches/01-brush-94ee1d8f-process-observer.patch",
        "patches/02-brush-94ee1d8f-rt8-corner-cull.patch",
        "patches/03-brush-94ee1d8f-rt8-gradient.patch",
        "patches/04-brush-94ee1d8f-bwd-compact-adjoints.patch",
        "patches/05-brush-94ee1d8f-fused-loss.patch",
        "patches/06-brush-94ee1d8f-sort-8bit.patch",
        "patches/07-brush-94ee1d8f-backward-image-pass.patch",
        "patches/08-brush-94ee1d8f-zero-readback.patch",
        "patches/09-brush-94ee1d8f-ssim-backward-2x.patch",
        "patches/10-brush-94ee1d8f-sampled-image-pass.patch",
    ]
    assert recipe.source.patches == sorted(recipe.source.patches)
    assert sorted(f"patches/{p.name}" for p in (source / "patches").glob("*.patch")) == recipe.source.patches
    for patch_rel in recipe.source.patches:
        assert (source / patch_rel).is_file()


def test_activation_preserves_a_live_link_and_repairs_a_dangling_link(tmp_path: Path) -> None:
    """Switching prod/dev environments must not change Cargo's source identity."""
    script = Path(__file__).resolve().parents[1] / "activate.sh"
    prefixes = [tmp_path / "prod", tmp_path / "dev"]
    for prefix in prefixes:
        (prefix / "share/brush-src").mkdir(parents=True)
    link = tmp_path / "packages/gsplat-rust-renderer/target/brush-src"
    for prefix in prefixes:
        result = subprocess.run(
            ["sh", str(script)],
            env=dict(os.environ, PIXI_PROJECT_ROOT=str(tmp_path), CONDA_PREFIX=str(prefix)),
            check=True, capture_output=True, text=True,
        )
        assert result.stdout == result.stderr == ""
        assert link.resolve() == prefixes[0] / "share/brush-src"
    (prefixes[0] / "share/brush-src").rmdir()
    subprocess.run(
        ["sh", str(script)],
        env=dict(os.environ, PIXI_PROJECT_ROOT=str(tmp_path), CONDA_PREFIX=str(prefixes[1])),
        check=True,
    )
    assert link.resolve() == prefixes[1] / "share/brush-src"


@pytest.mark.integration
def test_installed_brush_contains_all_reversible_patches(tmp_path: Path) -> None:
    """Every shipped Brush patch reverses cleanly 10..01 and re-applies cleanly 01..10."""
    root = Path(__file__).resolve().parents[1]
    tree = root / "target/brush-src"
    if not tree.is_dir():
        pytest.skip("missing installed Brush source; activate a gsplat Pixi environment")
    for excluded in (".git", "apps", ".github", ".zed", "build_env.sh", "conda_build.sh", "conda_build.bat", ".source_info.json", ".ok"):
        assert not (tree / excluded).exists()
    shutil.copytree(tree / "crates", tmp_path / "crates")
    source = root.parent.parent / "recipes" / "brush-src"
    recipe = from_yaml(Recipe, (source / "recipe.yaml").read_text())
    patches = [source / rel for rel in recipe.source.patches]
    environment = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tmp_path.parent))
    for patch in reversed(patches):
        subprocess.run(["git", "apply", "--reverse", str(patch)], cwd=tmp_path, env=environment, check=True)
    for patch in patches:
        subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, env=environment, check=True)


@pytest.mark.integration
def test_patched_brush_crate_unit_tests(tmp_path: Path) -> None:
    """Brush's own unit tests pass on the patched brush-sort, brush-loss, and brush-render crates."""
    root = Path(__file__).resolve().parents[1]
    tree = root / "target/brush-src"
    if not tree.is_dir():
        pytest.skip("missing installed Brush source; activate a gsplat Pixi environment")
    # recipe.yaml strips `apps/`; mirror `crates/` and `Cargo.lock` in tmp_path without the apps members.
    manifest = "\n".join(line for line in (tree / "Cargo.toml").read_text().splitlines() if '"apps/' not in line) + "\n"
    (tmp_path / "Cargo.toml").write_text(manifest)
    (tmp_path / "Cargo.lock").write_bytes((tree / "Cargo.lock").read_bytes())
    (tmp_path / "crates").symlink_to(tree.resolve() / "crates")
    subprocess.run(
        [
            "cargo",
            "test",
            "--manifest-path",
            str(tmp_path / "Cargo.toml"),
            "--target-dir",
            str(root / "target/brush-tests"),
            "-p",
            "brush-sort",
            "-p",
            "brush-loss",
            "-p",
            "brush-render",
        ],
        cwd=root,
        check=True,
    )
