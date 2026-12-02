"""A recipe that stages a Rust crate's manifest stages every source file of that crate.

The canonical viewer's recipes list their path sources one by one, so pixi fingerprints only what the build reads. A
module added to a crate (`mod segment;`) without a matching source entry builds in the repository and fails in the
recipe, where the file is missing ("file not found for module"). lens-viewer's `segment.rs` and `image3d.rs` were
missed that way.
"""

import re
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RECIPES: list[Path] = sorted([*REPO_ROOT.glob("recipes/*/recipe.yaml"), *REPO_ROOT.glob("packages/*/recipe/recipe.yaml")])
PATH_SOURCE: re.Pattern[str] = re.compile(r"^\s*-\s*path:\s*(\S+)\s*$", re.MULTILINE)


def staged_paths(recipe: Path) -> list[Path]:
    """Every `- path:` source of a recipe, resolved against the recipe's directory."""
    return [(recipe.parent / match).resolve() for match in PATH_SOURCE.findall(recipe.read_text())]


def unstaged_sources(staged: list[Path], root: Path = REPO_ROOT) -> list[str]:
    """The `src/**.rs` files (relative to `root`) of each crate whose `Cargo.toml` is staged on its own, that no staged
    path covers."""
    missing: list[str] = []
    for manifest in (path for path in staged if path.name == "Cargo.toml" and (path.parent / "src").is_dir()):
        for source in sorted((manifest.parent / "src").rglob("*.rs")):
            if not any(source == path or path in source.parents for path in staged):
                missing.append(source.relative_to(root).as_posix())
    return missing


def test_every_staged_crate_stages_all_its_sources() -> None:
    problems: dict[str, list[str]] = {
        recipe.relative_to(REPO_ROOT).as_posix(): missing for recipe in RECIPES if (missing := unstaged_sources(staged_paths(recipe)))
    }
    assert not problems, f"recipes stage a crate's Cargo.toml but not these sources of it: {problems}"


def test_a_module_file_left_out_is_reported(tmp_path: Path) -> None:
    crate: Path = tmp_path / "crate"
    (crate / "src").mkdir(parents=True)
    for name in ("Cargo.toml", "src/lib.rs", "src/segment.rs"):
        (crate / name).write_text("")
    assert unstaged_sources([crate / "Cargo.toml", crate / "src/lib.rs"], tmp_path) == ["crate/src/segment.rs"]
    assert unstaged_sources([crate / "Cargo.toml", crate / "src"], tmp_path) == []
