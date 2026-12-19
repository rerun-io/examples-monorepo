"""recipes/viewnext-space-src/gen_space_lfs_sources.py reproduces the LFS sources committed in that recipe."""

import importlib.util
import re
from pathlib import Path
from types import ModuleType

RECIPE_DIR: Path = Path(__file__).resolve().parents[2] / "recipes" / "viewnext-space-src"
COMMIT: str = "dda30d454ce20c5437b858069bab0d94e495c506"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_space_lfs_sources", RECIPE_DIR / "gen_space_lfs_sources.py")
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _committed_lfs_block() -> str:
    """The recipe's `- url:` source entries, as committed."""
    text: str = (RECIPE_DIR / "recipe.yaml").read_text()
    start: int = text.index("  - url: ")
    return text[start : text.index("\nbuild:")].rstrip("\n") + "\n"


def test_the_generator_reproduces_the_recipe_sources_from_git_lfs_ls_files() -> None:
    block: str = _committed_lfs_block()
    entries: list[tuple[str, str, str]] = re.findall(r"    sha256: (\w+)\n    file_name: ([^\n]+)\n(?:    target_directory: ([^\n]+)\n)?", block)
    assert len(entries) == 101
    # `git lfs ls-files -l` lines: "<oid> * <path>"
    ls_files: list[str] = [f"{oid} * {f'{folder}/{name}' if folder else name}\n" for oid, name, folder in entries]
    assert _generator().lfs_sources(ls_files, COMMIT) == block
