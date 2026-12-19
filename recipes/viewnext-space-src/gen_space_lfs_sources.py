"""Print this recipe's LFS sources: one url + sha256 entry per Git LFS file of the Space.

Usage (any Python 3.12, standard library only):
  git -C <space clone> lfs ls-files -l <commit> | python -I recipes/viewnext-space-src/gen_space_lfs_sources.py <commit>

A Git LFS oid is the sha256 of the file's content, so each entry pins the file the Space commit points to without
downloading it (clone with GIT_LFS_SKIP_SMUDGE=1). Paste the output under `source:` in recipe.yaml, after the git
source. ci/tests/test_viewnext_space_lfs_sources.py checks that the committed entries match this output.
"""

import sys
from collections.abc import Iterable
from pathlib import PurePosixPath
from urllib.parse import quote

SPACE_URL: str = "https://huggingface.co/spaces/Journey9ni/ViewNeXt/resolve"


def lfs_sources(ls_files: Iterable[str], commit: str) -> str:
    """The recipe source entries for `git lfs ls-files -l` lines (`<oid> <*|-> <path>`) at `commit`."""
    out: list[str] = []
    for line in ls_files:
        oid, _, path = line.rstrip("\n").split(" ", 2)
        posix: PurePosixPath = PurePosixPath(path)
        out.append(f"  - url: {SPACE_URL}/{commit}/{quote(path)}")
        out.append(f"    sha256: {oid}")
        out.append(f"    file_name: {posix.name}")
        if str(posix.parent) != ".":
            out.append(f"    target_directory: {posix.parent}")
    return "".join(f"{line}\n" for line in out)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.stdout.write(lfs_sources(sys.stdin, sys.argv[1]))
