"""depth-video-viewer's standalone Cargo workspace builds against the same patched Rerun as the canonical viewer.

Its `[patch]` sections repeat the canonical workspace's: the prepared trees under packages/canonical-viewer/target/patch/
(the Rerun checkout, re_rav1d) and the git revisions of the egui family. A Rerun bump or a new re_rav1d revision that
updates only the canonical manifest would leave depth-video-viewer pointing at a directory `canonical-viewer-prepare` no
longer writes, or at another egui. This test reads both manifests as TOML, so it needs neither crate built.
"""

from pathlib import Path

import tomllib

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
CANONICAL: Path = REPO_ROOT / "packages/canonical-viewer/rust/Cargo.toml"
DEPTH_VIDEO: Path = REPO_ROOT / "packages/depth-video-viewer/Cargo.toml"
PREPARED: Path = REPO_ROOT / "packages/canonical-viewer/target/patch"


def _patches(manifest: Path) -> dict[tuple[str, str], str]:
    """(source, crate) -> the prepared tree under target/patch/ it points at (`tree:<dir>/...`) or its git `rev`."""
    entries: dict[tuple[str, str], str] = {}
    for source, crates in tomllib.loads(manifest.read_text())["patch"].items():
        for crate, spec in crates.items():
            if "path" in spec:
                entries[source, crate] = f"tree:{(manifest.parent / spec['path']).resolve().relative_to(PREPARED.resolve())}"
            else:
                entries[source, crate] = f"{spec['git']}@{spec['rev']}"
    return entries


def test_depth_video_viewer_patches_match_the_canonical_workspace() -> None:
    canonical: dict[tuple[str, str], str] = _patches(CANONICAL)
    canonical_trees: set[str] = {target.split("/")[0] for target in canonical.values() if target.startswith("tree:")}
    for (source, crate), target in _patches(DEPTH_VIDEO).items():
        if (source, crate) in canonical:
            assert target == canonical[source, crate], f"[patch.{source}] {crate}: depth-video-viewer {target}, canonical {canonical[source, crate]}"
        else:
            # A Rerun crate the canonical workspace does not name itself: it must come from the same prepared checkout.
            assert target.split("/")[0] in canonical_trees, f"[patch.{source}] {crate}: {target} is not a tree canonical-viewer-prepare writes"
