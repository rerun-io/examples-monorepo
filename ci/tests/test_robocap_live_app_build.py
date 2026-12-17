"""robocap-live-app's build generates its screen layouts (dataforge build_layout) and stops when it cannot.

The .rbl files are not in git. Before, build-ios.sh copied it only when a stale local file happened to exist
(`[[ -f ... ]] && rsync ... || true`), so a clean build shipped the app without its layout and nobody noticed.
"""

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
BUILD_SCRIPT: Path = REPO_ROOT / "packages/robocap-live-app/scripts/build-ios.sh"


def test_build_ios_generates_the_layouts_and_never_skips_them() -> None:
    script: str = BUILD_SCRIPT.read_text()
    assert "-e dataforge --frozen robocap-layouts" in script, "the build must write the layouts from build_layout"
    assert "robocap-layouts]" in (REPO_ROOT / "pixi.toml").read_text()
    assert "|| true" not in script, "a failed copy must stop the build, not ship the app without its layout"
