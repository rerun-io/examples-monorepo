"""robocap-live-app's build generates its phone layout and stops when it cannot.

The .rbl is not in git. Before, build-ios.sh copied it only when a stale local file happened to exist
(`[[ -f ... ]] && rsync ... || true`), so a clean build shipped the app without its phone layout and nobody noticed.
"""

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
BUILD_SCRIPT: Path = REPO_ROOT / "packages/robocap-live-app/scripts/build-ios.sh"


def test_build_ios_generates_the_phone_layout_and_never_skips_it() -> None:
    script: str = BUILD_SCRIPT.read_text()
    assert "-e dataforge --frozen robocap-phone-blueprint" in script, "the build must write robocap-phone.rbl from build_phone_blueprint"
    assert "robocap-phone-blueprint]" in (REPO_ROOT / "pixi.toml").read_text()
    assert "|| true" not in script, "a failed copy must stop the build, not ship the app without its layout"
