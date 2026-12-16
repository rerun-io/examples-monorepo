"""Unit tests for `live-splat` Python helpers and Rust pin invariants."""

import tomllib
from pathlib import Path

from live_splat.apis.live_blueprint import build_live_blueprint
from live_splat.apis.run_splat import RunSplatConfig, build_command


def test_build_command_live_and_depth_none() -> None:
    cfg: RunSplatConfig = RunSplatConfig(
        dataset=Path("/tmp/scene"),
        mode="live",
        depth_provider="none",
        preset="balanced",
        max_gaussians=50_000,
        rate_scale=10.0,
        ppisp_full=True,
    )
    cmd: list[str] = build_command(cfg)
    assert cmd[1] == "live"
    assert "--depth-provider" in cmd and cmd[cmd.index("--depth-provider") + 1] == "none"
    assert "--ppisp-full" in cmd
    assert "--fast-converge" in cmd


def test_live_blueprint_builds() -> None:
    bp = build_live_blueprint()
    assert bp is not None


def test_cargo_manifest_shares_recipe_brush_and_kornia_camera() -> None:
    root: Path = Path(__file__).resolve().parents[1]
    manifest = tomllib.loads((root / "Cargo.toml").read_text())
    deps = manifest["workspace"]["dependencies"]
    assert deps["brush-render"] == {"path": "target/brush-src/crates/brush-render"}
    assert deps["kornia-staging-3d"]["path"] == "../kornia-staging/crates/kornia-staging-3d"
    assert deps["gsplat-core"]["path"] == "../gsplat-rust-renderer/crates/gsplat-core"
