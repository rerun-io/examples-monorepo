"""Unit tests for the Rust SOG v2 publisher adapter and loud-failure binary resolution."""

from __future__ import annotations

import json
import math
import stat
import sys
from pathlib import Path

import pytest

from gauss_surf.contracts import SPLAT_DEPTH_LAYER, SPLAT_LAYER, SPLAT_TRIAGE_LAYER
from gauss_surf.train_gsplat.publish import PublishStats
from gauss_surf.train_gsplat.rust_publish import find_live_splat_binary, parse_rust_publish_output, publish_via_rust

SAMPLE_PAYLOAD: dict[str, object] = {
    "total_seconds": 6.42,
    "publication": {
        "gaussian_count": 723622,
        "wall_seconds": 4.91,
        "splat_seconds": 0.88,
        "grid_seconds": 4.90,
        "render_readback_seconds": 3.55,
        "grid": {
            "wide_depth": {
                "camera": "wide",
                "frame_count": 651,
                "compared_frames": 651,
                "coverage_min": 0.99,
                "coverage_mean": 0.999,
                "coverage_max": 1.0,
                "joint_valid_fraction": 0.98,
                "joint_valid_pixels": 1000,
                "total_pixels": 1020,
                "mae_m": 0.0610,
                "resized_reference_frames": 0,
            },
            "ultrawide_depth": {
                "camera": "uw",
                "frame_count": 651,
                "compared_frames": 0,
                "coverage_min": 0.98,
                "coverage_mean": 0.995,
                "coverage_max": 1.0,
                "joint_valid_fraction": None,
                "joint_valid_pixels": 0,
                "total_pixels": 0,
                "mae_m": None,
                "resized_reference_frames": 0,
            },
            "diagnostic_frames": 651,
            "rgb": {"mean": 0.0708, "minimum": 0.02, "maximum": 0.14},
            "depth": {"mean": 0.0526, "minimum": 0.01, "maximum": 0.12},
            "normal": {"mean": 11.65, "minimum": 5.0, "maximum": 22.0},
        },
    },
}


def test_parse_rust_publish_output_valid_nan_and_strict() -> None:
    """Typed pyserde parser decodes Rust publish JSON, maps null to NaN, and rejects unknown fields."""
    rrd_paths: dict[str, str] = {
        SPLAT_LAYER: "/tmp/splat.rrd",
        SPLAT_DEPTH_LAYER: "/tmp/depth.rrd",
        SPLAT_TRIAGE_LAYER: "/tmp/triage.rrd",
    }
    stats: PublishStats = parse_rust_publish_output(json.dumps(SAMPLE_PAYLOAD), rrd_paths=rrd_paths)
    assert stats.gaussian_count == 723622
    assert stats.frame_count == 1302
    assert stats.wide_depth.mae_m == pytest.approx(0.0610)
    assert math.isnan(stats.ultrawide_depth.mae_m)
    assert stats.triage.ultrawide.normal.mean == pytest.approx(11.65)
    assert stats.rrd_paths == rrd_paths

    bad_payload: dict[str, object] = dict(SAMPLE_PAYLOAD, unexpected_key=123)
    with pytest.raises(ValueError, match="failed to parse"):
        parse_rust_publish_output(json.dumps(bad_payload), rrd_paths=rrd_paths)


def test_find_live_splat_binary_fails_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing live-splat binary raises FileNotFoundError with build instructions instead of returning None."""
    monkeypatch.delenv("LIVE_SPLAT_BIN", raising=False)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "empty-target"))
    monkeypatch.setenv("PATH", "")

    with pytest.raises(FileNotFoundError, match="configured live-splat binary"):
        find_live_splat_binary(tmp_path / "missing-live-splat")

    monkeypatch.setenv("LIVE_SPLAT_BIN", str(tmp_path / "missing-env-bin"))
    with pytest.raises(FileNotFoundError, match="LIVE_SPLAT_BIN"):
        find_live_splat_binary(None)

    monkeypatch.delenv("LIVE_SPLAT_BIN", raising=False)
    # If the repo-local release binary is not built, lookup fails loudly with pixi build instructions.
    repo_bin: Path = Path(__file__).resolve().parents[2] / "live-splat" / "target" / "release" / "live-splat"
    if not repo_bin.is_file():
        with pytest.raises(FileNotFoundError, match="gauss-surf-build-publisher"):
            find_live_splat_binary(None)


def test_publish_via_rust_with_fake_binary(tmp_path: Path) -> None:
    """publish_via_rust invokes the binary with expected flags, moves all three RRDs, and parses JSON stats."""
    fake_bin: Path = tmp_path / "fake-live-splat"
    args_log: Path = tmp_path / "args.json"
    script: str = (
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(args_log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        "out_idx = sys.argv.index('--output') + 1\n"
        "vid_idx = sys.argv.index('--video-id') + 1\n"
        "out_root = Path(sys.argv[out_idx])\n"
        "vid = sys.argv[vid_idx]\n"
        "for sub in ('splat', 'splat_depth', 'splat_triage'):\n"
        "    d = out_root / sub\n"
        "    d.mkdir(parents=True, exist_ok=True)\n"
        "    (d / f'{vid}.rrd').write_bytes(sub.encode())\n"
        f"print({json.dumps(json.dumps(SAMPLE_PAYLOAD))})\n"
    )
    fake_bin.write_text(script, encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    ply_path: Path = tmp_path / "splat.ply"
    ply_path.write_bytes(b"ply\n")
    bundle_dir: Path = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "cameras_all.json").write_text("{}", encoding="utf-8")
    ref_rrd: Path = tmp_path / "ref.rrd"
    ref_rrd.write_bytes(b"ref")

    layers_root: Path = tmp_path / "layers"
    stats: PublishStats = publish_via_rust(
        ply_path=ply_path,
        bundle_dir=bundle_dir,
        video_id="seg_001",
        splat_output_dir=layers_root / "splat",
        depth_output_dir=layers_root / "splat_depth",
        triage_output_dir=layers_root / "splat_triage",
        reference_rrds=(ref_rrd,),
        live_splat_bin=fake_bin,
        register_layers=False,
    )
    assert stats.gaussian_count == 723622
    assert (layers_root / "splat" / "seg_001.rrd").read_bytes() == b"splat"
    assert (layers_root / "splat_depth" / "seg_001.rrd").read_bytes() == b"splat_depth"
    assert (layers_root / "splat_triage" / "seg_001.rrd").read_bytes() == b"splat_triage"

    recorded_args: list[str] = json.loads(args_log.read_text(encoding="utf-8"))
    assert recorded_args[0] == "gauss-surf-publish"
    assert "--reference" in recorded_args
    assert str(ref_rrd) in recorded_args
