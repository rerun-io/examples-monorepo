"""Spark vs RTX 5090 view comparison: pairing, aggregation and the contact sheet (tiny synthetic images)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from viewnext_rerun.compare import FRAME_PATTERN, ViewScore, aggregate, contact_sheet, frame_picks, pair_views, temporal_curve, write_frames


def write(folder: Path, name: str, value: int, size: tuple[int, int] = (8, 6)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path: Path = folder / name
    Image.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(path)
    return path


def test_pairs_views_by_name(tmp_path: Path) -> None:
    for i in range(3):
        write(tmp_path / "ours", f"view-{i:02d}.jpg", 10)
        write(tmp_path / "ref", f"view-{i:02d}.jpg", 20)
    write(tmp_path / "ref", "input-00.jpg", 0)
    pairs = pair_views(tmp_path / "ours", tmp_path / "ref")
    assert [p.name for p in pairs] == ["view-00.jpg", "view-01.jpg", "view-02.jpg"]
    assert pairs[0].ours == tmp_path / "ours" / "view-00.jpg"


def test_missing_views_fail_loudly(tmp_path: Path) -> None:
    write(tmp_path / "ours", "view-00.jpg", 10)
    write(tmp_path / "ref", "view-00.jpg", 10)
    write(tmp_path / "ref", "view-01.jpg", 10)
    with pytest.raises(ValueError, match="view-01.jpg"):
        pair_views(tmp_path / "ours", tmp_path / "ref")


def test_aggregate_takes_the_mean_and_the_worst_view() -> None:
    scores: list[ViewScore] = [ViewScore("a", lpips=0.1, ssim=0.9, psnr=30.0), ViewScore("b", lpips=0.3, ssim=0.7, psnr=20.0)]
    summary = aggregate(scores)
    assert summary.lpips_mean == pytest.approx(0.2) and summary.lpips_worst == pytest.approx(0.3)
    assert summary.ssim_mean == pytest.approx(0.8) and summary.ssim_worst == pytest.approx(0.7)
    assert summary.psnr_mean == pytest.approx(25.0) and summary.psnr_worst == pytest.approx(20.0)
    assert summary.views == 2


def test_contact_sheet_has_three_rows_ref_ours_and_amplified_difference(tmp_path: Path) -> None:
    pairs = []
    for i in range(2):
        write(tmp_path / "ours", f"view-{i:02d}.jpg", 100)
        write(tmp_path / "ref", f"view-{i:02d}.jpg", 110)
    pairs = pair_views(tmp_path / "ours", tmp_path / "ref")
    sheet: Image.Image = contact_sheet(pairs, tile_width=8, gain=4)
    assert sheet.size == (2 * 8, 3 * 6)
    pixels: np.ndarray = np.asarray(sheet)
    assert abs(int(pixels[13, 3, 0]) - 40) <= 4   # |110 - 100| x 4 in the difference row


def test_frame_picks_keep_the_requested_frames_that_exist() -> None:
    assert frame_picks(49) == [0, 24, 48]
    assert frame_picks(30) == [0, 24, 29]
    assert frame_picks(1) == [0]


def test_temporal_curve_is_the_mean_change_between_frames() -> None:
    frames = [np.full((2, 2, 3), v, dtype=np.uint8) for v in (0, 10, 30)]
    curve = temporal_curve(frames)
    assert curve.tolist() == pytest.approx([10.0, 20.0])


def test_write_frames_names_them_for_pairing(tmp_path: Path) -> None:
    frames = [np.full((6, 8, 3), v, dtype=np.uint8) for v in (0, 50)]
    write_frames(frames, tmp_path / "ours")
    write_frames(frames, tmp_path / "ref")
    pairs = pair_views(tmp_path / "ours", tmp_path / "ref", pattern=FRAME_PATTERN)
    assert [p.name for p in pairs] == ["frame-00.png", "frame-01.png"]
