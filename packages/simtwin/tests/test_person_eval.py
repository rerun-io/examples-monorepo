"""Unit tests for full-resolution person evaluation and Round-2 person.html generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from simtwin.person_eval import (
    CROP_NAMES,
    VIEWS,
    AblationRow,
    CropMetric,
    MetricTriple,
    PersonFullResEvalReport,
    PoseShiftStats,
    RenderPart,
    _psnr_masked,
    _ssim_masked,
    render_parts_roi,
)
from simtwin.person_page import PersonPageConfig, build_person_page
from simtwin.types import save_json_record


def test_masked_psnr_and_ssim_synthetic() -> None:
    gt = np.full((64, 64, 3), 120, dtype=np.uint8)
    gt[16:48, 16:48] = [180, 140, 100]
    pred = gt.copy()
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:48, 16:48] = True
    assert _psnr_masked(pred, gt, mask) >= 59.9
    assert _ssim_masked(pred, gt, mask) >= 0.999

    noisy = gt.copy()
    noisy[mask] = np.clip(noisy[mask].astype(np.int32) + 20, 0, 255).astype(np.uint8)
    psnr = _psnr_masked(noisy, gt, mask)
    assert 20.0 < psnr < 24.0


def test_render_parts_roi_zbuffer_and_ssaa() -> None:
    pose = np.eye(4, dtype=np.float32)
    K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    tex_red = np.full((16, 16, 3), [220, 40, 40], dtype=np.uint8)
    tex_blue = np.full((16, 16, 3), [40, 80, 230], dtype=np.uint8)
    uv_f = np.array([[[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    # Far red triangle at z=2.0, closer blue triangle at z=1.5.
    v_far = np.array([[-0.3, -0.3, 2.0], [0.3, -0.3, 2.0], [0.0, 0.3, 2.0]], dtype=np.float32)
    v_near = np.array([[-0.2, -0.2, 1.5], [0.2, -0.2, 1.5], [0.0, 0.2, 1.5]], dtype=np.float32)
    parts = [RenderPart("far", v_far, faces, uv_f, tex_red), RenderPart("near", v_near, faces, uv_f, tex_blue)]

    rgb, cov, depth = render_parts_roi(parts, pose, K, (0, 0, 64, 64), bilinear=True, ssaa=2)
    assert rgb.shape == (64, 64, 3)
    assert cov[32, 32] > 0.9
    # Center pixel must be occluded by the closer blue triangle.
    assert rgb[32, 32, 2] > 200.0 and rgb[32, 32, 0] < 60.0
    assert abs(float(depth[32, 32]) - 1.5) < 0.05


def test_build_person_page_before_and_after(tmp_path: Path) -> None:
    base_m = MetricTriple(23.0, 0.57, 0.13, 17.3, 0.51, 0.24, 0.85, 16.2, 48)
    cur_m = MetricTriple(28.5, 0.78, 0.07, 23.4, 0.72, 0.11, 0.93, 10.5, 48)
    base_rep = PersonFullResEvalReport(
        episode_id="ep_test",
        tag="step0",
        resolution_wh=(1536, 1152),
        held_out_frames=[10, 228],
        showcase_frames=[10, 228],
        overall=base_m,
        per_view={v: base_m for v in VIEWS},
        per_crop={c: CropMetric(c, 21.0, 0.5, 0.15, 16.0, 0.45, 0.24, 0.82, 14.0, 12) for c in CROP_NAMES},
        standing_vs_bent={"standing": base_m, "bent_moving": base_m},
        held_out_view={"front": base_m},
        pose_shifts=[PoseShiftStats("face", 1.5, 3.0, 4.5, 0.2, -0.3)],
        ablations=[AblationRow("0_base", "Baseline", "baseline", 23.0, 0.57, 0.13, 17.3, 0.51, 0.24, 0.0, 0.0, 0.0, "ok")],
        summary="summary",
    )
    cur_rep = PersonFullResEvalReport(
        episode_id="ep_test",
        tag="round2",
        resolution_wh=(1536, 1152),
        held_out_frames=[10, 228],
        showcase_frames=[10, 228],
        overall=cur_m,
        per_view={v: cur_m for v in VIEWS},
        per_crop={c: CropMetric(c, 28.0, 0.75, 0.08, 23.0, 0.70, 0.12, 0.92, 4.0, 12) for c in CROP_NAMES},
        standing_vs_bent={"standing": cur_m, "bent_moving": cur_m},
        held_out_view={"front": cur_m},
        pose_shifts=[PoseShiftStats("face", 0.5, 1.0, 1.5, 0.0, 0.0)],
        ablations=[],
        summary="improved",
    )
    b_json = tmp_path / "base.json"
    c_json = tmp_path / "cur.json"
    save_json_record(base_rep, b_json)
    save_json_record(cur_rep, c_json)
    b_crops = tmp_path / "crops_r1"
    c_crops = tmp_path / "crops_r2"
    b_crops.mkdir()
    c_crops.mkdir()
    Image.fromarray(np.full((32, 96, 3), 100, dtype=np.uint8)).save(b_crops / "f0010_front_face.png")
    Image.fromarray(np.full((32, 96, 3), 140, dtype=np.uint8)).save(c_crops / "f0010_front_face.png")

    site = tmp_path / "site"
    out = build_person_page(PersonPageConfig(b_json, b_crops, site, c_json, c_crops, wip=False))
    html = out.read_text(encoding="utf-8")
    assert "28.50 dB" in html
    assert "Before (Round 1)" in html and "After (Round 2)" in html
    assert "Work in progress" not in html


def test_local_frame_skinning_and_poke_through() -> None:
    from simtwin.person_parts_io import compute_local_frame_skinning, count_poke_through_vertices

    # Reference body patch on z=0 plane, shifted by +0.5 m in frame 1.
    gx, gy = np.meshgrid(np.linspace(-0.2, 0.2, 5), np.linspace(-0.2, 0.2, 5))
    body_ref = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(25)]).astype(np.float32)
    body_seq = np.stack([body_ref, body_ref + np.array([0.5, -0.2, 0.1], dtype=np.float32)], axis=0)
    garment_ref = body_ref + np.array([0.0, 0.0, 0.01], dtype=np.float32)
    seq = compute_local_frame_skinning(garment_ref, body_ref, body_seq, k_neighbors=6, min_clearance_m=0.005)
    assert np.allclose(seq[1], garment_ref + np.array([0.5, -0.2, 0.1], dtype=np.float32), atol=1e-4)

    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (25, 1))
    covered = np.ones(25, dtype=bool)
    assert count_poke_through_vertices(body_seq[1], normals, covered, seq[1]) == 0
    # Push garment below body -> body pokes through.
    assert count_poke_through_vertices(body_seq[1], normals, covered, seq[1] - np.array([0.0, 0.0, 0.02], dtype=np.float32)) == 25
