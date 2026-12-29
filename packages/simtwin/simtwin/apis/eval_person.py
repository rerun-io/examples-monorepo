"""Tyro entrypoint for full-resolution (1536x1152) person evaluation and Step 0 error decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import MAIN_EPISODE, SECOND_EPISODE, episode_work_dir
from simtwin.person_eval import run_step0_baseline


@dataclass
class Config:
    """Configuration for Step 0 full-res person evaluation."""

    episode_id: str = MAIN_EPISODE
    """FORM-HOI episode identifier."""
    assets: Path = Path.home() / ".cache/huggingface/hub/models--nvidia--SOMA-X/snapshots"
    """Path to cached SOMA-X snapshot directory."""
    person_dir: Path | None = None
    """Round-1 person work directory (defaults to NAS episode work/person)."""
    plates_dir: Path | None = None
    """Empty-room plates directory (defaults to NAS episode work/room_evidence/plates)."""
    out: Path | None = None
    """Output directory for JSON report and 100%-zoom crop strips."""


def main(config: Config) -> None:
    import cv2

    cv2.setNumThreads(1 if config.episode_id == SECOND_EPISODE else 4)
    ep = load_form_hoi_episode(config.episode_id)
    work = episode_work_dir(config.episode_id)
    person_dir = config.person_dir or (work / "person")
    plates_dir = config.plates_dir or (work / "room_evidence/plates")
    out_dir = config.out or (work / "person_r2/step0")
    assets = config.assets if (config.assets / "SOMA_neutral.npz").exists() else sorted(config.assets.glob("*/SOMA_neutral.npz"))[-1].parent
    if config.episode_id == SECOND_EPISODE:
        # The main take's oracle ablations bake held-out images. Only score the frozen track here.
        from simtwin import person
        from simtwin import person_eval as ev
        from simtwin.person_align import EP2_HELD_OUT_FRAMES, EP2_SHOWCASE
        from simtwin.types import save_json_record

        frames = EP2_HELD_OUT_FRAMES
        cache = ev.load_held_out_cache(ep, plates_dir, frames)
        _, joints, _, info = person.body(ep, assets)
        parts, *_ = ev.load_round1_track_parts(person_dir, frames)
        overall, views, crops, _, shifts = ev.evaluate_parts_sequence(
            parts,
            joints,
            info.joint_names,
            cache,
            ev.AlexNetLPIPS(),
            frames,
            showcase_frames=EP2_SHOWCASE,
            save_crops_dir=out_dir / "crops_r1",
        )
        report = ev.PersonFullResEvalReport(
            ep.episode_id,
            "step0_round1_baseline",
            (cache.width, cache.height),
            list(frames),
            list(EP2_SHOWCASE),
            overall,
            views,
            crops,
            {},  # Pose groups in person_eval are specific to the main take.
            {},
            shifts,
            [],
            f"Round-1 baseline on {len(frames)} held-out frames. {overall}",
        )
        save_json_record(report, out_dir / "baseline_report.json")
    else:
        report = run_step0_baseline(ep, person_dir, plates_dir, assets, out_dir)
    print("\n" + report.summary, flush=True)
    print("\n=== PER VIEW (1536x1152) ===")
    for v, m in report.per_view.items():
        print(
            f"  {v:6s}: inter PSNR={m.psnr_inter:5.2f} SSIM={m.ssim_inter:.3f} LPIPS={m.lpips_inter:.4f} | "
            f"union PSNR={m.psnr_union:5.2f} SSIM={m.ssim_union:.3f} LPIPS={m.lpips_union:.4f} | IoU={m.mask_iou:.4f} depth={m.depth_median_mm:.1f}mm"
        )
    print("\n=== PER CROP (100% zoom, 1536x1152) ===")
    for cname, cm in report.per_crop.items():
        print(
            f"  {cname:9s}: inter PSNR={cm.psnr_inter:5.2f} SSIM={cm.ssim_inter:.3f} LPIPS={cm.lpips_inter:.4f} | "
            f"union PSNR={cm.psnr_union:5.2f} SSIM={cm.ssim_union:.3f} LPIPS={cm.lpips_union:.4f} | IoU={cm.mask_iou:.4f} miss={cm.missing_gt_pct:.1f}%"
        )
    print("\n=== STANDING vs BENT/MOVING ===")
    for k, m in report.standing_vs_bent.items():
        print(
            f"  {k:12s}: inter PSNR={m.psnr_inter:5.2f} LPIPS={m.lpips_inter:.4f} | union PSNR={m.psnr_union:5.2f} LPIPS={m.lpips_union:.4f} | IoU={m.mask_iou:.4f}"
        )
    print("\n=== HELD-OUT VIEW (3-cam fit -> 4th cam) ===")
    for v, m in report.held_out_view.items():
        print(
            f"  holdout {v:5s}: inter PSNR={m.psnr_inter:5.2f} SSIM={m.ssim_inter:.3f} LPIPS={m.lpips_inter:.4f} | "
            f"union PSNR={m.psnr_union:5.2f} SSIM={m.ssim_union:.3f} LPIPS={m.lpips_union:.4f} | IoU={m.mask_iou:.4f}"
        )
    print("\n=== 2D POSE SHIFT DIAGNOSTICS (px at 1536x1152) ===")
    for ps in report.pose_shifts:
        print(
            f"  {ps.region:7s}: median={ps.median_shift_px:4.1f} px  p90={ps.p90_shift_px:4.1f} px  max={ps.max_shift_px:4.1f} px  mean=({ps.mean_dx_px:+.1f},{ps.mean_dy_px:+.1f})"
        )
    print("\n=== ERROR DECOMPOSITION (one factor swapped at a time) ===")
    for ab in report.ablations:
        print(
            f"  {ab.key:32s}: inter={ab.psnr_inter:5.2f} ({ab.delta_psnr_inter:+5.2f}) LPIPS_i={ab.lpips_inter:.4f} | "
            f"union={ab.psnr_union:5.2f} ({ab.delta_psnr_union:+5.2f}) LPIPS_u={ab.lpips_union:.4f} ({ab.delta_lpips_union:+.4f}) | {ab.notes}"
        )
