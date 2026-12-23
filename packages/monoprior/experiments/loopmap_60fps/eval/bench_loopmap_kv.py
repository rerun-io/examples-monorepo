"""Neon-owned Stage 3 evaluation, speed, profiling, and canary harness for LoopMapKvStreamer.

Imports locked `loader.py`, `metrics.py`, and `bench_loopmap.py` without modifying them,
and verifies their SHA256 digests before every run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_loopmap import _git_head, compare_against_reference, load_reference_rrd, save_reference_rrd  # noqa: E402
from loader import LoadedClip, load_clip, load_manifest  # noqa: E402
from metrics import ClipEvalMetrics, evaluate_depths, evaluate_poses  # noqa: E402

LOCKED_SHA256: dict[str, str] = {
    "eval_manifest.json": "f44a476d13c6988648aadd48b7306ea0165cd108382f0922cb97a47e01ba9931",
    "hidden_manifest.json": "7d509f668c55d1baa277af1a3b5444aa250f8278137c1cd7086ce4d6876712f2",
    "metrics.py": "008e2ef03809cbd80883895d5eaff51aa0da1b269ecf34c830efd619350318b5",
    "loader.py": "3fd30cc250776415b396d167eca9f726bee5a6d594ba3b3dfdd1a74d4a98b69e",
    "bench_loopmap.py": "37139f45e7f06c95afc37f4f364ce2e110e7f17e2060a7205289c8ab45260d3d",
}


def verify_locked_hashes() -> None:
    eval_dir = Path(__file__).resolve().parent
    for fname, expected in LOCKED_SHA256.items():
        actual = hashlib.sha256((eval_dir / fname).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Locked eval file {fname} SHA256 mismatch: {actual} != {expected}")


def make_kv_streamer(args: argparse.Namespace) -> Any:
    from monopriors.models.multiview.loopmap_kv import LoopMapKvConfig, LoopMapKvStreamer

    cfg = LoopMapKvConfig(
        max_keyframes=args.max_keyframes,
        loops=args.loops,
        keyframe_stride=args.keyframe_stride,
        keep_anchor=not args.no_anchor,
        align_mode=args.align_mode,
        compute_dtype=args.compute_dtype,
        head_dtype=args.head_dtype,
        cast_weights=args.cast_weights,
        input_size=args.input_size,
        patch_size=16,
        preprocessing_mode="crop",
        device=args.device,
        local_files_only=True,
    )
    return LoopMapKvStreamer(cfg)


def _rel_degradation_pct(cand: float, base: float, *, lower_is_better: bool) -> float:
    denom = max(abs(base), 1e-9)
    if lower_is_better:
        return 100.0 * (cand - base) / denom
    return 100.0 * (base - cand) / denom


def compute_deltas_vs_baseline(clip_entry: dict[str, Any], base_entry: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    p_c, p_b = clip_entry["pose"], base_entry["pose"]
    out["ate_sim3_rel_pct"] = _rel_degradation_pct(p_c["ate_sim3_m"], p_b["ate_sim3_m"], lower_is_better=True)
    out["rpe_trans_rel_pct"] = _rel_degradation_pct(p_c["rpe_trans_m"], p_b["rpe_trans_m"], lower_is_better=True)
    out["rpe_rot_rel_pct"] = _rel_degradation_pct(p_c["rpe_rot_deg"], p_b["rpe_rot_deg"], lower_is_better=True)
    out["rot_auc15_rel_pct"] = _rel_degradation_pct(p_c["rot_auc_15"], p_b["rot_auc_15"], lower_is_better=False)
    if p_b["trans_auc_15"] > 0.05:
        out["trans_auc15_rel_pct"] = _rel_degradation_pct(p_c["trans_auc_15"], p_b["trans_auc_15"], lower_is_better=False)
    if clip_entry.get("depth") and base_entry.get("depth"):
        d_c, d_b = clip_entry["depth"], base_entry["depth"]
        out["depth_absrel_rel_pct"] = _rel_degradation_pct(
            d_c["abs_rel_seq_median"], d_b["abs_rel_seq_median"], lower_is_better=True
        )
        out["depth_d1_rel_pct"] = _rel_degradation_pct(
            d_c["delta1_seq_median"], d_b["delta1_seq_median"], lower_is_better=False
        )
    return out


def run_eval_clip(streamer: Any, clip: LoadedClip) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    streamer.reset()
    c2w_list: list[np.ndarray] = []
    depth_list: list[np.ndarray] = []
    intri_list: list[np.ndarray] = []
    frame_ms: list[float] = []
    for rgb in clip.rgb_frames:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = streamer.step(rgb)
        torch.cuda.synchronize()
        frame_ms.append((time.perf_counter() - t0) * 1e3)
        c2w_list.append(res.world_T_cam_cv.detach().cpu().numpy().astype(np.float64))
        depth_list.append(res.depth.detach().cpu().numpy().astype(np.float32))
        intri_list.append(res.intrinsics.detach().cpu().numpy().astype(np.float32))
    return np.stack(c2w_list, axis=0), np.stack(depth_list, axis=0), np.stack(intri_list, axis=0), frame_ms


def run_speed(streamer: Any, clip: LoadedClip, *, warmup_frames: int, max_keyframes: int, max_frames: int | None) -> dict[str, Any]:
    frames = clip.rgb_frames if max_frames is None else clip.rgb_frames[:max_frames]
    for rgb in frames[:warmup_frames]:
        _ = streamer.step(rgb)
    torch.cuda.synchronize()
    streamer.reset()
    torch.cuda.reset_peak_memory_stats()

    per_frame_ms: list[float] = []
    last_shape: tuple[int, int] = (0, 0)
    t_start_all = time.perf_counter()
    for rgb in frames:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = streamer.step(rgb)
        assert res.world_T_cam_cv.is_cuda and res.depth.is_cuda
        torch.cuda.synchronize()
        per_frame_ms.append((time.perf_counter() - t0) * 1e3)
        last_shape = (int(res.depth.shape[0]), int(res.depth.shape[1]))
    total_s = time.perf_counter() - t_start_all

    arr = np.asarray(per_frame_ms, dtype=np.float64)
    steady = arr[max_keyframes:] if arr.size > max_keyframes else arr
    n_q = min(1000, steady.size // 2) if steady.size >= 20 else max(1, steady.size // 2)
    first_ms = float(np.mean(steady[:n_q]))
    last_ms = float(np.mean(steady[-n_q:]))
    return {
        "clip_name": clip.name,
        "num_frames": len(frames),
        "model_resolution_hw": list(last_shape),
        "total_wall_s": total_s,
        "fps_mean": float(len(frames) / total_s),
        "fps_steady_mean": float(1000.0 / np.mean(steady)),
        "ms_mean": float(np.mean(arr)),
        "ms_median": float(np.median(arr)),
        "ms_p95": float(np.percentile(arr, 95)),
        "ms_p99": float(np.percentile(arr, 99)),
        "ms_steady_p95": float(np.percentile(steady, 95)),
        "ms_first_block_mean": first_ms,
        "ms_last_block_mean": last_ms,
        "growth_ratio": float(last_ms / max(first_ms, 1e-9)),
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "gpu_name": torch.cuda.get_device_name(0),
        "host": platform.node(),
        "git_commit": _git_head(),
    }


def run_profile(streamer: Any, clip: LoadedClip, *, max_keyframes: int, profile_frames: int, out_txt: Path | None) -> dict[str, Any]:
    warm = max(max_keyframes + 6, 14)
    for rgb in clip.rgb_frames[:warm]:
        _ = streamer.step(rgb)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=False,
    ) as prof:
        for rgb in clip.rgb_frames[warm : warm + profile_frames]:
            _ = streamer.step(rgb)
        torch.cuda.synchronize()
    table_cuda = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30)
    table_cpu = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
    if out_txt is not None:
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_text(f"=== TOP CUDA ===\n{table_cuda}\n\n=== TOP CPU ===\n{table_cpu}\n", encoding="utf-8")
    print(table_cuda)
    return {"profile_frames": profile_frames, "table_path": str(out_txt) if out_txt else None}


def run_canary(streamer: Any, clip: LoadedClip) -> dict[str, Any]:
    """Verify shuffled/perturbed input changes output significantly (no cached/canned outputs)."""
    frames = clip.rgb_frames[:12]
    streamer.reset()
    out_orig = [streamer.step(rgb) for rgb in frames]
    depths_orig = torch.stack([r.depth for r in out_orig]).cpu().numpy()
    poses_orig = torch.stack([r.world_T_cam_cv for r in out_orig]).cpu().numpy()

    rev_frames = list(reversed(frames))
    streamer.reset()
    out_rev = [streamer.step(rgb) for rgb in rev_frames]
    depths_rev = torch.stack([r.depth for r in out_rev]).cpu().numpy()
    poses_rev = torch.stack([r.world_T_cam_cv for r in out_rev]).cpu().numpy()

    depth_diff = float(np.mean(np.abs(depths_orig - depths_rev)))
    pose_diff = float(np.mean(np.linalg.norm(poses_orig[:, :3, 3] - poses_rev[:, :3, 3], axis=1)))
    passed = depth_diff > 1e-2 and pose_diff > 1e-3
    return {"depth_mean_abs_diff": depth_diff, "pose_trans_mean_diff": pose_diff, "canary_passed": passed}


def main() -> None:
    verify_locked_hashes()
    parser = argparse.ArgumentParser(description="Neon-owned Stage 3 LoopMapKvStreamer harness")
    parser.add_argument("--mode", choices=["eval", "speed", "profile", "canary"], required=True)
    parser.add_argument("--manifest", type=Path, default=Path("/mnt/nas/ssd-8tb/scratch/memor-60fps/eval/eval_manifest.json"))
    parser.add_argument("--catalog-url", type=str, default=None)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--max-keyframes", type=int, default=8)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--keyframe-stride", type=int, default=1)
    parser.add_argument("--no-anchor", action="store_true")
    parser.add_argument("--align-mode", choices=["camera_sim3", "direct"], default="camera_sim3")
    parser.add_argument("--compute-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--head-dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--cast-weights", action="store_true")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--compare-ref-dir", type=Path, default=None)
    parser.add_argument("--save-ref-dir", type=Path, default=None)
    parser.add_argument("--max-speed-frames", type=int, default=None)
    parser.add_argument("--warmup-frames", type=int, default=16)
    parser.add_argument("--profile-frames", type=int, default=8)
    parser.add_argument("--profile-txt", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    catalog_url: str = args.catalog_url if args.catalog_url is not None else manifest["catalog_url"]

    streamer = make_kv_streamer(args)
    try:
        if args.mode == "speed":
            spec = dict(manifest["speed_clip"])
            if args.max_speed_frames is not None:
                spec["num_frames"] = args.max_speed_frames
            print(f"Loading speed clip {spec['name']} ({spec['num_frames']} frames)...")
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
            report = run_speed(
                streamer,
                clip,
                warmup_frames=args.warmup_frames,
                max_keyframes=args.max_keyframes,
                max_frames=args.max_speed_frames,
            )
            report["settings"] = vars(args).copy()
            report["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in report["settings"].items()}
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return

        if args.mode == "profile":
            spec = dict(manifest["eval_clips"][0])
            spec["num_frames"] = max(args.max_keyframes + args.profile_frames + 10, 28)
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
            report = run_profile(
                streamer,
                clip,
                max_keyframes=args.max_keyframes,
                profile_frames=args.profile_frames,
                out_txt=args.profile_txt,
            )
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            return

        if args.mode == "canary":
            spec = dict(manifest["eval_clips"][0])
            spec["num_frames"] = 12
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
            report = run_canary(streamer, clip)
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return

        baseline_data = json.loads(args.baseline_json.read_text(encoding="utf-8")) if args.baseline_json else None
        results: dict[str, Any] = {
            "mode": "kv_eval",
            "host": platform.node(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "git_commit": _git_head(),
            "settings": {
                "max_keyframes": args.max_keyframes,
                "loops": args.loops,
                "keyframe_stride": args.keyframe_stride,
                "keep_anchor": not args.no_anchor,
                "align_mode": args.align_mode,
                "compute_dtype": args.compute_dtype,
                "head_dtype": args.head_dtype,
                "cast_weights": args.cast_weights,
                "input_size": args.input_size,
            },
            "clips": {},
        }
        for spec in manifest["eval_clips"]:
            if args.clips and spec["name"] not in args.clips:
                continue
            print(f"=== [kv] {spec['name']} ({spec['num_frames']} frames) ===")
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=True)
            c2w, depths, intrinsics, frame_ms = run_eval_clip(streamer, clip)
            arr = np.asarray(frame_ms, dtype=np.float64)
            steady = arr[args.max_keyframes :] if arr.size > args.max_keyframes else arr
            assert clip.gt_c2w is not None
            pose_m = evaluate_poses(c2w, clip.gt_c2w)
            depth_m = (
                evaluate_depths(depths, clip.gt_depths, global_scale=pose_m.sim3_scale, max_depth_m=clip.depth_max_m)
                if clip.gt_depths is not None
                else None
            )
            clip_eval = ClipEvalMetrics(clip_name=clip.name, pose=pose_m, depth=depth_m)
            entry: dict[str, Any] = {
                **clip_eval.to_dict(),
                "timing": {
                    "ms_mean": float(np.mean(arr)),
                    "ms_steady_mean": float(np.mean(steady)),
                    "ms_steady_p95": float(np.percentile(steady, 95)),
                    "fps_steady": float(1000.0 / np.mean(steady)),
                },
                "model_resolution_hw": [int(depths.shape[1]), int(depths.shape[2])],
            }
            if baseline_data and clip.name in baseline_data.get("clips", {}):
                entry["degradation_vs_baseline_pct"] = compute_deltas_vs_baseline(entry, baseline_data["clips"][clip.name])
            if args.compare_ref_dir is not None:
                ref_path = args.compare_ref_dir / f"{clip.name}_live.rrd"
                if ref_path.exists():
                    ref_c2w, ref_depths = load_reference_rrd(ref_path)
                    entry["parity_vs_live_ref"] = compare_against_reference(c2w, depths, ref_c2w, ref_depths)
            if args.save_ref_dir is not None:
                ref_path = args.save_ref_dir / f"{clip.name}_kv.rrd"
                save_reference_rrd(
                    ref_path,
                    timestamps_ns=clip.timestamps_ns,
                    c2w=c2w,
                    depths=depths,
                    intrinsics=intrinsics,
                    metadata={"clip": clip.name, "mode": "kv", "host": platform.node(), "settings": results["settings"]},
                )
                entry["reference_rrd"] = str(ref_path)
            results["clips"][clip.name] = entry
            delta_str = ""
            if "degradation_vs_baseline_pct" in entry:
                worst = max(entry["degradation_vs_baseline_pct"].values())
                delta_str = f" | worst_loss={worst:+.2f}%"
            print(
                f"  ATE={pose_m.ate_sim3_m:.4f}m RPE_t={pose_m.rpe_trans_m:.4f}m RPE_r={pose_m.rpe_rot_deg:.2f}deg "
                f"R_AUC15={pose_m.rot_auc_15:.4f} T_AUC15={pose_m.trans_auc_15:.4f}"
                + (f" AbsRel={depth_m.abs_rel_seq_median:.4f} d1={depth_m.delta1_seq_median:.4f}" if depth_m else "")
                + f" | {entry['timing']['fps_steady']:.2f} FPS (p95={entry['timing']['ms_steady_p95']:.1f}ms){delta_str}"
            )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {args.out_json}")
    finally:
        streamer.close()
        del streamer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
