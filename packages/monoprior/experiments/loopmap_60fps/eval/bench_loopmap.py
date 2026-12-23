"""Neon-owned evaluation, reference-saving, parity, speed, and profiling harness for LoopMap.

Astra may NEVER edit this file; its SHA256 is recorded in STATUS.md.
Reference outputs (poses, depth, intrinsics) are stored as bit-exact Rerun `.rrd`
recordings (never `.npz`/`.npy`) under `/mnt/nas/ssd-8tb/scratch/memor-60fps/references/`.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import torch
from rerun.chunk import RrdReader
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import LoadedClip, load_clip, load_manifest  # noqa: E402
from metrics import ClipEvalMetrics, evaluate_depths, evaluate_poses  # noqa: E402


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def save_reference_rrd(
    out_path: Path,
    *,
    timestamps_ns: np.ndarray,
    c2w: np.ndarray,
    depths: np.ndarray,
    intrinsics: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    """Write bit-exact FP32 poses, depths, and intrinsics to a Rerun `.rrd`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream("memor_60fps_reference")
    rec.save(str(out_path))
    rec.log("meta/info", rr.TextDocument(json.dumps(metadata, indent=2)), static=True)
    n, h, w = depths.shape
    for i in range(n):
        rec.set_time("video_time", duration=float(timestamps_ns[i]) * 1e-9)
        rec.set_time("frame_index", sequence=i)
        mat = np.asarray(c2w[i], dtype=np.float64)
        quat_xyzw = Rotation.from_matrix(mat[:3, :3]).as_quat().astype(np.float32)
        trans = mat[:3, 3].astype(np.float32)
        rec.log("world/cam", rr.Transform3D(translation=trans, quaternion=rr.Quaternion(xyzw=quat_xyzw)))
        k = np.asarray(intrinsics[i], dtype=np.float32)
        rec.log(
            "world/cam/pinhole",
            rr.Pinhole(image_from_camera=k, resolution=[w, h], camera_xyz=rr.ViewCoordinates.RDF),
        )
        rec.log("world/cam/pinhole/depth", rr.DepthImage(np.asarray(depths[i], dtype=np.float32), meter=1.0))
    rec.flush()


def load_reference_rrd(rrd_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read back (c2w [N, 4, 4] float64, depths [N, H, W] float32) from a reference `.rrd`."""
    pose_rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    depth_rows: dict[int, np.ndarray] = {}
    for chunk in RrdReader(rrd_path).stream():
        if chunk.entity_path == "/world/cam":
            rb = chunk.to_record_batch()
            if "frame_index" not in rb.schema.names:
                continue
            fids = rb.column("frame_index").to_pylist()
            ts = rb.column("Transform3D:translation").to_pylist()
            qs = rb.column("Transform3D:quaternion").to_pylist()
            for fid, tv, qv in zip(fids, ts, qs, strict=True):
                if fid is not None and tv is not None and qv is not None:
                    pose_rows[int(fid)] = (np.asarray(tv[0], dtype=np.float64), np.asarray(qv[0], dtype=np.float64))
        elif chunk.entity_path == "/world/cam/pinhole/depth":
            rb = chunk.to_record_batch()
            if "frame_index" not in rb.schema.names:
                continue
            fids = rb.column("frame_index").to_pylist()
            bufs = rb.column("DepthImage:buffer").to_pylist()
            fmts = rb.column("DepthImage:format").to_pylist()
            for fid, buf, fmt in zip(fids, bufs, fmts, strict=True):
                if fid is not None and buf is not None and fmt is not None:
                    f0 = fmt[0]
                    w, h = int(f0["width"]), int(f0["height"])
                    arr = np.frombuffer(bytes(buf[0]), dtype=np.float32).reshape(h, w).copy()
                    depth_rows[int(fid)] = arr

    n = len(pose_rows)
    if n == 0 or len(depth_rows) != n:
        raise ValueError(f"Incomplete reference RRD {rrd_path}: poses={n}, depths={len(depth_rows)}")
    c2w = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    depths = []
    for i in range(n):
        tv, qv = pose_rows[i]
        c2w[i, :3, :3] = Rotation.from_quat(qv).as_matrix()
        c2w[i, :3, 3] = tv
        depths.append(depth_rows[i])
    return c2w, np.stack(depths, axis=0)


def compare_against_reference(
    pred_c2w: np.ndarray, pred_depths: np.ndarray, ref_c2w: np.ndarray, ref_depths: np.ndarray
) -> dict[str, float]:
    """Frame-by-frame numerical parity comparison against a saved reference."""
    p_rot = pred_c2w[:, :3, :3].astype(np.float64)
    r_rot = ref_c2w[:, :3, :3].astype(np.float64)
    rel = np.matmul(np.swapaxes(p_rot, -1, -2), r_rot)
    tr = rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]
    rot_deg = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
    trans_err = np.linalg.norm(pred_c2w[:, :3, 3] - ref_c2w[:, :3, 3], axis=1)
    rel_depth = np.abs(pred_depths.astype(np.float64) - ref_depths.astype(np.float64)) / np.maximum(
        np.abs(ref_depths.astype(np.float64)), 1e-6
    )
    return {
        "max_rot_deg": float(np.max(rot_deg)),
        "median_rot_deg": float(np.median(rot_deg)),
        "max_trans_m": float(np.max(trans_err)),
        "median_trans_m": float(np.median(trans_err)),
        "max_depth_rel_pct": float(100.0 * np.max(rel_depth)),
        "median_depth_rel_pct": float(100.0 * np.median(rel_depth)),
        "p95_depth_rel_pct": float(100.0 * np.percentile(rel_depth, 95)),
    }


def run_offline_clip(
    clip: LoadedClip,
    *,
    loops: int,
    accelerate: str,
    memory_efficient: str,
    input_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run official offline LoopMapper.loop on all frames of clip in one batch."""
    from loopmap import LoopMapper
    from monopriors.models.multiview.multiview_model import preprocess_images
    from monopriors.models.multiview.multiview_predictor import (
        LOOPMAP_CHECKPOINT_REVISION,
        LOOPMAP_REPO_ID,
    )

    mapper = LoopMapper.from_pretrained(
        LOOPMAP_REPO_ID,
        revision=LOOPMAP_CHECKPOINT_REVISION,
        local_files_only=True,
        device=device,
        accelerate=accelerate,
        memory_efficient=memory_efficient,
    )
    try:
        pre = preprocess_images(clip.rgb_frames, mode="crop", target_size=input_size, patch_size=16)
        imgs = pre.images.to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = mapper.loop(imgs, max_steps=loops, adaptive_stopping=False)
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        rec = result.stop_result
        assert rec is not None
        c2w = rec.camera_to_world.detach().cpu().numpy().astype(np.float64)
        depths = rec.depth.detach().cpu().numpy().astype(np.float32)
        intrinsics = rec.intrinsics.detach().cpu().numpy().astype(np.float32)
        intrinsics[:, :2, 2] += 0.5
        return c2w, depths, intrinsics, elapsed_s
    finally:
        mapper.model.cpu()
        del mapper
        torch.cuda.empty_cache()


def run_live_clip(
    clip: LoadedClip,
    *,
    window_size: int,
    loops: int,
    adaptive_stopping: bool,
    accelerate: str,
    memory_efficient: str,
    input_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Run LoopMapLiveStreamer frame-by-frame on clip, returning aligned GPU->CPU outputs & per-frame ms."""
    from monopriors.models.multiview.loopmap_live import LoopMapLiveConfig, LoopMapLiveStreamer

    cfg = LoopMapLiveConfig(
        window_size=window_size,
        loops=loops,
        adaptive_stopping=adaptive_stopping,
        input_size=input_size,
        patch_size=16,
        accelerate=accelerate,  # type: ignore[arg-type]
        memory_efficient=memory_efficient,  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
        local_files_only=True,
        preprocessing_mode="crop",
    )
    streamer = LoopMapLiveStreamer(cfg)
    c2w_list: list[np.ndarray] = []
    depth_list: list[np.ndarray] = []
    intri_list: list[np.ndarray] = []
    frame_ms: list[float] = []
    try:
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
    finally:
        streamer.close()
        del streamer
        torch.cuda.empty_cache()


def run_speed_60s(
    clip: LoadedClip,
    *,
    window_size: int,
    loops: int,
    adaptive_stopping: bool,
    accelerate: str,
    memory_efficient: str,
    input_size: int,
    device: str,
    warmup_frames: int = 16,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Strict 60 s (3600 frames) live streaming speed benchmark per BRIEF.md."""
    from monopriors.models.multiview.loopmap_live import LoopMapLiveConfig, LoopMapLiveStreamer

    frames = clip.rgb_frames if max_frames is None else clip.rgb_frames[:max_frames]
    cfg = LoopMapLiveConfig(
        window_size=window_size,
        loops=loops,
        adaptive_stopping=adaptive_stopping,
        input_size=input_size,
        patch_size=16,
        accelerate=accelerate,  # type: ignore[arg-type]
        memory_efficient=memory_efficient,  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
        local_files_only=True,
        preprocessing_mode="crop",
    )
    streamer = LoopMapLiveStreamer(cfg)
    try:
        # Warmup on initial frames then reset so measurement runs clean from frame 0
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
            # Pose and depth must be materialized on GPU before stopping the clock.
            assert res.world_T_cam_cv.is_cuda and res.depth.is_cuda
            torch.cuda.synchronize()
            per_frame_ms.append((time.perf_counter() - t0) * 1e3)
            last_shape = (int(res.depth.shape[0]), int(res.depth.shape[1]))
        total_s = time.perf_counter() - t_start_all

        arr = np.asarray(per_frame_ms, dtype=np.float64)
        steady = arr[window_size:] if arr.size > window_size else arr
        n_q = min(1000, steady.size // 2) if steady.size >= 20 else max(1, steady.size // 2)
        first_chunk_ms = float(np.mean(steady[:n_q]))
        last_chunk_ms = float(np.mean(steady[-n_q:]))
        peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024**3))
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
            "ms_first_block_mean": first_chunk_ms,
            "ms_last_block_mean": last_chunk_ms,
            "growth_ratio": float(last_chunk_ms / max(first_chunk_ms, 1e-9)),
            "peak_vram_gib": peak_vram_gib,
            "gpu_name": torch.cuda.get_device_name(0),
            "host": platform.node(),
            "git_commit": _git_head(),
        }
    finally:
        streamer.close()
        del streamer
        torch.cuda.empty_cache()


def run_profile_steady(
    clip: LoadedClip,
    *,
    window_size: int,
    loops: int,
    adaptive_stopping: bool,
    accelerate: str,
    memory_efficient: str,
    input_size: int,
    device: str,
    profile_frames: int = 8,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run PyTorch CUDA profiler on steady-state full-window streaming frames."""
    from monopriors.models.multiview.loopmap_live import LoopMapLiveConfig, LoopMapLiveStreamer

    cfg = LoopMapLiveConfig(
        window_size=window_size,
        loops=loops,
        adaptive_stopping=adaptive_stopping,
        input_size=input_size,
        patch_size=16,
        accelerate=accelerate,  # type: ignore[arg-type]
        memory_efficient=memory_efficient,  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
        local_files_only=True,
        preprocessing_mode="crop",
    )
    streamer = LoopMapLiveStreamer(cfg)
    try:
        # Fill window + warmup Triton kernels
        warm = max(window_size + 4, 12)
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
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(f"=== TOP CUDA ===\n{table_cuda}\n\n=== TOP CPU ===\n{table_cpu}\n", encoding="utf-8")
        print(table_cuda)
        return {"profile_frames": profile_frames, "table_path": str(out_path) if out_path else None}
    finally:
        streamer.close()
        del streamer
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Neon-owned LoopMap eval/speed/profile harness")
    parser.add_argument("--mode", choices=["offline", "live", "speed", "profile"], required=True)
    parser.add_argument("--manifest", type=Path, default=Path("/mnt/nas/ssd-8tb/scratch/memor-60fps/eval/eval_manifest.json"))
    parser.add_argument("--catalog-url", type=str, default=None, help="Override catalog URL (e.g. from dgx-spark)")
    parser.add_argument("--clips", nargs="*", default=None, help="Optional subset of clip names")
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--adaptive-stopping", action="store_true")
    parser.add_argument("--accelerate", type=str, default="off")
    parser.add_argument("--memory-efficient", type=str, default="off")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-ref-dir", type=Path, default=None)
    parser.add_argument("--compare-ref-dir", type=Path, default=None)
    parser.add_argument("--max-speed-frames", type=int, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--profile-txt", type=Path, default=None)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    catalog_url: str = args.catalog_url if args.catalog_url is not None else manifest["catalog_url"]

    if args.mode == "speed":
        spec = dict(manifest["speed_clip"])
        if args.max_speed_frames is not None:
            spec["num_frames"] = args.max_speed_frames
        print(f"Loading speed clip {spec['name']} ({spec['num_frames']} frames)...")
        clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
        report = run_speed_60s(
            clip,
            window_size=args.window_size,
            loops=args.loops,
            adaptive_stopping=args.adaptive_stopping,
            accelerate=args.accelerate,
            memory_efficient=args.memory_efficient,
            input_size=args.input_size,
            device=args.device,
            max_frames=args.max_speed_frames,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    if args.mode == "profile":
        spec = dict(manifest["eval_clips"][0])
        spec["num_frames"] = max(args.window_size + 16, 24)
        clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
        report = run_profile_steady(
            clip,
            window_size=args.window_size,
            loops=args.loops,
            adaptive_stopping=args.adaptive_stopping,
            accelerate=args.accelerate,
            memory_efficient=args.memory_efficient,
            input_size=args.input_size,
            device=args.device,
            out_path=args.profile_txt,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    results: dict[str, Any] = {
        "mode": args.mode,
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "git_commit": _git_head(),
        "settings": {
            "window_size": args.window_size,
            "loops": args.loops,
            "adaptive_stopping": args.adaptive_stopping,
            "accelerate": args.accelerate,
            "memory_efficient": args.memory_efficient,
            "input_size": args.input_size,
        },
        "clips": {},
    }

    for spec in manifest["eval_clips"]:
        if args.clips and spec["name"] not in args.clips:
            continue
        print(f"=== [{args.mode}] {spec['name']} ({spec['num_frames']} frames) ===")
        clip = load_clip(spec, catalog_url=catalog_url, load_gt=True)
        if args.mode == "offline":
            c2w, depths, intrinsics, elapsed_s = run_offline_clip(
                clip,
                loops=args.loops,
                accelerate=args.accelerate,
                memory_efficient=args.memory_efficient,
                input_size=args.input_size,
                device=args.device,
            )
            timing_info: dict[str, Any] = {"batch_elapsed_s": elapsed_s}
        else:
            c2w, depths, intrinsics, frame_ms = run_live_clip(
                clip,
                window_size=args.window_size,
                loops=args.loops,
                adaptive_stopping=args.adaptive_stopping,
                accelerate=args.accelerate,
                memory_efficient=args.memory_efficient,
                input_size=args.input_size,
                device=args.device,
            )
            arr = np.asarray(frame_ms, dtype=np.float64)
            timing_info = {
                "ms_mean": float(np.mean(arr)),
                "ms_p95": float(np.percentile(arr, 95)),
                "fps_mean": float(1000.0 / np.mean(arr)),
            }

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
            "timing": timing_info,
            "model_resolution_hw": [int(depths.shape[1]), int(depths.shape[2])],
        }
        if args.save_ref_dir is not None:
            ref_path = args.save_ref_dir / f"{clip.name}_{args.mode}.rrd"
            save_reference_rrd(
                ref_path,
                timestamps_ns=clip.timestamps_ns,
                c2w=c2w,
                depths=depths,
                intrinsics=intrinsics,
                metadata={"clip": clip.name, "mode": args.mode, "host": platform.node(), "settings": results["settings"]},
            )
            entry["reference_rrd"] = str(ref_path)
        if args.compare_ref_dir is not None:
            ref_path = args.compare_ref_dir / f"{clip.name}_{args.mode}.rrd"
            ref_c2w, ref_depths = load_reference_rrd(ref_path)
            entry["parity_vs_ref"] = compare_against_reference(c2w, depths, ref_c2w, ref_depths)
        results["clips"][clip.name] = entry
        print(
            f"  ATE={pose_m.ate_sim3_m:.4f}m RPE_t={pose_m.rpe_trans_m:.4f}m RPE_r={pose_m.rpe_rot_deg:.2f}deg "
            f"R_AUC15={pose_m.rot_auc_15:.4f} T_AUC15={pose_m.trans_auc_15:.4f}"
            + (f" AbsRel={depth_m.abs_rel_seq_median:.4f} d1={depth_m.delta1_seq_median:.4f}" if depth_m else "")
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
