"""Neon-owned Stage 3 calibration, evaluation, 60s speed, and canary harness for LoopMapTrtStreamer.

Imports locked `loader.py`, `metrics.py`, and `bench_loopmap.py` without modifying them,
and verifies all locked SHA256 digests before every run.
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
from bench_loopmap_kv import LOCKED_SHA256, compute_deltas_vs_baseline, verify_locked_hashes  # noqa: E402
from loader import LoadedClip, load_clip, load_manifest  # noqa: E402
from metrics import ClipEvalMetrics, evaluate_depths, evaluate_poses  # noqa: E402

CALIBRATION_CLIPS: list[dict[str, Any]] = [
    {
        "name": "cal_arkit_1",
        "source": "catalog",
        "dataset": "dataforge.small.arkitscenes",
        "segment_id": "arkitscenes__44796214",
        "video_entity": "/world/rig_00/cam_00/pinhole/video",
        "camera_entity": "/world/rig_00/cam_00",
        "rig_entity": "/world/rig_00",
        "timeline": "video_time",
        "start_frame": 0,
        "stride": 20,
        "num_frames": 32,
        "undistort": False,
    },
    {
        "name": "cal_arkit_2",
        "source": "catalog",
        "dataset": "dataforge.small.arkitscenes",
        "segment_id": "arkitscenes__47115379",
        "video_entity": "/world/rig_00/cam_00/pinhole/video",
        "camera_entity": "/world/rig_00/cam_00",
        "rig_entity": "/world/rig_00",
        "timeline": "video_time",
        "start_frame": 0,
        "stride": 20,
        "num_frames": 32,
        "undistort": False,
    },
    {
        "name": "cal_euroc_1",
        "source": "catalog",
        "dataset": "dataforge.small.euroc",
        "segment_id": "euroc__MH_01_easy",
        "video_entity": "/world/rig_00/cam_00/pinhole/video",
        "camera_entity": "/world/rig_00/cam_00",
        "rig_entity": "/world/rig_00",
        "timeline": "video_time",
        "start_frame": 200,
        "stride": 10,
        "num_frames": 32,
        "undistort": True,
    },
    {
        "name": "cal_euroc_2",
        "source": "catalog",
        "dataset": "dataforge.small.euroc",
        "segment_id": "euroc__V2_01_easy",
        "video_entity": "/world/rig_00/cam_00/pinhole/video",
        "camera_entity": "/world/rig_00/cam_00",
        "rig_entity": "/world/rig_00",
        "timeline": "video_time",
        "start_frame": 200,
        "stride": 10,
        "num_frames": 32,
        "undistort": True,
    },
    {
        "name": "cal_hilti_1",
        "source": "catalog",
        "dataset": "dataforge.small.hilti2026",
        "segment_id": "hilti2026__floor_UG1_2025-12-02_run_1",
        "video_entity": "/world/rig_00/cam_02/pinhole/video",
        "camera_entity": "/world/rig_00/cam_02",
        "rig_entity": "/world/rig_00",
        "timeline": "video_time",
        "start_frame": 200,
        "stride": 10,
        "num_frames": 32,
        "undistort": False,
    },
    {
        "name": "cal_hilti_2",
        "source": "catalog",
        "dataset": "dataforge.small.hilti2026",
        "segment_id": "hilti2026__floor_7_2025-12-02_run_2",
        "video_entity": "/world/rig_00/cam_02/pinhole/video",
        "camera_entity": "/world/rig_00/cam_02",
        "rig_entity": "/world/rig_00",
        "timeline": "video_time",
        "start_frame": 200,
        "stride": 10,
        "num_frames": 32,
        "undistort": False,
    },
]


def assert_calibration_disjoint() -> None:
    eval_dir = Path(__file__).resolve().parent
    forbidden: set[str] = set()
    for mf in ("eval_manifest.json", "hidden_manifest.json"):
        data = load_manifest(eval_dir / mf)
        for clip in data.get("eval_clips", []):
            if "segment_id" in clip:
                forbidden.add(clip["segment_id"])
    for spec in CALIBRATION_CLIPS:
        if spec["segment_id"] in forbidden:
            raise RuntimeError(f"Calibration clip {spec['segment_id']} overlaps eval/hidden manifest!")


def run_calibrate(args: argparse.Namespace, catalog_url: str) -> None:
    assert_calibration_disjoint()
    from loopmap import LoopMapper
    from loopmap.models.loopmap import LoopMap
    from monopriors.models.multiview.loopmap_live import LoopMapLiveConfig, LoopMapLiveStreamer
    from monopriors.models.multiview.loopmap_trt import LoopMapActivationObserver, write_loopmap_calibration
    from monopriors.models.multiview.multiview_predictor import LOOPMAP_CHECKPOINT_REVISION, LOOPMAP_REPO_ID

    if args.weights_path is not None:
        model_cfg = {
            "depth": args.aggregator_depth,
            "register_attention_block_indices": tuple(args.register_blocks),
            "cached_layer_indices": tuple(args.cached_layers),
        }
        model = LoopMap.from_checkpoint(args.weights_path, model_config=model_cfg, device=args.device)
        mapper = LoopMapper(model, device=args.device, accelerate="off", memory_efficient="off")
        rev = f"local:{hashlib.sha256(args.weights_path.read_bytes()).hexdigest()[:12]}"
    else:
        mapper = LoopMapper.from_pretrained(
            LOOPMAP_REPO_ID,
            revision=LOOPMAP_CHECKPOINT_REVISION,
            local_files_only=True,
            device=args.device,
            accelerate="off",
            memory_efficient="off",
        )
        rev = LOOPMAP_CHECKPOINT_REVISION

    with LoopMapActivationObserver(mapper.model) as observer:
        for spec in CALIBRATION_CLIPS:
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
            streamer = LoopMapLiveStreamer(
                LoopMapLiveConfig(
                    window_size=args.window_size,
                    loops=args.loops,
                    input_size=args.input_size,
                    accelerate="off",
                    memory_efficient="off",
                    device=args.device,
                ),
                mapper=mapper,
            )
            print(f"Calibrating on {spec['segment_id']} ({len(clip.rgb_frames)} frames @ {args.input_size})...")
            for rgb in clip.rgb_frames:
                _ = streamer.step(rgb)
            streamer.reset()
        calibration = observer.to_calibration(revision=rev)

    assert args.calibration_out is not None
    write_loopmap_calibration(args.calibration_out, calibration)
    print(
        f"Wrote calibration {args.calibration_out}: "
        f"{len(calibration.input_amax)} linear ranges, {len(calibration.attention_amax)} attention ranges."
    )


def make_trt_streamer(args: argparse.Namespace) -> Any:
    from monopriors.models.multiview.loopmap_trt import LoopMapTrtConfig, LoopMapTrtStreamer

    cfg = LoopMapTrtConfig(
        window_size=args.window_size,
        window_offsets=tuple(args.window_offsets) if args.window_offsets is not None else None,
        align_recency_decay=args.align_recency_decay,
        loops=args.loops,
        input_size=args.input_size,
        patch_size=16,
        dpt_views=args.dpt_views,
        precision=args.precision,
        encoder_precision=args.encoder_precision,
        head_precision=args.head_precision,
        dense_precision=args.dense_precision,
        fp8_head_blocks=args.fp8_head_blocks,
        fp8_tail_blocks=args.fp8_tail_blocks,
        bf16_tail_blocks=args.bf16_tail_blocks,
        nvfp4_mlp_only=args.nvfp4_mlp_only,
        fp8_attention=not args.no_fp8_attention,
        encoder_fp8_attention=None if args.encoder_fp8_attention == "auto" else (args.encoder_fp8_attention == "on"),
        use_cuda_graph=not args.no_cuda_graph,
        gpu_preprocess=not args.cpu_preprocess,
        calibration_path=args.calibration_path,
        cache_dir=args.cache_dir,
        weights_path=args.weights_path,
        aggregator_depth=args.aggregator_depth,
        register_attention_block_indices=tuple(args.register_blocks),
        cached_layer_indices=tuple(args.cached_layers),
        builder_optimization_level=args.builder_opt_level,
        preprocessing_mode="crop",
        device=args.device,
        local_files_only=True,
    )
    return LoopMapTrtStreamer(cfg)


def main() -> None:
    verify_locked_hashes()
    parser = argparse.ArgumentParser(description="Neon-owned Stage 3 LoopMapTrtStreamer harness")
    parser.add_argument("--mode", choices=["calibrate", "eval", "speed", "canary"], required=True)
    parser.add_argument("--manifest", type=Path, default=Path("/mnt/nas/ssd-8tb/scratch/memor-60fps/eval/eval_manifest.json"))
    parser.add_argument("--catalog-url", type=str, default=None)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--window-offsets", type=int, nargs="+", default=None)
    parser.add_argument("--align-recency-decay", type=float, default=0.0)
    parser.add_argument("--loops", type=int, default=2)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--dpt-views", type=int, default=4)
    parser.add_argument("--precision", choices=["bf16", "fp8", "nvfp4"], default="nvfp4")
    parser.add_argument("--encoder-precision", choices=["bf16", "fp8", "nvfp4"], default=None)
    parser.add_argument("--head-precision", choices=["fp32", "bf16", "fp8"], default="fp32")
    parser.add_argument("--dense-precision", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--fp8-head-blocks", type=int, default=0)
    parser.add_argument("--fp8-tail-blocks", type=int, default=0)
    parser.add_argument("--bf16-tail-blocks", type=int, default=0)
    parser.add_argument("--nvfp4-mlp-only", action="store_true")
    parser.add_argument("--no-fp8-attention", action="store_true")
    parser.add_argument("--encoder-fp8-attention", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--cpu-preprocess", action="store_true")
    parser.add_argument("--calibration-path", type=Path, default=None)
    parser.add_argument("--calibration-out", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/loopmap_trt_cache"))
    parser.add_argument("--weights-path", type=Path, default=None)
    parser.add_argument("--aggregator-depth", type=int, default=24)
    parser.add_argument("--register-blocks", type=int, nargs="+", default=[2, 6, 9, 14, 20])
    parser.add_argument("--cached-layers", type=int, nargs="+", default=[4, 11, 17, 23])
    parser.add_argument("--builder-opt-level", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--compare-ref-dir", type=Path, default=None)
    parser.add_argument("--save-ref-dir", type=Path, default=None)
    parser.add_argument("--max-speed-frames", type=int, default=None)
    parser.add_argument("--warmup-frames", type=int, default=24)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    catalog_url: str = args.catalog_url if args.catalog_url is not None else manifest["catalog_url"]

    if args.mode == "calibrate":
        run_calibrate(args, catalog_url)
        return

    assert args.out_json is not None
    streamer = make_trt_streamer(args)
    try:
        if args.mode == "speed":
            spec = dict(manifest["speed_clip"])
            if args.max_speed_frames is not None:
                spec["num_frames"] = args.max_speed_frames
            print(f"Loading speed clip {spec['name']} ({spec['num_frames']} frames)...")
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
            frames = clip.rgb_frames
            # Warmup builds/loads engines and captures CUDA graphs, then reset() preserves engines!
            for rgb in frames[: args.warmup_frames]:
                _ = streamer.step(rgb)
            torch.cuda.synchronize()
            streamer.reset()
            torch.cuda.reset_peak_memory_stats()

            per_frame_ms: list[float] = []
            last_shape: tuple[int, int] = (0, 0)
            t_start = time.perf_counter()
            for rgb in frames:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                res = streamer.step(rgb)
                assert res.world_T_cam_cv.is_cuda and res.depth.is_cuda
                torch.cuda.synchronize()
                per_frame_ms.append((time.perf_counter() - t0) * 1e3)
                last_shape = (int(res.depth.shape[0]), int(res.depth.shape[1]))
            total_s = time.perf_counter() - t_start

            arr = np.asarray(per_frame_ms, dtype=np.float64)
            steady = arr[args.window_size :] if arr.size > args.window_size else arr
            n_q = min(1000, steady.size // 2) if steady.size >= 20 else max(1, steady.size // 2)
            first_ms = float(np.mean(steady[:n_q]))
            last_ms = float(np.mean(steady[-n_q:]))
            report: dict[str, Any] = {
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
                "ms_steady_p99": float(np.percentile(steady, 99)),
                "ms_first_block_mean": first_ms,
                "ms_last_block_mean": last_ms,
                "growth_ratio": float(last_ms / max(first_ms, 1e-9)),
                "peak_vram_gib": float(torch.cuda.max_memory_allocated() / (1024**3)),
                "gpu_name": torch.cuda.get_device_name(0),
                "host": platform.node(),
                "git_commit": _git_head(),
                "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return

        if args.mode == "canary":
            spec = dict(manifest["eval_clips"][0])
            spec["num_frames"] = 16
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
            streamer.reset()
            out_orig = [streamer.step(rgb) for rgb in clip.rgb_frames]
            depths_orig = torch.stack([r.depth for r in out_orig]).cpu().numpy()
            poses_orig = torch.stack([r.world_T_cam_cv for r in out_orig]).cpu().numpy()
            streamer.reset()
            out_rev = [streamer.step(rgb) for rgb in reversed(clip.rgb_frames)]
            depths_rev = torch.stack([r.depth for r in out_rev]).cpu().numpy()
            poses_rev = torch.stack([r.world_T_cam_cv for r in out_rev]).cpu().numpy()
            d_diff = float(np.mean(np.abs(depths_orig - depths_rev)))
            p_diff = float(np.mean(np.linalg.norm(poses_orig[:, :3, 3] - poses_rev[:, :3, 3], axis=1)))
            report = {"depth_mean_abs_diff": d_diff, "pose_trans_mean_diff": p_diff, "canary_passed": d_diff > 1e-2 and p_diff > 1e-3}
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return

        baseline_data = json.loads(args.baseline_json.read_text(encoding="utf-8")) if args.baseline_json else None
        results: dict[str, Any] = {
            "mode": "trt_eval",
            "host": platform.node(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "git_commit": _git_head(),
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "clips": {},
        }
        for spec in manifest["eval_clips"]:
            if args.clips and spec["name"] not in args.clips:
                continue
            print(f"=== [trt:{args.precision}] {spec['name']} ({spec['num_frames']} frames) ===")
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=True)
            # Warmup engines for this clip's aspect ratio before timing/eval
            streamer.reset()
            for rgb in clip.rgb_frames[: min(args.window_size + 2, len(clip.rgb_frames))]:
                _ = streamer.step(rgb)
            torch.cuda.synchronize()
            streamer.reset()

            c2w_list, dep_list, intri_list, frame_ms = [], [], [], []
            for rgb in clip.rgb_frames:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                res = streamer.step(rgb)
                torch.cuda.synchronize()
                frame_ms.append((time.perf_counter() - t0) * 1e3)
                c2w_list.append(res.world_T_cam_cv.detach().cpu().numpy().astype(np.float64))
                dep_list.append(res.depth.detach().cpu().numpy().astype(np.float32))
                intri_list.append(res.intrinsics.detach().cpu().numpy().astype(np.float32))
            c2w = np.stack(c2w_list, axis=0)
            depths = np.stack(dep_list, axis=0)
            intrinsics = np.stack(intri_list, axis=0)
            arr = np.asarray(frame_ms, dtype=np.float64)
            steady = arr[args.window_size :] if arr.size > args.window_size else arr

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
                    if ref_depths.shape == depths.shape:
                        entry["parity_vs_live_ref"] = compare_against_reference(c2w, depths, ref_c2w, ref_depths)
            if args.save_ref_dir is not None:
                ref_path = args.save_ref_dir / f"{clip.name}_trt_{args.precision}.rrd"
                save_reference_rrd(
                    ref_path,
                    timestamps_ns=clip.timestamps_ns,
                    c2w=c2w,
                    depths=depths,
                    intrinsics=intrinsics,
                    metadata={"clip": clip.name, "mode": f"trt_{args.precision}", "host": platform.node(), "settings": results["settings"]},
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
