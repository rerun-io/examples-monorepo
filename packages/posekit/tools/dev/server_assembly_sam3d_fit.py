"""Prototype runner: FORM-HOI-style SAM 3D Body + whole-sequence MHR fit on server-assembly.

Reads the v3 three-side-camera calibration (FRONT, LEFT, RIGHT) and held-out TOP pose from the
Rerun catalog, runs per-camera SAM3 video segmentation + FastSam3dBodyPredictor at 30 Hz (2,249
frames), computes geometric occlusion weights w_ctk (SAM mask + mesh self-occlusion + edge ramp),
fits a whole-sequence MHR model in world space across the three side views, logs the fused mesh,
3D keypoints, and 2D projections to a new RRD layer ``sam3d_body``, registers it and the default
``sam3d body`` blueprint, and prints all evaluation metrics.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from rerun.catalog import CatalogClient, OnDuplicateSegmentLayer
from simplecv.catalog_calibration import read_camera_calibration
from simplecv.catalog_layers import atomic_recording, register_named_blueprint
from simplecv.catalog_video_reader import open_decoders, read_video_index
from simplecv.data.skeleton.mhr70 import MHR70_LINKS, MHR70_NAMES
from simplecv.rerun_log_utils import log_pinhole
from torch import Tensor

from posekit.apis.body3d import pinhole_camera
from posekit.body_mv_inference import CameraSegmentation, Sam3MVBodyModelConfig, Sam3VideoSegmenter
from posekit.models.sam3d_body import Sam3dBodyReconstruction
from posekit.models.sam3d_body_fast import FastSam3dBodyPredictor, Sam3dBodyFastConfig
from posekit.ops.multiview_body import (
    MultiviewSequenceOptimizer,
    SequenceObservations,
    SequenceOptimizerConfig,
    crop_edge_falloff,
    evaluate_sequence_meshes,
    mask_visibility_weights,
    mesh_self_occlusion_weights,
)
from posekit.predictions import BoxDetections

CATALOG_URL: str = "rerun+http://localhost:51235"
DATASET_NAME: str = "dataforge.full.wildcap-server-assembly"
SEGMENT_ID: str = "wildcap-server-assembly__server-assembly-2025-11-03"
TIMELINE: str = "video_time"
LAYER_NAME: str = "sam3d_body"
BLUEPRINT_NAME: str = "sam3d body"

SIDE_CAMS: tuple[str, ...] = ("rig_00/cam_00", "rig_01/cam_00", "rig_02/cam_00")
TOP_CAM: str = "rig_03/cam_00"
ALL_CAMS: tuple[str, ...] = (*SIDE_CAMS, TOP_CAM)
CAM_LABELS: dict[str, str] = {
    "rig_00/cam_00": "FRONT",
    "rig_01/cam_00": "LEFT",
    "rig_02/cam_00": "RIGHT",
    "rig_03/cam_00": "TOP",
}
RIG_ENTITIES: dict[str, str] = {
    "rig_00/cam_00": "/world/pred/sapiens2/rig/rig_00/cam_00",
    "rig_01/cam_00": "/world/pred/sapiens2/rig/rig_01/cam_00",
    "rig_02/cam_00": "/world/pred/sapiens2/rig/rig_02/cam_00",
    "rig_03/cam_00": "/world/pred/sapiens2/rig_display_only/rig_03/cam_00",
}

MHR_BONES: tuple[tuple[str, int, int], ...] = (
    ("upper arm L", 5, 7),
    ("upper arm R", 6, 8),
    ("forearm L", 7, 62),
    ("forearm R", 8, 41),
    ("shoulder width", 5, 6),
    ("L wrist-middle base", 62, 53),
    ("R wrist-middle base", 41, 32),
    ("L middle base-tip", 53, 50),
    ("R middle base-tip", 32, 29),
)
MHR_UPPER_BODY_IDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 41, 62, 69)


def _select_primary_instance(seg: CameraSegmentation) -> int | None:
    """Pick the largest-score / largest-area person mask from a SAM3 segmentation frame."""
    if seg.boxes is None or seg.masks is None or len(seg.boxes) == 0:
        return None
    if len(seg.boxes) == 1:
        return 0
    # Prefer the highest-scoring large foreground person (worker behind table).
    areas: Float32[ndarray, "n"] = np.maximum(0.0, seg.boxes[:, 2] - seg.boxes[:, 0]) * np.maximum(0.0, seg.boxes[:, 3] - seg.boxes[:, 1])
    scores: Float32[ndarray, "n"] = seg.scores if seg.scores is not None else np.ones(len(seg.boxes), dtype=np.float32)
    return int(np.argmax(scores * np.sqrt(np.maximum(areas, 1.0))))


def _batch_vertex_normals(verts: Float32[ndarray, "t v 3"], faces: ndarray, device: torch.device, chunk_size: int = 128) -> Float32[ndarray, "t v 3"]:
    """Compute smooth unit vertex normals on GPU in chunks."""
    n_frames, n_verts, _ = verts.shape
    faces_t: Tensor = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)).to(device)
    i0, i1, i2 = faces_t[:, 0], faces_t[:, 1], faces_t[:, 2]
    out: Float32[ndarray, "t v 3"] = np.empty_like(verts)
    with torch.no_grad():
        for start in range(0, n_frames, chunk_size):
            stop: int = min(n_frames, start + chunk_size)
            v: Tensor = torch.from_numpy(verts[start:stop]).to(device)
            v0, v1, v2 = v[:, i0], v[:, i1], v[:, i2]
            fn: Tensor = torch.cross(v1 - v0, v2 - v0, dim=-1)
            vn: Tensor = torch.zeros_like(v)
            vn.index_add_(1, i0, fn)
            vn.index_add_(1, i1, fn)
            vn.index_add_(1, i2, fn)
            vn = vn / torch.linalg.norm(vn, dim=-1, keepdim=True).clamp(min=1e-8)
            out[start:stop] = vn.cpu().numpy()
    return out


def _project_points(cam_T_world: Float64[ndarray, "4 4"], K: Float64[ndarray, "3 3"], pts: Float32[ndarray, "t k 3"]) -> tuple[Float32[ndarray, "t k 2"], Float32[ndarray, "t k"]]:
    """Project world points ``[t, k, 3]`` into one pinhole view."""
    pts64: Float64[ndarray, "t k 3"] = pts.astype(np.float64)
    xc: Float64[ndarray, "t k 3"] = pts64 @ cam_T_world[:3, :3].T + cam_T_world[:3, 3]
    uv_h: Float64[ndarray, "t k 3"] = xc @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv: Float32[ndarray, "t k 2"] = (uv_h[..., :2] / uv_h[..., 2:3]).astype(np.float32)
    return uv, xc[..., 2].astype(np.float32)


def _mhr70_context(color: tuple[int, int, int], label: str) -> rr.AnnotationContext:
    return rr.AnnotationContext(
        [
            rr.ClassDescription(
                info=rr.AnnotationInfo(id=0, label=label, color=color),
                keypoint_annotations=[rr.AnnotationInfo(id=i, label=name) for i, name in enumerate(MHR70_NAMES)],
                keypoint_connections=list(MHR70_LINKS),
            )
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FORM-HOI-style SAM 3D Body sequence fit on server-assembly.")
    parser.add_argument("--stride", type=int, default=2, help="Container frame stride (2 => 30 Hz = 2,249 frames).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--iterations", type=int, default=150, help="Whole-sequence Adam iterations.")
    parser.add_argument("--sigma-px", type=float, default=15.0, help="Geman-McClure scale in pixels.")
    parser.add_argument("--lambda-temp", type=float, default=2.0, help="FORM-HOI temporal smoothness weight.")
    parser.add_argument("--sam3-threshold", type=float, default=0.5, help="SAM3 person detection score threshold.")
    parser.add_argument("--freeze-lower-body", action="store_true", help="Freeze lower-body DOFs behind the table.")
    parser.add_argument("--output-rrd", type=Path, default=Path("/mnt/nas/ssd-8tb/datasets/dataforge-rrd/wildcap-server-assembly/sam3d_body/sam3d_body_v1.rrd"))
    parser.add_argument("--scratch-dir", type=Path, default=Path("/mnt/nas/ssd-8tb/scratch/server-assembly-calib-plan/sam3d"))
    parser.add_argument("--register", action="store_true", help="Register layer sam3d_body and default blueprint on the catalog.")
    args = parser.parse_args()

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    t_all_start: float = time.perf_counter()

    # 1. Read v3 calibration (FRONT, LEFT, RIGHT + display-only TOP) and video streams from catalog.
    client = CatalogClient(CATALOG_URL)
    dataset = client.get_dataset(name=DATASET_NAME)
    calibrations = read_camera_calibration(dataset, SEGMENT_ID, [RIG_ENTITIES[cam] for cam in ALL_CAMS])
    intrinsics: Float64[ndarray, "4 3 3"] = np.stack(
        [np.asarray(calibrations[RIG_ENTITIES[cam]].intrinsics.k_matrix, dtype=np.float64) for cam in ALL_CAMS], axis=0
    )
    cam_T_world: Float64[ndarray, "4 4 4"] = np.stack(
        [np.asarray(calibrations[RIG_ENTITIES[cam]].extrinsics.cam_T_world, dtype=np.float64) for cam in ALL_CAMS], axis=0
    )
    world_T_cam: Float64[ndarray, "4 4 4"] = np.stack(
        [np.asarray(calibrations[RIG_ENTITIES[cam]].extrinsics.world_T_cam, dtype=np.float64) for cam in ALL_CAMS], axis=0
    )
    video_entities: list[str] = [f"/world/{cam}/pinhole/video" for cam in ALL_CAMS]
    streams = read_video_index(dataset, SEGMENT_ID, video_entities, TIMELINE)
    decoders = open_decoders(dataset, SEGMENT_ID, video_entities, TIMELINE, device, streams=streams)
    num_raw_samples: int = min(len(s.t_ns) for s in streams)
    sample_indices: Int64[ndarray, "n"] = np.arange(0, num_raw_samples, args.stride, dtype=np.int64)
    if args.max_frames is not None:
        sample_indices = sample_indices[: args.max_frames]
    n_frames: int = int(sample_indices.size)
    times_ns: Int64[ndarray, "n"] = streams[0].t_ns[sample_indices]
    print(f"[setup] {n_frames} framesets (stride={args.stride}), duration {float(times_ns[-1] - times_ns[0]) * 1e-9:.2f} s", flush=True)

    # 2. Load SAM3 video segmenter and FastSam3dBodyPredictor.
    t_load_start: float = time.perf_counter()
    sam3_cfg = Sam3MVBodyModelConfig(
        dtype="bfloat16",
        processing_device="cpu",
        video_storage_device="cpu",
        score_threshold_detection=args.sam3_threshold,
    )
    segmenter = Sam3VideoSegmenter(sam3_cfg, prompt="person", device=device, dtype=torch.bfloat16)
    body = FastSam3dBodyPredictor(Sam3dBodyFastConfig(mode="full"))
    faces: ndarray = body.faces.cpu().numpy().astype(np.int32)
    t_load_s: float = time.perf_counter() - t_load_start
    print(f"[setup] loaded SAM3 video + FastSam3dBodyPredictor in {t_load_s:.1f} s", flush=True)

    # Allocate observation buffers for all 4 cameras (first 3 fit, 4th held out).
    n_all: int = len(ALL_CAMS)
    kp2d = np.full((n_all, n_frames, 70, 2), np.nan, dtype=np.float32)
    kp3d_cam = np.full((n_all, n_frames, 70, 3), np.nan, dtype=np.float32)
    global_rot = np.zeros((n_all, n_frames, 3), dtype=np.float32)
    body_pose = np.zeros((n_all, n_frames, 133), dtype=np.float32)
    hand_pose = np.zeros((n_all, n_frames, 108), dtype=np.float32)
    scale = np.zeros((n_all, n_frames, 28), dtype=np.float32)
    shape = np.zeros((n_all, n_frames, 45), dtype=np.float32)
    trans_cam = np.zeros((n_all, n_frames, 3), dtype=np.float32)
    valid = np.zeros((n_all, n_frames), dtype=bool)
    weights = np.zeros((n_all, n_frames, 70), dtype=np.float32)

    time_decode: float = 0.0
    time_sam3: float = 0.0
    time_sam3d: float = 0.0
    time_occ: float = 0.0
    image_wh: tuple[int, int] = (640, 480)

    # 3. Run one independent SAM3 video session per camera + FastSam3dBodyPredictor + online occlusion weights.
    with torch.no_grad():
        for cam_idx, cam_name in enumerate(ALL_CAMS):
            label: str = CAM_LABELS[cam_name]
            K_cam: Float32[ndarray, "3 3"] = intrinsics[cam_idx].astype(np.float32)
            t_cam_start: float = time.perf_counter()
            cam_detected: int = 0
            for t, s_idx in enumerate(sample_indices.tolist()):
                t0 = time.perf_counter()
                frame_chw: UInt8[Tensor, "3 h w"] = decoders[cam_idx].get_frame_at(s_idx)
                frame_hwc: UInt8[Tensor, "h w 3"] = frame_chw.permute(1, 2, 0).contiguous()
                frame_rgb: UInt8[ndarray, "h w 3"] = frame_hwc.cpu().numpy()
                h, w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
                image_wh = (w, h)
                t1 = time.perf_counter()
                time_decode += t1 - t0

                seg: CameraSegmentation = segmenter.segment(frame_rgb, camera_id=cam_name)
                t2 = time.perf_counter()
                time_sam3 += t2 - t1

                inst: int | None = _select_primary_instance(seg)
                if inst is None or seg.boxes is None or seg.masks is None:
                    continue
                mask_bool: Bool[ndarray, "h w"] = seg.masks[inst] >= 0.5
                if not mask_bool.any():
                    continue

                score_val: float = float(seg.scores[inst]) if seg.scores is not None else 1.0
                det = BoxDetections(
                    xyxy=torch.from_numpy(seg.boxes[inst : inst + 1]).float().to(device),
                    scores=torch.tensor([score_val], dtype=torch.float32, device=device),
                    frame_indices=torch.zeros(1, dtype=torch.int64, device=device),
                    masks=torch.from_numpy(mask_bool[None]).to(device),
                )
                rec: Sam3dBodyReconstruction = body(frame_hwc[None], det, pinhole_camera(K_cam, w, h))
                t3 = time.perf_counter()
                time_sam3d += t3 - t2
                if rec.num_people == 0:
                    continue

                uv_np: Float32[ndarray, "70 2"] = rec.keypoints.xy[0].cpu().numpy().astype(np.float32)
                assert rec.keypoints.xyz_camera is not None
                xyz_cam_np: Float32[ndarray, "70 3"] = rec.keypoints.xyz_camera[0].cpu().numpy().astype(np.float32)
                verts_cam_np: Float32[ndarray, "v 3"] = rec.vertices[0].cpu().numpy().astype(np.float32)

                kp2d[cam_idx, t] = uv_np
                kp3d_cam[cam_idx, t] = xyz_cam_np
                global_rot[cam_idx, t] = rec.global_rotation[0].cpu().numpy().astype(np.float32)
                body_pose[cam_idx, t] = rec.body_pose[0].cpu().numpy().astype(np.float32)
                hand_pose[cam_idx, t] = rec.hand_pose[0].cpu().numpy().astype(np.float32)
                scale[cam_idx, t] = rec.scale[0].cpu().numpy().astype(np.float32)
                shape[cam_idx, t] = rec.shape[0].cpu().numpy().astype(np.float32)
                trans_cam[cam_idx, t] = rec.translation[0].cpu().numpy().astype(np.float32)
                valid[cam_idx, t] = True
                cam_detected += 1

                # Compute FORM-HOI w_ctk = edge_falloff * mask_visibility * mesh_self_occlusion online.
                w_edge = crop_edge_falloff(uv_np, image_wh, margin_px=24.0)
                w_mask = mask_visibility_weights(uv_np, mask_bool, outside_weight=0.05)
                w_occ = mesh_self_occlusion_weights(
                    xyz_cam_np, verts_cam_np, K_cam, image_wh, depth_margin_m=0.08, grid_downsample=2, occluded_weight=0.15
                )
                weights[cam_idx, t] = w_edge * w_mask * w_occ
                time_occ += time.perf_counter() - t3

                if (t + 1) % 500 == 0 or t == n_frames - 1:
                    print(f"  [{label}] {t + 1}/{n_frames} frames ({cam_detected} detected, {time.perf_counter() - t_cam_start:.1f}s)", flush=True)

            segmenter.release_session(cam_name)
            torch.cuda.empty_cache()

    print(
        f"[inference] decode={time_decode:.1f}s sam3={time_sam3:.1f}s sam3d={time_sam3d:.1f}s occ={time_occ:.1f}s",
        flush=True,
    )
    for idx, cam_name in enumerate(ALL_CAMS):
        mean_w: float = float(weights[idx, valid[idx]].mean()) if valid[idx].any() else 0.0
        print(f"  {CAM_LABELS[cam_name]}: detected {int(valid[idx].sum())}/{n_frames} ({valid[idx].mean():.1%}), mean w_ctk={mean_w:.3f}", flush=True)

    # Free SAM3 video model VRAM before whole-sequence MHR optimization.
    del segmenter
    torch.cuda.empty_cache()

    # 4. Whole-sequence MHR fit on FRONT, LEFT, RIGHT only (TOP held out).
    proj_side: Float32[ndarray, "3 3 4"] = np.stack(
        [(intrinsics[v] @ cam_T_world[v, :3, :]).astype(np.float32) for v in range(3)], axis=0
    )
    side_obs = SequenceObservations(
        keypoints_2d=kp2d[:3],
        keypoints_3d_cam=kp3d_cam[:3],
        global_rot=global_rot[:3],
        body_pose=body_pose[:3],
        hand_pose=hand_pose[:3],
        scale=scale[:3],
        shape=shape[:3],
        translation_cam=trans_cam[:3],
        valid=valid[:3],
        weights=weights[:3],
    )
    opt_cfg = SequenceOptimizerConfig(
        num_iterations=args.iterations,
        learning_rate=0.02,
        final_learning_rate=0.002,
        chunk_size=64,
        geman_mcclure_sigma_px=args.sigma_px,
        lambda_temp=args.lambda_temp,
        lambda_accel=0.5,
        lambda_shape_prior=0.01,
        lambda_hand_prior=0.005,
        lambda_pose_prior=0.001,
        anatomical_group_weights=(1.0, 1.0, 0.2, 1.0, 1.0),
        disagreement_threshold_m=0.12,
        hysteresis_frames=10,
        hysteresis_margin_m=0.02,
        freeze_lower_body=args.freeze_lower_body,
    )
    t_opt_start: float = time.perf_counter()
    optimizer = MultiviewSequenceOptimizer(
        projection_matrices=proj_side,
        world_T_cams=world_T_cam[:3],
        mhr_head=body.mhr_model,
        config=opt_cfg,
        device="cuda",
    )
    result = optimizer.optimize(side_obs, log_interval=25)
    t_opt_s: float = time.perf_counter() - t_opt_start
    n_fallback: int = int((result.selected_init_view >= 0).sum())
    print(
        f"[optimize] {args.iterations} iters in {t_opt_s:.1f}s; loss {result.loss_history[0]:.5f} -> {result.loss_history[-1]:.5f}; "
        f"init fallback frames: {n_fallback}/{n_frames} ({n_fallback / max(n_frames, 1):.1%})",
        flush=True,
    )

    # 5. Evaluate full MHR meshes and normals once after optimization.
    t_mesh_start: float = time.perf_counter()
    verts_world: Float32[ndarray, "n v 3"] = evaluate_sequence_meshes(result, body.mhr_model, device="cuda", chunk_size=64)
    normals_world: Float32[ndarray, "n v 3"] = _batch_vertex_normals(verts_world, faces, device)
    t_mesh_s: float = time.perf_counter() - t_mesh_start
    print(f"[mesh] evaluated {verts_world.shape} + normals in {t_mesh_s:.1f}s", flush=True)

    # 6. Quantitative checks: per-view reprojection, bone-length CV, upper-body completeness, held-out TOP.
    kpts_world: Float32[ndarray, "n 70 3"] = result.keypoints_3d_world
    proj_all: list[Float32[ndarray, "n 70 2"]] = []
    depth_all: list[Float32[ndarray, "n 70"]] = []
    print("\n=== Per-view 2D reprojection (fused MHR-70 vs SAM 3D Body 2D) ===", flush=True)
    for v, cam_name in enumerate(ALL_CAMS):
        uv_p, z_p = _project_points(cam_T_world[v], intrinsics[v], kpts_world)
        proj_all.append(uv_p)
        depth_all.append(z_p)
        err: Float32[ndarray, "n 70"] = np.linalg.norm(uv_p - kp2d[v], axis=-1).astype(np.float32)
        seen = valid[v, :, None] & np.isfinite(kp2d[v]).all(axis=-1) & (z_p > 0.0)
        vis = seen & (weights[v] >= 0.5)
        upper_vis = vis[:, list(MHR_UPPER_BODY_IDS)]
        hands_vis = vis[:, 21:63]
        tag: str = " [HELD-OUT]" if v == 3 else ""
        print(
            f"  {CAM_LABELS[cam_name]}{tag}: all median={float(np.median(err[seen])):.2f} px (n={int(seen.sum())}), "
            f"visible(w>=0.5) median={float(np.median(err[vis])):.2f} px (n={int(vis.sum())}), "
            f"upper_vis={float(np.median(err[:, list(MHR_UPPER_BODY_IDS)][upper_vis])):.2f} px, "
            f"hands_vis={float(np.median(err[:, 21:63][hands_vis])):.2f} px",
            flush=True,
        )

    # Detailed held-out TOP breakdown.
    top_uv_p, top_z = proj_all[3], depth_all[3]
    top_err: Float32[ndarray, "n 70"] = np.linalg.norm(top_uv_p - kp2d[3], axis=-1).astype(np.float32)
    top_valid = valid[3, :, None] & np.isfinite(kp2d[3]).all(axis=-1) & (top_z > 0.0)
    print("\n=== Held-out TOP check (fused MHR-70 projected into TOP vs SAM 3D Body TOP 2D) ===", flush=True)
    for g_name, g_ids in (
        ("all 70", list(range(70))),
        ("body (0-14)", list(range(15))),
        ("upper body", list(MHR_UPPER_BODY_IDS)),
        ("hands (21-62)", list(range(21, 63))),
        ("wrists (41,62)", [41, 62]),
    ):
        e = top_err[:, g_ids][top_valid[:, g_ids]]
        if e.size:
            print(
                f"  {g_name}: n={e.size}, median={float(np.median(e)):.1f} px, "
                f"p25-p75={float(np.percentile(e, 25)):.1f}-{float(np.percentile(e, 75)):.1f} px, "
                f"within 20px={float(np.mean(e < 20.0)):.1%}",
                flush=True,
            )

    # Full upper-body share & bone-length CV.
    upper_complete: float = float(np.isfinite(kpts_world[:, list(MHR_UPPER_BODY_IDS)]).all(axis=(-1, -2)).mean())
    side_support = valid[:3].sum(axis=0)
    print(
        f"\n=== Completeness & bone lengths ===\n"
        f"  frames with complete upper body (MHR-70): {upper_complete:.1%}\n"
        f"  side-view support: >=1 view {(side_support >= 1).mean():.1%}, >=2 views {(side_support >= 2).mean():.1%}, 3 views {(side_support == 3).mean():.1%}",
        flush=True,
    )
    for b_name, a, b in MHR_BONES:
        d: Float64[ndarray, "n"] = np.linalg.norm(kpts_world[:, a].astype(np.float64) - kpts_world[:, b].astype(np.float64), axis=-1)
        cv: float = float(d.std() / max(d.mean(), 1e-8) * 100.0)
        print(f"  {b_name}: median={float(np.median(d)) * 100.0:.2f} cm, CV={cv:.3f} %", flush=True)

    # 7. Write Rerun layer RRD (new path, never overwriting existing registered files) and blueprint.
    t_log_start: float = time.perf_counter()
    rrd_path: Path = args.output_rrd
    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_entity: str = "/world/pred/sam3d_body/mesh"
    kp3d_entity: str = "/world/pred/sam3d_body/keypoints3d"
    table_entity: str = "/world/pred/sam3d_body/table_plane"
    rig_root: str = "/world/pred/sam3d_body/rig"
    rig_top_root: str = "/world/pred/sam3d_body/rig_display_only"
    color_fit = (80, 210, 255)
    color_top = (160, 160, 160)
    color_top_det = (255, 165, 60)

    centre_xy: Float64[ndarray, "2"] = np.nanmedian(kpts_world[:, [41, 62], :2].reshape(-1, 2), axis=0).astype(np.float64)
    with atomic_recording(rrd_path, application_id=LAYER_NAME, recording_id=SEGMENT_ID, send_properties=False, exclusive=True) as rec:
        rec.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rec.log(kp3d_entity, _mhr70_context(color_fit, "SAM 3D Body MHR-70 3D"), static=True)
        rec.log(
            "/world/pred/sam3d_body",
            rr.AnyValues(
                method=[
                    "Per-camera SAM3 video masks + FastSam3dBodyPredictor (MHR-70) + whole-sequence FORM-HOI MHR fit "
                    "(shared beta/scale, 6D root + CompactPose body + 108D hands, Geman-McClure + mask/self-occ/edge weights, "
                    "lambda_temp=2.0, 64-frame chunks) on FRONT+LEFT+RIGHT; TOP held out"
                ],
                frame_rate_hz=np.array([30.0]),
            ),
            static=True,
        )
        # Static mesh topology and albedo; per-frame updates send only positions + normals.
        rec.log(
            mesh_entity,
            rr.Mesh3D.from_fields(
                triangle_indices=faces,
                albedo_factor=(0.35, 0.72, 0.96, 0.85),
            ),
            static=True,
        )
        # Log camera frusta (side views in cyan, display-only TOP in grey).
        for idx, cam_name in enumerate(ALL_CAMS):
            cam_param = calibrations[RIG_ENTITIES[cam_name]]
            root_path = Path(rig_root if idx < 3 else rig_top_root) / cam_name
            log_pinhole(cam_param, cam_log_path=root_path, image_plane_distance=0.1, static=True, recording=rec)
            rec.log(
                f"{root_path}/pinhole",
                rr.Pinhole.from_fields(color=color_fit if idx < 3 else color_top),
                static=True,
            )
        rec.log(
            table_entity,
            rr.Boxes3D(
                centers=[[float(centre_xy[0]), float(centre_xy[1]), 0.0]],
                half_sizes=[[0.6, 0.4, 0.002]],
                colors=[(200, 200, 200, 60)],
                fill_mode="solid",
                labels=["table plane z=0"],
            ),
            static=True,
        )
        for cam_name in ALL_CAMS:
            rec.log(
                f"/world/{cam_name}/pinhole/pred/sam3d_body/keypoints2d",
                _mhr70_context(color_fit, "SAM 3D Body projected MHR-70"),
                static=True,
            )
        rec.log(
            f"/world/{TOP_CAM}/pinhole/pred/sam3d_body/keypoints2d_detected",
            _mhr70_context(color_top_det, "SAM 3D Body TOP 2D detection"),
            static=True,
        )

        kp_ids: ndarray = np.arange(70, dtype=np.int32)
        for t in range(n_frames):
            rec.set_time(TIMELINE, duration=1e-9 * float(times_ns[t]))
            rec.log(
                mesh_entity,
                rr.Mesh3D.from_fields(
                    vertex_positions=verts_world[t],
                    vertex_normals=normals_world[t],
                ),
            )
            rec.log(
                kp3d_entity,
                rr.Points3D(
                    positions=kpts_world[t],
                    keypoint_ids=kp_ids,
                    class_ids=0,
                    radii=0.010,
                ),
            )
            for v, cam_name in enumerate(ALL_CAMS):
                uv_t = proj_all[v][t].copy()
                uv_t[depth_all[v][t] <= 0.0] = np.nan
                rec.log(
                    f"/world/{cam_name}/pinhole/pred/sam3d_body/keypoints2d",
                    rr.Points2D(positions=uv_t, keypoint_ids=kp_ids, class_ids=0, radii=2.5),
                )
            if valid[3, t]:
                rec.log(
                    f"/world/{TOP_CAM}/pinhole/pred/sam3d_body/keypoints2d_detected",
                    rr.Points2D(positions=kp2d[3, t], keypoint_ids=kp_ids, class_ids=0, radii=2.0),
                )
    t_log_s: float = time.perf_counter() - t_log_start
    print(f"[rrd] wrote {rrd_path} ({rrd_path.stat().st_size / 1e6:.1f} MB) in {t_log_s:.1f}s", flush=True)

    # Blueprint: 3D (frusta + mesh + skeleton + table plane) next to the four cameras with projected 2D.
    views_2d: list[rrb.ContainerLike] = []
    for cam_name in ALL_CAMS:
        title: str = CAM_LABELS[cam_name] + (" (held out: cyan=3D proj, orange=TOP 2D)" if cam_name == TOP_CAM else "")
        views_2d.append(
            rrb.Spatial2DView(
                name=title,
                origin=f"/world/{cam_name}/pinhole",
                contents=[f"/world/{cam_name}/pinhole/video", f"/world/{cam_name}/pinhole/pred/sam3d_body/**"],
            )
        )
    eye = rrb.EyeControls3D(
        position=(float(centre_xy[0]) - 1.4, float(centre_xy[1]) - 1.6, 1.5),
        look_target=(float(centre_xy[0]), float(centre_xy[1]), 0.35),
        eye_up=(0.0, 0.0, 1.0),
    )
    view_3d = rrb.Spatial3DView(
        name="3D: SAM 3D Body MHR mesh + skeleton + rig + table",
        origin="/world",
        contents=[f"{rig_root}/**", f"{rig_top_root}/**", mesh_entity, kp3d_entity, table_entity],
        eye_controls=eye,
    )
    bp = rrb.Blueprint(rrb.Horizontal(view_3d, rrb.Grid(*views_2d), column_shares=[3, 2]), collapse_panels=True)
    rbl_catalog: Path = rrd_path.with_suffix(".rbl")
    rbl_export: Path = args.scratch_dir / f"{rrd_path.stem}-export.rbl"
    bp.save(str(dataset.id), str(rbl_catalog))
    bp.save(DATASET_NAME, str(rbl_export))
    os.chmod(rbl_catalog, 0o644)
    os.chmod(rbl_export, 0o644)

    if args.register:
        op = dataset.register([rrd_path.resolve().as_uri()], layer_name=[LAYER_NAME], on_duplicate=OnDuplicateSegmentLayer.ERROR)
        op.wait()
        registered = register_named_blueprint(dataset, rbl_catalog.resolve().as_uri(), BLUEPRINT_NAME)
        print(f"[catalog] registered layer {LAYER_NAME} <- {rrd_path} and default blueprint '{registered.name}' ({registered.id})", flush=True)

    print(f"[done] total wall time: {time.perf_counter() - t_all_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
