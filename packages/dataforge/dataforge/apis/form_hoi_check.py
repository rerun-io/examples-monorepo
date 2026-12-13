"""``dataforge-form-hoi-check``: offline agreement check of FORM-HOI's SOMA and MHR releases, masks and depth."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import cv2
import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64, UInt32
from numpy import ndarray
from scipy.spatial import KDTree

from dataforge.datasets.form_hoi import FormHoiConfig, FormHoiDataset
from dataforge.datasets.form_hoi_body import SOMA_LOD, BodyModel, BodyTrack, SomaLod, mhr_track, read_mhr_mesh, read_mhr_params, read_soma_params
from dataforge.datasets.form_hoi_layers import check_sidecar, depth_m_from_pixels, iter_depth_pixels, mask_frames
from dataforge.datasets.form_hoi_source import DEPTH_SCALE, FormHoiCamera, FormHoiEpisode, read_episode
from dataforge.identity import SequenceIdentity

JOINT_PAIRS: tuple[tuple[str, str], ...] = (
    ("LeftArm", "left_shoulder"), ("RightArm", "right_shoulder"), ("LeftForeArm", "left_elbow"), ("RightForeArm", "right_elbow"),
    ("LeftHand", "left_wrist"), ("RightHand", "right_wrist"), ("LeftLeg", "left_hip"), ("RightLeg", "right_hip"),
    ("LeftShin", "left_knee"), ("RightShin", "right_knee"), ("LeftFoot", "left_ankle"), ("RightFoot", "right_ankle"),
    ("LeftHandThumbEnd", "left_thumb4"), ("RightHandThumbEnd", "right_thumb4"), ("LeftHandIndexEnd", "left_forefinger4"), ("RightHandIndexEnd", "right_forefinger4"),
    ("LeftHandMiddleEnd", "left_middle_finger4"), ("RightHandMiddleEnd", "right_middle_finger4"), ("LeftHandRingEnd", "left_ring_finger4"),
    ("RightHandRingEnd", "right_ring_finger4"), ("LeftHandPinkyEnd", "left_pinky_finger4"), ("RightHandPinkyEnd", "right_pinky_finger4"),
)
FACE_WEIGHTS: Float32[ndarray, "4 3"] = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]], dtype=np.float32)
RANGE_BINS_M: tuple[float, ...] = (0.0, 2.0, 3.0, 4.0, 5.0, float("inf"))


@dataclass
class Config:
    sequences: tuple[str, ...] | None = None
    stride: int = 10
    soma_lod: SomaLod = SOMA_LOD
    device: Literal["cuda", "cpu"] = "cuda"
    assets: Path | None = None


class MaskAgreement(NamedTuple):
    iou: float
    boundary_px: float


class ViewAgreement(NamedTuple):
    iou: Float64[ndarray, "k"]
    boundary_px: Float64[ndarray, "k"]
    depth_mm: list[Float64[ndarray, "n"]]
    depth_range_m: list[Float64[ndarray, "n"]]


class Alignment(NamedTuple):
    frames: Int64[ndarray, "k"]
    failed: Bool[ndarray, "k"]
    joint_mm: Float64[ndarray, "k p"]
    joint_offset_mm: Float64[ndarray, "k 3"]
    surface_mm: list[Float64[ndarray, "n"]]
    views: dict[tuple[BodyModel, str], ViewAgreement]


def _surface(v: Float32[ndarray, "v 3"], f: UInt32[ndarray, "f 3"]) -> Float32[ndarray, "s 3"]: return np.concatenate([v, np.einsum("bk,fkc->fbc", FACE_WEIGHTS, v[f]).reshape(-1, 3)])


def surface_distance_mm(va: Float32[ndarray, "va 3"], fa: UInt32[ndarray, "fa 3"], vb: Float32[ndarray, "vb 3"], fb: UInt32[ndarray, "fb 3"]) -> Float64[ndarray, "n"]:
    sa, sb = _surface(va, fa), _surface(vb, fb)
    return np.concatenate([KDTree(sb).query(sa)[0], KDTree(sa).query(sb)[0]]) * 1000.0


def silhouette(vertices_world: Float32[ndarray, "v 3"], faces: UInt32[ndarray, "f 3"], intrinsics: Float64[ndarray, "3 3"], cam_T_world: Float64[ndarray, "4 4"], size_wh: tuple[int, int]) -> Bool[ndarray, "h w"]:
    cam = vertices_world.astype(np.float64) @ cam_T_world[:3, :3].T + cam_T_world[:3, 3]
    uv = (cam @ intrinsics.T)[:, :2] / cam[:, 2:3]
    canvas = np.zeros((size_wh[1], size_wh[0]), dtype=np.uint8)
    for tri in np.round(uv[faces[(cam[faces, 2] > 1e-3).all(axis=1)]] * 16.0).astype(np.int32):  # fill per tri: fillPoly leaves even-odd holes
        cv2.fillConvexPoly(canvas, tri, 1, lineType=cv2.LINE_8, shift=4)
    return canvas.astype(bool)


def mask_agreement(rendered: Bool[ndarray, "h w"], mask: Bool[ndarray, "h w"]) -> MaskAgreement:
    iou = float((rendered & mask).sum()) / union if (union := int((rendered | mask).sum())) else float("nan")
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    er, em = (m & ~cv2.erode(m.astype(np.uint8), cross, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool) for m in (rendered, mask))
    if not er.any() or not em.any():
        return MaskAgreement(iou, float("nan"))
    dm, dr = (cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for e in (em, er))
    return MaskAgreement(iou, float(np.concatenate([dm[er], dr[em]]).mean()))


def depth_points_world(depth_m: Float32[ndarray, "h w"], mask: Bool[ndarray, "h w"], intrinsics: Float64[ndarray, "3 3"], world_T_cam: Float64[ndarray, "4 4"]) -> Float32[ndarray, "n 3"]:
    rows, cols = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0))
    z = depth_m[rows, cols].astype(np.float64)
    cam = np.stack([(cols - intrinsics[0, 2]) / intrinsics[0, 0] * z, (rows - intrinsics[1, 2]) / intrinsics[1, 1] * z, z], axis=1)
    return (cam @ world_T_cam[:3, :3].T + world_T_cam[:3, 3]).astype(np.float32)


def signed_depth_residual_mm(vertices_world: Float32[ndarray, "v 3"], faces: UInt32[ndarray, "f 3"], points_world: Float32[ndarray, "n 3"], camera_world: Float64[ndarray, "3"]) -> Float64[ndarray, "n"]:
    surface = _surface(vertices_world, faces)
    dist, nearest = KDTree(surface).query(points_world)
    along = np.einsum("nc,nc->n", points_world.astype(np.float64) - surface[nearest], points_world.astype(np.float64) - camera_world)
    return np.where(along >= 0.0, dist, -dist) * 1000.0


def _measure_view(episode: FormHoiEpisode, tracks: dict[BodyModel, BodyTrack], cam: FormHoiCamera, frames: Int64[ndarray, "k"]) -> dict[BodyModel, ViewAgreement]:
    check_sidecar(episode, cam)
    measured, size_wh, depth_wh = set(frames.tolist()), (cam.width, cam.height), (cam.width // DEPTH_SCALE, cam.height // DEPTH_SCALE)
    scores: dict[BodyModel, list[MaskAgreement]] = {"soma": [], "mhr": []}
    residuals: dict[BodyModel, list[Float64[ndarray, "n"]]] = {"soma": [], "mhr": []}
    ranges, cam_world, kernel, total = [], cam.world_T_cam[:3, 3], np.ones((5, 5), dtype=np.uint8), 0
    for i, (mask, codes) in enumerate(zip(mask_frames(episode.human_mask_path(cam.view), size_wh), iter_depth_pixels(episode.depth_video_path(cam.view), expected_shape=(depth_wh[1], depth_wh[0])), strict=True)):
        total += 1
        if i not in measured:
            continue
        dmask = cv2.erode((cv2.resize(mask.astype(np.float32), depth_wh, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8), kernel).astype(bool)
        pts = depth_points_world(depth_m_from_pixels(codes), dmask, cam.depth_K, cam.world_T_cam)
        ranges.append(np.linalg.norm(pts.astype(np.float64) - cam_world, axis=1))
        for m, tr in tracks.items():
            scores[m].append(mask_agreement(silhouette(tr.vertices[i], tr.faces, cam.K, cam.cam_T_world, size_wh), mask))
            residuals[m].append(signed_depth_residual_mm(tr.vertices[i], tr.faces, pts, cam_world))
    if total != episode.count or len(ranges) != len(frames):
        raise ValueError(f"{cam.view}: {total} total / {len(ranges)} measured, expected {episode.count} / {len(frames)}")
    return {m: ViewAgreement(np.array([a.iou for a in ags]), np.array([a.boundary_px for a in ags]), residuals[m], ranges) for m, ags in scores.items()}


def check_episode(config: Config, episode: FormHoiEpisode, assets: Path) -> Alignment:
    from dataforge.datasets.form_hoi_forward import soma_track  # py-soma-x lives only in dataforge-soma-x

    soma = soma_track(read_soma_params(episode.soma_params_path), assets=assets, lod=config.soma_lod, device=config.device)
    mhr = mhr_track(read_mhr_params(episode.mhr_params_path), read_mhr_mesh(episode.mhr_mesh_path))
    if len(soma.vertices) != episode.count or len(mhr.vertices) != episode.count:
        raise ValueError(f"{episode.sequence_id}: soma={len(soma.vertices)}, mhr={len(mhr.vertices)} frames, expected {episode.count}")
    tracks: dict[BodyModel, BodyTrack] = {"soma": soma, "mhr": mhr}
    frames = np.arange(0, episode.count, config.stride)
    diff = soma.joints[frames][:, [soma.joint_names.index(s) for s, _ in JOINT_PAIRS]].astype(np.float64) - mhr.joints[frames][:, [mhr.joint_names.index(m) for _, m in JOINT_PAIRS]]
    with ThreadPoolExecutor(max_workers=len(episode.cameras)) as pool:
        futs = [pool.submit(_measure_view, episode, tracks, cam, frames) for cam in episode.cameras]
        surface_mm = [surface_distance_mm(soma.vertices[i], soma.faces, mhr.vertices[i], mhr.faces) for i in frames]
        views = {(m, c.view): ag for c, f in zip(episode.cameras, futs, strict=True) for m, ag in f.result().items()}
    return Alignment(frames, episode.failure_mask()[frames], np.linalg.norm(diff, axis=-1) * 1000.0, diff.mean(axis=1) * 1000.0, surface_mm, views)


def _stats(values: Float64[ndarray, "n"]) -> tuple[float, float, float, float]:
    f = values[np.isfinite(values)]
    return (float("nan"),) * 4 if not len(f) else (float(f.mean()), float(np.median(f)), float(np.percentile(f, 95)), float(f.max()))


def _print_table(identity: SequenceIdentity, alignment: Alignment) -> None:
    for label, sel in (("ok", ~alignment.failed), ("failed", alignment.failed)):
        if not sel.any():
            continue
        jm, jmed, jp95, jmax = _stats(alignment.joint_mm[sel].reshape(-1))
        sm, smed, sp95, smax = _stats(np.concatenate([v for v, k in zip(alignment.surface_mm, sel, strict=True) if k]))
        pj = np.nanmedian(alignment.joint_mm[sel], axis=0)
        worst = ", ".join(f"{JOINT_PAIRS[i][0]} {pj[i]:.0f}" for i in np.argsort(pj)[::-1][:3])
        off = ", ".join(f"{v:.1f}" for v in alignment.joint_offset_mm[sel].mean(axis=0))
        print(f"  {identity.recording_id} [{label}, {int(sel.sum())} frames]\n    SOMA-MHR joints mm  mean {jm:.1f} median {jmed:.1f} p95 {jp95:.1f} max {jmax:.1f}; worst (median): {worst}\n    SOMA-MHR surface mm mean {sm:.1f} median {smed:.1f} p95 {sp95:.1f} max {smax:.1f}\n    mean SOMA-MHR joint offset mm (x, y, z): {off}")
        for (m, v), ag in alignment.views.items():
            im, imed, _, _ = _stats(ag.iou[sel])
            em, emed, ep95, _ = _stats(ag.boundary_px[sel])
            print(f"    {m:4s} {v:5s} mask IoU mean {im:.3f} median {imed:.3f}; boundary px mean {em:.1f} median {emed:.1f} p95 {ep95:.1f}")
        print(f"    depth residual (mm, + = depth behind mesh), points inside the eroded human mask; signed median per range bin {RANGE_BINS_M[1:-1]} m")
        for (m, v), ag in alignment.views.items():
            signed = np.concatenate([np.zeros(0), *(r for r, k in zip(ag.depth_mm, sel, strict=True) if k)])
            dist = np.concatenate([np.zeros(0), *(r for r, k in zip(ag.depth_range_m, sel, strict=True) if k)])
            s_med, a_med, a_p95, r_med = (float(np.median(signed)), float(np.median(np.abs(signed))), float(np.percentile(np.abs(signed), 95)), float(np.median(dist))) if len(signed) else (float("nan"),) * 4
            bins = [f"{np.median(signed[(dist >= lo) & (dist < hi)]):+.0f}" if len(signed) and ((dist >= lo) & (dist < hi)).any() else "-" for lo, hi in zip(RANGE_BINS_M[:-1], RANGE_BINS_M[1:], strict=True)]
            print(f"    {m:4s} {v:5s} signed median {s_med:+6.1f} |median| {a_med:5.1f} p95 {a_p95:6.1f} n {len(signed):7d} range {r_med:.2f} m; by range: {' '.join(bins)}")


def main(config: Config) -> None:
    from dataforge.datasets.form_hoi_forward import soma_x_assets

    if config.stride < 1:
        raise ValueError(f"stride must be positive, got {config.stride}")
    episodes, assets = FormHoiDataset(FormHoiConfig(sequences=config.sequences)).selected(), soma_x_assets(config.assets)
    print(f"dataforge-form-hoi-check: {len(episodes)} episode(s), every {config.stride}th frame")
    for identity, source in episodes:
        t0 = time.perf_counter()
        _print_table(identity, check_episode(config, read_episode(source), assets))
        print(f"    measured in {time.perf_counter() - t0:.1f} s")
