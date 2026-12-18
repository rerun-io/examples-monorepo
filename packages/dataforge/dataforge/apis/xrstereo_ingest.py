"""Shard-by-shard streaming ingest for Meta XRStereo: download -> convert -> validate -> delete raw shard."""

from __future__ import annotations

import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import depth_png
import rerun as rr
import rerun.chunk as rrc

from dataforge import paths, schema
from dataforge.datasets.xrstereo import (
    DEPTH_METER,
    FRAMES_PER_SEQUENCE,
    HF_BASE_URL,
    NUM_SHARDS,
    ShardSplitSource,
    SplitName,
    XRStereoConfig,
    XRStereoDataset,
    XRStereoManifest,
    XRStereoShardMeta,
    download_file_direct,
    shard_segment_key,
)
from dataforge.identity import SequenceIdentity


@dataclass(frozen=True, slots=True)
class XRStereoIngestConfig:
    """Stream-ingest ``facebook/xrstereo`` shards without keeping raw archives on disk."""

    raw_root: Path = Path("/home/pablo/data/dataforge-scratch/xrstereo/raw")
    """Local NVMe directory holding at most one shard tar at a time."""
    start_shard: int = 0
    """First shard index (inclusive, 0..71)."""
    end_shard: int = NUM_SHARDS
    """Last shard index (exclusive, 1..72)."""
    encode_threads: int = 4
    """CPU threads for SVT-AV1 and depth-png encoding."""
    min_root_free_gb: float = 100.0
    """Abort before downloading the next shard if ``raw_root`` filesystem free space drops below this floor."""
    force: bool = False
    """Re-convert shards whose output RRDs already exist."""
    keep_raw: bool = False
    """Never set in full ingest; kept false by default so every shard is deleted after validation."""

    def __post_init__(self) -> None:
        if not (0 <= self.start_shard < self.end_shard <= NUM_SHARDS):
            raise ValueError(f"Expected 0 <= start_shard < end_shard <= {NUM_SHARDS}, got [{self.start_shard}, {self.end_shard})")
        if self.encode_threads < 1:
            raise ValueError(f"encode_threads must be >= 1, got {self.encode_threads}")


def validate_segment_rrd(rrd_path: Path) -> tuple[int, int]:
    """Read back a converted XRStereo segment RRD and verify required streams and depth PNG integrity.

    Returns:
        ``(num_left_depth_frames, num_right_depth_frames)`` verified in the recording.
    """
    if not rrd_path.exists() or rrd_path.stat().st_size == 0:
        raise ValueError(f"{rrd_path}: missing or empty RRD")
    reader: rrc.RrdReader = rrc.RrdReader(rrd_path)
    recordings = reader.recordings()
    if not recordings:
        raise ValueError(f"{rrd_path}: no recording store found")
    store: rrc.LazyStore = reader.store(store=recordings[0])
    left_depth_path: str = schema.depth_path(0, 0)
    right_depth_path: str = schema.depth_path(0, 1)
    left_video_path: str = schema.video_path(0, 0)
    right_video_path: str = schema.video_path(0, 1)

    counts: dict[str, int] = {left_depth_path: 0, right_depth_path: 0, left_video_path: 0, right_video_path: 0}
    checked_png: bool = False
    for chunk in store.stream().filter(content=list(counts)).to_chunks():
        ep: str = chunk.entity_path
        if ep in (left_depth_path, right_depth_path):
            if chunk.is_static:
                continue
            counts[ep] += chunk.num_rows
            if not checked_png and chunk.num_rows > 0:
                batch = chunk.to_record_batch()
                blob_col: str = rr.EncodedDepthImage.descriptor_blob().component
                first_png: bytes = bytes(batch.column(blob_col)[0][0].as_py())
                arr = depth_png.decode(first_png, threads=1)
                if arr.shape != (1024, 1024) or arr.dtype.name != "uint16":
                    raise ValueError(f"{rrd_path}: unexpected decoded depth shape/dtype {arr.shape} {arr.dtype}")
                checked_png = True
        elif ep in (left_video_path, right_video_path):
            if chunk.is_static:
                continue
            batch = chunk.to_record_batch()
            if "VideoStream:sample" in batch.schema.names:
                counts[ep] += chunk.num_rows

    n_ld: int = counts[left_depth_path]
    n_rd: int = counts[right_depth_path]
    n_lv: int = counts[left_video_path]
    n_rv: int = counts[right_video_path]
    if n_ld == 0 or not (n_ld == n_rd == n_lv == n_rv) or (n_ld % FRAMES_PER_SEQUENCE != 0):
        raise ValueError(
            f"{rrd_path}: frame count mismatch (left_depth={n_ld}, right_depth={n_rd}, left_video={n_lv}, right_video={n_rv})"
        )
    if not checked_png:
        raise ValueError(f"{rrd_path}: failed to verify a decoded depth PNG")
    return n_ld, n_rd


def free_gb(path: Path) -> float:
    """Free space in GiB on the filesystem containing ``path``."""
    target: Path = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    return usage.free / (1024.0**3)


def main(cfg: XRStereoIngestConfig) -> None:
    """Download, convert, validate, and delete raw shards one by one."""
    dataset_cfg: XRStereoConfig = XRStereoConfig(root=cfg.raw_root, encode_threads=cfg.encode_threads)
    dataset: XRStereoDataset = XRStereoDataset(dataset_cfg)
    manifest: XRStereoManifest = dataset.ensure_manifest()
    if len(manifest.shards) != NUM_SHARDS:
        raise ValueError(f"Expected {NUM_SHARDS} shards in manifest, found {len(manifest.shards)}")

    out_root: Path = paths.output_root()
    print(
        f"xrstereo-ingest: shards=[{cfg.start_shard}, {cfg.end_shard}) raw={cfg.raw_root} out={out_root} "
        f"depth_meter={DEPTH_METER} threads={cfg.encode_threads} min_free_gb={cfg.min_root_free_gb}",
        flush=True,
    )

    def _shard_needs_work(shard_idx: int) -> bool:
        if cfg.force:
            return True
        idents = (
            SequenceIdentity(dataset_cfg.name, (shard_segment_key(shard_idx, "train"),)),
            SequenceIdentity(dataset_cfg.name, (shard_segment_key(shard_idx, "val"),)),
        )
        return not all(dataset.targets(ident, force=False)[paths.BASE_LAYER].exists() for ident in idents)

    def _fetch_shard(shard_idx: int) -> float:
        meta: XRStereoShardMeta = manifest.shards[shard_idx]
        tar_path: Path = cfg.raw_root / meta.path
        if tar_path.exists() and tar_path.stat().st_size == meta.size_bytes:
            return 0.0
        avail_gb: float = free_gb(cfg.raw_root)
        if avail_gb < cfg.min_root_free_gb:
            raise RuntimeError(
                f"Disk guard triggered before shard {shard_idx:05d}: {avail_gb:.1f} GiB free < floor {cfg.min_root_free_gb:.1f} GiB"
            )
        t0: float = time.perf_counter()
        download_file_direct(
            f"{HF_BASE_URL}/{meta.path}",
            tar_path,
            expected_sha256=meta.sha256,
            expected_size=meta.size_bytes,
        )
        return time.perf_counter() - t0

    pending_indices: list[int] = [idx for idx in range(cfg.start_shard, cfg.end_shard) if _shard_needs_work(idx)]
    total_frames: int = 0
    with ThreadPoolExecutor(max_workers=1) as dl_pool:
        next_future: Future[float] | None = dl_pool.submit(_fetch_shard, pending_indices[0]) if pending_indices else None
        for pos, shard_idx in enumerate(pending_indices):
            meta = manifest.shards[shard_idx]
            tar_path = cfg.raw_root / meta.path
            identities: dict[SplitName, SequenceIdentity] = {
                "train": SequenceIdentity(dataset_cfg.name, (shard_segment_key(shard_idx, "train"),)),
                "val": SequenceIdentity(dataset_cfg.name, (shard_segment_key(shard_idx, "val"),)),
            }

            assert next_future is not None
            t_dl: float = next_future.result()
            next_future = dl_pool.submit(_fetch_shard, pending_indices[pos + 1]) if pos + 1 < len(pending_indices) else None

            shard_frames: int = 0
            shard_bytes: int = 0
            t_conv_start: float = time.perf_counter()
            for split in ("train", "val"):
                split_name: SplitName = split
                ident: SequenceIdentity = identities[split_name]
                src: ShardSplitSource = ShardSplitSource(tar_path=tar_path, shard_index=shard_idx, split=split_name)
                try:
                    out_rrd: Path = dataset.convert(ident, src, force=cfg.force)
                except ValueError as exc:
                    if "contains zero sequences" in str(exc):
                        print(f"[shard {shard_idx:05d}] {split_name}: 0 sequences, skipping segment", flush=True)
                        continue
                    raise
                n_frames, _ = validate_segment_rrd(out_rrd)
                shard_frames += n_frames
                shard_bytes += out_rrd.stat().st_size
            t_conv: float = time.perf_counter() - t_conv_start

            expected_frames: int = meta.num_sequences * FRAMES_PER_SEQUENCE
            if shard_frames != expected_frames:
                raise ValueError(f"shard {shard_idx:05d}: converted {shard_frames} frames, expected {expected_frames}")
            total_frames += shard_frames

            if not cfg.keep_raw and tar_path.exists():
                tar_path.unlink()

            print(
                f"[shard {shard_idx:05d}/{NUM_SHARDS - 1:05d}] ok: {meta.num_sequences} seqs ({shard_frames} frames), "
                f"rrd={shard_bytes / 1e6:.1f} MB, dl={t_dl:.1f}s, conv+val={t_conv:.1f}s, root_free={free_gb(cfg.raw_root):.1f} GiB",
                flush=True,
            )

    print(f"xrstereo-ingest: finished shards [{cfg.start_shard}, {cfg.end_shard}), total_frames={total_frames}", flush=True)
