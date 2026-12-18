"""Rerun catalog dataloader and K1-geometry stereo preprocessing for ``dataforge-xrstereo``."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import depth_png
import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from jaxtyping import Float32, UInt8, UInt16
from numpy import ndarray
from rerun.catalog import CatalogClient, DatasetEntry
from rerun.experimental.dataloader import (
    BlockShuffle,
    ColumnDecoder,
    DataSource,
    DecodeRequest,
    Field,
    FieldBatch,
    NumericDecoder,
    RerunIterableDataset,
    ShuffleStrategy,
)
from simplecv.rerun_dataloader import KeyedBatchNvdecDecoder, KeyedFrame
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import IterableDataset

from zipstereo_train.model import IMAGENET_MEAN, IMAGENET_STD

DEFAULT_CATALOG_URL: str = "rerun+http://127.0.0.1:51235"
"""Default standing catalog on ``pablo-dl-server``."""
DEFAULT_DATASET_NAME: str = "dataforge-xrstereo"
"""Registered XRStereo catalog dataset name."""

LEFT_VIDEO_PATH: str = "/world/rig_00/cam_00/pinhole/video"
RIGHT_VIDEO_PATH: str = "/world/rig_00/cam_01/pinhole/video"
LEFT_DEPTH_PATH: str = "/world/rig_00/cam_00/pinhole/depth"
LEFT_PINHOLE_PATH: str = "/world/rig_00/cam_00/pinhole"
RIGHT_CAM_PATH: str = "/world/rig_00/cam_01"
TIMELINE: str = "frame_index"
DEFAULT_DEPTH_METER: float = 5000.0
"""Codes per metre stored by ``dataforge`` XRStereo (0.2 mm resolution)."""

K1_HEIGHT: int = 448
K1_WIDTH: int = 544
FRAMES_PER_SEQUENCE: int = 5

SplitName: TypeAlias = Literal["train", "val"]


@dataclass(frozen=True, slots=True)
class StereoSample:
    """One stereo training/validation sample at K1 geometry ``(544x448, luma, ImageNet-normalized)``."""

    left_norm: Float32[Tensor, "3 h w"]
    """ImageNet-normalized 3-channel replicated luma left image."""
    right_norm: Float32[Tensor, "3 h w"]
    """ImageNet-normalized 3-channel replicated luma right image."""
    disp_gt: Float32[Tensor, "1 h w"]
    """Ground-truth left disparity in pixels at ``(h, w)`` (0 where invalid)."""
    focal_px: float
    """Effective horizontal focal length in pixels after crop/resize."""
    baseline_m: float
    """Stereo baseline in metres."""


class EncodedDepthPngDecoder(ColumnDecoder[Tensor]):
    """Decode ``EncodedDepthImage:blob`` 16-bit PNG rows via ``depth-png`` into int32 ``(H, W)`` tensors."""

    def decode(self, batch: FieldBatch, requests: Sequence[DecodeRequest]) -> Sequence[Tensor | None]:
        column: pa.Array = batch.column
        decoded: list[Tensor | None] = []
        for request in requests:
            row: int = request.output_row_indices[0]
            cell = column[row]
            if not cell.is_valid:
                decoded.append(None)
                continue
            items = cell.as_py()
            if not items:
                decoded.append(None)
                continue
            raw_blob: object = items[0] if not isinstance(items[0], int) else items
            if raw_blob is None:
                decoded.append(None)
                continue
            if not isinstance(raw_blob, (bytes, bytearray, memoryview, list)):
                raise TypeError(f"Expected PNG bytes in EncodedDepthImage:blob, got {type(raw_blob).__name__}")
            depth_u16: UInt16[ndarray, "h w"] | UInt8[ndarray, "h w"] = depth_png.decode(bytes(raw_blob), threads=1)
            # Store as int32 because PyTorch uint16 lacks full op coverage in torch.nn.functional.
            decoded.append(torch.from_numpy(depth_u16.astype(np.int32)))
        return decoded


def rgb_to_luma_01(rgb_3hw: Tensor) -> Float32[Tensor, "1 h w"]:
    """Convert uint8 or float ``[0, 255]`` RGB ``(3, H, W)`` to BT.601 luma in ``[0, 1]``."""
    rgb_f: Tensor = rgb_3hw.float() / 255.0
    luma: Float32[Tensor, "1 h w"] = 0.299 * rgb_f[0:1] + 0.587 * rgb_f[1:2] + 0.114 * rgb_f[2:3]
    return luma.clamp(0.0, 1.0)


def luma_to_imagenet_norm(luma_1hw: Float32[Tensor, "1 h w"]) -> Float32[Tensor, "3 h w"]:
    """Replicate single-channel ``[0, 1]`` luma to 3 channels and apply ImageNet normalization."""
    mean: Tensor = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=luma_1hw.device).view(3, 1, 1)
    std: Tensor = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=luma_1hw.device).view(3, 1, 1)
    return (luma_1hw.expand(3, -1, -1) - mean) / std


def _augment_k1_luma(
    left_1hw: Float32[Tensor, "1 h w"],
    right_1hw: Float32[Tensor, "1 h w"],
    rng: np.random.Generator,
) -> tuple[Float32[Tensor, "1 h w"], Float32[Tensor, "1 h w"]]:
    """Photometric and mild rectification-jitter augmentations matching K1's monochrome X5 camera."""
    # Shared gamma + contrast + brightness
    gamma: float = float(rng.uniform(0.75, 1.35))
    gain: float = float(rng.uniform(0.85, 1.15))
    bias: float = float(rng.uniform(-0.06, 0.06))
    left_aug: Tensor = (left_1hw.clamp(1e-4, 1.0).pow(gamma) * gain + bias).clamp(0.0, 1.0)
    right_aug: Tensor = (right_1hw.clamp(1e-4, 1.0).pow(gamma) * gain + bias).clamp(0.0, 1.0)

    # Asymmetric L/R exposure mismatch (common on dual monochrome auto-exposure)
    asym_gain: float = float(rng.uniform(0.88, 1.12))
    asym_bias: float = float(rng.uniform(-0.04, 0.04))
    right_aug = (right_aug * asym_gain + asym_bias).clamp(0.0, 1.0)

    # Mild Gaussian sensor noise
    if rng.random() < 0.6:
        sigma: float = float(rng.uniform(0.002, 0.02))
        left_aug = (left_aug + torch.randn_like(left_aug) * sigma).clamp(0.0, 1.0)
        right_aug = (right_aug + torch.randn_like(right_aug) * sigma).clamp(0.0, 1.0)

    # Occasional mild lens softness (matches K1 OV9281 MTF vs sharp synthetic renders)
    if rng.random() < 0.25:
        left_aug = F.avg_pool2d(left_aug.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        right_aug = F.avg_pool2d(right_aug.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)

    # Random right-view rectangular occlusion (forces monocular prior + aggregator to handle glare/occlusions)
    if rng.random() < 0.45:
        h_r, w_r = right_aug.shape[-2], right_aug.shape[-1]
        fill_val: float = float(right_aug.mean().item())
        for _ in range(int(rng.integers(1, 3))):
            bh: int = int(rng.integers(32, 96))
            bw: int = int(rng.integers(32, 112))
            by: int = int(rng.integers(0, max(h_r - bh, 1)))
            bx: int = int(rng.integers(0, max(w_r - bw, 1)))
            right_aug[:, by : by + bh, bx : bx + bw] = fill_val

    # Mild vertical rectification residual on right view (+-0.5 px subpixel shift via grid_sample)
    if rng.random() < 0.25:
        h, w = right_aug.shape[-2], right_aug.shape[-1]
        dy_px: float = float(rng.uniform(-0.5, 0.5))
        dy_norm: float = 2.0 * dy_px / max(h - 1, 1)
        theta: Tensor = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, dy_norm]]], dtype=torch.float32, device=right_aug.device)
        grid: Tensor = F.affine_grid(theta, [1, 1, h, w], align_corners=False)
        right_aug = F.grid_sample(right_aug.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(0)

    return left_aug, right_aug


def prepare_k1_stereo_sample(
    left_rgb_3hw: Tensor,
    right_rgb_3hw: Tensor,
    depth_codes_hw: Tensor,
    *,
    focal_px: float,
    baseline_m: float,
    depth_meter: float = DEFAULT_DEPTH_METER,
    out_height: int = K1_HEIGHT,
    out_width: int = K1_WIDTH,
    augment: bool = True,
    rng: np.random.Generator | None = None,
) -> StereoSample:
    """Convert raw 1024x1024 XRStereo RGB + depth codes into a 544x448 K1-luma stereo sample."""
    h_in: int = int(left_rgb_3hw.shape[-2])
    w_in: int = int(left_rgb_3hw.shape[-1])
    if rng is None:
        rng = np.random.default_rng()

    # Exact metric disparity from lossless u16 depth codes.
    depth_f: Tensor = depth_codes_hw.float()
    valid: Tensor = depth_f > 0.0
    disp_hw: Tensor = torch.where(valid, (focal_px * baseline_m * depth_meter) / depth_f.clamp(min=1.0), torch.zeros_like(depth_f))

    # Choose crop matching K1 aspect ratio (448 / 544), biased toward wide FOV to cover small K1 disparities.
    aspect: float = out_height / out_width
    max_crop_w: int = min(w_in, int(h_in / aspect))
    shift_r_px: int = 0
    if augment:
        min_crop_w: int = min(max_crop_w, max(out_width, int(0.75 * max_crop_w)))
        crop_w: int = int(rng.integers(min_crop_w, max_crop_w + 1))
        crop_h: int = min(h_in, max(out_height, int(round(crop_w * aspect))))
        x0: int = int(rng.integers(0, w_in - crop_w + 1))
        y0: int = int(rng.integers(0, h_in - crop_h + 1))
        # Exact horizontal disparity-shift augmentation (50%): shifting the right crop left by s px
        # yields physically exact d' = d - s, densely populating [0.5, 10 px] far-field K1 disparities.
        if x0 >= 4 and rng.random() < 0.5:
            disp_probe: Tensor = disp_hw[y0 : y0 + crop_h : 8, x0 : x0 + crop_w : 8]
            valid_probe: Tensor = disp_probe[disp_probe > 1.0]
            if valid_probe.numel() > 16:
                p20: float = float(torch.quantile(valid_probe, 0.20).item())
                max_shift: int = min(x0, int(0.85 * p20), 48)
                if max_shift >= 3:
                    shift_r_px = int(rng.integers(2, max_shift + 1))
    else:
        crop_w = max_crop_w
        crop_h = min(h_in, int(round(crop_w * aspect)))
        x0 = (w_in - crop_w) // 2
        y0 = (h_in - crop_h) // 2

    scale_x: float = out_width / float(crop_w)

    left_luma: Float32[Tensor, "1 ch cw"] = rgb_to_luma_01(left_rgb_3hw[:, y0 : y0 + crop_h, x0 : x0 + crop_w])
    right_luma: Float32[Tensor, "1 ch cw"] = rgb_to_luma_01(
        right_rgb_3hw[:, y0 : y0 + crop_h, x0 - shift_r_px : x0 - shift_r_px + crop_w]
    )
    disp_crop_raw: Float32[Tensor, "ch cw"] = disp_hw[y0 : y0 + crop_h, x0 : x0 + crop_w]
    if shift_r_px > 0:
        shifted_d: Tensor = disp_crop_raw - float(shift_r_px)
        disp_crop_raw = torch.where((disp_crop_raw > 0.0) & (shifted_d > 0.25), shifted_d, torch.zeros_like(disp_crop_raw))
    disp_crop: Float32[Tensor, "1 ch cw"] = disp_crop_raw.unsqueeze(0)

    # Bilinear resize for luma; nearest-neighbor for disparity to preserve crisp depth discontinuities.
    left_res: Float32[Tensor, "1 h w"] = F.interpolate(
        left_luma.unsqueeze(0), size=(out_height, out_width), mode="bilinear", align_corners=False
    ).squeeze(0)
    right_res: Float32[Tensor, "1 h w"] = F.interpolate(
        right_luma.unsqueeze(0), size=(out_height, out_width), mode="bilinear", align_corners=False
    ).squeeze(0)
    disp_res: Float32[Tensor, "1 h w"] = (
        F.interpolate(disp_crop.unsqueeze(0), size=(out_height, out_width), mode="nearest").squeeze(0) * scale_x
    )

    if augment:
        left_res, right_res = _augment_k1_luma(left_res, right_res, rng)

    return StereoSample(
        left_norm=luma_to_imagenet_norm(left_res),
        right_norm=luma_to_imagenet_norm(right_res),
        disp_gt=disp_res,
        focal_px=focal_px * scale_x,
        baseline_m=baseline_m,
    )


def _extract_focal_and_baseline(k_tensor: Tensor, t_tensor: Tensor) -> tuple[float, float]:
    """Extract scalar ``fx`` and ``baseline_m`` from Rerun Pinhole + Transform3D decoded tensors."""
    k_flat: Tensor = k_tensor.reshape(-1).float()
    t_flat: Tensor = t_tensor.reshape(-1).float()
    focal_px: float = float(k_flat[0].item())
    baseline_m: float = abs(float(t_flat[0].item()))
    return focal_px, baseline_m


def list_split_segments(catalog_url: str, dataset_name: str, split: SplitName) -> tuple[DatasetEntry, list[str]]:
    """Query the catalog segment table and return segment IDs belonging to ``split``."""
    client: CatalogClient = CatalogClient(catalog_url)
    entry: DatasetEntry = client.get_dataset(dataset_name)
    table = entry.segment_table().select("rerun_segment_id", "property:capture:split").to_arrow_table()
    seg_ids: list[str] = table.column("rerun_segment_id").to_pylist()
    splits: list[object] = table.column("property:capture:split").to_pylist()
    selected: list[str] = []
    for seg_id, sp_val in zip(seg_ids, splits, strict=True):
        val: str = sp_val[0] if isinstance(sp_val, list) and sp_val else str(sp_val)
        if val == split:
            selected.append(seg_id)
    selected.sort()
    return entry, selected


def build_xrstereo_rerun_dataset(
    entry: DatasetEntry,
    segment_ids: Sequence[str],
    *,
    video_device: str = "cpu",
    shuffle: bool = True,
    fetch_block_size: int = 32,
    shuffle_pool: int = 128,
    seed: int = 0,
) -> RerunIterableDataset:
    """Build a ``RerunIterableDataset`` streaming left/right AV1 RGB, u16 depth PNG, intrinsics, and baseline."""
    dev: torch.device = torch.device(video_device)
    strategy: ShuffleStrategy | None = BlockShuffle(buffer_size=shuffle_pool) if shuffle else None
    source: DataSource = DataSource(dataset=entry, segments=list(segment_ids))
    fields: dict[str, Field] = {
        "left_rgb": Field(
            f"{LEFT_VIDEO_PATH}:VideoStream:sample",
            decode=KeyedBatchNvdecDecoder("av1", dev, max_frames_per_call=min(fetch_block_size, 16)),
        ),
        "right_rgb": Field(
            f"{RIGHT_VIDEO_PATH}:VideoStream:sample",
            decode=KeyedBatchNvdecDecoder("av1", dev, max_frames_per_call=min(fetch_block_size, 16)),
        ),
        "left_depth": Field(
            f"{LEFT_DEPTH_PATH}:{rr.EncodedDepthImage.descriptor_blob().component}",
            decode=EncodedDepthPngDecoder(),
        ),
        "pinhole_k": Field(
            f"{LEFT_PINHOLE_PATH}:Pinhole:image_from_camera",
            decode=NumericDecoder(),
        ),
        "right_t": Field(
            f"{RIGHT_CAM_PATH}:Transform3D:translation",
            decode=NumericDecoder(),
        ),
    }
    return RerunIterableDataset(
        source=source,
        index=TIMELINE,
        fields=fields,
        fetch_block_size=fetch_block_size,
        shuffle_strategy=strategy,
        seed=seed,
    )


class XRStereoCatalogDataset(IterableDataset[dict[str, Tensor]]):
    """PyTorch ``IterableDataset`` yielding K1-geometry stereo pairs from ``dataforge-xrstereo``."""

    def __init__(
        self,
        catalog_url: str = DEFAULT_CATALOG_URL,
        dataset_name: str = DEFAULT_DATASET_NAME,
        split: SplitName = "train",
        *,
        segment_ids: Sequence[str] | None = None,
        video_device: str = "cpu",
        augment: bool = True,
        fetch_block_size: int = 32,
        shuffle_pool: int = 128,
        seed: int = 0,
        max_samples: int | None = None,
        depth_meter: float = DEFAULT_DEPTH_METER,
    ) -> None:
        super().__init__()
        self.catalog_url: str = catalog_url
        self.dataset_name: str = dataset_name
        self.split: SplitName = split
        self.segment_ids: tuple[str, ...] | None = tuple(segment_ids) if segment_ids is not None else None
        self.video_device: str = video_device
        self.augment: bool = augment
        self.fetch_block_size: int = fetch_block_size
        self.shuffle_pool: int = shuffle_pool
        self.seed: int = seed
        self.max_samples: int | None = max_samples
        self.depth_meter: float = depth_meter
        self._epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        if self.segment_ids is not None:
            entry: DatasetEntry = CatalogClient(self.catalog_url).get_dataset(self.dataset_name)
            segs: list[str] = list(self.segment_ids)
        else:
            entry, segs = list_split_segments(self.catalog_url, self.dataset_name, self.split)
        if not segs:
            raise ValueError(f"No segments found in {self.dataset_name} for split={self.split!r}")

        rr_ds: RerunIterableDataset = build_xrstereo_rerun_dataset(
            entry,
            segs,
            video_device=self.video_device,
            shuffle=self.augment,
            fetch_block_size=self.fetch_block_size,
            shuffle_pool=self.shuffle_pool,
            seed=self.seed + self._epoch * 997,
        )
        rng: np.random.Generator = np.random.default_rng(self.seed + self._epoch * 7919)
        yielded: int = 0
        for row in rr_ds:
            left_item: object = row.get("left_rgb")
            right_item: object = row.get("right_rgb")
            depth_item: object = row.get("left_depth")
            k_item: object = row.get("pinhole_k")
            t_item: object = row.get("right_t")
            if left_item is None or right_item is None or depth_item is None or k_item is None or t_item is None:
                continue
            left_rgb: Tensor = left_item.image if isinstance(left_item, KeyedFrame) else left_item  # type: ignore[assignment]
            right_rgb: Tensor = right_item.image if isinstance(right_item, KeyedFrame) else right_item  # type: ignore[assignment]
            if not isinstance(depth_item, Tensor) or not isinstance(k_item, Tensor) or not isinstance(t_item, Tensor):
                continue
            focal_px, baseline_m = _extract_focal_and_baseline(k_item, t_item)
            if focal_px <= 0.0 or baseline_m <= 0.0:
                continue
            sample: StereoSample = prepare_k1_stereo_sample(
                left_rgb.cpu(),
                right_rgb.cpu(),
                depth_item.cpu(),
                focal_px=focal_px,
                baseline_m=baseline_m,
                depth_meter=self.depth_meter,
                augment=self.augment,
                rng=rng,
            )
            yield {
                "left_norm": sample.left_norm,
                "right_norm": sample.right_norm,
                "disp_gt": sample.disp_gt,
                "focal_px": torch.tensor(sample.focal_px, dtype=torch.float32),
                "baseline_m": torch.tensor(sample.baseline_m, dtype=torch.float32),
            }
            yielded += 1
            if self.max_samples is not None and yielded >= self.max_samples:
                return
