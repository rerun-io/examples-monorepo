"""Causal LoopMap inference with bounded per-pass attention caches."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import torch
from jaxtyping import Float32, Float64, UInt8
from numpy import ndarray
from torch import Tensor
from torch.nn import functional as F
from torch.utils.hooks import RemovableHandle

from monopriors.models.multiview.loopmap_live import LiveFrameResult
from monopriors.models.multiview.multiview_model import preprocess_images
from monopriors.models.multiview.multiview_predictor import (
    LOOPMAP_CHECKPOINT_REVISION,
    LOOPMAP_REPO_ID,
    CheckpointUnavailableError,
    ImagePreprocessingMode,
)

if TYPE_CHECKING:
    from loopmap import LoopMapper
    from loopmap.models.layers.attention import SelfAttention
    from loopmap.models.layers.block import SelfAttentionBlock
    from loopmap.models.loopmap import LoopMap
else:
    LoopMapper = SelfAttention = SelfAttentionBlock = LoopMap = object


@dataclass(frozen=True, slots=True)
class LoopMapKvConfig:
    max_keyframes: int = 8
    """Context capacity excluding the current frame."""
    loops: int = 4
    """Recurrent passes per frame."""
    keyframe_stride: int = 1
    """Commit every nth frame once the context is full."""
    keep_anchor: bool = True
    """Protect the first view from eviction."""
    align_mode: Literal["camera_sim3", "direct"] = "camera_sim3"
    """Align camera estimates to committed poses or use the current reference."""
    compute_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    """Encoder, attention and KV storage precision."""
    head_dtype: Literal["float32", "bfloat16"] = "float32"
    """Camera and depth decoder precision."""
    cast_weights: bool = False
    """Convert encoder and aggregator linear layers in place at startup."""
    input_size: int = 512
    """Preprocessing target in pixels."""
    patch_size: int = 16
    """Encoder patch width in pixels."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Device for inference and alignment."""
    local_files_only: bool = True
    """Load weights only from the local cache."""
    preprocessing_mode: ImagePreprocessingMode = "crop"
    """How to fit RGB frames to the model input."""

    def __post_init__(self) -> None:
        if self.max_keyframes < 2:
            raise ValueError("max_keyframes must be at least 2")
        if self.keyframe_stride < 1:
            raise ValueError("keyframe_stride must be positive")
        if self.loops < 1:
            raise ValueError("loops must be at least 1")
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if self.input_size <= 0 or self.input_size % self.patch_size:
            raise ValueError("input_size must be a positive multiple of patch_size")


def _align(poses: Float32[Tensor, "V 4 4"], target: Float64[Tensor, "N 4 4"], depth: Float32[Tensor, "H W"]) -> tuple[Tensor, Tensor, float]:
    """Fit committed camera orientations first, then scale and translate centers."""
    source = poses[:-1].double()
    cross = (target[:, :3, :3] @ source[:, :3, :3].mT).sum(0)
    identity = torch.eye(3, device=poses.device, dtype=torch.float64)
    valid = torch.isfinite(cross).all()
    u, s, vh = torch.linalg.svd(torch.where(valid, cross, identity))
    u[:, -1] *= torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
    rotation = torch.where(valid & (s[-1] > 1e-12), u @ vh, identity)
    src = source[:, :3, 3]
    tgt = target[:, :3, 3]
    scale = src.new_ones(())
    if len(target) >= 2:
        sc = src - src.mean(0)
        tc = tgt - tgt.mean(0)
        denom = sc.square().sum()
        raw = (tc * (sc @ rotation.T)).sum() / denom.clamp_min(1e-6)
        scale = torch.where((denom > 1e-6) & torch.isfinite(raw) & (raw > 1e-4), raw, scale)
    offset = tgt.mean(0) - scale * (src.mean(0) @ rotation.T)
    pose = poses[-1].double()
    pose[:3, :3] = rotation @ pose[:3, :3]
    pose[:3, 3] = scale * (rotation @ pose[:3, 3]) + offset
    return pose.float(), (depth.double() * scale).float(), float(scale)


def _attend(block: SelfAttentionBlock, x: Tensor, keys: Tensor, values: Tensor, count: int) -> Tensor:
    """Append this view and query only its rows against the active prefix."""
    attn = cast(SelfAttention, block.attn)
    n = x.size(1)
    qkv = attn.qkv(block.norm1(x)).reshape(1, n, 3, keys.size(1), keys.size(3))
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
    if attn.use_qk_norm:
        assert attn.q_norm is not None and attn.k_norm is not None
        q = attn.q_norm(q)
        k = attn.k_norm(k)
    end = (count + 1) * n
    keys[:, :, end - n : end] = k
    values[:, :, end - n : end] = v
    attended = F.scaled_dot_product_attention(q.to(keys.dtype), keys[:, :, :end], values[:, :, :end])
    x = x + block.ls1(attn.proj(attended.transpose(1, 2).reshape_as(x)))
    return x + block.ls2(block.mlp(block.norm2(x)))


def _cast_input(module: torch.nn.Linear, args: tuple[Tensor]) -> tuple[Tensor]:
    return (args[0].to(module.weight.dtype),)


def _float_logits(_module: torch.nn.Module, _args: tuple[Tensor], output: Tensor) -> Tensor:
    # DenseHead requires FP32 before exponentiation, inside its forward method.
    return output.float()


class LoopMapKvStreamer:
    """Refine one view at a time with frozen keyframe context."""

    def __init__(self, config: LoopMapKvConfig, *, mapper: LoopMapper | None = None) -> None:
        if mapper is None:
            from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
            from loopmap import LoopMapper as Loader

            try:
                mapper = Loader.from_pretrained(
                    LOOPMAP_REPO_ID,
                    revision=LOOPMAP_CHECKPOINT_REVISION,
                    local_files_only=config.local_files_only,
                    device=config.device,
                    accelerate="off",
                    memory_efficient="off",
                )
            except (RepositoryNotFoundError, LocalEntryNotFoundError, FileNotFoundError) as error:
                raise CheckpointUnavailableError(f"Could not load the LoopMap checkpoint {LOOPMAP_REPO_ID}") from error
        self.mapper: LoopMapper = mapper
        self.config: LoopMapKvConfig = config
        self.model = cast(LoopMap, mapper.model)
        self.dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[config.compute_dtype]
        self._hooks: list[RemovableHandle] = []
        if config.cast_weights and self.dtype != torch.float32:
            from loopmap.models._device import device_compute_dtype

            encoder_dtype = device_compute_dtype(torch.device(config.device)) or torch.float32
            for component in (self.model.image_encoder, self.model.aggregator):
                for module in component.modules():
                    if isinstance(module, torch.nn.Linear):
                        module.to(dtype=self.dtype)
                        # ImageEncoder chooses its own autocast dtype inside forward.
                        if component is self.model.image_encoder and self.dtype != encoder_dtype:
                            self._hooks.append(module.register_forward_pre_hook(_cast_input))
        if config.head_dtype == "bfloat16":
            self._hooks.append(self.model.dense_head.proj.register_forward_hook(_float_logits))
        self.reset()

    def reset(self) -> None:
        self.active_count = 0
        self.frame_index = 0
        self._write_slot = int(self.config.keep_anchor)
        self.k_cache: list[list[Tensor]] = []
        self.v_cache: list[list[Tensor]] = []
        self.ctx_special_tokens = torch.empty(0)
        self.ctx_committed_poses = torch.empty(0)
        self.frame_rope = (torch.empty(0), torch.empty(0))
        self.resolution: tuple[int, int] | None = None

    def close(self) -> None:
        self.reset()
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self.mapper.model.cpu()

    def _allocate(self, height: int, width: int, device: torch.device) -> None:
        config = self.config
        agg = self.model.aggregator
        grid = (height // config.patch_size, width // config.patch_size)
        self.frame_rope = agg.patch_rope(grid, device)
        s = agg.patch_token_start
        c = self.model.embed_dim
        capacity = config.max_keyframes
        self.ctx_special_tokens = torch.empty(1, capacity, s, 2 * c, device=device, dtype=torch.float32)
        self.ctx_committed_poses = torch.empty(capacity, 4, 4, device=device, dtype=torch.float64)
        for _ in range(config.loops):
            keys: list[Tensor] = []
            for i, kind in enumerate(agg.inter_frame_attention_types):
                heads = cast(SelfAttention, agg.inter_frame_blocks[i].attn).num_heads
                stride = s + grid[0] * grid[1] if kind == "global" else s
                keys.append(torch.empty(1, heads, (capacity + 1) * stride, c // heads, device=device, dtype=self.dtype))
            self.k_cache.append(keys)
            self.v_cache.append([torch.empty_like(key) for key in keys])
        self.resolution = (height, width)

    def _refine(self, image: Tensor) -> list[Tensor | None]:
        model = self.model
        agg = model.aggregator
        s = agg.patch_token_start
        patches = model.image_encoder(image)
        prefix = model.special_tokens(1, 1, has_first_view=self.active_count == 0)
        original = torch.cat([prefix, patches], dim=1).unsqueeze(0)
        tokens = original
        outputs: list[Tensor | None] = [None] * agg.depth
        for k in range(self.config.loops):
            if k:
                with torch.autocast(image.device.type, enabled=False):
                    tokens = model._fuse_tokens(original.float(), tokens.unsqueeze(0).float())
            for i, kind in enumerate(agg.inter_frame_attention_types):
                frame = agg.frame_blocks[i](tokens.view(1, -1, model.embed_dim), self.frame_rope)
                block = cast(SelfAttentionBlock, agg.inter_frame_blocks[i])
                x = frame if kind == "global" else frame[:, :s]
                tokens = _attend(block, x, self.k_cache[k][i], self.v_cache[k][i], self.active_count)
                if kind == "register":
                    tokens = torch.cat([tokens, frame[:, s:]], dim=1)
                if k == self.config.loops - 1 and i in agg.cached_layer_indices:
                    outputs[i] = torch.cat([frame, tokens], dim=-1).unsqueeze(0)
        return outputs

    def _commit(self, special: Tensor, pose: Tensor) -> None:
        cfg = self.config
        capacity = cfg.max_keyframes
        if self.active_count < capacity:
            slot = self.active_count
            self.active_count += 1
        elif self.frame_index % cfg.keyframe_stride:
            return
        else:
            slot = self._write_slot
            self._write_slot = slot + 1 if slot + 1 < capacity else int(cfg.keep_anchor)
            for cache in (self.k_cache, self.v_cache):
                for layers in cache:
                    for buf in layers:
                        stride = buf.size(2) // (capacity + 1)
                        buf[:, :, slot * stride : (slot + 1) * stride].copy_(buf[:, :, -stride:])
        self.ctx_special_tokens[0, slot] = special[0, 0]
        self.ctx_committed_poses[slot] = pose

    @torch.inference_mode()
    def step(self, rgb: UInt8[ndarray, "H W 3"]) -> LiveFrameResult:
        from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera

        cfg = self.config
        image = (
            preprocess_images([rgb], mode=cfg.preprocessing_mode, target_size=cfg.input_size, patch_size=cfg.patch_size)
            .images.unsqueeze(0)
            .to(cfg.device)
        )
        h, w = image.shape[-2:]
        if self.resolution is None:
            self._allocate(h, w, image.device)
        elif self.resolution != (h, w):
            raise ValueError("Model input resolution changed during the stream")
        count = self.active_count
        s = self.model.patch_token_start
        with torch.autocast(cfg.device, dtype=self.dtype, enabled=self.dtype != torch.float32, cache_enabled=False):
            outputs = self._refine(image)
        final = outputs[-1]
        assert final is not None
        special = final[:, :, :s].float()
        context = torch.cat([self.ctx_special_tokens[:, :count], special], dim=1)
        with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.head_dtype == "bfloat16"):
            encoding = self.model.camera_head([context], patch_token_start=s)
            depths = self.model.dense_head(outputs, images=image, patch_token_start=s).squeeze(-1).float()
        low, high = torch.aminmax(depths)
        if not bool(torch.isfinite(high) & (low > 0)):
            raise ValueError("Predicted depth has nonfinite or nonpositive values")
        with torch.autocast(cfg.device, enabled=False):
            extrinsics, intrinsics = encoding_to_camera(encoding.float(), (h, w))
            cameras = closed_form_inverse_se3(extrinsics.reshape(-1, 3, 4))
            poses = cast(Tensor, closed_form_inverse_se3(cameras[:1, :3, :]) @ cameras)
            assert intrinsics is not None
            calibration = intrinsics[0, -1].clone()
            calibration[:2, 2] += 0.5
            if count and cfg.align_mode == "camera_sim3":
                pose, depth, scale = _align(poses, self.ctx_committed_poses[:count], depths[0, 0])
            else:
                pose = poses[-1].clone() if count else torch.eye(4, device=image.device)
                depth = depths[0, 0].clone()
                scale = 1.0
        self._commit(special, pose)
        result = LiveFrameResult(self.frame_index, pose, depth, calibration, count + 1, cfg.loops, scale)
        self.frame_index += 1
        return result
