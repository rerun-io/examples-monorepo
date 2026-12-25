"""UniDepthV2: metric depth, a pinhole camera and a predicted error from one photo. See the package docstring."""

from math import ceil, log2, pi
from typing import Literal, Self, TypeAlias, TypedDict

import torch
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import hf_hub_download
from jaxtyping import Float, UInt8
from safetensors.torch import load_file
from torch import Tensor, nn

from monopriors.third_party.dinov2 import dinov2_vitl14, dinov2_vits14
from monopriors.third_party.dinov2.vision_transformer import DinoVisionTransformer

UniDepthBackbone: TypeAlias = Literal["vits14", "vitl14"]

REVISIONS: dict[UniDepthBackbone, str] = {
    "vits14": "038c238f06c87b6c2f5b3749fd51fbf442b1f218",
    "vitl14": "52b349b514bd8b47642f67ac78cb7b5dc5c51dd9",
}
"""Commit of the released weights ``lpiccinelli/unidepth-v2-<backbone>``."""
IMAGE_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGE_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
RATIO_BOUNDS: tuple[float, float] = (0.5, 2.5)
"""Photos outside these width / height ratios are padded."""
PIXEL_BOUNDS: tuple[int, int] = (200_000, 600_000)
"""Fewest and most pixels the network sees."""
PATCH: int = 14
NUM_HEADS: int = 8
EXPANSION: int = 4
UP_STAGES: int = 3
CONVS_PER_STAGE: int = 2


class UniDepthPredictions(TypedDict):
    """What :meth:`UniDepthV2.infer` returns, at the size of the photo."""

    depth: Float[Tensor, "b 1 h w"]
    """Metres."""
    intrinsics: Float[Tensor, "b 3 3"]
    """Predicted pinhole camera in pixels, also when the caller gave one: that one only shapes the depth."""
    confidence: Float[Tensor, "b 1 h w"]
    """Its logarithm is the predicted depth error in metres: higher is worse."""


class LayerScale(nn.Module):
    """A learned factor per channel."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma: nn.Parameter = nn.Parameter(torch.ones(dim))

    def forward(self, x: Float[Tensor, "b n d"]) -> Float[Tensor, "b n d"]:
        return x * self.gamma


class MLP(nn.Module):
    """Normalization, then two linear layers."""

    def __init__(self, input_dim: int, expansion: int, output_dim: int) -> None:
        super().__init__()
        self.norm: nn.LayerNorm = nn.LayerNorm(input_dim)
        self.proj1: nn.Linear = nn.Linear(input_dim, input_dim * expansion)
        self.proj2: nn.Linear = nn.Linear(input_dim * expansion, output_dim)

    def forward(self, x: Float[Tensor, "b n d"]) -> Float[Tensor, "b n d2"]:
        return self.proj2(F.gelu(self.proj1(self.norm(x))))


class AttentionBlock(nn.Module):
    """Attention on ``context`` (or on ``x`` itself), then an :class:`MLP`."""

    def __init__(self, dim: int, layer_scale: bool) -> None:
        super().__init__()
        self.mlp: MLP = MLP(dim, expansion=EXPANSION, output_dim=dim)
        self.kv: nn.Linear = nn.Linear(dim, dim * 2, bias=False)
        self.q: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.norm_attnx: nn.LayerNorm = nn.LayerNorm(dim)
        self.norm_attnctx: nn.LayerNorm = nn.LayerNorm(dim)
        self.out: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.ls1: nn.Module = LayerScale(dim) if layer_scale else nn.Identity()
        self.ls2: nn.Module = LayerScale(dim) if layer_scale else nn.Identity()

    def attn(
        self, x: Float[Tensor, "b n d"], context: Float[Tensor, "b m d"], pos_embed: Float[Tensor, "b n d"] | None
    ) -> Float[Tensor, "b n d"]:
        x = self.norm_attnx(x)
        k, v = rearrange(self.kv(self.norm_attnctx(context)), "b n (kv h d) -> b h n d kv", h=NUM_HEADS, kv=2).unbind(dim=-1)
        q: Float[Tensor, "b h n d2"] = rearrange(self.q(x), "b n (h d) -> b h n d", h=NUM_HEADS)
        if pos_embed is not None:
            q = q + rearrange(pos_embed, "b n (h d) -> b h n d", h=NUM_HEADS)
        return self.out(rearrange(F.scaled_dot_product_attention(q, k, v), "b h n d -> b n (h d)"))

    def forward(
        self, x: Float[Tensor, "b n d"], context: Float[Tensor, "b m d"] | None = None, pos_embed: Float[Tensor, "b n d"] | None = None
    ) -> Float[Tensor, "b n d"]:
        x = self.ls1(self.attn(x, x if context is None else context, pos_embed)) + x
        return self.ls2(self.mlp(x)) + x


class AttentionLayer(nn.Module):
    """One :class:`AttentionBlock` without layer scale, under the name the weights use."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers: nn.ModuleList = nn.ModuleList([AttentionBlock(dim, layer_scale=False)])

    def forward(self, x: Float[Tensor, "b n d"], context: Float[Tensor, "b m d"]) -> Float[Tensor, "b n d"]:
        for layer in self.layers:
            x = layer(x, context=context)
        return x


class ResidualConvUnit(nn.Module):
    """Two convolutions around a residual connection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv1: nn.Conv2d = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.conv2: nn.Conv2d = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.gamma: nn.Parameter = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x: Float[Tensor, "b c h w"]) -> Float[Tensor, "b c h w"]:
        return self.gamma * self.conv2(F.leaky_relu(self.conv1(F.leaky_relu(x)))) + x


class ResUpsampleBil(nn.Module):
    """Residual convolutions, then twice the size."""

    def __init__(self, dim: int, output_dim: int) -> None:
        super().__init__()
        self.convs: nn.ModuleList = nn.ModuleList([ResidualConvUnit(dim) for _ in range(CONVS_PER_STAGE)])
        self.up: nn.Sequential = nn.Sequential(
            nn.Conv2d(dim, output_dim, kernel_size=1), nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

    def forward(self, x: Float[Tensor, "b c h w"]) -> Float[Tensor, "b c2 h2 w2"]:
        for conv in self.convs:
            x = conv(x)
        return self.up(x)


class ListAdapter(nn.Module):
    """One linear layer per feature level."""

    def __init__(self, input_dims: list[int], hidden_dim: int) -> None:
        super().__init__()
        self.input_adapters: nn.ModuleList = nn.ModuleList([nn.Linear(input_dim, hidden_dim) for input_dim in input_dims])

    def forward(self, xs: list[Float[Tensor, "*level d"]]) -> list[Float[Tensor, "*level d2"]]:
        return [adapter(x) for adapter, x in zip(self.input_adapters, xs, strict=True)]


class CameraHead(nn.Module):
    """Focal lengths and principal point from the four class tokens."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.aggregate1: AttentionBlock = AttentionBlock(dim, layer_scale=True)
        self.aggregate2: AttentionBlock = AttentionBlock(dim, layer_scale=True)
        self.latents_pos: nn.Parameter = nn.Parameter(torch.zeros(1, 4, dim))
        self.project: MLP = MLP(dim, expansion=1, output_dim=dim)
        self.out_pinhole: MLP = MLP(dim, expansion=1, output_dim=1)

    def forward(self, cls_tokens: Float[Tensor, "b 4 d"], image_hw: tuple[int, int]) -> Float[Tensor, "b 4"]:
        """``fx, fy, cx, cy`` in pixels of the network's image."""
        tokens: Float[Tensor, "b 4 d"] = self.project(cls_tokens)
        latents_pos: Float[Tensor, "b 4 d"] = self.latents_pos.expand(cls_tokens.shape[0], -1, -1)
        tokens = self.aggregate2(self.aggregate1(tokens, pos_embed=latents_pos), pos_embed=latents_pos)
        fx, fy, cx, cy = self.out_pinhole(tokens).squeeze(-1).unbind(dim=-1)
        height, width = image_hw
        diagonal: float = (height**2 + width**2) ** 0.5
        size: Float[Tensor, "4"] = torch.tensor([0.7 * diagonal, 0.7 * diagonal, width, height], device=fx.device, dtype=fx.dtype)
        return size.unsqueeze(0) * torch.stack([torch.exp(fx), torch.exp(fy), torch.sigmoid(cx), torch.sigmoid(cy)], dim=1)


class DepthHead(nn.Module):
    """Log distance and log confidence from the image features, with the camera rays as a prompt."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim: int = dim
        self.to_latents: nn.Linear = nn.Linear(dim, dim)
        self.prompt_camera: nn.ModuleList = nn.ModuleList([AttentionLayer(dim) for _ in range(4)])
        self.process_features: nn.ModuleList = nn.ModuleList()
        self.ups: nn.ModuleList = nn.ModuleList()
        output_dim: int = dim
        for stage in range(UP_STAGES):
            stage_dim: int = min(dim, 2 * dim // 2**stage)
            output_dim = 2 * dim // 2 ** (stage + 1)
            size: int = max(1, 2 * stage)
            self.process_features.append(nn.ConvTranspose2d(dim, stage_dim, kernel_size=size, stride=size))
            self.ups.append(ResUpsampleBil(stage_dim, output_dim=output_dim))
        # Only the last stage has weights; the identities keep its index.
        self.depth_mlp: nn.ModuleList = nn.ModuleList(
            [*[nn.Identity() for _ in range(UP_STAGES - 1)], nn.Sequential(nn.LayerNorm(output_dim), nn.Linear(output_dim, output_dim))]
        )
        self.confidence_mlp: nn.Sequential = nn.Sequential(nn.LayerNorm(output_dim), nn.Linear(output_dim, output_dim))
        self.to_depth_lr: nn.Conv2d = nn.Conv2d(output_dim, output_dim // 2, kernel_size=3, padding=1, padding_mode="reflect")
        self.to_confidence_lr: nn.Conv2d = nn.Conv2d(output_dim, output_dim // 2, kernel_size=3, padding=1, padding_mode="reflect")
        self.to_depth_hr: nn.Sequential = self._last_layers(output_dim // 2)
        self.to_confidence_hr: nn.Sequential = self._last_layers(output_dim // 2)

    @staticmethod
    def _last_layers(dim: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(dim, 32, kernel_size=3, padding=1, padding_mode="reflect"), nn.LeakyReLU(), nn.Conv2d(32, 1, kernel_size=1))

    def embed_rays(self, rays: Float[Tensor, "b 3 h w"], patches_hw: tuple[int, int]) -> Float[Tensor, "b n d"]:
        """Fourier features of the angles of one ray per patch."""
        small: Float[Tensor, "b 3 ph pw"] = F.interpolate(rays, size=patches_hw, mode="bilinear", align_corners=False, antialias=True)
        unit: Float[Tensor, "b n 3"] = rearrange(small, "b c h w -> b (h w) c")
        unit = unit / torch.norm(unit, dim=-1, keepdim=True).clip(min=1e-4)
        x, y, z = unit.unbind(dim=-1)
        x_clipped: Float[Tensor, "b n"] = x.abs().clip(min=1e-3) * (2 * (x >= 0).int() - 1)
        angles: Float[Tensor, "b n 2"] = torch.stack([torch.acos(z), torch.atan2(y, x_clipped)], dim=-1)
        scales: Float[Tensor, "bands"] = 2.0 ** torch.linspace(0.0, log2(max(patches_hw) // 2), steps=self.dim // 2, device=rays.device, dtype=rays.dtype)
        return (angles.unsqueeze(-1) * scales * pi).sin().flatten(-2)

    def _full_size(self, lowest: nn.Conv2d, last: nn.Sequential, features: Float[Tensor, "b c h2 w2"], image_hw: tuple[int, int]) -> Float[Tensor, "b 1 h w"]:
        return last(F.interpolate(lowest(features), size=image_hw, mode="bilinear", align_corners=True))

    def forward(
        self, features: list[Float[Tensor, "b ph pw d"]], rays: Float[Tensor, "b 3 h w"]
    ) -> tuple[Float[Tensor, "b 1 h w"], Float[Tensor, "b 1 h w"]]:
        patches_hw: tuple[int, int] = (features[0].shape[1], features[0].shape[2])
        image_hw: tuple[int, int] = (rays.shape[2], rays.shape[3])
        rays_embedding: Float[Tensor, "b n d"] = self.embed_rays(rays, patches_hw)
        prompted: list[Float[Tensor, "b n d"]] = [
            prompter(rearrange(feature, "b h w c -> b (h w) c"), rays_embedding)
            for prompter, feature in zip(self.prompt_camera, features, strict=True)
        ]
        maps: list[Float[Tensor, "b d ph pw"]] = [
            rearrange(x, "b (h w) c -> b c h w", h=patches_hw[0], w=patches_hw[1]).contiguous() for x in (self.to_latents(prompted[0]), *prompted[1:])
        ]
        latents: Float[Tensor, "b c h2 w2"] = maps[0]
        for process, up, feature_map in zip(self.process_features, self.ups, maps[1:], strict=True):
            latents = up(latents + process(feature_map))
        channels_last: Float[Tensor, "b h2 w2 c"] = latents.permute(0, 2, 3, 1)
        log_depth: Float[Tensor, "b c h2 w2"] = self.depth_mlp[-1](channels_last).permute(0, 3, 1, 2)
        log_confidence: Float[Tensor, "b c h2 w2"] = self.confidence_mlp(channels_last).permute(0, 3, 1, 2)
        return (
            self._full_size(self.to_depth_lr, self.to_depth_hr, log_depth, image_hw),
            self._full_size(self.to_confidence_lr, self.to_confidence_hr, log_confidence, image_hw),
        )


class Decoder(nn.Module):
    """Camera first, then depth along its rays."""

    def __init__(self, input_dim: int, dim: int) -> None:
        super().__init__()
        self.input_adapter: ListAdapter = ListAdapter([input_dim] * 4, dim)
        self.camera_token_adapter: ListAdapter = ListAdapter([input_dim] * 4, dim)
        self.camera_layer: CameraHead = CameraHead(dim)
        self.depth_layer: DepthHead = DepthHead(dim)

    def forward(
        self,
        features: list[Float[Tensor, "b ph pw d"]],
        cls_tokens: list[Float[Tensor, "b 1 d"]],
        rays: Float[Tensor, "b 3 h w"] | None,
        image_hw: tuple[int, int],
    ) -> tuple[Float[Tensor, "b 1 h w"], Float[Tensor, "b 1 h w"], Float[Tensor, "b 3 h w"], Float[Tensor, "b 3 3"]]:
        """Distance, confidence, rays and camera, for the network's image."""
        adapted: list[Float[Tensor, "b ph pw d2"]] = self.input_adapter(features)
        camera: Float[Tensor, "b 4"] = self.camera_layer(torch.cat(self.camera_token_adapter(cls_tokens), dim=1), image_hw)
        fx, fy, cx, cy = camera.unbind(dim=1)
        K: Float[Tensor, "b 3 3"] = torch.eye(3, device=camera.device, dtype=camera.dtype).repeat(camera.shape[0], 1, 1)
        K_inverse: Float[Tensor, "b 3 3"] = K.clone()
        K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2] = fx, fy, cx, cy
        K_inverse[:, 0, 0], K_inverse[:, 1, 1], K_inverse[:, 0, 2], K_inverse[:, 1, 2] = 1.0 / fx, 1.0 / fy, -cx / fx, -cy / fy
        if rays is None:
            rays = K_inverse @ pixel_grid(image_hw, camera.device).flatten(2).expand(camera.shape[0], -1, -1)
            rays = rays.reshape(camera.shape[0], 3, *image_hw)
            rays = rays / torch.norm(rays, dim=1, keepdim=True).clamp(min=1e-5)
        log_depth, log_confidence = self.depth_layer(adapted, rays)
        return torch.exp(log_depth.clip(min=-8.0, max=8.0) + 2.0), torch.exp(log_confidence.clip(min=-8.0, max=8.0)), rays, K


def pixel_grid(image_hw: tuple[int, int], device: torch.device) -> Float[Tensor, "1 3 h w"]:
    """Homogeneous pixel centres."""
    height, width = image_hw
    y, x = torch.meshgrid(
        torch.linspace(0.5, height - 0.5, height, device=device), torch.linspace(0.5, width - 0.5, width, device=device), indexing="ij"
    )
    return torch.stack([x, y, torch.ones_like(x)])[None]


class UniDepthV2(nn.Module):
    """UniDepthV2 with its released weights: :meth:`from_pretrained`, then :meth:`infer`."""

    def __init__(self, backbone: UniDepthBackbone) -> None:
        super().__init__()
        large: bool = backbone == "vitl14"
        self.pixel_encoder: DinoVisionTransformer = dinov2_vitl14() if large else dinov2_vits14()
        # MoGe's variant differs from UniDepth's in these two settings.
        self.pixel_encoder.interpolate_offset = 0.0
        assert isinstance(self.pixel_encoder.norm, nn.LayerNorm)
        self.pixel_encoder.norm.eps = 1e-5
        self.pixel_decoder: Decoder = Decoder(self.pixel_encoder.embed_dim, dim=512 if large else 256)
        depth: int = len(self.pixel_encoder.blocks)
        self.levels: list[int] = [depth * i // 4 - 1 for i in range(1, 5)]
        """The four backbone blocks whose output the decoder reads."""
        self.resolution_level: int | None = None
        """0 (fewest pixels) to 9; None lets the photo's own size decide, within :data:`PIXEL_BOUNDS`."""

    @classmethod
    def from_pretrained(cls, backbone: UniDepthBackbone) -> Self:
        """Load the released weights on the CPU, in evaluation mode."""
        path: str = hf_hub_download(f"lpiccinelli/unidepth-v2-{backbone}", "model.safetensors", revision=REVISIONS[backbone])
        # Released but unused in a prediction: the register tokens of a backbone without any, and a constant level embedding.
        unused: tuple[str, ...] = ("pixel_encoder.register_tokens", "pixel_decoder.level_embeds")
        weights: dict[str, Tensor] = {name: value for name, value in load_file(path).items() if name not in unused}
        with torch.device("meta"):
            model = cls(backbone)
        model.load_state_dict(weights, assign=True)
        return model.eval()

    @torch.no_grad()
    @torch.autocast(device_type="cuda", dtype=torch.float16)
    def infer(self, rgb: UInt8[Tensor, "3 h w"], K_33: Float[Tensor, "3 3"] | None = None) -> UniDepthPredictions:
        """Predict one photo.

        Args:
            rgb: Photo.
            K_33: Its camera in pixels; None: predicted.
        """
        device: torch.device = self.pixel_encoder.cls_token.device
        height, width = rgb.shape[1:]
        # Upstream omits the ``max``: rounding can lose a column there, and its crop then returns a sliver.
        # Pad to an allowed ratio, then resize to an allowed number of pixels in whole patches.
        ratio: float = min(RATIO_BOUNDS[1], max(RATIO_BOUNDS[0], width / height))
        padded_hw: tuple[int, int] = (int(width / ratio), width) if width / height > ratio else (height, max(width, int(height * ratio)))
        top: int = (padded_hw[0] - height) // 2
        left: int = (padded_hw[1] - width) // 2
        fewest, most = (float(bound) for bound in PIXEL_BOUNDS)
        if self.resolution_level is not None:
            step: float = (most - fewest) / 10
            fewest, most = self.resolution_level * step + fewest, (self.resolution_level + 1) * step + fewest
        num_pixels: int = padded_hw[0] * padded_hw[1]
        scale: float = (min(most, max(fewest, num_pixels)) / num_pixels) ** 0.5
        image_hw: tuple[int, int] = (ceil(int(padded_hw[0] * scale) / PATCH) * PATCH, ceil(int(padded_hw[1] * scale) / PATCH) * PATCH)

        mean: Float[Tensor, "3 1 1"] = torch.tensor(IMAGE_MEAN, device=device)[:, None, None]
        std: Float[Tensor, "3 1 1"] = torch.tensor(IMAGE_STD, device=device)[:, None, None]
        image: Float[Tensor, "1 3 h2 w2"] = ((rgb.to(device).float() / 255.0 - mean) / std)[None]
        image = F.pad(image, (left, padded_hw[1] - width - left, top, padded_hw[0] - height - top), value=0.0)
        image = F.interpolate(image, size=image_hw, mode="bilinear", align_corners=False)

        rays: Float[Tensor, "1 3 h2 w2"] | None = None
        if K_33 is not None:
            K: Float[Tensor, "3 3"] = K_33.to(device, torch.float32).clone()
            K[0, 2] += left
            K[1, 2] += top
            K[:2] *= scale
            with torch.autocast(device_type="cuda", enabled=False):
                rays = (torch.inverse(K) @ pixel_grid(image_hw, device).flatten(2)).reshape(1, 3, *image_hw)
                rays = rays / rays[:, -1:].clip(min=1e-4)
                rays = rays / torch.norm(rays, dim=1, keepdim=True).clamp(min=1e-4)

        patches_hw: tuple[int, int] = (image_hw[0] // PATCH, image_hw[1] // PATCH)
        features: list[Float[Tensor, "1 ph pw d"]] = []
        cls_tokens: list[Float[Tensor, "1 1 d"]] = []
        for level in self.pixel_encoder.get_intermediate_layers(image, n=self.levels, return_class_token=True):
            assert isinstance(level, tuple)
            features.append(rearrange(level[0], "b (h w) d -> b h w d", h=patches_hw[0]).contiguous())
            cls_tokens.append(level[1][:, None].contiguous())
        distance, confidence, rays, intrinsics = self.pixel_decoder(features, cls_tokens, rays, image_hw)

        def to_photo(x: Float[Tensor, "1 c h2 w2"]) -> Float[Tensor, "1 c h w"]:
            x = F.interpolate(x, size=padded_hw, mode="bilinear", align_corners=False)
            return x[..., top : top + height, left : left + width]

        intrinsics = intrinsics.clone()
        intrinsics[:, :2] /= scale
        intrinsics[:, 0, 2] -= left
        intrinsics[:, 1, 2] -= top
        return UniDepthPredictions(depth=to_photo(rays[:, -1:] * distance), intrinsics=intrinsics, confidence=to_photo(confidence))
