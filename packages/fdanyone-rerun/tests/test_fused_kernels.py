"""The fused Triton glue kernels of the DiT against the eager code they replace (CUDA, small shapes)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (Triton kernels)"),
]

DEVICE = torch.device("cuda")


def _bf16_flip_fraction(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of elements whose BF16 values differ (FP32 reduction order may flip a rounding)."""

    return float((a != b).float().mean())


@pytest.mark.parametrize("cols", [3072, 14336])
@pytest.mark.parametrize("gelu", [False, True])
def test_row_quantization_matches_the_eager_fp8_path(cols: int, gelu: bool) -> None:
    from fdanyone.model.fused import quantize_rows_fp8
    from fdanyone.model.quantization import _TINY_AMAX, FP8_DTYPE, FP8_MAX

    torch.manual_seed(0)
    rows = (torch.randn(257, cols, device=DEVICE) * 3).to(torch.bfloat16)
    rows[5] = 0  # an all-zero row gets the floor scale
    source = torch.nn.functional.gelu(rows, approximate="tanh") if gelu else rows
    amax = torch.linalg.vector_norm(source, ord=float("inf"), dim=-1, keepdim=True, dtype=torch.float32)
    inverse_scale = (FP8_MAX / amax.clamp_(min=_TINY_AMAX)).to(torch.bfloat16)
    expected = source.mul(inverse_scale).to(FP8_DTYPE)
    quantized, scale = quantize_rows_fp8(rows, gelu=gelu)
    torch.testing.assert_close(scale, inverse_scale.float().reciprocal(), rtol=0, atol=0)
    if gelu:  # libdevice tanh vs aten's: a rare BF16 flip of the activation, then at most one FP8 step
        assert _bf16_flip_fraction(quantized.view(torch.uint8), expected.view(torch.uint8)) < 1e-3
        torch.testing.assert_close(quantized.float(), expected.float(), rtol=0.07, atol=0.0)
    else:
        assert torch.equal(quantized.view(torch.uint8), expected.view(torch.uint8))


def _rope_reference(x: torch.Tensor, norm, freqs: torch.Tensor | None) -> torch.Tensor:
    from fdanyone.vendor.diffsynth.models.wan_video_dit import rope_apply

    normalized = norm.forward_inplace(x.clone())
    return normalized if freqs is None else rope_apply(normalized, freqs, 24)


@pytest.mark.parametrize("rope", [False, True])
def test_rms_norm_rope_matches_rmsnorm_then_rope_apply(rope: bool) -> None:
    from fdanyone.model.fused import rms_norm_rope_, rope_tables
    from fdanyone.vendor.diffsynth.models.wan_video_dit import RMSNorm, precompute_freqs_cis_3d

    torch.manual_seed(0)
    b, s, c = 3, 50, 3072
    norm = RMSNorm(c, eps=1e-6).to(DEVICE, torch.bfloat16)
    norm.weight.data.uniform_(0.5, 1.5)
    f0, f1, f2 = precompute_freqs_cis_3d(128)
    freqs = torch.cat([f0[:2].view(2, 1, 1, -1).expand(2, 5, 5, -1), f1[:5].view(1, 5, 1, -1).expand(2, 5, 5, -1),
                       f2[:5].view(1, 1, 5, -1).expand(2, 5, 5, -1)], dim=-1).reshape(s, 1, -1).to(DEVICE)
    x = (torch.randn(b, s, c, device=DEVICE) * 4).to(torch.bfloat16)
    with torch.inference_mode():
        expected = _rope_reference(x, norm, freqs if rope else None)
        out = rms_norm_rope_(x.clone(), norm.weight, norm.eps, rope_tables(freqs) if rope else None)
    assert _bf16_flip_fraction(out, expected) < 2e-3
    torch.testing.assert_close(out.float(), expected.float(), rtol=1.6e-2, atol=1e-2)


def test_layer_norm_modulation_matches_the_autocast_eager_path() -> None:
    from fdanyone.model.fused import layer_norm_modulation
    from fdanyone.vendor.diffsynth.models.wan_video_dit import normalized_modulation

    torch.manual_seed(0)
    v, n, c = 3, 40, 3072
    norm = torch.nn.LayerNorm(c, eps=1e-6, elementwise_affine=False).to(DEVICE)
    x = (torch.randn(v, n, c, device=DEVICE) * 2 + 0.5).to(torch.bfloat16)
    shift = (torch.randn(v, 1, c, device=DEVICE) * 0.2).to(torch.bfloat16)
    scale = (torch.randn(v, 1, c, device=DEVICE) * 0.2).to(torch.bfloat16)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        expected = normalized_modulation(norm, x, shift, scale)
        out = layer_norm_modulation(x, shift, scale, 1e-6)
    assert out.dtype is torch.bfloat16
    assert _bf16_flip_fraction(out, expected) < 2e-3
    torch.testing.assert_close(out.float(), expected.float(), rtol=1.6e-2, atol=1e-2)


def test_gated_residual_is_bit_exact() -> None:
    from fdanyone.model.fused import gated_residual_

    torch.manual_seed(0)
    v, n, c = 3, 40, 3072
    x = torch.randn(v, n, c, device=DEVICE).to(torch.bfloat16)
    branch = torch.randn(v, n, c, device=DEVICE).to(torch.bfloat16)
    gate = torch.randn(v, 1, c, device=DEVICE).to(torch.bfloat16)
    expected = x.clone().add_(branch.clone().mul_(gate))
    assert torch.equal(gated_residual_(x, branch, gate), expected)


def test_layer_norm_affine_matches_autocast_layer_norm_then_the_bf16_cast() -> None:
    from fdanyone.model.fused import layer_norm_affine

    torch.manual_seed(0)
    v, n, c = 3, 40, 3072
    norm = torch.nn.LayerNorm(c, eps=1e-6).to(DEVICE, torch.bfloat16)
    norm.weight.data.uniform_(0.5, 1.5)
    norm.bias.data.uniform_(-0.2, 0.2)
    x = (torch.randn(v, n, c, device=DEVICE) * 2 + 0.5).to(torch.bfloat16)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        expected = norm(x).to(torch.bfloat16)
        out = layer_norm_affine(x, norm.weight, norm.bias, norm.eps)
    assert _bf16_flip_fraction(out, expected) < 2e-3
    torch.testing.assert_close(out.float(), expected.float(), rtol=1.6e-2, atol=1e-2)


def test_frame_major_multiview_layout_matches_the_rearranged_eager_path() -> None:
    from einops import rearrange

    from fdanyone.model.fused import gated_residual_, layer_norm_modulation
    from fdanyone.vendor.diffsynth.models.wan_video_dit import normalized_modulation

    torch.manual_seed(0)
    v, f, hw, c = 3, 4, 10, 3072
    norm = torch.nn.LayerNorm(c, eps=1e-6, elementwise_affine=False).to(DEVICE)
    x = torch.randn(v, f * hw, c, device=DEVICE).to(torch.bfloat16)
    shift, scale, gate = ((torch.randn(v, 1, c, device=DEVICE) * 0.2).to(torch.bfloat16) for _ in range(3))
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        eager = rearrange(normalized_modulation(norm, x, shift, scale), "v (f n) c -> f (v n) c", f=f)
        fused = layer_norm_modulation(x, shift, scale, 1e-6, frames=f)
    assert fused.shape == eager.shape and _bf16_flip_fraction(fused, eager) < 2e-3
    branch = torch.randn(f, v * hw, c, device=DEVICE).to(torch.bfloat16)
    expected = x.clone().add_(rearrange(branch, "f (v n) c -> v (f n) c", v=v).clone().mul_(gate))
    assert torch.equal(gated_residual_(x.clone(), branch, gate, frames=f), expected)


def test_shared_fp8_projections_equal_the_eager_linears(monkeypatch: pytest.MonkeyPatch) -> None:
    import fdanyone.model.fused as fused
    from fdanyone.model.quantization import Fp8RowwiseLinear, project_fp8_shared

    torch.manual_seed(0)
    linears = tuple(Fp8RowwiseLinear(torch.nn.Linear(256, 128).to(DEVICE, torch.bfloat16)) for _ in range(3))
    x = (torch.randn(2, 300, 256, device=DEVICE) * 3).to(torch.bfloat16)
    with torch.inference_mode():
        monkeypatch.setattr(fused, "ENABLED", False)
        eager = [linear(x) for linear in linears]
        monkeypatch.setattr(fused, "ENABLED", True)
        shared = project_fp8_shared(linears, x)
    assert all(torch.equal(a, b) for a, b in zip(eager, shared, strict=True))


def test_dit_block_fused_path_stays_near_the_eager_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """One random FP8 DiT block on a 3-view, 4-frame grid: the fused glue changes only FP32 reduction order."""

    import fdanyone.model.fused as fused
    import fdanyone.vendor.diffsynth.models.wan_video_dit as w
    from fdanyone.model.quantization import quantize_dit_fp8_w8a8

    torch.manual_seed(0)
    with torch.device(DEVICE):
        dit = torch.nn.Module()
        dit.blocks = torch.nn.ModuleList([torch.nn.Identity()] * 3 + [w.DiTBlock(attention_backend="sdpa")])
    dit = dit.to(torch.bfloat16).eval().requires_grad_(False)
    for module in dit.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.normal_(module.weight, std=0.02)
    assert quantize_dit_fp8_w8a8(dit).module_count == 14
    block = dit.blocks[3]
    views, frames, height, width = 3, 4, 8, 6
    freqs = w.precompute_freqs_cis_3d(128)
    grid = torch.nn.Module()
    grid.freqs = freqs
    spatial = w.FourDAnyoneDiT._spatial_frequencies(grid, frames, height, width, DEVICE)
    multiview = w.FourDAnyoneDiT._multiview_frequencies(grid, views, height, width, DEVICE)
    x = torch.randn(views, frames * height * width, 3072, device=DEVICE).to(torch.bfloat16)
    context = torch.randn(1, 64, 3072, device=DEVICE).to(torch.bfloat16)
    modulation = (torch.randn(views, 6, 3072, device=DEVICE) * 0.1).to(torch.bfloat16)
    outputs = []
    for enabled in (False, True):
        monkeypatch.setattr(fused, "ENABLED", enabled)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs.append(block(x.clone(), context, modulation, spatial, multiview, (views, frames, height, width)).float())
    eager, fast = outputs
    assert float((fast - eager).norm() / eager.norm()) < 0.02


def test_inputs_off_the_kernel_contract_run_the_eager_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """An FP32 stream or a strided view must not reach a BF16 row kernel (it would round differently or raise)."""

    import fdanyone.model.fused as fused
    from fdanyone.vendor.diffsynth.models.wan_video_dit import normalized_modulation

    monkeypatch.setattr(fused, "ENABLED", True)
    torch.manual_seed(0)
    v, n, c = 2, 16, 256
    norm = torch.nn.LayerNorm(c, eps=1e-6, elementwise_affine=False).to(DEVICE)
    shift, scale = (torch.randn(v, 1, c, device=DEVICE) * 0.2 for _ in range(2))
    with torch.inference_mode():
        bf16 = torch.randn(v, n, c, device=DEVICE).to(torch.bfloat16)
        assert fused.active(bf16)
        assert not fused.active(bf16.float())
        assert not fused.active(bf16.transpose(1, 2))
        fp32 = torch.randn(v, n, c, device=DEVICE)
        out = normalized_modulation(norm, fp32, shift, scale)
        monkeypatch.setattr(fused, "ENABLED", False)
        expected = normalized_modulation(norm, fp32, shift, scale)
    assert out.dtype is torch.float32 and torch.equal(out, expected)


@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("c", [160, 320, 640])
def test_vae_rms_norm_matches_eager_and_supports_sliced_out(c: int, silu: bool) -> None:
    from fdanyone.model.fused import vae_rms_norm
    from fdanyone.vendor.diffsynth.models.wan_video_vae import RMS_norm

    torch.manual_seed(0)
    norm = RMS_norm(c, images=False).to(DEVICE, torch.bfloat16)
    norm.gamma.data.uniform_(0.5, 1.5)
    x = (torch.randn(1, c, 4, 16, 12, device=DEVICE) * 2.0).to(torch.bfloat16)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        eager = norm(x)
        if silu:
            eager = torch.nn.functional.silu(eager)
        eager = eager.to(torch.bfloat16)
        direct = vae_rms_norm(x, norm.gamma, norm.scale, silu=silu)
        padded = torch.full((1, c, 6, 16, 12), -7.0, dtype=torch.bfloat16, device=DEVICE)
        vae_rms_norm(x, norm.gamma, norm.scale, silu=silu, out=padded[:, :, 2:])
    assert torch.equal(direct, padded[:, :, 2:])
    assert torch.all(padded[:, :, :2] == -7.0)
    assert _bf16_flip_fraction(direct, eager) < 2e-3
    torch.testing.assert_close(direct.float(), eager.float(), rtol=1.6e-2, atol=1e-2)


def test_vae_residual_block_cached_fused_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    import fdanyone.model.fused as fused
    from fdanyone.vendor.diffsynth.models.wan_video_vae import ResidualBlock

    torch.manual_seed(0)
    block = ResidualBlock(160, 160).to(DEVICE, torch.bfloat16).eval()
    chunks = [
        (torch.randn(1, 160, 1, 16, 12, device=DEVICE) * 0.5).to(torch.bfloat16),
        (torch.randn(1, 160, 4, 16, 12, device=DEVICE) * 0.5).to(torch.bfloat16),
        (torch.randn(1, 160, 4, 16, 12, device=DEVICE) * 0.5).to(torch.bfloat16),
    ]
    results = []
    caches = []
    for enabled in (False, True):
        monkeypatch.setattr(fused, "VAE_ENABLED", enabled)
        feat_cache: list[torch.Tensor | None] = [None, None]
        outs = []
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for chunk in chunks:
                feat_idx = [0]
                outs.append(block(chunk, feat_cache=feat_cache, feat_idx=feat_idx))
        results.append(torch.cat(outs, dim=2).float())
        caches.append([c.float() for c in feat_cache if c is not None])
    eager, fast = results
    assert float((fast - eager).norm() / eager.norm()) < 1e-2
    for c_eager, c_fast in zip(caches[0], caches[1], strict=True):
        assert c_eager.shape == c_fast.shape
        assert float((c_fast - c_eager).norm() / c_eager.norm()) < 1e-2


def test_vae_fused_flag_defaults_off() -> None:
    import os

    from fdanyone.config import InferenceConfig

    if "FDANYONE_VAE_FUSED" not in os.environ:
        assert InferenceConfig().vae_fused is False


def test_vae_rms_norm_rejects_overlapping_output_strides() -> None:
    from fdanyone.model.fused import vae_rms_norm

    x = torch.randn(2, 4, 2, 4, 4, device=DEVICE, dtype=torch.bfloat16)
    gamma = torch.ones(4, device=DEVICE, dtype=torch.bfloat16)
    expanded_c = torch.empty((2, 1, 2, 4, 4), device=DEVICE, dtype=torch.bfloat16).expand(2, 4, 2, 4, 4)
    with pytest.raises(ValueError, match="overlapping"):
        vae_rms_norm(x, gamma, 2.0, out=expanded_c)
    expanded_b = torch.empty((1, 4, 2, 4, 4), device=DEVICE, dtype=torch.bfloat16).expand(2, 4, 2, 4, 4)
    with pytest.raises(ValueError, match="overlapping"):
        vae_rms_norm(x, gamma, 2.0, out=expanded_b)
