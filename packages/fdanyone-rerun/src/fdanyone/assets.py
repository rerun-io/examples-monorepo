"""Locate the model files used by 4DAnyone.

Every published file is anchored by one immutable Hugging Face revision. In the
monorepo the pixi download task (``_fdanyone-download``) fetches them; the resolvers
here only locate them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fdanyone.errors import AssetError
from fdanyone.io import sha256_file

HF_REPO_ID = "AntResearch/4DAnyone"
HF_REVISION = "4c80e87b805a5f8461cf339cdbe2fb4249e585aa"

BIREFNET_REPO_ID = "ZhengPeng7/BiRefNet"
BIREFNET_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
BIREFNET_DIR = "birefnet"
BIREFNET_FILES = (
    "BiRefNet_config.py",
    "birefnet.py",
    "config.json",
    "model.safetensors",
)

CHECKPOINT = "4danyone/model.safetensors"
MHR70_REGRESSOR = "4danyone/smplx_to_goliath70.pt"
WAN_VAE = "4danyone/Wan2.2_VAE.pth"
PROMPT_CONTEXT = "4danyone/prompt_context.safetensors"

TURBO_LORA = "4danyone/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors"
TURBO_LORA_NAME = "wan22_ti2v_5b_turbo_lora"
TURBO_LORA_SIZE_BYTES = 332_348_584
TURBO_LORA_SHA256 = "0ace5244e3d1256f884662c261b017249796cf5b95f05d5ed93cc02a478967b8"

GVHMR_CHECKPOINT = "gvhmr/gvhmr_siga24_release.ckpt"
HMR2_CHECKPOINT = "gvhmr/epoch=10-step=25000.ckpt"
VITPOSE_CHECKPOINT = "gvhmr/vitpose-h-multi-coco.pth"
YOLO_CHECKPOINT = "gvhmr/yolov8x.pt"

DOWNLOAD_COMMAND = "pixi run -e fdanyone-rerun _fdanyone-download"
"""The monorepo task that fetches every weight (upstream's scripts/download_*.py are not copied)."""

TAEW2_2 = "taehv/taew2_2.pth"
TAEW2_2_URL = "https://raw.githubusercontent.com/madebyollin/taehv/e743234f3217ab3d1570f65642ab06596d1bd7c5/taew2_2.pth"
TAEW2_2_SHA256 = "d053e216ca50e2bb837bbcd79b85f0366bea00e5938025572382a773b74c559a"

SMPLX_MODEL = "body_models/smplx/SMPLX_NEUTRAL.npz"
SMPLX_REPO_ID = "pablovela5620/mamma-streaming-data"
SMPLX_REVISION = "24949820c406805ef8d78c0bd9728991cf1a1934"


@dataclass(frozen=True, slots=True)
class HubFile:
    """One file from a Hugging Face repo at an immutable revision, and the size and SHA-256 that make it that file."""

    path: str
    """Where it lives, relative to the model directory (the example clips: to the package directory)."""
    size: int
    """Bytes."""
    sha256: str
    """Hex digest of the contents."""
    repo_id: str
    """The Hugging Face repo."""
    revision: str
    """Full commit hash."""
    remote_path: str
    """Its path in the repo."""
    repo_type: str = "model"
    """``model`` or ``dataset``."""


@dataclass(frozen=True, slots=True)
class UrlFile:
    """One file from a URL that names an immutable commit, and the size and SHA-256 that make it that file."""

    path: str
    """Where it lives, relative to the model directory."""
    size: int
    """Bytes."""
    sha256: str
    """Hex digest of the contents."""
    url: str
    """Where it comes from."""


def _hub(repo_id: str, revision: str, remote_path: str, size: int, sha256: str, path: str | None = None, repo_type: str = "model") -> HubFile:
    return HubFile(path if path is not None else remote_path, size, sha256, repo_id, revision, remote_path, repo_type)


MODEL_FILES: tuple[HubFile | UrlFile, ...] = (
    _hub(HF_REPO_ID, HF_REVISION, CHECKPOINT, 12_296_825_310, "aff60b0db2d333bd9e960a9cf3333cc8dd40fe76614a22f75a0da72be4e8289f"),
    _hub(HF_REPO_ID, HF_REVISION, WAN_VAE, 2_818_839_170, "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"),
    _hub(HF_REPO_ID, HF_REVISION, TURBO_LORA, TURBO_LORA_SIZE_BYTES, TURBO_LORA_SHA256),
    _hub(HF_REPO_ID, HF_REVISION, PROMPT_CONTEXT, 4_194_840, "50a71c4447c2121837f09619946a8190e2bddd76ed1baffac0a5f1b3b430a669"),
    _hub(HF_REPO_ID, HF_REVISION, MHR70_REGRESSOR, 541_437, "725139e6cd14f986cd835468b2d62ca7abb9ffe29beb204d11f816e8e3fab40f"),
    _hub(HF_REPO_ID, HF_REVISION, GVHMR_CHECKPOINT, 163_508_011, "4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91"),
    _hub(HF_REPO_ID, HF_REVISION, HMR2_CHECKPOINT, 2_709_494_041, "2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e"),
    _hub(HF_REPO_ID, HF_REVISION, VITPOSE_CHECKPOINT, 2_549_075_546, "50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc"),
    _hub(HF_REPO_ID, HF_REVISION, YOLO_CHECKPOINT, 136_867_539, "c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b"),
    _hub(BIREFNET_REPO_ID, BIREFNET_REVISION, "BiRefNet_config.py", 298, "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52", f"{BIREFNET_DIR}/BiRefNet_config.py"),
    _hub(BIREFNET_REPO_ID, BIREFNET_REVISION, "birefnet.py", 91_896, "208771ae626f653d64128fbf2d6ac9f8e645c5cc5e286258a73ec3322bbfe5ef", f"{BIREFNET_DIR}/birefnet.py"),
    _hub(BIREFNET_REPO_ID, BIREFNET_REVISION, "config.json", 405, "c97ea21569daf66b205491a4635147dd3bc42c7c168b89d7d75b53f67ef548ae", f"{BIREFNET_DIR}/config.json"),
    _hub(BIREFNET_REPO_ID, BIREFNET_REVISION, "model.safetensors", 444_473_596, "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154", f"{BIREFNET_DIR}/model.safetensors"),
    _hub(SMPLX_REPO_ID, SMPLX_REVISION, SMPLX_MODEL, 108_752_058, "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992", repo_type="dataset"),
    UrlFile(TAEW2_2, 22_884_021, TAEW2_2_SHA256, TAEW2_2_URL),
)
"""Every weight a run reads (``resolve_*`` find them), each pinned to its source, size and SHA-256."""

EXAMPLE_CLIPS: tuple[HubFile, ...] = (
    _hub(HF_REPO_ID, HF_REVISION, "data/source/pexels/2785536-uhd_2160_3840_25fps.mp4", 16_393_845, "c1f9462b062b407f8ce8c8ba93923eba0cb4bf46ebf96e6927c4268a5b2a0699"),
    _hub(HF_REPO_ID, HF_REVISION, "data/source/pexels/5885633-hd_1080_1920_25fps.mp4", 4_230_726, "b537fceb3c0a0902df8b1185e7c615e53bc8ad249a514a275717e058681dc7ac"),
)
"""The README and Space example clips, at the same paths under the package directory as in upstream's repo."""


# Upstream GVHMR resolves its model files relative to its own checkout, so the
# install commands link each downloaded file to the location GVHMR expects.
GVHMR_LINKS = (
    (GVHMR_CHECKPOINT, "inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt"),
    (HMR2_CHECKPOINT, "inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt"),
    (VITPOSE_CHECKPOINT, "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth"),
    (YOLO_CHECKPOINT, "inputs/checkpoints/yolo/yolov8x.pt"),
    (SMPLX_MODEL, "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"),
)


@dataclass(frozen=True)
class BaseAssets:
    vae: Path
    prompt_context: Path
    tiny_decoder: Path | None = None


def _require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise AssetError(f"{label} does not exist: {resolved}. Run `{DOWNLOAD_COMMAND}` to install it.")
    return resolved


def resolve_checkpoint(path: str | Path | None = None, model_dir: str | Path = "models") -> Path:
    if path is not None:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise AssetError(f"Checkpoint override does not exist: {resolved}")
        return resolved
    return _require_file(Path(model_dir) / CHECKPOINT, "Checkpoint")


def resolve_turbo_lora(model_dir: str | Path = "models") -> Path:
    """Resolve and authenticate the exact Wan2.2 5B Turbo LoRA."""

    resolved = _require_file(Path(model_dir) / TURBO_LORA, "Turbo LoRA")
    size = resolved.stat().st_size
    if size != TURBO_LORA_SIZE_BYTES:
        raise AssetError(f"Turbo LoRA size mismatch: {size} != {TURBO_LORA_SIZE_BYTES} bytes ({resolved})")
    digest = sha256_file(resolved)
    if digest != TURBO_LORA_SHA256:
        raise AssetError(f"Turbo LoRA SHA-256 mismatch: {digest} != {TURBO_LORA_SHA256} ({resolved})")
    return resolved


def resolve_regressor(path: str | Path | None = None, model_dir: str | Path = "models") -> Path:
    if path is not None:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise AssetError(f"MHR70 regressor override does not exist: {resolved}")
        return resolved
    return _require_file(Path(model_dir) / MHR70_REGRESSOR, "MHR70 regressor")


def resolve_foreground_model(model_dir: str | Path = "models") -> Path:
    root = Path(model_dir).expanduser() / BIREFNET_DIR
    for relative in BIREFNET_FILES:
        _require_file(root / relative, "BiRefNet file")
    return root.resolve()


def resolve_base_assets(model_dir: str | Path = "models") -> BaseAssets:
    """Resolve the local VAE and frozen prompt conditioning."""

    from fdanyone.config import INFERENCE

    root = Path(model_dir).expanduser()
    return BaseAssets(
        vae=_require_file(root / WAN_VAE, "VAE"),
        prompt_context=_require_file(root / PROMPT_CONTEXT, "Prompt conditioning"),
        tiny_decoder=(
            _require_file(root / TAEW2_2, "TAEW2.2 decoder")
            if INFERENCE.target_decoder == "taew2_2"
            else None
        ),
    )
