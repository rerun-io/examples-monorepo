"""Typed model-zoo registry and solution presets.

This is rtmlib's zoo curation adopted *as data* (docs/design.md §4): every
entry records where the weights come from, which inference paradigm the model
uses, and whether posekit runs it today — so tools and consumers can enumerate
or validate model choices without touching model code. rtmlib's solution
classes (``Body``, ``Wholebody``, ...) become named presets pairing a detector
config with a pose config.
"""

from dataclasses import dataclass, replace
from typing import Literal

from posekit.models import (
    DetectorConfig,
    Pose2dConfig,
    RtDetrDetectorConfig,
    RtmPoseConfig,
    SapiensPoseConfig,
    VitPoseConfig,
    YoloxDetectorConfig,
)
from posekit.models.rtmpose import RTMPOSE_ONNX_ZIP_URLS
from posekit.models.sam3d_body import SAM3D_BODY_REVISION
from posekit.models.wilor import WILOR_REVISION
from posekit.models.yolox import YOLOX_ONNX_ZIP_URLS
from posekit.runtimes import OnnxOrTrtBackendConfig

ZooRole = Literal["detector", "hand-detector", "pose2d", "instance-pose2d", "pose3d", "hand-pose3d", "body-pose3d", "segmenter", "identity"]
ZooParadigm = Literal["detector", "top-down", "one-stage", "query-based", "full-frame"]
ZooSource = Literal["openmmlab-onnx", "transformers", "huggingface", "ultralytics", "local"]
ZooStatus = Literal["implemented", "planned"]


RTDETR_HAND_FT_REPO_ID: str = "pablovela5620/RT-DETR-Hand-Detector-v1-ego-ft"
"""Hugging Face repo (private) of the fine-tuned EgoHand hand detector, laid out like the stock one (``hand_detector.onnx``)."""
RTDETR_HAND_FT_REVISION: str = "ff80a3fc105770185206f08e43d7ab30bfa3c372"
"""Pinned commit of that repo; its hand_detector.onnx is the long-70k export (sha256 1429721b...ce0d0)."""

@dataclass(frozen=True, slots=True)
class ZooModel:
    """One model checkpoint the abstraction knows about."""

    key: str
    """Registry key, unique."""
    role: ZooRole
    """Pipeline role the model fills."""
    paradigm: ZooParadigm
    """Inference paradigm (docs/design.md §2)."""
    source: ZooSource
    """Where the weights come from."""
    location: str
    """ONNX zip URL, HF model id, or local checkpoint hint."""
    input_size: tuple[int, int]
    """Network input size as ``(width, height)``."""
    skeleton: str | None
    """Skeleton registry name, or ``None`` for detectors/segmenters."""
    status: ZooStatus
    """Whether posekit runs it today."""
    notes: str = ""
    """Constraints worth knowing before picking the model."""


ZOO: dict[str, ZooModel] = {
    model.key: model
    for model in (
        # Detectors.
        ZooModel(
            "yolox-m-humanart", "detector", "detector", "openmmlab-onnx",
            YOLOX_ONNX_ZIP_URLS["yolox-m-humanart"],
            (640, 640), None, "implemented", "mmdeploy NMS stripped at load; GPU torchvision NMS instead.",
        ),
        ZooModel(
            "yolox-x-humanart", "detector", "detector", "openmmlab-onnx",
            YOLOX_ONNX_ZIP_URLS["yolox-x-humanart"],
            (640, 640), None, "implemented", "",
        ),
        ZooModel(
            "yolo12-x", "detector", "detector", "ultralytics",
            "yolo12x.pt", (640, 640), None, "implemented",
            "YoloDetectorConfig: Ultralytics pre/postprocessing per frame, person class, conf 0.5, IoU-0.75 dedup.",
        ),
        ZooModel(
            "rtdetr-v2-r50", "detector", "query-based", "transformers",
            "PekingU/rtdetr_v2_r50vd", (640, 640), None, "implemented",
            "NMS-free; person class read from config.id2label.",
        ),
        ZooModel(
            "rtmdet-nano-hand", "detector", "detector", "openmmlab-onnx",
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f.zip",
            (320, 320), None, "planned", "Hand detector for the rtmlib Hand solution; NMS strip untested on RTMDet topology.",
        ),
        # Top-down 2D pose.
        ZooModel(
            "rtmpose-m-coco17", "pose2d", "top-down", "openmmlab-onnx",
            RTMPOSE_ONNX_ZIP_URLS["rtmpose-m-coco17"],
            (192, 256), "coco_17", "implemented", "body7 checkpoint.",
        ),
        ZooModel(
            "rtmpose-x-coco17", "pose2d", "top-down", "openmmlab-onnx",
            RTMPOSE_ONNX_ZIP_URLS["rtmpose-x-coco17"],
            (288, 384), "coco_17", "implemented", "body7 checkpoint.",
        ),
        ZooModel(
            "rtmw-x-coco133", "pose2d", "top-down", "openmmlab-onnx",
            RTMPOSE_ONNX_ZIP_URLS["rtmw-x-coco133"],
            (192, 256), "coco_133", "implemented", "cocktail14 wholebody checkpoint (DW-distilled).",
        ),
        ZooModel(
            "vitpose-base-coco17", "pose2d", "top-down", "transformers",
            "usyd-community/vitpose-base-simple", (192, 256), "coco_17", "implemented",
            "UDP crops + DARK-UDP decode; dataset_index pins the expert on ViTPose+ checkpoints.",
        ),
        ZooModel(
            "sapiens2-pose-coco133", "pose2d", "full-frame", "local",
            "facebook/sapiens2-pose-* (network: posekit.models.sapiens_net + sapiens2-src)", (768, 1024), "coco_133", "implemented",
            "308-kpt full-frame net projected to coco133; fp32 graph for ORT, bf16-typed graph for TRT (fp16 overflows).",
        ),
        ZooModel(
            "rtmpose-m-hand21", "pose2d", "top-down", "openmmlab-onnx",
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
            (256, 256), "hand_21", "planned", "Pairs with rtmdet-nano-hand for the rtmlib Hand solution.",
        ),
        ZooModel(
            "rtmo-l-coco17", "instance-pose2d", "one-stage", "openmmlab-onnx",
            "https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip",
            (640, 640), "coco_17", "planned", "One full-frame pass, boxes+keypoints jointly; needs GPU NMS port (Phase 4).",
        ),
        # Hands: detector + top-down 3D hand model per stack.
        ZooModel(
            "wilor-yolo-hand", "hand-detector", "detector", "huggingface",
            f"pablovela5620/wilor-nano@{WILOR_REVISION[:8]} pretrained_models/detector.pt", (416, 512), None, "implemented",
            "WilorHandDetectorConfig: Ultralytics YOLO (left/right classes); torch per frame or a static-batch TensorRT engine.",
        ),
        ZooModel(
            "wilor", "hand-pose3d", "top-down", "huggingface",
            f"pablovela5620/wilor-nano@{WILOR_REVISION[:8]} pretrained_models/wilor_final.ckpt", (256, 256), "hand_21", "implemented",
            "WilorHandPoseConfig: ViT-H + RefineNet + MANO (21 joints, 778-vertex mesh) in a virtual pinhole camera; torch fp16 or TensorRT fp16. "
            "Uses the posekit-hands Pixi environment.",
        ),
        ZooModel(
            "rtdetr-hand-v1", "hand-detector", "query-based", "huggingface",
            "nvidia/RT-DETR-Hand-Detector-v1@55572ddc hand_detector.onnx", (640, 640), None, "implemented",
            "EgoHandDetectorConfig: ONNX Runtime or TensorRT; sequence-level left/right identity assignment.",
        ),
        ZooModel(
            "rtdetr-hand-v1-ft", "hand-detector", "query-based", "huggingface",
            f"{RTDETR_HAND_FT_REPO_ID}@{RTDETR_HAND_FT_REVISION[:8]} hand_detector.onnx", (640, 640), None, "implemented",
            "rtdetr-hand-v1 fine-tuned in handtrack on GSI RoboCap-10k + Gen-HumanEgo, with boxes for hands that show at least 5 "
            "keypoints (partial hands). Stock I/O: EgoHandDetectorConfig(hf_detector_repo_id=RTDETR_HAND_FT_REPO_ID, "
            "hf_detector_revision=RTDETR_HAND_FT_REVISION); private repo, needs an HF token that can read it. ONNX Runtime, TensorRT "
            "and fp16_trunk; not FP8 until recalibrated (the stock ranges are refused).",
        ),
        ZooModel(
            "egohand-v1", "hand-pose3d", "top-down", "huggingface",
            "nvidia/EgoHand-v1", (256, 256), "soma_hand_25", "implemented",
            "EgoHandConfig: downloads pablovela5620/egohand, a safetensors copy of these weights. SOMA hand mesh; HAND_21 view via "
            "HandPoses3d.as_hand21(). Needs a CalibratedCamera. Uses the posekit-hands Pixi environment.",
        ),
        ZooModel(
            "rtdetr-hand-v1-fast", "hand-detector", "query-based", "huggingface",
            "nvidia/RT-DETR-Hand-Detector-v1@55572ddc hand_detector.onnx", (640, 640), None, "implemented",
            "fast_egohand_configs() detector: PIL-exact GPU resize and captured batch-one TensorRT inference; FP8 encoder input projections "
            "(egohand-fast) or an FP16 trunk (egohand-fast-bf16). Select the stack name in the hand-detector CLI.",
        ),
        ZooModel(
            "detnet-f", "hand-detector", "detector", "local",
            "handtrack's export_detnet: detnet_pooled.onnx", (160, 120), None, "implemented",
            "DetNetHandDetectorConfig: MEgATrack's two-slot DetNet-F trained in handtrack; at most one left and one right box per frame. "
            "Input built with handtrack's simplecv ops (BT.709 grey, letterbox + 4 x 4 mean in one call); TensorRT engine as a CUDA graph, "
            "box decode on the GPU. INT8 with handtrack's detnet_calibration.rrd (int8_calibration; trtkit Q/DQ). "
            "Select detnet in the hand-detector CLI or hands_bench (--detnet-onnx, --detnet-int8-calibration).",
        ),
        ZooModel(
            "egohand-v1-fast", "hand-pose3d", "top-down", "huggingface",
            "nvidia/EgoHand-v1", (256, 256), "soma_hand_25", "implemented",
            "EgoHandFastConfig: calibrated NVFP4 DINOv3 (first 8 blocks NVFP4, last 24 FP8, five-dataset calibration), FP8 attention, "
            "TensorRT heads, CUDA crops and full SOMA meshes. egohand-fast needs NVFP4 (Blackwell); egohand-fast-bf16 runs the same "
            "executor unquantized on older GPUs. Select the same name in the hand-detector and hand-pose3d CLI.",
        ),
        # Whole-body 3D: any PersonDetector (or a SAM3 segmenter for masks) + a top-down body model.
        ZooModel(
            "sam3d-body-dinov3", "body-pose3d", "top-down", "huggingface",
            f"facebook/sam-3d-body-dinov3@{SAM3D_BODY_REVISION[:8]} model.ckpt", (512, 512), "mhr_70", "implemented",
            "Sam3dBodyConfig: DINOv3 ViT-H+/16 + promptable MHR decoder; full mesh (18,439 vertices), MHR parameters and hands. "
            "mode=full adds a mirrored left-hand and a right-hand pass (3 backbone passes per person); masks and a camera are optional. "
            "Gated checkpoint. Uses the posekit-body Pixi environment.",
        ),
        ZooModel(
            "sam3d-body-dinov3-fast", "body-pose3d", "top-down", "huggingface",
            f"facebook/sam-3d-body-dinov3@{SAM3D_BODY_REVISION[:8]} model.ckpt", (512, 512), "mhr_70", "implemented",
            "Sam3dBodyFastConfig: captured decoder execution with dynamic MHR geometry and the complete body role output. "
            "Select sam3d-body-fast in the body CLI; uses the posekit-body environment and CUDA.",
        ),
        # 3D (Phase 4).
        ZooModel(
            "rtmw3d-l-coco133", "pose3d", "top-down", "local",
            "mmpose projects/rtmpose3d (no official ONNX; posekit exports the raw simcc_x/y/z heads)",
            (192, 256), "coco_133", "planned", "3D SimCC, root-relative z at kpts 11/12; upstream scores ignore z.",
        ),
    )
}


@dataclass(frozen=True, slots=True)
class PosePreset:
    """A named detector + top-down pose pairing (rtmlib solution equivalent)."""

    detector: DetectorConfig
    """Detector stage configuration."""
    pose: Pose2dConfig
    """Pose stage configuration."""
    description: str
    """What the preset is tuned for."""

    def with_backend(self, backend: OnnxOrTrtBackendConfig) -> tuple[YoloxDetectorConfig, RtmPoseConfig]:
        """The preset's detector and pose configs, both on ``backend``.

        Args:
            backend: What runs both models.

        Returns:
            The detector and the pose config.

        Raises:
            TypeError: For a preset whose models do not run from ONNX artifacts (no swappable backend).
        """
        if not (isinstance(self.detector, YoloxDetectorConfig) and isinstance(self.pose, RtmPoseConfig)):
            raise TypeError(f"only the YOLOX + RTMPose presets take a backend, not {type(self.detector).__name__} + {type(self.pose).__name__}")
        return replace(self.detector, backend=backend), replace(self.pose, backend=backend)


PRESETS: dict[str, PosePreset] = {
    "body": PosePreset(
        YoloxDetectorConfig(variant="yolox-m-humanart"),
        RtmPoseConfig(variant="rtmpose-m-coco17"),
        "rtmlib Body(mode='balanced'): YOLOX-m + RTMPose-m body7, COCO-17.",
    ),
    "body-performance": PosePreset(
        YoloxDetectorConfig(variant="yolox-x-humanart"),
        RtmPoseConfig(variant="rtmpose-x-coco17"),
        "rtmlib Body(mode='performance'): YOLOX-x + RTMPose-x body7, COCO-17.",
    ),
    "wholebody": PosePreset(
        YoloxDetectorConfig(variant="yolox-m-humanart"),
        RtmPoseConfig(variant="rtmw-x-coco133"),
        "rtmlib Wholebody: YOLOX-m + RTMW cocktail14, COCO-133 (mv-api's pairing).",
    ),
    "body-nmsfree": PosePreset(
        RtDetrDetectorConfig(),
        VitPoseConfig(),
        "Transformers-sourced pairing: RT-DETRv2 (query-based, NMS-free) + ViTPose-base, COCO-17.",
    ),
    "wholebody-fullframe": PosePreset(
        YoloxDetectorConfig(variant="yolox-m-humanart"),
        SapiensPoseConfig(),
        "Sapiens2 full-frame 308->133 keypoints with YOLOX instancing.",
    ),
}


def preset(name: str) -> PosePreset:
    """Look up a named detector + pose preset.

    Args:
        name: Preset key from :data:`PRESETS`.

    Returns:
        The preset's configs, ready for ``.setup()``.

    Raises:
        KeyError: If the preset name is unknown.
    """
    if name not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}.")
    return PRESETS[name]


__all__ = ("PRESETS", "ZOO", "PosePreset", "ZooModel", "preset")
