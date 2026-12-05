"""NVIDIA's EgoHand RT-DETR hand detector as a trainable transformers ``RTDetrV2ForObjectDetection``, and back to ONNX.

NVIDIA ships the detector only as ``hand_detector.onnx`` (nvidia/RT-DETR-Hand-Detector-v1): RT-DETRv2 R18-vd, 640 x 640,
3 classes (0 unused, 1 left hand, 2 right hand, anatomical to the wearer), 300 queries, 3 decoder layers, postprocess baked
in (sigmoid, top-300 over queries x classes, boxes scaled to the original size). ``build_egohand_rtdetr`` reads those
weights into the transformers architecture of ``PekingU/rtdetr_v2_r18vd``.

How the ONNX weights land in the module (the export folded what training needs back out):
- Every BatchNorm was folded into its convolution. The folded kernel goes into the conv, the folded bias into the
  BatchNorm's ``bias`` with ``weight`` 1, ``running_mean`` 0 and ``running_var`` 1 - eps, so the BatchNorm is the identity
  plus that bias. The original running statistics are gone; ``freeze_batch_norm_statistics`` keeps every BatchNorm on its
  running statistics in training too (affine weight and bias stay trainable), otherwise batch statistics would rescale
  every folded activation.
- The encoder's RepVGG blocks were fused into one 3 x 3 conv. It goes into the block's ``conv1`` (3 x 3 branch); the
  1 x 1 branch ``conv2`` gets zero weights, so it adds nothing until training moves it.
- Not in the graph, because inference never runs them: ``denoising_class_embed`` (training-only denoising queries) keeps
  its random initialisation, and the auxiliary score heads ``decoder.class_embed.0/1`` start as copies of the final head
  ``class_embed.2``.
"""

import copy
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import torch
from huggingface_hub import hf_hub_download
from jaxtyping import Bool, Float, Float32, Int64
from numpy import ndarray
from onnx import numpy_helper
from torch import Tensor, nn
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

STOCK_REPO_ID: str = "nvidia/RT-DETR-Hand-Detector-v1"
"""Hugging Face repo holding hand_detector.onnx (posekit's ``EgoHandDetectorConfig`` default)."""
STOCK_REVISION: str = "55572ddc93a5916c3e486811dc6e62bb2b7bdb9d"
"""Pinned commit of that repo, the same one posekit pins."""
COCO_REPO_ID: str = "PekingU/rtdetr_v2_r18vd"
"""transformers port of upstream RT-DETRv2 R18-vd: the architecture config."""
COCO_REVISION: str = "5650961749fa93567c0d46fc7f43ea4f9e914107"
"""Pinned commit of that repo."""
LEFT: int = 1
RIGHT: int = 2
"""The stock class ids of the wearer's anatomical left and right hand (class 0 is unused); a hand slot's class is slot + 1."""
ID2LABEL: dict[int, str] = {0: "unused", LEFT: "left_hand", RIGHT: "right_hand"}
INPUT_SIZE: int = 640
"""Square network input; frames are resized bilinearly to it without a letterbox."""
EGOHAND_INPUT_NAMES: tuple[str, str] = ("images", "orig_target_sizes")
EGOHAND_OUTPUT_NAMES: tuple[str, str, str] = ("labels", "boxes", "scores")

# Upstream RT-DETR module path (from ONNX node names) -> transformers prefix, and the conv / norm suffixes of that module.
_CONV_RULES: tuple[tuple[str, str, str, str], ...] = (
    (r"backbone\.conv1\.conv1_(\d)\.conv", "model.backbone.model.embedder.embedder.{stem}", ".convolution", ".normalization"),
    (r"backbone\.res_layers\.(\d)\.blocks\.(\d)\.branch2a\.conv", "model.backbone.model.encoder.stages.{0}.layers.{1}.layer.0", ".convolution", ".normalization"),
    (r"backbone\.res_layers\.(\d)\.blocks\.(\d)\.branch2b\.conv", "model.backbone.model.encoder.stages.{0}.layers.{1}.layer.1", ".convolution", ".normalization"),
    (r"backbone\.res_layers\.(0)\.blocks\.(0)\.short\.conv", "model.backbone.model.encoder.stages.{0}.layers.{1}.shortcut", ".convolution", ".normalization"),
    (r"backbone\.res_layers\.(\d)\.blocks\.(0)\.short\.conv\.conv", "model.backbone.model.encoder.stages.{0}.layers.{1}.shortcut.1", ".convolution", ".normalization"),
    (r"encoder\.input_proj\.(\d)\.conv", "model.encoder_input_proj.{0}", ".0", ".1"),
    (r"decoder\.input_proj\.(\d)\.conv", "model.decoder_input_proj.{0}", ".0", ".1"),
    (r"encoder\.(lateral_convs|downsample_convs)\.(\d)\.conv", "model.encoder.{0}.{1}", ".conv", ".norm"),
    (r"encoder\.(fpn_blocks|pan_blocks)\.(\d)\.(conv[123])\.conv", "model.encoder.{0}.{1}.{2}", ".conv", ".norm"),
    (r"encoder\.(fpn_blocks|pan_blocks)\.(\d)\.bottlenecks\.bottlenecks\.(\d)\.conv", "model.encoder.{0}.{1}.bottlenecks.{2}.conv1", ".conv", ".norm"),
)
_ATTENTION_OPS: dict[str, str] = {"MatMul": "q_proj", "MatMul_1": "k_proj", "MatMul_2": "v_proj", "Gemm": "o_proj"}
"""nn.MultiheadAttention exports q, k, v as three MatMuls in that order and the output projection as a Gemm."""
_LINEAR_RULES: tuple[tuple[str, str], ...] = (
    (r"encoder\.encoder\.0\.layers\.0\.self_attn", "model.encoder.aifi.0.layers.0.self_attn.{op}"),
    (r"encoder\.encoder\.0\.layers\.0\.linear([12])", "model.encoder.aifi.0.layers.0.mlp.fc{0}"),
    (r"decoder\.decoder\.layers\.(\d)\.self_attn", "model.decoder.layers.{0}.self_attn.{op}"),
    (r"decoder\.decoder\.layers\.(\d)\.cross_attn\.(\w+)", "model.decoder.layers.{0}.encoder_attn.{1}"),
    (r"decoder\.decoder\.layers\.(\d)\.linear([12])", "model.decoder.layers.{0}.mlp.fc{1}"),
    (r"decoder\.enc_output\.proj", "model.enc_output.0"),
    (r"decoder\.(enc_score_head|enc_bbox_head\.layers\.\d)", "model.{0}"),
    (r"decoder\.decoder\.query_pos_head\.layers\.(\d)", "model.decoder.query_pos_head.layers.{0}"),
    (r"decoder\.decoder\.dec_bbox_head\.(\d)\.layers\.(\d)", "model.decoder.bbox_embed.{0}.layers.{1}"),
    (r"decoder\.decoder\.dec_score_head\.(\d)", "model.decoder.class_embed.{0}"),
)
_LAYER_NORM_RULES: tuple[tuple[str, str], ...] = (
    (r"model\.encoder\.encoder\.0\.layers\.0\.norm1\.(weight|bias)", "model.encoder.aifi.0.layers.0.self_attn_layer_norm.{0}"),
    (r"model\.encoder\.encoder\.0\.layers\.0\.norm2\.(weight|bias)", "model.encoder.aifi.0.layers.0.final_layer_norm.{0}"),
    (r"model\.decoder\.decoder\.layers\.(\d)\.norm1\.(weight|bias)", "model.decoder.layers.{0}.self_attn_layer_norm.{1}"),
    (r"model\.decoder\.decoder\.layers\.(\d)\.norm2\.(weight|bias)", "model.decoder.layers.{0}.encoder_attn_layer_norm.{1}"),
    (r"model\.decoder\.decoder\.layers\.(\d)\.norm3\.(weight|bias)", "model.decoder.layers.{0}.final_layer_norm.{1}"),
    (r"model\.decoder\.enc_output\.norm\.(weight|bias)", "model.enc_output.1.{0}"),
)
_GRAPH_CONSTANTS: tuple[str, ...] = ("model.decoder.anchors", "onnx::Mul_2582", "onnx::Mul_2635")
"""Initializers transformers computes itself: anchors (1, 8400, 4), their valid mask, and n_points_scale; checked, not copied. The
``onnx::Mul_*`` names are autogenerated in the graph pinned by ``STOCK_REVISION``; another revision fails the unmapped-initializer check."""


@dataclass(frozen=True, slots=True)
class OnnxWeights:
    """The stock graph's weights under transformers names, and what the graph did not carry."""

    state: dict[str, Tensor]
    """transformers state-dict key -> tensor, every key the graph determines (folded BatchNorms included)."""
    anchors: Float32[ndarray, "1 8400 4"]
    """The graph's baked anchor logits (inverse sigmoid of cxcywh), for comparison with the ones transformers generates."""
    n_points_scale: Float32[ndarray, "12"]
    """The graph's baked deformable-attention point scale."""


def stock_detector_onnx() -> Path:
    """The pinned stock ``hand_detector.onnx`` from the Hugging Face cache (downloaded once)."""
    return Path(hf_hub_download(repo_id=STOCK_REPO_ID, filename="hand_detector.onnx", revision=STOCK_REVISION))


def egohand_rtdetr_config() -> RTDetrV2Config:
    """``PekingU/rtdetr_v2_r18vd``'s architecture with the stock 3-class label map; backbone BatchNorms left as modules."""
    return RTDetrV2Config.from_pretrained(
        COCO_REPO_ID, revision=COCO_REVISION, id2label=ID2LABEL, label2id={name: index for index, name in ID2LABEL.items()},
        freeze_backbone_batch_norms=False, anchor_image_size=[INPUT_SIZE, INPUT_SIZE],
    )


def _format(template: str, groups: tuple[str, ...], **extra: str) -> str:
    stem: dict[str, str] = {"stem": str(int(groups[0]) - 1)} if "{stem}" in template else {}
    return template.format(*groups, **stem, **extra)


def read_onnx_weights(path: Path, eps: float = 1e-5) -> OnnxWeights:
    """Every weight of the stock graph, under the transformers key it belongs to (see the module docstring for the scheme).

    Weights are found by the ONNX node names, which carry upstream's module paths (``/model/encoder/input_proj.0/conv/Conv``).
    Raises if an initializer is left unmapped, so a different graph cannot load silently half-mapped.
    """
    graph: onnx.GraphProto = onnx.load(str(path)).graph
    inits: dict[str, ndarray] = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    state: dict[str, Tensor] = {}
    used: set[str] = set(_GRAPH_CONSTANTS)

    def put(key: str, value: ndarray, source: str) -> None:
        tensor: Tensor = torch.from_numpy(np.array(value, dtype=np.float32, order="C"))
        if key in state:  # query_pos_head runs once per decoder layer on the same initializer
            if not torch.equal(state[key], tensor):
                raise ValueError(f"{path}: {key} maps to two different initializers")
            return
        state[key] = tensor
        used.add(source)

    for node in graph.node:
        weights: list[str] = [name for name in node.input if name in inits]
        if node.op_type not in ("Conv", "MatMul", "Gemm") or not weights:
            continue
        module_path, op = node.name.removeprefix("/model/").rsplit("/", 1)
        module_path = re.sub(r"_\d+$", "", module_path).replace("/", ".")
        if node.op_type == "Conv":
            rule = next(((p, t, c, n) for p, t, c, n in _CONV_RULES if re.fullmatch(p, module_path)), None)
            if rule is None:
                raise ValueError(f"{path}: no transformers module for conv {node.name}")
            pattern, template, conv, norm = rule
            prefix: str = _format(template, re.fullmatch(pattern, module_path).groups())  # type: ignore[union-attr]
            kernel: ndarray = inits[node.input[1]]
            put(f"{prefix}{conv}.weight", kernel, node.input[1])
            put(f"{prefix}{norm}.bias", inits[node.input[2]], node.input[2])
            channels: int = kernel.shape[0]
            put(f"{prefix}{norm}.weight", np.ones(channels, np.float32), node.input[2])
            put(f"{prefix}{norm}.running_mean", np.zeros(channels, np.float32), node.input[2])
            put(f"{prefix}{norm}.running_var", np.full(channels, 1.0 - eps, np.float32), node.input[2])
            if ".bottlenecks." in prefix:  # fused RepVGG: the 1 x 1 branch starts at zero
                branch: str = prefix.removesuffix(".conv1") + ".conv2"
                put(f"{branch}.conv.weight", np.zeros((channels, kernel.shape[1], 1, 1), np.float32), node.input[1])
                put(f"{branch}.norm.weight", np.ones(channels, np.float32), node.input[1])
                put(f"{branch}.norm.bias", np.zeros(channels, np.float32), node.input[1])
                put(f"{branch}.norm.running_mean", np.zeros(channels, np.float32), node.input[1])
                put(f"{branch}.norm.running_var", np.full(channels, 1.0 - eps, np.float32), node.input[1])
            continue
        rule_linear = next(((p, t) for p, t in _LINEAR_RULES if re.fullmatch(p, module_path)), None)
        if rule_linear is None:
            raise ValueError(f"{path}: no transformers module for {node.op_type} {node.name}")
        pattern, template = rule_linear
        key: str = _format(template, re.fullmatch(pattern, module_path).groups(), op=_ATTENTION_OPS.get(op, ""))  # type: ignore[union-attr]
        if node.op_type == "Gemm":  # transB=1: the weight is already (out, in)
            put(f"{key}.weight", inits[node.input[1]], node.input[1])
            put(f"{key}.bias", inits[node.input[2]], node.input[2])
            continue
        put(f"{key}.weight", inits[node.input[1]].T, node.input[1])
        bias: list[str] = [name for add in consumers[node.output[0]] if add.op_type == "Add" for name in add.input if name in inits]
        if len(bias) != 1:
            raise ValueError(f"{path}: {node.name} has {len(bias)} bias initializers")
        put(f"{key}.bias", inits[bias[0]], bias[0])
    for name, value in inits.items():
        rule_norm = next(((p, t) for p, t in _LAYER_NORM_RULES if re.fullmatch(p, name)), None)
        if rule_norm is not None:
            put(_format(rule_norm[1], re.fullmatch(rule_norm[0], name).groups()), value, name)  # type: ignore[union-attr]
    unmapped: list[str] = sorted(set(inits) - used)
    if unmapped:
        raise ValueError(f"{path}: initializers without a transformers parameter: {unmapped}")
    return OnnxWeights(state=state, anchors=inits["model.decoder.anchors"], n_points_scale=inits["onnx::Mul_2635"].reshape(-1))


class FrozenStatisticsBatchNorm2d(nn.BatchNorm2d):
    """A BatchNorm2d that normalises with its running statistics in train mode too; weight and bias stay trainable."""

    def forward(self, input: Float[Tensor, "b c h w"]) -> Float[Tensor, "b c h w"]:
        """Any float precision: under autocast the trunk hands it BF16."""
        # An affine map, not F.batch_norm(training=False): same math, but its backward is two elementwise kernels instead of
        # native_batch_norm_backward (18 ms of a 153 ms batch-32 BF16 step on the 5090).
        scale: Tensor = self.weight * torch.rsqrt(self.running_var + self.eps)  # type: ignore[operator]
        shift: Tensor = self.bias - self.running_mean * scale  # type: ignore[operator]
        return input * scale[None, :, None, None].to(input.dtype) + shift[None, :, None, None].to(input.dtype)


def freeze_batch_norm_statistics(model: nn.Module) -> None:
    """Turn every BatchNorm2d of ``model`` into a ``FrozenStatisticsBatchNorm2d`` (in place, same parameters and buffers).

    Needed for the stock weights, whose BatchNorms are folded identities (module docstring): batch statistics would
    renormalise every folded activation, and the original statistics are gone.
    """
    for module in model.modules():
        if type(module) is nn.BatchNorm2d:
            module.__class__ = FrozenStatisticsBatchNorm2d


def build_egohand_rtdetr(onnx_path: Path | None = None) -> RTDetrV2ForObjectDetection:
    """The stock EgoHand detector from ``onnx_path`` (default: the pinned download) as RT-DETRv2 R18-vd with 3 classes, in eval
    mode, BatchNorm statistics frozen (``freeze_batch_norm_statistics``)."""
    config: RTDetrV2Config = egohand_rtdetr_config()
    weights: OnnxWeights = read_onnx_weights(onnx_path if onnx_path is not None else stock_detector_onnx(), eps=config.batch_norm_eps)
    model: RTDetrV2ForObjectDetection = RTDetrV2ForObjectDetection(config)
    state: dict[str, Tensor] = dict(weights.state)
    for layer in range(config.decoder_layers):
        state[f"model.decoder.layers.{layer}.encoder_attn.n_points_scale"] = torch.from_numpy(weights.n_points_scale.copy())
    for aux in (0, 1):  # auxiliary heads, absent from the inference graph
        state[f"model.decoder.class_embed.{aux}.weight"] = state["model.decoder.class_embed.2.weight"].clone()
        state[f"model.decoder.class_embed.{aux}.bias"] = state["model.decoder.class_embed.2.bias"].clone()
    missing, unexpected = model.load_state_dict(state, strict=False)
    uncovered: set[str] = {key for key in missing if not key.endswith("num_batches_tracked")} - {"model.denoising_class_embed.weight"}
    # The heads are tied: the top-level class_embed / bbox_embed are the decoder's modules under a second name.
    uncovered = {key for key in uncovered if not re.match(r"(class_embed|bbox_embed)\.", key)}
    if uncovered or unexpected:
        raise ValueError(f"stock weights do not cover the model: missing {sorted(uncovered)}, unexpected {sorted(unexpected)}")
    # Eval-mode anchors (training regenerates them): the graph's baked values, which differ from transformers' by up to
    # 7e-4 in logit space near the image border, enough to move final logits by 6e-3.
    valid: Tensor = model.model.valid_mask
    model.model.anchors = torch.where(valid, torch.from_numpy(weights.anchors.copy()), torch.finfo(torch.float32).max)
    freeze_batch_norm_statistics(model)
    return model.eval()


def postprocess(
    logits: Float32[Tensor, "b q c"], pred_boxes: Float32[Tensor, "b q 4"], orig_target_sizes: Int64[Tensor, "b 2"]
) -> tuple[Int64[Tensor, "b q"], Float32[Tensor, "b q 4"], Float32[Tensor, "b q"]]:
    """The stock graph's postprocess: sigmoid, top-``q`` over queries x classes, cxcywh -> xyxy in original pixels (w, h)."""
    # Shapes stay unannotated: under ONNX tracing they are tensors.
    num_queries, num_classes = logits.shape[1], logits.shape[2]
    scores, index = torch.topk(torch.sigmoid(logits).flatten(1), num_queries, dim=-1)
    labels: Int64[Tensor, "b q"] = index % num_classes
    query: Int64[Tensor, "b q"] = index // num_classes
    center, size = pred_boxes[..., :2], pred_boxes[..., 2:]
    xyxy: Float32[Tensor, "b q 4"] = torch.cat((center - size / 2, center + size / 2), dim=-1) * orig_target_sizes.repeat(1, 2)[:, None, :].float()
    boxes: Float32[Tensor, "b q 4"] = torch.gather(xyxy, 1, query[..., None].expand(-1, -1, 4))
    return labels, boxes, scores


class EgoHandDetectorGraph(nn.Module):
    """The model behind the stock ONNX I/O: (images, orig_target_sizes) -> (labels, boxes, scores)."""

    def __init__(self, model: RTDetrV2ForObjectDetection) -> None:
        super().__init__()
        self.model: RTDetrV2ForObjectDetection = model

    def forward(
        self, images: Float32[Tensor, "b 3 640 640"], orig_target_sizes: Int64[Tensor, "b 2"]
    ) -> tuple[Int64[Tensor, "b q"], Float32[Tensor, "b q 4"], Float32[Tensor, "b q"]]:
        output = self.model(pixel_values=images)
        return postprocess(output.logits, output.pred_boxes, orig_target_sizes)


class FixedPositionEmbedding(nn.Module):
    """The AIFI sine position embedding for one fixed feature map, stored as a buffer (an initializer once exported)."""

    def __init__(self, table: Float32[Tensor, "1 hw c"]) -> None:
        super().__init__()
        self.table: Tensor
        self.register_buffer("table", table)

    def forward(self, width: int | Tensor, height: int | Tensor, device: torch.device, dtype: torch.dtype) -> Tensor:
        """The table in ``dtype``; ``width`` and ``height`` arrive as tensors under ONNX tracing."""
        del width, height, device  # fixed by construction: the 640 x 640 input's feature map
        return self.table.to(dtype)


def bake_position_embedding(model: RTDetrV2ForObjectDetection) -> None:
    """Replace each AIFI layer's computed position embedding by its table for the 640 x 640 input (in place, same values).

    transformers computes the embedding from the feature map's shape; exported, that float subgraph sits inside the convolutional
    trunk and breaks trtkit's ``fp16_trunk`` rewrite (posekit ``fp16_trunk=True``, the ``egohand-fast-bf16`` stack: TensorRT refuses a
    Half + Float Add in the AIFI attention). The stock graph has it baked as a constant too.
    """
    for level, aifi in zip(model.config.encode_proj_layers, model.model.encoder.aifi, strict=True):
        side: int = INPUT_SIZE // model.config.feat_strides[level]
        table: Float32[Tensor, "1 hw c"] = aifi.position_embedding(width=side, height=side, device=torch.device("cpu"), dtype=torch.float32)
        aifi.position_embedding = FixedPositionEmbedding(table)


def export_egohand_onnx(model: RTDetrV2ForObjectDetection, path: Path, opset: int = 16) -> Path:
    """Write ``model`` as an ONNX with the stock detector's I/O names, dtypes and dynamic batch, on the CPU in FP32.

    The model is copied, so the caller's (training) module keeps its device, mode and computed position embedding; the copy gets
    ``bake_position_embedding``, so every export also builds through posekit's ``fp16_trunk`` TensorRT path.
    """
    exported: RTDetrV2ForObjectDetection = copy.deepcopy(model).float().cpu().eval()
    bake_position_embedding(exported)
    graph: EgoHandDetectorGraph = EgoHandDetectorGraph(exported).eval()
    images: Float32[Tensor, "2 3 640 640"] = torch.rand(2, 3, INPUT_SIZE, INPUT_SIZE)
    sizes: Int64[Tensor, "2 2"] = torch.tensor([[1280, 720], [640, 480]], dtype=torch.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            graph, (images, sizes), str(path), input_names=list(EGOHAND_INPUT_NAMES), output_names=list(EGOHAND_OUTPUT_NAMES),
            dynamic_axes={name: {0: "N"} for name in (*EGOHAND_INPUT_NAMES, *EGOHAND_OUTPUT_NAMES)}, opset_version=opset, dynamo=False,
        )
    return path


def detection_loss(
    model: RTDetrV2ForObjectDetection, pixel_values: Float32[Tensor, "b 3 h w"], targets: Float32[Tensor, "b 2 4"]
) -> tuple[Tensor, dict[str, Tensor]]:
    """RT-DETRv2's training loss (VFL + L1 + GIoU, auxiliary decoder and encoder losses, denoising losses), as upstream.

    ``RTDetrV2ForObjectDetection(pixel_values, labels=...)`` in transformers 5.17 passes the last layer's logits and boxes
    to the loss *with* the denoising queries in front (``logits`` is ``[b, num_denoising + num_queries, c]`` in training),
    so its main Hungarian match and VFL run over the noised ground-truth queries too. Upstream RT-DETR splits them off
    first; so does this function: it runs the same model and loss and slices the last ``num_queries`` queries.
    ``targets``: per image the normalised cxcywh box of each hand slot (class = slot + 1), NaN where the hand is not a target; they
    become transformers' per-image label dicts here, the one place those exist.
    """
    present: Bool[Tensor, "b 2"] = torch.isfinite(targets).all(-1)
    classes: Int64[Tensor, "2"] = torch.tensor([LEFT, RIGHT], device=targets.device)
    labels: list[dict[str, Tensor]] = [{"class_labels": classes[mask], "boxes": boxes[mask]} for boxes, mask in zip(targets, present, strict=True)]
    outputs = model.model(pixel_values=pixel_values, labels=labels)
    outputs_class: Tensor = outputs.intermediate_logits
    outputs_coord: Tensor = outputs.intermediate_reference_points
    queries: int = model.config.num_queries
    loss, loss_dict, _ = model.loss_function(
        outputs_class[:, -1, -queries:], labels, pixel_values.device, outputs_coord[:, -1, -queries:], model.config, outputs_class, outputs_coord,
        enc_topk_logits=outputs.enc_topk_logits, enc_topk_bboxes=outputs.enc_topk_bboxes,
        denoising_meta_values=outputs.denoising_meta_values if model.training else None,
    )
    return loss, loss_dict
