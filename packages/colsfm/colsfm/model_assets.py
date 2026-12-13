"""Where the uncommitted model graphs live, and what to run when they are not there.

`colsfm.MODEL_DIR` holds them: `$COLSFM_MODEL_DIR`, else a worktree's gitignored
`data/models/` that already has graphs, else the host-local `~/.cache/colsfm/models/`.
The RaCo graphs are exported, not shipped, and the engines built from them are specific
to one TensorRT version and one GPU architecture. A fresh host therefore has none of it —
and the default run asks for RaCo-ALIKED and the hybrid matcher (guided MNN, FlexGlue
anchors, batched LightGlue+), so "none of it" is the first thing a fresh host hits.

The pipeline **stops** there rather than falling back to `pycolmap`. A silent
fallback would be the one failure mode worth avoiding: every number a run reports —
keypoints, matches, reprojection, ATE — moves with the extractor, so a run that
quietly changed backend would be a different experiment wearing the same name. The
message names both ways out: build the graphs, or ask for the ablation.

The path constants live here rather than beside the code that runs them because
naming a file has no business importing TensorRT: `colsfm.features_raco` and
`colsfm.matching_trt` both pull in `colsfm.tensorrt_runtime`, which imports
`tensorrt` and `cuda.bindings` at module scope, and `colsfm.run_config` has to be
able to check for a missing graph without any of that.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from colsfm import MODEL_DIR, MODEL_DIR_ENV
from colsfm.features import FeatureBackend
from colsfm.inference import InferenceRuntime
from colsfm.matching import FLEXGLUE_FP8_COMMAND, FLEXGLUE_MODEL_DIR, FLEXGLUE_MODEL_FILES, FlexGlueOptions, MatchingBackend, gpu_has_fp8

RACO_ONNX_PATH: Final[Path] = MODEL_DIR / "raco-aliked-b1-16.onnx"
"""The batch-dynamic RaCo-ALIKED graph; its engine is cached beside it.

Not committed (8.9 MB of weights; `colsfm.MODEL_DIR`). Produce it with
`pixi run -e colsfm colsfm-raco-export`."""

RACO_DYNAMIC_ONNX_PATH: Final[Path] = MODEL_DIR / "raco-aliked-dyn.onnx"
"""The batch- **and** shape-dynamic RaCo-ALIKED graph; its engine is cached beside it.

Also not committed. Produce it with
`pixi run -e colsfm colsfm-raco-export`.

In `required_raco_graphs` only for ONNX Runtime: on TensorRT it is only reached by an
image whose size group the fixed-shape engine does not cover
(`colsfm.features_raco.select_raco_engine`), which Galileo, at the profile maximum,
never is, and a dataset that does need it says so at the engine build, by name. ONNX
Runtime builds nothing, so it asks up front."""

RACO_LIGHTGLUE_ONNX_PATH: Final[Path] = MODEL_DIR / "raco" / "aliked_lightglue" / "lightglue_aliked.onnx"
"""The RaCo-trained LightGlue+ graph; its engine is cached beside it.

Not committed either. Produce it with `pixi run -e colsfm colsfm-raco-export`, which writes
both this and the batch-1 extractor under `MODEL_DIR/raco/aliked_lightglue/`."""

RACO_BATCHED_LIGHTGLUE_TOP_K: Final[int] = 512
"""Fixed top-K keypoint count exported in `RACO_BATCHED_LIGHTGLUE_ONNX_PATH` for the hybrid matcher."""

RACO_BATCHED_LIGHTGLUE_ONNX_PATH: Final[Path] = MODEL_DIR / f"raco-lightglue-batched-fp16-v1-k{RACO_BATCHED_LIGHTGLUE_TOP_K}.onnx"
"""The fixed top-K batched FP16 LightGlue+ graph used by the default `hybrid` matcher.

Not committed. Produce it with `pixi run -e colsfm colsfm-raco-export`."""

RACO_EXPORT_COMMANDS: Final[tuple[str, ...]] = (
    "pixi run -e colsfm colsfm-raco-export",
    "pixi run -e colsfm colsfm-download-flexglue",
    FLEXGLUE_FP8_COMMAND,
)
"""The commands that produce every graph `required_raco_graphs` asks for: the RaCo export, the FlexGlue download and
the FlexGlue FP8 calibration."""

PYCOLMAP_ABLATION_FLAGS: Final[str] = "--features-backend pycolmap --matching-backend pycolmap"
"""The ablation that needs no graph of ours: COLMAP's own ALIKED and LightGlue (other models than RaCo's), downloaded by
COLMAP. Without TensorRT, the product's models run on `--inference-runtime onnxruntime`."""


def required_raco_graphs(
    features_backend: FeatureBackend, matching_backend: MatchingBackend, inference_runtime: InferenceRuntime
) -> tuple[Path, ...]:
    """The RaCo graphs one pair of backend choices cannot run without.

    Args:
        features_backend: `--features-backend`.
        matching_backend: `--matching-backend`.
        inference_runtime: `--inference-runtime`. ONNX Runtime builds no engine, so it needs the shape-dynamic RaCo graph
            up front (`RACO_DYNAMIC_ONNX_PATH`); it runs FlexGlue's fp32 matcher, so it needs no FP8 graph.

    Returns:
        The graphs, in stage order; empty unless a `raco` backend was asked for.
    """
    graphs: list[Path] = []
    if features_backend == "raco":
        graphs.extend((RACO_ONNX_PATH,) if inference_runtime == "tensorrt" else (RACO_ONNX_PATH, RACO_DYNAMIC_ONNX_PATH))
    if matching_backend == "raco":
        graphs.append(RACO_LIGHTGLUE_ONNX_PATH)
    if matching_backend in ("flexglue", "flexglue_ort", "hybrid"):
        graphs.extend(FLEXGLUE_MODEL_DIR / name for name in FLEXGLUE_MODEL_FILES.values())
    if matching_backend == "hybrid":
        graphs.append(RACO_BATCHED_LIGHTGLUE_ONNX_PATH)
    if (
        matching_backend in ("flexglue", "hybrid") and inference_runtime == "tensorrt" and gpu_has_fp8()
    ):  # below sm_89 the matcher runs its prepared graph, no FP8 file
        graphs.append(FLEXGLUE_MODEL_DIR / FlexGlueOptions().fp8_file())  # a run keeps FlexGlue's default thresholds
    return tuple(graphs)


def missing_raco_graphs_message(missing: Sequence[Path]) -> str:
    """What a run says when the default backend's graphs are not in this checkout.

    Args:
        missing: The graphs `required_raco_graphs` named and the disk does not have.

    Returns:
        One message naming the files, the export that produces them, and the
        ablation that needs none of them.
    """
    files: str = "\n".join(f"  {path}" for path in missing)
    exports: str = "\n".join(f"  {command}" for command in RACO_EXPORT_COMMANDS)
    return (
        "[colsfm] the default feature and matching backends are RaCo-ALIKED and hybrid (FlexGlue + batched LightGlue+), "
        f"and the model directory {MODEL_DIR} is missing:\n{files}\n"
        f"Create them (they are not committed; ${MODEL_DIR_ENV} points at another directory):\n{exports}\n"
        "With the graphs but no TensorRT, `--inference-runtime onnxruntime --matching-backend flexglue` runs on the CPU.\n"
        f"Or run COLMAP's own ALIKED and LightGlue (other models), which need no graph of ours: {PYCOLMAP_ABLATION_FLAGS}"
    )


def check_raco_graphs(features_backend: FeatureBackend, matching_backend: MatchingBackend, inference_runtime: InferenceRuntime) -> None:
    """Stop a run whose backends need a graph this checkout does not have.

    Called from `colsfm.run_config.resolve_run`, i.e. before the workspace exists,
    so a fresh clone pays nothing to find out.

    Args:
        features_backend: `--features-backend`.
        matching_backend: `--matching-backend`.
        inference_runtime: `--inference-runtime`.

    Raises:
        FileNotFoundError: When a required graph is missing, with the export command
            and the ablation named.
    """
    missing: tuple[Path, ...] = tuple(
        path for path in required_raco_graphs(features_backend, matching_backend, inference_runtime) if not path.is_file()
    )
    if missing:
        raise FileNotFoundError(missing_raco_graphs_message(missing))
