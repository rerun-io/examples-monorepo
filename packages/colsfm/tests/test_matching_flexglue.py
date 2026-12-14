"""FlexGlue: parity with COLMAP's own FlexGlue, and the graph pre-flight."""

from __future__ import annotations

import shutil
from pathlib import Path

import pycolmap
import pytest

from colsfm import model_assets
from colsfm.database import ImagePair, create_database, raw_match_counts
from colsfm.features import FeatureOptions, extract_features
from colsfm.frames_meta import FramesMeta
from colsfm.matching import FLEXGLUE_MODEL_FILES, FlexGlueOptions, MatchingOptions, gpu_has_fp8, match_pairs
from colsfm.model_assets import required_raco_graphs
from colsfm.pairs import select_pairs, write_pair_list

COLMAP_PARITY_MATCH_DIFFERENCE: float = 0.03
"""Largest summed per-pair |ours - COLMAP| raw-match difference, as a share of COLMAP's total (both on ONNX Runtime's CPU)."""


@pytest.mark.integration
def test_flexglue_matches_what_colmaps_flexglue_matches(galileo_input: FramesMeta, galileo_input_dir: Path, tmp_path: Path) -> None:
    """Our FlexGlue pre/post code against COLMAP's C++ FlexGlue (`pycolmap.match_image_pairs`) on one Galileo rig frame.

    Both run the same fp32 graphs on ONNX Runtime's CPU provider, so what differs is only the code around them.
    COLMAP's GPU provider is not used: it hangs on GB10.
    """
    graphs: list[Path] = [*required_raco_graphs("raco", "flexglue", "onnxruntime")]
    if not all(path.is_file() for path in graphs):
        pytest.skip("needs the RaCo and FlexGlue graphs")
    subset: FramesMeta = galileo_input.filtered(list(galileo_input.rig_frames()[0].keyframe_ids))
    pairs: list[ImagePair] = select_pairs(subset, connected_keyframe_num=1)
    names: list[str] = [keyframe.image_name for keyframe in subset.keyframes]
    ours, colmap = tmp_path / "ours.db", tmp_path / "colmap.db"
    create_database(ours, subset)
    extract_features(ours, galileo_input_dir, names, FeatureOptions(backend="raco", inference_runtime="onnxruntime"))
    shutil.copyfile(ours, colmap)
    match_pairs(ours, pairs, MatchingOptions(backend="flexglue", inference_runtime="onnxruntime", image_dir=galileo_input_dir))

    reference = MatchingOptions()
    options = pycolmap.FeatureMatchingOptions()
    options.type = pycolmap.FeatureMatcherType.FLEXGLUE
    options.use_gpu = False
    options.flexglue.image_path = str(galileo_input_dir)
    options.flexglue.min_covisibility = reference.flexglue_min_covisibility
    for field_name, file_name in FLEXGLUE_MODEL_FILES.items():
        setattr(options.flexglue, field_name, str(reference.flexglue_model_dir / file_name))
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = tmp_path / "pairs.txt"
    write_pair_list(pairing.match_list_path, pairs, colmap)
    options.skip_geometric_verification = True
    pycolmap.match_image_pairs(colmap, matching_options=options, pairing_options=pairing, device=pycolmap.Device.cpu)

    expected: dict[ImagePair, int] = raw_match_counts(colmap, pairs)
    found: dict[ImagePair, int] = raw_match_counts(ours, pairs)
    difference: int = sum(abs(found.get(pair, 0) - expected.get(pair, 0)) for pair in pairs)
    print(f"[flexglue parity] raw matches: COLMAP {sum(expected.values())}, ours {sum(found.values())}, summed |difference| {difference}")
    assert sum(expected.values()) > 0
    assert difference <= COLMAP_PARITY_MATCH_DIFFERENCE * sum(expected.values())


def test_a_flexglue_run_requires_its_three_graphs_and_the_fp8_matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pre-flight names the FlexGlue graphs and the calibrated FP8 matcher (TensorRT backend on an FP8 GPU only),
    next to the RaCo extractor; ONNX Runtime runs the fp32 matcher and needs no FP8 graph."""
    monkeypatch.setattr(model_assets, "gpu_has_fp8", lambda: True)
    names = [path.name for path in required_raco_graphs("raco", "flexglue", "tensorrt")]
    assert names[1:] == [*FLEXGLUE_MODEL_FILES.values(), FlexGlueOptions().fp8_file()]
    assert FlexGlueOptions().fp8_file() not in [path.name for path in required_raco_graphs("raco", "flexglue", "onnxruntime")]


def test_a_hybrid_run_requires_flexglue_batched_lightglue_and_fp8_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default hybrid matcher registers FlexGlue and the fixed top-K batched LightGlue+ graph up front."""
    monkeypatch.setattr(model_assets, "gpu_has_fp8", lambda: True)
    names = [path.name for path in required_raco_graphs("raco", "hybrid", "tensorrt")]
    assert names[1:] == [
        *FLEXGLUE_MODEL_FILES.values(),
        model_assets.RACO_BATCHED_LIGHTGLUE_ONNX_PATH.name,
        FlexGlueOptions().fp8_file(),
    ]
    monkeypatch.setattr(model_assets, "gpu_has_fp8", lambda: False)
    names_no_fp8 = [path.name for path in required_raco_graphs("raco", "hybrid", "tensorrt")]
    assert names_no_fp8[1:] == [*FLEXGLUE_MODEL_FILES.values(), model_assets.RACO_BATCHED_LIGHTGLUE_ONNX_PATH.name]


def test_a_gpu_without_fp8_needs_no_fp8_matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Below sm_89 (an RTX 3060) TensorRT refuses FP8 Q/DQ graphs: the matcher runs its prepared graph, so the pre-flight
    asks for the three FlexGlue graphs alone."""
    monkeypatch.setattr(model_assets, "gpu_has_fp8", lambda: False)
    names = [path.name for path in required_raco_graphs("raco", "flexglue", "tensorrt")]
    assert names[1:] == list(FLEXGLUE_MODEL_FILES.values())


@pytest.mark.parametrize(("capability", "fp8"), [((8, 6), False), ((8, 9), True), ((12, 0), True)])
def test_fp8_starts_at_compute_capability_8_9(monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int], fp8: bool) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert gpu_has_fp8() is fp8
