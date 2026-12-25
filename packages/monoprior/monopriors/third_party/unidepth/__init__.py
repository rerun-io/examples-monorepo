"""UniDepthV2, inference only (https://github.com/lpiccinelli-eth/UniDepth at 8d8cfe4c7ee15297099983607febf0d4f32eb3d6).

``model.py`` gathers what a prediction runs, from ``unidepth/models/unidepthv2/{unidepthv2,decoder}.py``, ``unidepth/layers``
and ``unidepth/utils/{camera,coordinate,geometric,positional_embedding}.py``. The backbone is the DINOv2 that this package
already vendors for MoGe. Module and parameter names, the math and its order are those of upstream, so the released
weights load as they are and the output is upstream's to float rounding (camera equal, depth within 4e-6 on 20 cases).

Left out: training (losses, optimizer groups, ``wandb`` plots, which made ``torch.hub.load`` fail without that package),
UniDepthV1 (it needs xFormers), the ConvNeXt backbones, and every camera but the pinhole.

To re-sync, compare those files with the commit above, then run ``tests/test_unidepth_vendored.py``.
"""

from monopriors.third_party.unidepth.model import UniDepthBackbone, UniDepthPredictions, UniDepthV2

__all__: tuple[str, ...] = ("UniDepthBackbone", "UniDepthPredictions", "UniDepthV2")
