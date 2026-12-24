# Monopriors
A library to easily get monocular priors such as scale-invariant depths, metric depths, or surface normals. Using Rerun viewer, Pixi and Gradio for easy use
<p align="center">
  <img src="media/depth-compare.gif" alt="example output" width="480" />
</p>


## Installation
Easily installable via [Pixi](https://pixi.sh/latest/).
```bash
git clone https://github.com/pablovela5620/monoprior.git
cd monoprior
pixi run -e monoprior monoprior-depth-compare-app
```

## Demo
Hosted Demos can be found on huggingface spaces

<a href='https://huggingface.co/spaces/pablovela5620/depth-compare'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue'></a>

### CLI demos (auto-download example data from HuggingFace)
```bash
pixi run -e monoprior monoprior-relative-depth          # Single-image relative depth
pixi run -e monoprior monoprior-multiview-depth          # LoopMap multi-view depth (default backend)
pixi run -e monoprior monoprior-multiview-calibration    # Multi-view calibration
pixi run -e monoprior monoprior-video-depth              # Video depth estimation
pixi run -e monoprior monoprior-polycam-inference        # Polycam dataset inference
pixi run -e monoprior monoprior-promptda-polycam         # PromptDA depth completion
pixi run -e monoprior monoprior-surface-normals          # Compare surface normal models
```

### Gradio web UIs
```bash
pixi run -e monoprior monoprior-depth-compare-app        # Depth comparison UI
pixi run -e monoprior monoprior-metric-depth-app         # Metric depth UI
pixi run -e monoprior monoprior-calibration-app          # Multi-view calibration UI
```

To see all available tasks
```bash
pixi task list -e monoprior
```

## Features

### Multi-view Depth Estimation
Use a multi-view model (LoopMap by default) for multi-view consistent depth estimation and camera pose recovery:

```bash
pixi run -e monoprior monoprior-multiview-depth
```

The multi-view tools and both Gradio apps default to LoopMap
([facebookresearch/loopmap](https://github.com/facebookresearch/loopmap)), which runs 4 aggregator passes
(`--predictor-config.loopmap.loops`, `--predictor-config.loopmap.adaptive-stopping`). Its weights
(`facebook/loopmap`) are gated: request access on Hugging Face and run `hf auth login` first. Without access,
pick another backend with `--predictor-config.model-name vggt` (or `g3t`, which predicts gravity). Code and
weights are under the FAIR Noncommercial Research License.

### Memor streaming

LoopMap remains the default for the shared multi-view tools and both Gradio apps.
To select Memor for batch inference, pass `--predictor-config.model-name memor`.

The [facebook/memor weights](https://huggingface.co/facebook/memor) are gated under the
FAIR Noncommercial Research License. Sign in to Hugging Face, review the terms and
submit the access request on the model page. Approval is manual. After approval,
run `hf auth login` with a token from the approved account.

Run the Memor demo from the repository root with a directory of JPG, JPEG or PNG frames.
Use zero-padded names so lexicographic order matches capture order.

```bash
pixi run -e monoprior python packages/monoprior/tools/demos/memor_streaming.py \
  --image-dir /path/to/frames --initial-chunk 4 --stream-chunk 2
```

The demo loads and preprocesses the selected frames together. It builds scene memory
from the first four views, then appends two at a time. Scrub `frame_index` in Rerun
to inspect each camera pose, pinhole, RGB image and depth map. Use `--max-frames 20`
to limit input or `--rr-config.save memor.rrd` to save a recording without opening the viewer.

## Removed Models

### Metric3D
Metric3D was removed because it depends on mmcv/mmengine (OpenMMLab), which is not conda-installable with CUDA support and therefore incompatible with Pixi. The last mmcv release (April 2024) has no wheels for recent PyTorch/CUDA versions, and the model is loaded via `torch.hub.load` which clones the entire 290 MB repo unpinned from `main`.

To re-add Metric3D in the future, vendor the model code directly into `monopriors/third_party/metric3d/` instead of using `torch.hub`. The actual model architecture (ViT backbone, RAFT heads) is pure PyTorch — mmcv is only used for config parsing and can be replaced. The relevant source files are in the `mono/` directory of [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D).

## Acknowledgements
Thanks to the following great works!

[DepthAnything](https://github.com/LiheYoung/Depth-Anything)
```bibtex
@inproceedings{depthanything,
      title={Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data}, 
      author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
      booktitle={CVPR},
      year={2024}
}
```

[Unidepth](https://github.com/lpiccinelli-eth/UniDepth)
```bibtex
@inproceedings{piccinelli2024unidepth,
    title     = {{U}ni{D}epth: Universal Monocular Metric Depth Estimation},
    author    = {Piccinelli, Luigi and Yang, Yung-Hsu and Sakaridis, Christos and Segu, Mattia and Li, Siyuan and Van Gool, Luc and Yu, Fisher},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2024}
}
```

[VGGT](https://github.com/facebookresearch/vggt)
```bibtex
@inproceedings{wang2025vggt,
  title={VGGT: Visual Geometry Grounded Transformer},
  author={Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea and Rupprecht, Christian and Novotny, David},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```
