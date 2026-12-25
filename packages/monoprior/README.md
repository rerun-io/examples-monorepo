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
pixi run -e monoprior monoprior-marigold-v2              # Marigold V2: depth, see-through depth, normals, albedo, 3D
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

`--predictor-config.model-name dmap` refines LoopMap's cameras with [DMap](https://github.com/cvg/dmap): dense matches
from LoopMap's own features, then dense bundle adjustment. It needs a CUDA GPU and two photos or more. It helps when
the photos overlap well; when they share little, LoopMap alone is often better.

- **Use it when you need better cameras; the point cloud is not cleaner than LoopMap's.** The depth stays LoopMap's:
  DMap changes one scale per photo, not the shape. Where two photos disagree about a surface, you still see it twice.
- **Focal lengths.** Each photo gets its own, as a camera rig needs. For photos from one camera with a fixed zoom,
  `--predictor-config.dmap.focal shared` is a little more accurate.
- **Photos that DMap cannot link** to the others keep LoopMap's camera. The run names them (`camera_0` is photo 1),
  both apps show them in the status line, and `MultiviewPred.camera_refined` is False.
- **All photos need one shape** (width-to-height ratio); the backend refuses a mix.
- **The first run on a machine** compiles DMap's kernels, which takes about a minute.

### Marigold V2
[Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) gives depth, see-through depth (the scene behind glass),
normals and albedo, one model step each, from one shared backbone. Choose it as `marigold-v2`,
`marigold-v2-see-through` or `marigold-v2-normal` in the demos and the depth-compare app (its default pair is Marigold V2
against MoGe V2), or log everything for one photo:

```bash
pixi run -e monoprior monoprior-marigold-v2 --image-path <photo>
```

It downloads 46 GB once. It predicts log depth without a scale, a range or a camera; MoGe V2 supplies those, see
`monopriors/models/relative_depth/marigold_v2.py`. Only the monoprior environments install its extra packages (`peft`,
`bitsandbytes`).

The transformer runs in a TensorRT engine by default, or in PyTorch (`backend`). Both start from the 4-bit weights that
the adapters were trained on. Measured on an RTX 5090 at 1152x1536:

| `backend` | `precision` | One output | Load | GPU memory in use, at rest / peak |
|---|---|---|---|---|
| `tensorrt` (default) | `fp8` | 0.65 s | 21 s | 22 / 24 GiB |
| `torch` | `fp8` | 0.77 s | 23 s (34 s on the first start) | 20 / 23 GiB |
| `torch` | `nf4` | 0.97 s | 21 s | 14 / 17 GiB |

**The first use on a machine builds the engine.** That takes about 10 minutes, the GPU, 70 GiB of host RAM and 55 GiB of
disk, of which 13 stay in use. The build checks these first and stops with a message if one is short. To build it ahead:

```bash
pixi run -e monoprior monoprior-marigold-v2-build-engine
```

`torch` starts without a build: `monoprior-marigold-v2 --backend torch`. Its `fp8` needs a Blackwell GPU, `nf4` runs on
any that fits it, and nothing switches by itself. `model.backend` and `model.precision` say what runs. A new photo size
does not wait with any of them. On ground-truth photos all three give the same accuracy, but not the same pixels: in 8 bits
the normals turn by 2 to 4 degrees on average.

The engine's 8-bit scales come from activation ranges measured once and committed (`marigold_v2_ranges.rrd`), so a build
does not measure them. `monoprior-marigold-v2-calibrate` measures them again: it downloads the same nine photos from the
authors' Space at a fixed revision, makes the same 24 images (plain, dark, overexposed, low contrast, sketch, odd shapes),
and runs all four outputs in PyTorch. Add `--ranges-path <file>.rrd` to compare before you replace the committed file.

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
