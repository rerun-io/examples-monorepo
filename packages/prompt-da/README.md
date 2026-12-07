# Prompt Depth Anything with Rerun
An unofficial implementation of Prompting Depth Anything for 4K Resolution Accurate Metric Depth Estimation. Using the high resolution depth maps for 3D reconstruction

Uses [Rerun](https://rerun.io/) to visualize, [Gradio](https://www.gradio.app) for an interactive UI, and [Pixi](https://pixi.sh/latest/) for a easy installation

<p align="center">
  <a title="Website" href="https://rerun.io/" target="_blank" rel="noopener noreferrer" style="display: inline-block;">
          <img src="https://img.shields.io/badge/Rerun-0.21.0-blue.svg?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPGcgY2xpcC1wYXRoPSJ1cmwoI2NsaXAwXzQ0MV8xMTAzOCkiPgo8cmVjdCB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHJ4PSI4IiBmaWxsPSJibGFjayIvPgo8cGF0aCBkPSJNMy41OTcwMSA1Ljg5NTM0TDkuNTQyOTEgMi41MjM1OUw4Ljg3ODg2IDIuMTQ3MDVMMi45MzMgNS41MTg3NUwyLjkzMjk1IDExLjI5TDMuNTk2NDIgMTEuNjY2MkwzLjU5NzAxIDUuODk1MzRaTTUuMDExMjkgNi42OTc1NEw5LjU0NTc1IDQuMTI2MDlMOS41NDU4NCA0Ljk3NzA3TDUuNzYxNDMgNy4xMjI5OVYxMi44OTM4SDcuMDg5MzZMNi40MjU1MSAxMi41MTczVjExLjY2Nkw4LjU5MDY4IDEyLjg5MzhIOS45MTc5NUw2LjQyNTQxIDEwLjkxMzNWMTAuMDYyMUwxMS40MTkyIDEyLjg5MzhIMTIuNzQ2M0wxMC41ODQ5IDExLjY2ODJMMTMuMDM4MyAxMC4yNzY3VjQuNTA1NTlMMTIuMzc0OCA0LjEyOTQ0TDEyLjM3NDMgOS45MDAyOEw5LjkyMDkyIDExLjI5MTVMOS4xNzA0IDEwLjg2NTlMMTEuNjI0IDkuNDc0NTRWMy43MDM2OUwxMC45NjAyIDMuMzI3MjRMMTAuOTYwMSA5LjA5ODA2TDguNTA2MyAxMC40ODk0TDcuNzU2MDEgMTAuMDY0TDEwLjIwOTggOC42NzI1MlYyLjk5NjU2TDQuMzQ3MjMgNi4zMjEwOUw0LjM0NzE3IDEyLjA5Mkw1LjAxMDk0IDEyLjQ2ODNMNS4wMTEyOSA2LjY5NzU0Wk05LjU0NTc5IDUuNzMzNDFMOS41NDU4NCA4LjI5MjA2TDcuMDg4ODYgOS42ODU2NEw2LjQyNTQxIDkuMzA5NDJWNy41MDM0QzYuNzkwMzIgNy4yOTY0OSA5LjU0NTg4IDUuNzI3MTQgOS41NDU3OSA1LjczMzQxWiIgZmlsbD0id2hpdGUiLz4KPC9nPgo8ZGVmcz4KPGNsaXBQYXRoIGlkPSJjbGlwMF80NDFfMTEwMzgiPgo8cmVjdCB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIGZpbGw9IndoaXRlIi8+CjwvY2xpcFBhdGg+CjwvZGVmcz4KPC9zdmc+Cg==">
      </a>
    <a title="Website" href="https://promptda.github.io/" target="_blank" rel="noopener noreferrer" style="display: inline-block;">
        <img src="https://www.obukhov.ai/img/badges/badge-website.svg">
    <a title="arXiv" href="https://arxiv.org/abs/2412.14015" target="_blank" rel="noopener noreferrer" style="display: inline-block;">
        <img src="https://www.obukhov.ai/img/badges/badge-pdf.svg">
    </a>
    <a title="Github" href="https://github.com/rerun-io/prompt-da" target="_blank" rel="noopener noreferrer" style="display: inline-block;">
        <img src="https://img.shields.io/github/stars/rerun-io/prompt-da?label=GitHub%20%E2%98%85&logo=github&color=C8C" alt="badge-github-stars">
    </a>
    <a title="Social" href="https://x.com/pablovelagomez1" target="_blank" rel="noopener noreferrer" style="display: inline-block;">
        <img src="https://www.obukhov.ai/img/badges/badge-social.svg" alt="social">
    </a>
  </p>

<p align="center">
  <img src="media/promptda-github-demo.gif" alt="example output" width="720" />
</p>

## Installation
### Using Pixi
Make sure you have the [Pixi](https://pixi.sh/latest/#installation) package manager installed
```bash
git clone https://github.com/rerun-io/prompt-da.git
cd prompt-da
pixi run -e prompt-da --frozen prompt-da-app
```

All commands can be listed using `pixi task list -e prompt-da`.

## Usage
### Gradio App
```
pixi run -e prompt-da --frozen prompt-da-app
```
### CLI
with pixi example task
```bash
pixi run -e prompt-da --frozen prompt-da-polycam
```

with python in pixi shell
```bash
python tools/prompt_da_polycam.py --polycam-zip-path $PATH_TO_POLYCAM_ZIP
```

### ARKitScenes from a Rerun catalog
Stream depth completion off the cloud catalog into the viewer. No local server, no
download step:

```bash
pixi run -e prompt-da-stream --frozen prompt-da-arkitscenes --data.segments 45662951
```

To register a `promptda` layer on a **local** catalog instead (needs
`dataforge-serve` running and the dataforge `arkitscenes` dataset registered; its "with PromptDA" blueprint shows the
layer, so these tools register none), use the sibling tools — `-raw` decodes the
source `.mov` with torchcodec rather than reading video from the catalog:

```bash
pixi run -e prompt-da-stream --frozen prompt-da-arkitscenes-register --video-id arkitscenes__42899799
pixi run -e prompt-da-stream --frozen prompt-da-arkitscenes-register-raw --video-id arkitscenes__42899799
```

Both write the depth as a 10-bit AV1 `DepthVideoStream` in the dataforge corpus format (6 mm per code up to 6.138 m,
NVENC constant QP 16, GOP 10, 200-frame chunks; `PromptDADepthVideo`). The raw tool's layer is
`.../pred/promptda_raw/depth`; it used to log one 16-bit PNG per frame. On capture 47670311 (ViT-L, 576 frames) the AV1
depth differs from the old PNG depth by 2 mm at the median, 9 mm at p99 and 17 mm at p99.9 (the 6 mm code step alone
gives up to 3 mm), no hole appears or disappears, and the layer file shrinks from 576 to 98 MB.

The raw tool fuses the depth with tsdf-rs (`packages/tsdf-rs`, a sparse colour TSDF in Rust): 1.5 cm voxels,
truncation 3 voxels, depth up to 4 m, averaged colour, the mesh at `world/pred/promptda_raw/mesh`. It replaced
Open3D's `ScalableTSDFVolume` on 2026-12-07; on capture 47670311 both gave the same vertex positions, and Open3D's
mesh had 0.9 % more vertices at the edge of the observed region.

Both loops decode only the frames they use and the pictures those reference (`hevc_selected_decode`): the wide video is
HEVC with three temporal layers and the 10 Hz selection lands on layers 0 and 1, so on capture 47670311 1,154 of 3,460
packets go to NVDEC. The frames are pixel-identical to a full decode; a stream outside the rule (not HEVC, unknown NAL
types, unexpected frame count, ...) is decoded whole.

The raw tool runs a pipelined loop by default: decode and prompt reads in a prefetch thread (video decode on its own
CUDA stream), TSDF fusion in one ordered worker, the depth video in one ordered writer thread. `--no-pipelined` runs
the stages one after another; it writes the same depth and gives the same mesh. The layer file is replaced only when
the run completes, so a failed run leaves the registered layer as it was.

Measured on 2026-12-07 on an RTX 5090 (capture 47670311, 576 frames, the old default conversion — Open3D TSDF, PNG
depth, serial, 15-18 f/s — run before and after in the same window): ViT-L with the pipelined loop, tsdf-rs, AV1 depth
and the selected-frame decode runs at 32-34 f/s, 1.8-1.9x the fastest old run (1.5-1.7x before the selected-frame
decode). Writing AV1 instead of PNG costs 4-11 % of the pipelined speed (the final 200-frame chunk is encoded after the
last frame).

**On the GB10 (DGX Spark), use `--no-pipelined`.** There the pipelined loop stalled to about the old serial speed
(~1x) in 6 of 7 runs (and in 4 of 5 runs of a second series), with either fuser: decode and inference took about 10x
their serial busy times. The cause is not confirmed; the likely cause is the NVDEC prefetch competing with the engine
and the host copies for the unified memory. The serial loop did not stall there.

#### Distilled student and FP8 (opt-in; the default stays ViT-L 756x1008 fp16)

```bash
pixi run -e prompt-da-stream --frozen prompt-da-arkitscenes-register-raw --video-id arkitscenes__42899799 \
    --model-type small --checkpoint-path /path/to/student.ckpt --max-image-size 672
```

- `--model-type small --checkpoint-path`: an upstream-format PromptDA checkpoint (`{"state_dict": {"pipeline.<key>": ...}}`),
  e.g. a ViT-L -> ViT-S distillation. The ONNX graph and the TensorRT engine are cached under the checkpoint's content
  SHA-256 (never its path), so a new checkpoint never reuses an old engine.
- `--max-image-size`: the longest network side; 1440x1920 maps to 756x1008 (1008), 588x784 (784), 504x672 (672), 420x560 (560).
- `--precision fp8 --calibration-path calib.rrd`: FP8 ViT linears and FP8 attention (DPT head fp16). Write the calibration
  (a trtkit calibration recording that names its checkpoint and network size; any other checkpoint or size is refused)
  once per checkpoint and network size from raw Training captures:
  `python tools/promptda_calibrate.py --output calib.rrd --checkpoint-path /path/to/student.ckpt --max-image-size 672`.

Measured on 2026-12-07 (held-out ARKitScenes Validation frames, CA-1M laser depth):
- **Model speed:** the distilled ViT-S student (`student_024411`, not published) at 672x896 (fp16) runs 10.4x faster than
  the ViT-L engine at batch 8 on an RTX 5090 (7.9x on a GB10); at 504x672 23x (15.9x on the GB10). At both sizes its
  accuracy stays within 5 % of ViT-L and it agrees with the ViT-L output at least twice as closely as the upsampled ARKit
  prompt. FP8 adds 0-11 % at batch 8 (20-31 % at batch 1) for the student at 336x448-420x560 on the 5090; the measured choice
  stays fp16.
- **End to end** (capture 47670311, RTX 5090, against the old default conversion in the same window): the student at 504x672
  with the pipelined loop runs at 45-50 f/s, 2.5-2.8x the fastest old run (2.5-2.9x across five earlier windows; ViT-L
  with the same loop: 1.8-1.9x). The CPU stages (fusion pre-processing, the depth-video encode) then set the speed, not the model.

`prompt-da-arkitscenes-chosen` infers only at the wide frames gauss-surf's
frame selection chose (the segment needs a registered `frame_selection` layer),
so the depth aligns exactly with the frames later stages train on. Same
`promptda` layer; accepts `--video-ids-file` for batches and `--force` to redo.

## Acknowledgements
Thanks to the original Prompt DepthAnything and DepthAnythingV2 repos!

[Prompt DepthAnything](https://github.com/DepthAnything/PromptDA)
```bibtex
@inproceedings{lin2024promptda,
  title={Prompting Depth Anything for 4K Resolution Accurate Metric Depth Estimation},
  author={Lin, Haotong and Peng, Sida and Chen, Jingxiao and Peng, Songyou and Sun, Jiaming and Liu, Minghuan and Bao, Hujun and Feng, Jiashi and Zhou, Xiaowei and Kang, Bingyi},
  journal={arXiv},
  year={2024}
}
```

[DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2)
```bibtex
@article{depth_anything_v2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv:2406.09414},
  year={2024}
}

@inproceedings{depth_anything_v1,
  title={Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data}, 
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  booktitle={CVPR},
  year={2024}
}
```
