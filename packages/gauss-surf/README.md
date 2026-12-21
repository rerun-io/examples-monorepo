# gauss-surf

Surface-aligned Gaussian splatting for ARKitScenes, end to end from a Rerun
catalog: select sharp frames, infer MoGe v2 normals, rectify the ultrawide
camera with mesh depth, train a direct [gsplat](https://github.com/nerfstudio-project/gsplat)
recipe with PGSR-style planar regularization, and publish the splat plus its
rendered depth/normal layers back to the catalog — one segment in about four
minutes on an RTX 5090.

Uses [Rerun](https://rerun.io/) for data loading and visualization and
[Pixi](https://pixi.sh/latest/) for installation. Everything reads from and
writes to catalog layers stacked on the dataforge `arkitscenes` dataset
([`packages/dataforge/docs/arkitscenes.md`](../dataforge/docs/arkitscenes.md); segments `arkitscenes__<video_id>`)
and the [`prompt-da`](../prompt-da) package's `promptda` layer. Layouts come from that dataset: `dataforge-register
arkitscenes` publishes the named blueprint "with gauss-surf" (splats, video, PromptDA kept out);
gauss-surf registers no blueprints of its own.

<p align="center">
  <img src="media/gauss-surf-github.gif" alt="Splat chase-cam with live video, splat depth, and splat normal layers" width="960" />
</p>

## Quickstart

```bash
# 1. Serve the catalog (terminal 1) and register a segment's layers into it
pixi run -e gauss-surf gauss-surf-serve
pixi run -e gauss-surf gauss-surf-register-segment --video-id arkitscenes__48018538 --dataset-root $DATAFORGE_OUTPUT_ROOT

# 2. Generate the PromptDA depth layer for the segment (once per segment)
pixi run -e prompt-da-stream prompt-da-arkitscenes-register --video-id arkitscenes__48018538 \
  --catalog-url rerun+http://127.0.0.1:51236 --dataset-name dataforge.full.arkitscenes

# 3. Run the whole pipeline: frame selection -> MoGe normals -> ultrawide signals -> training
pixi run gauss-surf-segment-pipeline arkitscenes__48018538 dataforge.full.arkitscenes my-first-run

# 4. Open the viewer on the result
rerun "rerun+http://127.0.0.1:51236/dataset/<dataset-id>?segment_id=arkitscenes__48018538"
```

Each pipeline stage is also its own task (`gauss-surf-frame-selection`,
`gauss-surf-moge-normals`, `gauss-surf-ultrawide-signals`,
`gauss-surf-train-gsplat`) — `pixi task list -e gauss-surf` lists everything.

## Prepare a segment locally

After step 2, run all three preparation stages with one catalog reader and
one dynamic MoGe TensorRT engine. This command reads from the catalog and
writes four local RRDs. It does not register them. Use a fresh output directory
to avoid replacing files that a catalog already serves.

```bash
flock -x /tmp/gpu-5090.lock pixi run -e gauss-surf --frozen python packages/gauss-surf/tools/apps/prep_segment.py \
  --video-id arkitscenes__48018538 --catalog-url rerun+http://127.0.0.1:51236 \
  --dataset-name dataforge.full.arkitscenes --output-dir /tmp/gauss-prep
```

`gauss_surf.apis.prep_segment.main(config)` returns a mapping from layer
names to paths. Both normal passes use the packet times selected in this run.
The reader reuses compressed packets and keeps decoded streams of up to
1 GiB per camera on device. Larger streams decode again in batches.

## Corpus run: frame selection + chosen-frame PromptDA

The first two stages run over many segments in one process each, writing one
layer RRD per segment straight into the corpus layer tree and registering it.
Existing outputs are skipped (`--force` regenerates); a segment that fails is
logged and the batch continues, so a run can be stopped and resumed at will.

```bash
CATALOG=rerun+http://<host>:51235
CORPUS="$DATAFORGE_OUTPUT_ROOT"   # the dataforge arkitscenes output root (layer-major): fast storage with room

# 1. Queue: one segment id per line (e.g. every landscape gt-clean segment)
pixi run -e prompt-da-stream python -c "
from rerun.catalog import CatalogClient; import pyarrow as pa
t = pa.Table.from_batches(CatalogClient('$CATALOG').get_dataset('dataforge.full.arkitscenes-gt-clean').segment_table().collect())
print('\n'.join(sorted(str(r['rerun_segment_id']) for r in t.to_pylist()
      if int(r['property:capture:orientation_quarter_turns_ccw'][0]) == 0)))" > queue.txt

# 2. Frame selection (~6 s/segment) — must finish before PromptDA reads its chosen frames
pixi run -e gauss-surf gauss-surf-frame-selection --video-ids-file queue.txt \
  --catalog-url $CATALOG --output-dir "$CORPUS/frame_selection"

# 3. PromptDA at the chosen frames (~35-50 s/segment; fine to run concurrently, it trails stage 2)
pixi run -e prompt-da-stream prompt-da-arkitscenes-chosen --video-ids-file queue.txt \
  --catalog-url $CATALOG --output-dir "$CORPUS/promptda"

# 4. Sub-datasets are snapshots: rebuild gt-clean so it sees the new layers
pixi run -e arkitscenes-download arkitscenes-download-gt-subdataset --catalog-url $CATALOG
```

Run long batches in a tmux session started over `ssh <host>` (a tmux server
started from an agent shell dies with that shell). The catalog is in-memory: if
the server restarts, re-register from the layer tree
(`dataforge-register arkitscenes`, then `dataset.register(<layer>/*.rrd)` for
the derived layers) — the RRDs on disk are the durable product. Segments with
fewer than `--min-chosen` sharp windows (default 200) are rejected by design and
get no PromptDA layer.

## What the trainer does

- **Catalog-native zero-copy input**: all cameras, poses, video, PromptDA depth,
  and MoGe normals stream from the Rerun dataset through a pipelined GPU-resident
  quantized cache (NVDEC-decoded RGB, uint16-mm depth, uint8 normals).
- **Batched gsplat 1.6 + Triton PGSR + Mojo SSIM training**: single-pass 8-channel
  rasterization with fused Triton plane-feature and PGSR depth/normal/Sobel-consistency
  kernels, shared `hexels_mojo.fused_ssim` 11×11 SSIM, `SelectiveAdam`, and
  budget-steered `DefaultStrategy`. Defaults to `--quality-preset fast_10x`
  (1,120 batched steps, ~11.3 s on RTX 5090), with `balanced_20s`, `high_30s`,
  and `ultra_60s` Stage-2 surfel-spawning presets.
- **Rust SOG v2 publication**: after training, the Rust `live-splat gauss-surf-publish`
  binary renders tangent-plane depth, normals, and ultrawide RGB on GPU, compresses
  opacity-filtered splats into SOG v2 (`SogSplats3D`), and writes all three catalog
  layers (`splat`, `splat_depth`, `splat_triage`).
- **Holdout evaluation**: PSNR/SSIM plus depth-MAE triage against ARKit and
  PromptDA depth on frames the trainer never saw.

## Acknowledgements

Built on [gsplat](https://github.com/nerfstudio-project/gsplat), with geometry
losses adapted from [PGSR](https://github.com/zju3dv/PGSR), normals from
[MoGe](https://github.com/microsoft/MoGe), and data from
[ARKitScenes](https://github.com/apple/ARKitScenes).

```bibtex
@article{ye2024gsplat,
  title={gsplat: An Open-Source Library for Gaussian Splatting},
  author={Ye, Vickie and Li, Ruilong and Kerr, Justin and Turkulainen, Matias and Yi, Brent and Pan, Zhuoyang and Seiskari, Otto and Ye, Jianbo and Hu, Jeffrey and Tancik, Matthew and Kanazawa, Angjoo},
  journal={arXiv preprint arXiv:2409.06765},
  year={2024}
}

@article{chen2024pgsr,
  title={PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction},
  author={Chen, Danpeng and Li, Hai and Ye, Weicai and Wang, Yifan and Xie, Weijian and Zhai, Shangjin and Wang, Nan and Liu, Haomin and Bao, Hujun and Zhang, Guofeng},
  journal={arXiv preprint arXiv:2406.06521},
  year={2024}
}

@article{wang2025moge2,
  title={MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details},
  author={Wang, Ruicheng and Xu, Sicheng and Yang, Yue and Dai, Yizhong and Xiu, Wenxiang and Tong, Xin and Yang, Jiaolong},
  journal={arXiv preprint arXiv:2507.02546},
  year={2025}
}

@inproceedings{baruch2021arkitscenes,
  title={ARKitScenes: A Diverse Real-World Dataset For 3D Indoor Scene Understanding Using Mobile RGB-D Data},
  author={Baruch, Gilad and Chen, Zhuoyuan and Dehghan, Afshin and Dimry, Tal and Feigin, Yuri and Fu, Peter and Gebauer, Thomas and Joffe, Brandon and Kurz, Daniel and Schwartz, Arik and Shulman, Elad},
  booktitle={NeurIPS Datasets and Benchmarks},
  year={2021}
}
```
