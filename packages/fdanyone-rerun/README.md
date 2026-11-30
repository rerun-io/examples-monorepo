# fdanyone-rerun

[4DAnyone](https://github.com/ant-research/4DAnyone) ([paper](https://arxiv.org/abs/2608.20335)) turns one casual video
of a person into synchronized videos of that person from many new cameras, for downstream 4D Gaussian splatting. GVHMR
recovers the SMPL-X motion; 4DAnyone-Turbo (Wan 2.2 5B with the Turbo-LoRA, four denoising steps) generates the views,
six at a time. This package runs it and shows the run in Rerun.

- Upstream source: `src/fdanyone`, the run-path copy of ant-research/4DAnyone `6dcf626` plus the speed levers (import name `fdanyone`), with GVHMR from
  `recipes/gvhmr-src` and SageAttention's CUDA kernels from ai-demos' prebuilt `sageattention` package.
- Our code: the run core with its observers (`fdanyone_rerun.core`), the typed run-directory readers (`outputs`), the
  Rerun recording and layout (`rerun_log`), the tyro CLIs (`apis/`) and the tasks in the root `pixi.toml`.

## Quick start

```bash
pixi run -e fdanyone-rerun fdanyone-run                       # the example clip: six views, then its 4D person, in Rerun
pixi run -e fdanyone-rerun fdanyone-run --run.video my.mp4    # your video; each stage streams into Rerun and lands on the catalog
pixi run -e fdanyone-rerun fdanyone-run --no-train            # the views only
pixi run -e fdanyone-rerun fdanyone-run --run.layout.views-per-layer 24   # upstream's 24-view full orbit (dense coverage for 4DGS)
pixi run -e fdanyone-rerun fdanyone-app                       # the Gradio app (below)
rerun-canonical '<segment URL the run prints at the end>'     # reopen a finished run
```

The first run downloads ~21 GB of weights and builds the Mojo SSIM kernels and the BiRefNet TensorRT engine for this
machine; later runs skip all three. The weights are the manifest in `src/fdanyone/assets.py` (immutable revisions, sizes,
SHA-256; BiRefNet's from `open4dgs.birefnet_snapshot`), fetched and checked by `fdanyone_rerun.download` into
`$FDANYONE_MODEL_DIR/<revision-digest>` and `$FDANYONE_MODEL_DIR/birefnet-<revision>` (default `data/models`; set it
in the shell to share one copy between checkouts, as our hosts do with `/mnt/nas/ssd-8tb/fdanyone-rerun/models`). The runs register on
`$FDANYONE_CATALOG_URL` (default `rerun+http://127.0.0.1:51235`); add `--rr-config.headless` without a display. Input
video: one person, full or upper body, mild camera motion, at least 121 frames; 1080p+ portrait is best.

`--run.layout` sets the rig: `views-per-layer`, `layer-pitches` (degrees, -15..45), `start-yaw`, `yaw-span`. The total
view count must be a multiple of six (upstream denoises groups of six; more than six views first generate six reference
proposals).

## Recording and catalog

The run logs straight into the catalog's `exoego:v2` rig layout, so the live recording is the catalog segment
`<clip>__v<NN>-seed<seed>-<run id>` (`--run.clip`, default the video's file name; `--run.run-id`, default random). Each
stage writes its own layer to `--layers-dir/<segment>/<layer>.rrd` and registers it on `--catalog-url` (dataset
`--dataset`, default the scratch `fdanyone-live-dev`) as soon as the stage ends; the viewer shows every stage live and
switches to its layout. A 6-view run then registers the stage layouts by name on the dataset ("1 Detect" ... "9 4D
person", the last one as default), so a reopened segment looks as the live run ended and the viewer's top-bar dropdown
gives back each stage. Upstream's run directory is a temp directory deleted at the end of the run: everything is in the
layers.

| Layer | Entities | When |
| --- | --- | --- |
| `base` | `/world` (Y up), `/world/source/pinhole/video` (the input clip), properties `input:*` | motion recovery |
| `body` | `/world/pred/fdanyone/people/person_00/{body/mesh,mhr70_xyz,mhr70_skeleton}`, `/world/source` (pose per frame) + `/pinhole` | conditioning |
| `denoise` | `/previews/<NN>`: each view's x_0 estimate per step, on `diffusion_step` | denoising |
| `views` | `/world/rig_NN/cam_00` (`cam_T_world`, yaw, pitch), `/pinhole`, `/pinhole/video` (H.264 as generated); properties `capture:*`, `episode:*`, `generation:*` | views done |
| `train` | `/train/preview`, `/train/loss_rgb` on `train_step` | not with `--no-train` |
| `asog` | `/world/person/splats`: Animated SOG + a one-pose stock preview; properties `person:*`, `timing:*` | not with `--no-train` |

Clip data sits on `frame_index` and `video_time`; `/log` holds the progress lines of each layer's stage. Every layer
carries its run record (`run_<layer>`, `simplecv.run_record`).

## The 4D person

After the views, `fdanyone-run` (and the app's second step) trains a 4D Gaussian model of the person on the generated views
(`fdanyone_rerun.person4d`, Open4DGS / TRiGS from `packages/open4dgs`): every view at 704x1280 with the GVHMR SMPL-X body
as the person, BiRefNet mattes in a crop around the projected body, a body-surface init, optionally the MoGe-2 prior,
then TRiGS. The model is encoded as Animated SOG and logged as the run's `asog` layer; there is no other output file.
The custom gsplat viewer (`packages/gsplat-rust-renderer`) plays it on `video_time`; a stock viewer shows one still pose. The
app embeds that viewer: its gradio-rerun comes from `recipes/gradio-rerun-src` (the fdanyone envs do not take the PyPI
wheel). CLI defaults: 20,000 steps of the 25,000-step schedule (`--person.train.schedule-steps`), prior on (`--person.no-prior`); the app starts at 5,000 steps with the prior on (about 3 to 3.5 min on an
RTX 5090; held-out normal error 30° -> 16°). "Depth + normal prior (MoGe-2)" under Advanced settings turns it off for a faster run.
MoGe-2 runs through TensorRT when monopriors' engine cache already holds an engine for the frames' size on this machine
(built by an earlier `MoGeV2TrtPredictor` run), else through torch. BiRefNet's engine (`open4dgs.birefnet_trt`) is
built on the first run, once per machine (ONNX export ~40-50 s on the CPU, engine build 81 s on an RTX 5090); the
mattes then take 16 ms per frame instead of 42 ms. If the engine cannot be built or loaded, the mattes run in torch and
the run says why; `--person.matte-backend torch` skips TensorRT.

## Tests

`pixi run -e fdanyone-rerun-dev gate` (lint, typecheck, deadcode, unit, integration). The integration lane runs the
example clip once on the GPU (`FDANYONE_TEST_RUN=<run dir>` reuses a finished run). `tests-golden` compares that run
with the banked reference recording (below).

## App

`pixi run -e fdanyone-rerun fdanyone-app` serves a Gradio app on the same core as `fdanyone-run`
(`fdanyone_rerun.stream.RunStreamer`). Pick the example or upload a clip, press Run, and the embedded viewer follows
the run through five layouts:

1. motion recovery (source clip and progress log);
2. the recovered body in 3D and over the source;
3. a TAEW2.2 preview of every view at each denoising step (`previews/<NN>` on `diffusion_step`);
4. the camera rig and the generated videos;
5. with "Train the 4D person after the views" (on by default; steps under Advanced settings): the front view as it trains, the loss and the
   progress (step, it/s, ETA), then the person in 3D, playing with the views.

The page fits the window. One run at a time; Stop ends the run at the next stage, denoising step or training step.
Each run saves what the viewer showed as `data/app-runs/<run_id>.rrd` beside its run directory, and the
page offers it for download when the run has finished.

The gsplat renderer in the embedded viewer needs WebGPU. A browser without it (Linux Chrome until
`chrome://flags/#enable-vulkan` is enabled) gets Rerun's basic splats, and the page says so above the viewer; the saved
recording plays in the native canonical viewer (`rerun-canonical`, `packages/canonical-viewer`).

On a GPU shared with other jobs, pass `--gpu-lock <file>` (e.g. `/tmp/gpu-5090.lock`): the app holds that flock only
while a run is on the GPU and says "Waiting for the GPU" until it gets it. Do not wrap the whole app in `flock`: an app
idles most of its life, and that would block every other job for as long as it is up.

## Speed

The recipe builds upstream plus speed levers (fork branch `upstream-fast`, one commit each; see `recipes/README.md`).
RTX 5090, prod env (no beartype), busy host (load ~10 unless noted), whole CLI run including Rerun logging:

| build | wall | own CPU | denoise | peak reserved |
| --- | ---: | ---: | ---: | ---: |
| default (FP8 W8A8 row-wise) | 199 s | 1,342 CPU-s | 86 s | 24.5 GB |
| default + fused DiT glue (`dit_fused_glue`, 2026-11-27, load 4-11; `FDANYONE_DIT_FUSED=0` turns it off) | 195 s | - | 47 s | - |
| `FDANYONE_DIT_FP8=0` (BF16) | 230 s | 1,389 CPU-s | 112 s | 29.2 GB |
| `FDANYONE_TURBO_KEPT_STEPS=0,2,3` (3 steps, BF16) | 184 s | 1,324 CPU-s | 72 s | 29.2 GB |
| default, 24-view orbit (RCP + 4 TCR groups, 8-view groups), busy host (load 16-38) | 767 s | 4,444 CPU-s | 85 s RCP + 389 s | 25.8 GB |

The fused glue (`fdanyone/model/fused.py`, Triton) replaces the eager FP32 RMSNorm + RoPE, LayerNorm + modulation,
gated residuals and FP8 activation quantisation of every block with one pass each; one six-view forward drops from
19.7 to 11.6 s at equal load. What is left is GEMM and attention at the hardware peak.

The 3-step Turbo schedule is opt-in: it is visibly softer (mean per-view SSIM 0.862 against the full-VAE reference,
versus 0.897 for the default).

## Goldens

- `tests-golden` compares a fresh example run (six views, seed 42) with the banked reference recording
  `$FDANYONE_GOLDEN_RRD`, by default `data/golden/example-fp8.rrd`. The banked copy of the default (FP8) build is
  `/mnt/nas/ssd-8tb/fdanyone-rerun/golden/example-fp8.rrd` (RTX 5090, 2026-11-15).
- The band is per-view SSIM at frames 0/30/60/90/120, calibrated from a same-code repeat of the default build
  (see `tests/test_golden.py`). FP8 (dynamic activation scales) and SageAttention do not give bit-identical runs.
- The earlier BF16 + full-VAE reference stays at `/mnt/nas/ssd-8tb/fdanyone-rerun/golden/example.rrd`: against it the
  default scores 0.897 mean SSIM.
