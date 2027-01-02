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
in the shell to share one copy between checkouts, on fast storage with room). The runs register on
`$FDANYONE_CATALOG_URL` (default `rerun+http://127.0.0.1:51235`); add `--rr-config.headless` without a display. Input
video: one person, full or upper body, mild camera motion, at least 121 frames; 1080p+ portrait is best.

`--run.layout` sets the rig: `views-per-layer`, `layer-pitches` (degrees, -15..45), `start-yaw`, `yaw-span`. The total
view count must be a multiple of six (upstream denoises groups of six; more than six views first generate six reference
proposals, which a dense full circle keeps as views: "Speed").

## Several input cameras

```bash
pixi run -e fdanyone-rerun fdanyone-run --run.video front.mp4 --run.reference-video-paths left.mp4 back.mp4 right.mp4
```

```python
run_views(RunConfig(video=Path("front.mp4"), reference_video_paths=(Path("left.mp4"), Path("back.mp4"))), Path("out"))
```

One main video and up to four references: five cameras (upstream PR #62, `--reference_video_paths`). The main video
drives the motion and the clock; the references only show the model how the person looks from there. No calibration.

- **Sync**: every reference is sampled on the main video's clock: same `start_time`, same clip rate, 121 frames, nearest
  frame. The files must start at the same moment and be long enough; their frame rates and sizes may differ.
- **Order**: it names no angle; the model gets no camera pose for a reference.
- **Free places**: the model reads the main video alone, or with exactly four references. Generated views fill the rest,
  at these yaws (0 faces the person): one reference: 180, 285, 60; two: 180, 285; three: 180. With four references the
  proposal pass is skipped; with one to three it runs, for six views too.
- **One person**: each reference is cropped to what BiRefNet finds. Crop bystanders away first.

## External body motion

```bash
pixi run -e fdanyone-rerun fdanyone-run --run.video front.mp4 --run.save-motion motion.json   # write GVHMR's estimate
pixi run -e fdanyone-rerun fdanyone-run --run.video front.mp4 --run.motion motion.json        # use a motion file; GVHMR does not run
```

In Python: `RunConfig(motion=Path("motion.json"))`. The file is JSON (`fdanyone_rerun.body_motion.BodyMotionFile`; build
one in Python and write `serde.json.to_json(file)`). Unknown keys, wrong shapes and non-finite values are refused.

| Key | Shape | Meaning |
| --- | --- | --- |
| `format` | string | `fdanyone.smplx-motion.v1` |
| `fps` | string | `num/den`; must equal the clip rate (48/50/60/120 fps videos become 24/25/30/30) |
| `world` | object | the body in a fixed world: metres, **+Y up**. Origin and heading are free |
| `camera` or `cam_T_world` | object, or `[121, 4, 4]` | exactly one: the same body in the main camera, or that camera's extrinsics (world point to camera point). OpenCV axes: x right, y down, z forward; metres |
| `camera_K` | `[121, 3, 3]` | the main video's pinhole intrinsics, pixels of the upright full frame |
| `keypoints_2d` | `[121, 17, 3]`, optional | COCO-17 `x y score` seen in the main video; without it the body's own joints are projected |
| `source` | string, optional | what fitted the motion; the run records it (`property:episode:body_source`) |

A body object holds SMPL-X parameters (neutral model, 10 betas), float32, one row per frame: `betas` `[121, 10]`,
`body_pose` `[121, 63]` (axis-angle, radians), `global_orient` `[121, 3]` (axis-angle), `transl` `[121, 3]` (metres, added
after the body turns about its pelvis, as the `smplx` package does). Frame `k` is the main video at `start_time + k / fps`.

- **Works**: SMPL-X, and SOMA after conversion (below). **Does not work**: ready skeleton videos (the camera ring is
  computed from the 3D body, so there is no body to frame), gendered or template SMPL-X (fit neutral betas), finger poses
  (hands stay at the model's mean).
- The camera is needed because the framing of the generated views copies how much of the body the main video shows.

### SOMA to SMPL-X

```bash
pixi run -e fdanyone-rerun fdanyone-soma-motion --soma soma.npz --camera camera.json --video front.mp4 --output motion.json
pixi run -e fdanyone-rerun fdanyone-run --run.video front.mp4 --run.motion motion.json
```

In Python: `convert(read_soma_motion(path), camera, source_fps=..., clip_fps=..., ...)` in `fdanyone_rerun.soma_motion`. Give
both commands the same start: `--start-time 2` here, `--run.start-time 2` to `fdanyone-run`.

`--soma` is SOMA-X's own animation file (`soma.io.save_soma_npz`; FORM-HOI ships it):

| Key | Shape | Meaning |
| --- | --- | --- |
| `poses` | `[n, 77, 3]` or `[n, 77, 3, 3]` | rotation per joint, axis-angle in radians or matrices, as `rotation_repr` (`rotvec`, `matrix`) says. With 78 joints the first, `Root`, must be the identity and is dropped |
| `joint_names` | `[77]` | SOMA-X's public joints in its order: `Hips`, `Spine1` ... `RightToeEnd` |
| `absolute_pose` | bool | false: relative to the T-pose; true: relative to the parent joint's axes |
| `transl` | `[n, 3]` | hips position in `unit` (`meters`, `centimeters`, `millimeters`) |
| `identity_model_type` | string | `mhr`, `soma` or `smplx` (neutral) |
| `identity_coeffs` | `[1 or n, 45 / 128 / 10]` | the shape; it must be the same in every frame |
| `scale_params` | `[1 or n, 68]` for `mhr` | body-part scales, the same in every frame; required for `mhr`, optional for `soma`, refused for `smplx` |
| `bone_length_flexibles` | `[1 or n, 6]` | optional, `mhr` only |
| `global_scale` | number above 0 | optional |

The file has no frame rate: give it with `--source-fps`. Without it the command assumes 30 and says so. It prints the length of the
motion and of the clip, warns when the motion and the main video are not equally long, and refuses a motion that does not cover the clip. Its frame 0 is the main video at 0 s. The body is taken
at the time of each of the 121 pictures the run takes from the video. They are source frames as they are when the times agree, else rotations are interpolated along the shortest arc; the command prints which.

`--camera` is the main video's camera in the SOMA file's world: `{"K": [1 or n, 3, 3], "cam_T_world": [1 or n, 4, 4], "up": [x, y, z]}`,
OpenCV axes, metres, pixels of the upright full frame. `up` points against gravity in that world (default `[0, 1, 0]`); the output world is turned so that it is +Y.

How it works: SOMA-X poses its mesh and carries it to SMPL-X's vertices with its published correspondence; a Gauss-Newton
fit then finds every frame's SMPL-X pose and one neutral shape for the clip, on the SMPL-X model the pipeline poses.

Measured on five public FORM-HOI clips (121 frames each, real SOMA fits): the drawn body keypoints are 3.6-5.7 mm off on average (worst
24 mm), the skin without fingers 6.5-10.3 mm; the thighs of strongly bent legs are worst (up to 100 mm). The body is 9.8-16.5 mm from
FORM-HOI's own MHR70 keypoints, which the converter never sees.

The motion is as steady as the source (frame-to-frame jitter equal within 1 %). Round trip SMPL-X -> SOMA -> SMPL-X on a MAMMA clip: the 30
drawn body keypoints come back 10.6 mm off (p95 27, worst 34). The rest is the difference between the two models' skins (14-28 mm at torso,
arms and thighs), not the fit: on a mesh SMPL-X can reach exactly it lands within 0.9 mm. Scores leave out the shoulder and
hip centres: their regressor weighs skin vertices by up to +-200, so skin detail of millimetres shows as centimetres.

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

`skeletons` (conditioning) also holds `/input/reference_NN/video`: what the model sees of each reference video, half size.

Clip data sits on `frame_index` and `video_time`; `/log` holds the progress lines of each layer's stage. Every layer
carries its run record (`run_<layer>`, `simplecv.run_record`).

## The 4D person

After the views, `fdanyone-run` (and the app's second step) trains a 4D Gaussian model of the person on the generated views
(`fdanyone_rerun.person4d`, Open4DGS / TRiGS from `packages/open4dgs`): every view at 704x1280 with the GVHMR SMPL-X body
as the person, BiRefNet mattes in a crop around the projected body, a body-surface init, optionally the MoGe-2 prior,
then TRiGS. It trains on the generated views only; the input videos are not training views. The model is encoded as
Animated SOG and logged as the run's `asog` layer; there is no other output file.
Training steps, by camera layout (`fdanyone_rerun.layouts`):

| layout | app | `fdanyone-run` |
| --- | --- | --- |
| 48 views at three heights | 20,000 | 20,000 |
| every other | 5,000 | 20,000 of a 25,000-step schedule |

Where one number stands, the schedule is as long as the run. 48 views have their own number because it was measured there: on
three public clips, against cameras the model never saw, 20,000 steps instead of 5,000 give 9 % less LPIPS (10 % on the face) for
0.3 dB less PSNR, a little more flicker and about 100 s. "Training steps" under Advanced settings shows the chosen layout's number and keeps one you typed. On the
command line, `--person.train.steps` or `--person.train.schedule-steps` with another number than the default wins over the layout.

The prior is on (`--person.no-prior`; "Depth + normal prior (MoGe-2)" in the app): held-out normal error 30° -> 16°. Six views in
the app take about 2 min on an RTX 5090, less without it.
MoGe-2 runs through TensorRT when monopriors' engine cache already holds an engine for the frames' size on this machine
(built by an earlier `MoGeV2TrtPredictor` run), else through torch. BiRefNet's engine (`open4dgs.birefnet_trt`) is
built on the first run, once per machine (ONNX export ~40-50 s on the CPU, engine build 81 s on an RTX 5090), and once
more on the first run with 16 or more views, whose mattes have their own engine; the mattes then take 16 ms per frame
instead of 42 ms (6 ms with 16 or more views). If the engine cannot be built or loaded, the mattes run in torch and
the run says why; `--person.matte-backend torch` skips TensorRT.

### How the 4D Gaussians are logged

One entity, `/world/person/splats`, in layer `asog` (`<layers-dir>/<segment>/asog.rrd`), logged once, **static**: no
timeline has rows on it. It carries two archetypes (`gsplat_rust_renderer.sog3d.log_asog`):

| Component | Type | Content |
| --- | --- | --- |
| `AnimatedSogSplats3D:format` | Utf8 x1 | `asog/1` |
| `AnimatedSogSplats3D:asog` | UInt8 xN | the whole `.asog` file: Gaussians and their motion |
| `AnimatedSogSplats3D:frame_origin` | Float64 x1 | `0`: the `frame_index` at clip time 0 |
| `AnimatedSogSplats3D:active_threshold` | Float32 x1 | `0.05`: a Gaussian with less temporal weight is not drawn |
| `GaussianSplats3D:centers`, `:quaternions` (xyzw), `:scales`, `:colors` | stock Rerun | a preview: at most 16,384 Gaussians in one pose, the middle of the clip |

`AnimatedSogSplats3D` is our own archetype, not a stock Rerun one. The viewer evaluates the motion at the time cursor, so
the person plays on `video_time` (seconds) and `frame_index` (0-120) with the body and the views in `/world` (metres, Y
up). During training `/train/splats` gets a stock `GaussianSplats3D` snapshot on `train_step`.

**Viewer**: `rerun-canonical` 0.46.1 (`packages/canonical-viewer`; the fleet installs the conda package) plays it.
The app and web pages embed the same build (`gradio-rerun-canonical`, `/rerun-viewer/embed.js`). A stock Rerun viewer shows
only the still preview. In a browser it needs WebGPU.

## Tests

`pixi run -e fdanyone-rerun-dev gate` (lint, typecheck, deadcode, unit, integration). The integration lane runs the
example clip once on the GPU (`FDANYONE_TEST_RUN=<run dir>` reuses a finished run). `tests-golden` compares that run
with the banked reference recording (below).

## App

"Camera layout" offers upstream's four example layouts (6, 24 or 48 views on a full circle, 24 on the front half), and the
viewer shows each one's cameras as soon as it is picked. The example clip on an RTX 5090: 24 views take
about 5 min on the full circle and 5.5 min on the front half (3.5 and 4.5 min without training the 4D person), 48 views about 10 min (7 min without).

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

RTX 5090, quiet host, warm caches, PyTorch capped at 65 % of the card; whole runs with live previews, the app's
training steps and the prior (2027-01-01):

| clip and layout | whole run | views | person |
| --- | ---: | ---: | ---: |
| example, 6 views | 122 s | 60 s | 61 s |
| example, 48 views, 20,000 steps | 601 s | 405 s | 194 s |
| example, 48 views, 5,000 steps (median of 3; 534 s with empty compile caches) | 505 s | 405 s | 98 s |
| public dance clip, 6 views from five input cameras | 150 s | | |
| public dance clip, 24 views on a full circle | 286 s | | |
| example, 24 views on a full circle | 287 s | 206 s | 80 s |
| example, 24 views on the front half circle | 336 s | 256 s | 79 s |

What a run leaves out, and when:

- **Every run on a Blackwell GPU**: the DiT's projections run in MXFP8, in all 30 blocks. Other GPUs run row-wise FP8 in
  blocks 3-26. `FDANYONE_DIT_FP8=0` runs BF16.
- **12 or more views on a full circle at 15 degrees, one input video**: the six proposals stay as six of the views.
- **16 or more views**: BiRefNet reads the person at 512 x 512 instead of 1024 x 1024.
- **16 or more views that do not fit the GPU at full size**: MoGe-2 runs on every 2nd to 6th frame of a view. The views take
  turns, so each frame keeps about 8 views with maps, and the prior's weight grows as much.

With 24 views on a full circle and with 48, real cameras that the model never saw lost at most 0.8 % on the clips used for tuning. On one clip
kept aside for the end (48 views) the worst losses were surface normals 2.4 %, flicker 2.2 % and face 2.0 %; the limits
were 3 %, and 5 % for the face.

24 views on the front half circle lose more depth: 3.5 % on the cameras they cover (1.09 to 1.13 cm) and 8.5 % on one above
them, the mean of three seeds on one clip. The cause is most likely MXFP8. The pictures stay level.

The fused glue (`fdanyone/model/fused.py`, Triton) replaces the eager FP32 RMSNorm + RoPE, LayerNorm + modulation,
gated residuals and FP8 activation quantisation of every block with one pass each; one six-view forward drops from
19.7 to 11.6 s at equal load. What is left is GEMM and attention at the hardware peak.

The 3-step Turbo schedule is opt-in: it is visibly softer (mean per-view SSIM 0.862 against the full-VAE reference,
versus 0.897 for the default).

## Goldens

- `tests-golden` compares a fresh example run (six views, seed 42) with the banked reference recording
  `$FDANYONE_GOLDEN_RRD`, by default `data/golden/example-mxfp8.rrd`: the `views` layer of a run on an RTX 5090 (2027-01-02).
  It is banked as `fdanyone-rerun/golden/example-mxfp8.rrd` in the shared storage area, outside this repository. A GPU without
  MXFP8 skips the test, because row-wise FP8 gives other pixels.
- The floors are a per-view SSIM of 0.97 on average and 0.96 for the worst view, at frames 0/30/60/90/120. Runs of the same code
  are byte-identical and score 1.0. When a library update or other maths changes the pixels, judge the quality against real
  cameras first, then bank a new reference beside the old ones.
- The skeletons are encoded one view at a time. Six in one call want 20 GB: when that is not free, PyTorch catches cuDNN's
  out-of-memory error and tries another convolution, so the views changed with the free GPU memory (worst view 0.905 or
  0.888 for the same code). `tests/test_pose_encoder_memory.py` holds this down.
- Two earlier references stay beside it: `example-fp8.rrd` (row-wise FP8, 2026-11-15), against which the code now scores 0.885 on
  average and 0.822 for the worst view, and `example.rrd` (BF16 and the full VAE), against which the row-wise FP8 code scored 0.897.
