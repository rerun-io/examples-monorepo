# Monoprior Architecture

Monoprior is a library for monocular geometric priors: depth estimation (metric and relative), surface normal estimation, and multi-view geometry recovery. It wraps several state-of-the-art models behind a unified predictor API, logs results to Rerun for 3D visualization, and exposes both CLI tools and a Gradio web UI.

## Model families

### Metric depth (absolute scale in meters)

Predict depth maps with real-world scale. Defined in `monopriors/models/metric_depth/`.

| Predictor class | Model | Source |
|---|---|---|
| `UniDepthMetricPredictor` | UniDepth | [lpiccinelli-eth/UniDepth](https://github.com/lpiccinelli-eth/UniDepth) |

Base class: `BaseMetricPredictor`
Output: `MetricDepthPrediction(depth_meters, confidence, K_33)`

### Relative depth (scale-invariant)

Predict depth/disparity without absolute scale. Defined in `monopriors/models/relative_depth/`.

| Predictor class | Model | Source |
|---|---|---|
| `DepthAnythingV1Predictor` | Depth Anything V1 | [LiheYoung/Depth-Anything](https://github.com/LiheYoung/Depth-Anything) |
| `DepthAnythingV2Predictor` | Depth Anything V2 | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) |
| `MoGeV1Predictor` | MoGe V1 | [microsoft/MoGe](https://github.com/microsoft/MoGe) |
| `UniDepthRelativePredictor` | UniDepth (relative mode) | [lpiccinelli-eth/UniDepth](https://github.com/lpiccinelli-eth/UniDepth) |
| `MoGeV2RelativePredictor` | MoGe V2 | [microsoft/MoGe](https://github.com/microsoft/MoGe) |
| `MarigoldV2RelativePredictor` | Marigold V2, depth or see-through depth | [huawei-bayerlab/marigold-v2](https://github.com/huawei-bayerlab/marigold-v2) |

There is also a `BaseVideoRelativePredictor` for temporal video depth (`VideoDepthAnythingPredictor`), which takes `UInt8[ndarray, "T H W 3"]` frame sequences and returns per-frame predictions with temporal consistency.

Base class: `BaseRelativePredictor`
Output: `RelativeDepthPrediction(disparity, depth, confidence, K_33)`

### Surface normals

Predict per-pixel surface normal direction. Defined in `monopriors/models/surface_normal/`.

| Predictor class | Model | Source |
|---|---|---|
| `DSineNormalPredictor` | DSINE | [baegmon/DSINE](https://github.com/baegmon/DSINE) |
| `StableNormalPredictor` | Stable Normal Maps | [Stable-X/StableNormal](https://github.com/Stable-X/StableNormal) |
| `OmniNormalPredictor` | OmniData | [EPFL-VILAB/omnidata](https://github.com/EPFL-VILAB/omnidata) |
| `MoGeV2NormalPredictor` | MoGe V2 | [microsoft/MoGe](https://github.com/microsoft/MoGe) |
| `MarigoldV2NormalPredictor` | Marigold V2 | [huawei-bayerlab/marigold-v2](https://github.com/huawei-bayerlab/marigold-v2) |

Base class: `BaseNormalPredictor`
Output: `SurfaceNormalPrediction(normal_hw3, confidence_hw1)`

### Albedo

Predict the colour of the surfaces without the light on them. Defined in `monopriors/models/albedo/`.

| Predictor class | Model | Source |
|---|---|---|
| `MarigoldV2AlbedoPredictor` | Marigold V2 | [huawei-bayerlab/marigold-v2](https://github.com/huawei-bayerlab/marigold-v2) |

Base class: `BaseAlbedoPredictor`
Output: `AlbedoPrediction(albedo_hw3)`, linear RGB

### Shared networks

Two models serve several families, so their predictors share one network per process. It goes when the last of them goes.

- **Marigold V2** (`models/marigold_v2.py`): one Qwen backbone of 14 to 20 GiB for depth, see-through depth, normals and
  albedo. `shared_marigold_v2()` returns it, `predict_pixels()` gives raw pixels, and each family's `marigold_v2.py` says what
  they mean. The transformer blocks run in a TensorRT engine or in PyTorch (`backend`). Depth takes its range, camera and sky from MoGe V2.
  `models/marigold_v2_engine.py` exports the blocks, quantizes them to FP8 with the committed activation ranges
  (`marigold_v2_ranges.rrd`) and builds the engine once per machine. `apis/build_marigold_v2_engine.py` builds it ahead of the
  first use, or measures the ranges again.
- **MoGe V2** (`models/moge_v2/predictor.py`): every `MoGeV2TorchPredictor` of one encoder uses the same `MoGeModel`.

### Multi-view geometry (DMap / LoopMap / VGGT / G3T)

Recovers camera poses and dense depth from unposed image collections. The common data model lives in `monopriors/models/multiview/multiview_model.py`; backend loading and pose conventions live in `multiview_predictor.py`.

| Predictor class | Model | Source |
|---|---|---|
| `MultiviewPredictor` | DMap (default: LoopMap with refined cameras), LoopMap, VGGT, or gravity-aligned G3T | Selected by `MultiviewPredictorConfig.model_name` |

Output: one `MultiviewPred` per camera containing RGB, depth, confidence, and calibrated intrinsics/extrinsics. Point clouds are materialized separately from these predictions.

Each backend declares its input grid (`input_size`, `patch_size`): VGGT and G3T take 518 px on patch 14, LoopMap 512 px on patch 16.

**LoopMap** ([facebookresearch/loopmap](https://github.com/facebookresearch/loopmap), weights `facebook/loopmap` pinned to a revision, FAIR noncommercial licence, gated) is a post-trained VGGT-Ω that runs its aggregator several times. Without access to the gated weights, loading fails with a message that names the repo and says how to pick `vggt` instead. `MultiviewPredictorConfig.loopmap` sets the pass count (default 4, exactly 4 passes) and opt-in adaptive stopping (stops early once the latent tokens settle; `loops` is then the upper bound); both are read per call, so changing them reuses the loaded model. LoopMap's `accelerate` / `memory_efficient` presets are fixed at load, and a change reloads the predictor (each backend names its load-time settings in `load_settings`). LoopMap has no confidence head: its predictions carry `confidence_mask=None` and a `valid_mask` that drops depth edges, and `run_multiview_geometry` keeps every valid pixel instead of a confidence percentile. Like VGGT it predicts no gravity, so up is estimated from the cameras (the base-class default; only G3T keeps its predicted gravity). Where gravity from the model is required, use G3T: `calibrate_synced_videos --gravity model` accepts only `g3t`, and exo-calib uses G3T on purpose. LoopMap's Triton kernels find `ptxas` through the activated pixi environment: run it with `pixi run` (or direnv), since the env's Python started without activation fails Triton's probe on Blackwell and falls back to slower PyTorch kernels. At load the backend prints which kernel backend `accelerate` resolved to, and warns on CUDA when it is not Triton. `config.loopmap.precision="fp16"` (per call, default `"bf16"`) computes the fused transformer blocks of the Triton path in FP16. On an RTX 5090 a call took 17 to 18 % less time with 4 and 8 photos and 8 % less with 30, not less with one or two, with the same peak memory; on five HO-Cap and FORM-HOI clips the depth error against the sensors changed by at most 0.5 %. LoopMap has no such setting, so `loopmap_precision.py` replaces its choice of dtype for the calling thread and turns on PyTorch's FP16 accumulation. That switch is one for the whole process: while such a call runs, FP16 matrix products of other models in other threads accumulate in FP16 too. DMap runs its own bf16 trunk and does not read the setting.

**DMap** (`recipes/dmap-src`, `dmap_refinement.py`) is the default backend: `MultiviewPredictorConfig.model_name` holds the default for the CLIs and both Gradio apps. mv-api's pipeline sets `loopmap` (its environment has no DMap, and it stretches its frames, which DMap's one focal length per photo cannot describe), and exo-calib sets `g3t` for its gravity. It reads the photos themselves, so its backend derives from `MultiviewBackend` directly; the other three derive from `ResizedBatchBackend`, which resizes the photos to the model's grid. One LoopMap run (four passes, full-precision weights; `config.loopmap` does not apply) gives the starting cameras, the depth and the features that DMap's matcher reads. `matched_inputs` matches the photos and `register` solves poses, focal lengths and a depth per matched pixel; the principal point stays at the image centre. `combine` keeps LoopMap's depth, scaled per photo by the median ratio to DMap's: it has more pixels and is about as accurate within a photo. DMap's own depth agrees better between photos, but is not returned. `MultiviewPredictorConfig.dmap.focal` is read per call: a focal length per photo (default) is better on camera rigs, a shared one is slightly better for one fixed-zoom camera. DMap solves only the photos it can link (a 16th of a photo matched with confidence); the others keep LoopMap's camera, moved into the refined world by the similarity between the two solutions, and have `camera_refined=False`. A set that DMap cannot refine at all gets LoopMap's own result with the reason in `loopmap_only`. For no overlap, and for photos from one spot (LoopMap's cameras lie closer together than 1 % of the depth, so no parallax ties the depth scales of the photos together), the refiner returns its LoopMap run; for one photo, photos of different shapes and too little GPU memory, the backend unloads DMap and runs `LoopMapBackend`. Known weak case: on ARKitScenes video frames LoopMap alone was closer on 15 of 19 sets.

### Depth completion

Refines sparse or noisy depth using an RGB guide. Defined in `monopriors/models/depth_completion/`.

| Predictor class | Model | Source |
|---|---|---|
| `PromptDAPredictor` | PromptDA | [PromptDA](https://github.com/AnyQuantAI/PromptDA) |
| `ZipDepthPromptPredictor` | ZipDepth-PromptDA | [ZipDepth](https://github.com/fabiotosi92/ZipDepth) |

Base class: `BaseCompletionPredictor`
Output: `Float32[Tensor, "b h w"]` metric depth in metres. `CompletionDepthPrediction` is a compatibility-only legacy container, not the current predictor return type.

### Composite models

`monopriors/models/monoprior/monoprior_models.py` combines depth + normals into a single call:

```
MonoPriorModel (abstract)
 └── DsineAndUnidepth
      ├── metric depth  → UniDepthMetricPredictor
      └── surface normals → DSineNormalPredictor
```

Output: `MonoPriorPrediction(metric_pred, normal_pred)`

## Predictor API pattern

Every model family exposes per-model configuration dataclasses with a common ``setup`` method:

```python
from monopriors.models.relative_depth import DepthAnythingV2Config

predictor = DepthAnythingV2Config(encoder="vits").setup(device="cuda")
result: RelativeDepthPrediction = predictor(rgb=rgb_hw3, K_33=None)
```

Tyro-facing tools use subcommand unions built from named default configs. All predictors have a `set_model_device()` method for moving weights between CPU/GPU.

## Core data types

All arrays use jaxtyping annotations for dtype and shape.

```
MetricDepthPrediction
  depth_meters : Float[ndarray, "h w"]     # absolute depth in meters
  confidence   : Float[ndarray, "h w"]
  K_33         : Float[ndarray, "3 3"]     # camera intrinsics

RelativeDepthPrediction
  disparity    : Float32[ndarray, "h w"]   # inverse depth (scale-free)
  depth        : Float32[ndarray, "h w"]   # 1/disparity (scale-free)
  confidence   : Float32[ndarray, "h w"]
  K_33         : Float32[ndarray, "3 3"]

SurfaceNormalPrediction
  normal_hw3      : Float[ndarray, "h w 3"]
  confidence_hw1  : Float[ndarray, "h w 1"]

MultiviewPred
  rgb_image       : UInt8[ndarray, "H W 3"]
  depth_map       : Float32[ndarray, "H W"]
  confidence_mask : Float32[ndarray, "H W"]
  pinhole_param   : PinholeParameters
```

Camera parameters use `simplecv.camera_parameters.PinholeParameters` which bundles `Intrinsics` (K matrix + resolution) and `Extrinsics` (both `cam_T_world` and `world_T_cam` directions).

## Module map

```
monopriors/
  __init__.py
  depth_utils.py                  # depth<->disparity, depth->points, edge masks, intrinsics estimation
  depth_edges.py                  # LoopMap's depth-edge rule on the GPU (mask of the multi-view backends)
  scale_utils.py                  # scale-shift alignment (relative->metric)
  rr_logging_utils.py             # Rerun logging helpers for depth/normal predictions
  dc_utils.py                     # Frame reading and video I/O

  models/                         # Model families + factories
    metric_depth/                 # Metric depth predictors + factory
    relative_depth/               # Relative depth predictors + factory
    surface_normal/               # Normal predictors + factory
    albedo/                       # Albedo predictors + factory
    marigold_v2.py                # Marigold V2 backbone behind three families
    marigold_v2_engine.py         # Its TensorRT engine: export, quantization, build, runtime
    moge_v2/                      # MoGe V2 torch and TensorRT predictors
    multiview/                    # LoopMap/VGGT/G3T/DMap multi-view geometry
    depth_completion/             # PromptDA depth completion
    monoprior/                    # Composite model (depth + normals)
      monoprior_models.py         # MonoPriorModel / DsineAndUnidepth

  apis/                           # High-level inference pipelines (tyro configs)
    relative_depth_inference.py   # Single-image relative depth → rerun
    multiview_inference.py        # Multi-view depth + pose recovery → rerun + COLMAP export
    multiview_calibration.py      # Multi-view calibration with SAM2 + pose optimization
    polycam_inference.py          # Polycam dataset processing
    vda_inference.py              # Video Depth Anything temporal inference
    promptda_polycam.py           # PromptDA on Polycam data

  gradio_ui/                      # Gradio web UI components
    depth_compare_ui.py           # Side-by-side model comparison
    multiview_calibration_ui.py   # Multi-view calibration UI

  data/                           # Dataset loaders
    nerfstudio_data.py            # Nerfstudio transforms.json format
    sdfstudio_data.py             # SDFStudio meta_data.json format

  third_party/                    # Vendored model implementations
    depth_anything_v2/            # DepthAnything V2 model code
    dsine/                        # DSINE surface normal code
    promptda/                     # PromptDA + DINOv2 backbone
    unidepth/                     # UniDepthV2, inference only
    video_depth_anything/         # Video DepthAnything temporal module
```

## CLI tools

Entry points are organized under `tools/` in three subdirectories. All are exposed as pixi tasks (run with `pixi run -e monoprior <task>`).

### tools/demos/ — CLI demo scripts

| Script | Pixi task | What it does |
|---|---|---|
| `relative_depth.py` | `relative-depth` | Single-image relative depth + rerun viewer |
| `multiview_depth.py` | `multiview-depth` | VGGT multi-view inference, exports COLMAP format |
| `multiview_calibration.py` | `multiview-calibration` | Multi-view refinement with SAM2 |
| `video_depth.py` | `video-depth` | Video Depth Anything temporal inference |
| `polycam_inference.py` | `polycam-inference` | Process Polycam dataset with DsineAndUnidepth |
| `promptda_polycam.py` | `promptda-polycam` | PromptDA depth completion on Polycam data |
| `surface_normals.py` | `surface-normals` | Surface normal model inference |

### tools/apps/ — Gradio web UIs

| Script | Pixi task | What it does |
|---|---|---|
| `depth_compare_app.py` | `depth-compare-app` | Depth comparison UI with Rerun viewer |
| `calibration_app.py` | `calibration-app` | Multi-view calibration UI |
| `multiview_geometry_app.py` | `multiview-geometry-app` | Multi-view geometry UI |
| `metric_depth_app.py` | `metric-depth-app` | Metric depth estimation UI |
| `depth_alignment_app.py` | `depth-alignment-app` | Depth alignment UI |

### tools/utils/ — Packaging, conversion, deployment

| Script | Pixi task | What it does |
|---|---|---|
| `hf_spaces_launcher.py` | (startup helper) | Checks environment, kills port 7860, launches Gradio |
| `upload_to_hf.py` | `upload-hf` | Upload wheel to HuggingFace |
| `nerfstudio_to_sdfstudio.py` | (manual) | Convert Nerfstudio format to SDFStudio |
| `view_sdfstudio.py` | (manual) | View SDFStudio data |

## Inference pipelines

### Single-image depth

```
RGB image (h, w, 3)
  → [optional] estimate intrinsics from FOV
  → predictor(rgb, K_33)
  → MetricDepthPrediction | RelativeDepthPrediction
  → depth_to_points() → 3D point cloud
  → depth_edges_mask() → filter flying pixels
  → log to Rerun (pinhole + image + depth + points)
```

### Multi-view (DMap / LoopMap / VGGT / G3T)

```
Image set [N images]
  → preprocess (crop/pad to the backend's grid: 518 px / patch 14, LoopMap 512 px / patch 16)
  → selected backend → backend-neutral tensor predictions
      ├── pose_encoding_to_extri_intri → camera poses
      ├── depth maps per view
      └── confidence masks (LoopMap: depth-edge masks instead)
  → normalize the backend's world convention to +Z up
  → multidepth_to_points → combined point cloud
  → [optional] MoGe refinement via scale-shift alignment
  → voxel downsampling (binary search for target count)
  → log to Rerun (3D spatial view + per-camera 2D tabs)
  → [optional] export COLMAP-format poses
```

### Depth comparison (Gradio)

```
Pick a photo and two models (relative or metric), press Run
  → a worker thread predicts, the quick model first, then the normals
  → each result is logged under its slot (left, right) at median depth 1, as a surface and as sparse points
  → the bytes stream to the Gradio Rerun viewer as soon as each model is ready
```

## Rerun integration

`rr_logging_utils.py` provides:
- `log_relative_pred()` / `log_metric_pred()` — log camera transform, pinhole, RGB, depth, confidence, and back-projected point cloud
- `create_compare_depth_blueprint()` — side-by-side 3D + 2D views for model comparison
- `surface_mesh()` / `surface_cloud()` — a depth map for a web page. Rerun 0.46 copies every `Points3D` to the GPU on each
  frame, so a full-resolution cloud (1.4 M points) turns at 35 fps on an M4; the same surface as a mesh turns at 150+

The depth-comparison app logs into an `rr.RecordingStream` on a worker thread and yields the bytes of its `binary_stream()` to the
`gradio-rerun` viewer; the other Gradio callbacks use `@rr.thread_local_stream()` + `rr.binary_stream()`.

Multi-view inference creates tabbed blueprints grouping cameras 4 per tab, with depth/filtered-depth/MoGe-depth sub-tabs per camera.

## Utility modules

| Module | Key functions |
|---|---|
| `depth_utils` | `estimate_intrinsics`, `depth_to_points`, `multidepth_to_points`, `depth_edges_mask`, `depth_to_disparity`, `disparity_to_depth`, `clip_disparity` |
| `scale_utils` | `compute_scale_and_shift` (least-squares alignment of relative depth to metric), `compute_scale`, `get_interpolate_frames` |

Pose orientation/centering is provided by `simplecv.camera_orient_utils.auto_orient_and_center_poses` (PCA-based, numpy), imported in `apis/multiview_inference.py`.

## Runtime type checking

pytest-beartype (`beartype_packages = ["monopriors"]` in `pyproject.toml`) installs the beartype claw while pytest runs, enabling runtime shape/dtype enforcement on every jaxtyping-annotated function and dataclass in the package. Outside pytest beartype is never imported, so there is zero overhead.
