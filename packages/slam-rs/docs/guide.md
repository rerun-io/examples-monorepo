# slam-rs guide

The README shows the main commands. This page holds the details: the lanes and
profiles, decoding, the data the library reads, masks, articulated rigs, macOS and
the package outputs.

## More commands

Run them from `packages/slam-rs`.

```bash
pixi run -e slam-rs slam-rs-gate --tier smoke      # score the two smoke clips against the checked-in baselines
pixi run -e slam-rs slam-rs-download-all           # all 64 recordings, 15.5 GB
pixi run -e slam-rs slam-rs-register               # picks up the new files; idempotent
pixi run -e slam-rs slam-rs-gate --tier release    # three longer clips; --tier listed scores the other five
pixi run -e slam-rs slam-rs-gate --backend cpu     # the same clips on the CPU lane
pixi run -e slam-rs-cuda slam-rs-catalog-layer --segment <id> --output-dir <dir>   # write the layer, register it as slam_rs
pixi run -e slam-rs slam-rs-replay --segment <id> --rrd base.rrd --mask-entity people_mask --mask-rrd masks.rrd  # no features on masked pixels
```

With `--rrd`, `--segment` names the recording's dataset (its prefix, e.g. `msd-g2__...`), which picks the VIO
config and IMU model. Tasks run in `packages/slam-rs`, so give file paths relative to it or absolute.

The gate prints the ATE beside the baseline and pass or fail. On a host that
recorded no baseline, the gate reports the speed clause and does not gate it.
`slam-rs-serve` starts the catalog by hand in its own terminal. Registrations live
in memory, so register again after a restart. More in [reproduce.md](reproduce.md).

## Lanes

Every slam-rs tool runs the frontend on the GPU by default. With no backend flag
(`--backend auto`) it uses the GPU frontend when the host has a Vulkan or Metal
adapter that passes the subgroup check; otherwise it runs on the CPU and prints
one warning that names the reason. `--backend cpu` forces the CPU lane;
`--backend gpu` fails instead of falling back. The estimator always runs on the CPU.

The **GPU lane** runs the frontend as CubeCL kernels through wgpu. Every tool asks
`slam_rs::select_backend` (the Rust CLI directly, the Python tools through
`slam_rs._core`). The GPU lane's estimator runs on one CPU thread; the CPU lane can
use its work pool. The global BA at the end of a sequence runs on the CPU on both
lanes. Both lanes are checked against the same trajectory accuracy gates, each
against its own baselines. The core crate keeps the `gpu-wgpu` cargo feature off by
default, so wasm, iOS and embedded builds stay CPU-only; the pixi build task, the
Python package and the CLI builds turn it on.

The GPU lane uses fused KLT on every device. Each point uses 16 subgroup lanes;
larger power-of-two subgroups hold more than one point group. Templates stay in
registers, and both tracking directions run in one launch per phase. Replay
summaries count the frames that use one-wait, lookahead and packed uploads.

The design decisions are in [design-notes.md](design-notes.md#decision-references).

## Profiles

The **fast profile** is the default. It detects only when camera 0 has lost 15 % of
its keypoints. It solves the whole sliding window at keyframes and only the newest
state between them. KLT stops each level when its update is below 0.05 pixels.
`--profile reference` runs the unmodified dataset configuration. The fast profile's
exit threshold works on both lanes. Speed and accuracy of both profiles:
[benchmarks.md](benchmarks.md#fast-versus-reference-profile).

## Decoding

Every task builds the core first, so no manual build step is necessary. Decoding
follows the same rule as the frontend: NVDEC when CUDA is available, otherwise the
CPU decoder (PyAV with dav1d). Only the `slam-rs-cuda` environment has the CUDA
torch stack for NVDEC. The `slam-rs` environment stays small and portable (Linux
x86-64 and aarch64 without CUDA, and `slam-rs-osx` on macOS), so it decodes on the
CPU and says so once. Two measurements always decode on the CPU: the gate, whose
baselines are frozen on the single-threaded dav1d path, and the RoboCap fleet rows,
which compare machines and so need the same pixels on every machine.

```mermaid
flowchart TB
    subgraph data["Get the data, once"]
        direction LR
        HF[("HuggingFace: msd-rrd")] -->|slam-rs-download-sample, -all| DATA["data/msd-rrd: base, gt, sensor_metadata"]
        DATA -->|slam-rs-register| CAT["local rerun server :51235"]
    end
    subgraph run["Every replay or gate run"]
        direction LR
        CAT2["local rerun server"] --> TOOL["replay / gate"]
        TOOL --> DEC["decode AV1 to gray"]
        DEC --> FE["frontend: pyramid, detect, KLT (CPU or GPU)"]
        FE --> EST["estimator: sliding window (CPU)"]
        EST --> OUT["poses, ATE, Rerun viewer"]
    end
    data ~~~ run
```

The catalog serves the encoded video and the sensor streams. slam-rs decodes them
itself; the estimator only sees grayscale framesets and IMU samples.

## Data

The library reads one thing: a recording in the `exoego:v2` rig schema. One base
`.rrd` per sequence has the rig calibration, one video stream per camera and the IMU
stream. Ground truth and results are separate layers on the same entity paths, and
the catalog stacks them under one recording id. In code the contract is three calls:
`Calibration` is the rig, `Vio.push_imu` takes one IMU sample, and `Vio.track` takes
one synchronized frameset and returns a pose. The Python API:
[design-notes.md](design-notes.md#python-api).

## Masks

Segmentation masks (people, the operator, a selfie stick) keep the frontend off
moving pixels. The mask layer has, per camera, a `SegmentationImage` at
`<camera>/pinhole/<name>` (nonzero = masked) at the resolution it was computed at,
with a static `Transform3D(scale=[W_img / W_mask, H_img / H_mask, 1])` on the same
entity. Masks can be sparser than the video; each frame takes the latest one at or
before it (`slam_rs.frame_masks`). colsfm reads the same layer for its keypoint
masks. The frontend does not detect in, and does not keep a track in, a detection
cell that holds a masked pixel (Basalt's per-frame `img->masks`). Without
`--mask-entity` nothing changes.

## Articulated rigs

Articulated rigs (e.g. a pan/tilt stereo head above a body-mounted IMU) can pass
per-frame camera-to-IMU extrinsics through `Vio::track_with_extrinsics` or
`slam-rs replay --extrinsics <csv>` (`#t_ns,cam_idx,px,py,pz,qx,qy,qz,qw`). Lookahead
overlap is off on articulated frames. When the persistent map backend is on, the map,
GBA and loop closure still use the static `calib.t_i_c` (logged once as a warning).

## macOS

On macOS use `-e slam-rs-osx` for the Rust side: the core, its Metal GPU frontend and
the catalog replay CLI ([crates/slam-rs-cli](../crates/slam-rs-cli/README.md)) against
a catalog on another host. The Python tools (demo, replay, gate, catalog layer) and
registration import dataforge, which is Linux only, and the environment has no `hf`
CLI for the downloads, so those run on Linux. The iPad and iPhone apps:
[apple/README.md](../apple/README.md).

## Package outputs

The package is a pixi-build source dependency with two outputs. `pixi install`
compiles the Rust core once per checkout and installs `slam_rs` with `_core`, `rig`,
`frontend_log`, `config` and `machine`, which import only numpy, jaxtyping, pyserde
and rerun-sdk (0.46, from conda-forge). Add `slam-rs-catalog` from the same source
for the catalog readers, `tracking`, `vio_log`, `trajectory`, `reference` and the
tyro apis; that output expects `simplecv` and `dataforge` from your workspace, as
this monorepo supplies them through `catalog-common`. Pin a commit with
`rev = "<sha>"` once you depend on it.

## Test time under beartype

Under pytest, beartype checks the two annotated frame locals in
`SegmentFeed.framesets` (`image`, `current`) on every decoded frame. This doubles
the `slam-rs-dev` gate (about 63 s instead of 31 s). Time runs outside pytest,
which never loads beartype. If the gate time starts to matter, remove those two
annotations.
