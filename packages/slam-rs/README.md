# slam-rs

<!-- MP4 slam-rs-video-16x9.mp4: drag-drop into GitHub, then put its user-attachments URL here in place of the <img>. -->
<p align="center">
  <img src="docs/media/slam-rs-hero.webp" alt="slam-rs on the MSD MGO07 clip in mono, stereo and 4-camera mode, side by side in the Rerun viewer: the trajectory growing against ground truth, the landmark map, and the tracked keypoints on each camera, with each mode's measured speed and ATE on the CPU and GPU lanes" width="900" />
</p>

Visual-inertial SLAM in Rust. One core tracks 1, 2 or 4+ cameras with an IMU, on the
CPU or on the GPU, on a desktop, a Mac, an iPhone, an iPad or a robot. It reads Rerun recordings
and writes its result back as a Rerun layer.

## Features

<table>
<tr><td><img src="docs/media/icons/cameras.svg" width="40" height="40" align="left" alt="">&nbsp; <b>Mono, stereo or multi-camera + IMU</b><br>1, 2 or 4+ cameras with one IMU, one estimator.</td></tr>
<tr><td><img src="docs/media/icons/lanes.svg" width="40" height="40" align="left" alt="">&nbsp; <b>CPU lane and GPU lane</b><br>The frontend runs as CubeCL kernels through wgpu, or on the CPU. <code>--backend auto</code> picks the GPU when the host has one.</td></tr>
<tr><td><img src="docs/media/icons/gpu.svg" width="40" height="40" align="left" alt="">&nbsp; <b>NVIDIA RTX</b><br>Vulkan frontend; NVDEC video decode in the <code>slam-rs-cuda</code> environment.</td></tr>
<tr><td><img src="docs/media/icons/apple.svg" width="40" height="40" align="left" alt="">&nbsp; <b>Apple Metal</b><br>Mac, iPad and iPhone.</td></tr>
<tr><td><img src="docs/media/icons/robot.svg" width="40" height="40" align="left" alt="">&nbsp; <b>Mobile GPUs</b><br>Adreno 740 (Qualcomm QCS8550, Booster K1 humanoid) and Mali-G610 (Rockchip RK3588, head-worn capture rig).</td></tr>
<tr><td><img src="docs/media/icons/catalog.svg" width="40" height="40" align="left" alt="">&nbsp; <b>Rerun catalog in and out</b><br>Reads any <code>exoego:v2</code> segment from a catalog or a local <code>.rrd</code>; writes a <code>slam_rs</code> layer back.</td></tr>
<tr><td><img src="docs/media/icons/live.svg" width="40" height="40" align="left" alt="">&nbsp; <b>Live</b><br>The Rerun viewer shows the run while it tracks: trajectory, map, keypoints, IMU.</td></tr>
<tr><td><img src="docs/media/icons/devices.svg" width="40" height="40" align="left" alt="">&nbsp; <b>iOS app</b><br>SlamViewer: live SLAM on iPhone and iPad, camera + IMU, with the Rerun viewer in the app.</td></tr>
<tr><td><img src="docs/media/icons/loop.svg" width="40" height="40" align="left" alt="">&nbsp; <b>Loop closing and global BA</b><br>A map backend closes loops and runs a global bundle adjustment at the end.</td></tr>
<tr><td><img src="docs/media/icons/python.svg" width="40" height="40" align="left" alt="">&nbsp; <b>Rust core, Python API</b><br>A PyO3 module; a pixi package that other repos can use.</td></tr>
</table>

## Usage

You need [pixi](https://pixi.sh) and Linux (x86-64 or aarch64) for the Python tools.
macOS runs the Rust core and CLI ([docs/guide.md](docs/guide.md#macos)).

**Install and run the demo.** One command builds the core (a few minutes the first
time), downloads three short [MSD](https://huggingface.co/datasets/pablovela5620/msd-rrd)
clips (about 50 MB), starts a local Rerun catalog, registers the clips and replays the
four-camera clip above in the viewer:

```bash
git clone https://github.com/rerun-io/examples-monorepo.git
cd examples-monorepo/packages/slam-rs
pixi run -e slam-rs slam-rs-demo
```

**Run on a catalog segment.** The catalog stays up after the demo. The replay prints the
ATE against ground truth at the end. `--backend cpu` forces the CPU lane.

```bash
pixi run -e slam-rs slam-rs-replay --segment msd-index__MIO_others__MIO10_short_2_panorama
pixi run -e slam-rs slam-rs-replay --backend cpu --segment msd-index__MIO_others__MIO10_short_2_panorama
```

**Run on a local `.rrd`.** No catalog is necessary. The base recording must state its
IMU model and time shift; for the MSD downloads they are in the `sensor_metadata` layer,
so merge the two first. `--segment` gives the dataset prefix, which selects the VIO config.

```bash
pixi run -e slam-rs rerun rrd merge data/msd-rrd/base/msd-g2__MGO_others__MGO09_short_1_updown.rrd \
  data/msd-rrd/sensor_metadata/msd-g2__MGO_others__MGO09_short_1_updown.rrd -o data/mgo09.rrd
pixi run -e slam-rs slam-rs-replay --segment msd-g2__MGO_others__MGO09_short_1_updown \
  --rrd data/mgo09.rrd --gt-rrd data/msd-rrd/gt/msd-g2__MGO_others__MGO09_short_1_updown.rrd
```

Without a display, add `--rr-config.headless --rr-config.save out.rrd`.

**Write the result to the catalog** as a `slam_rs` layer (NVDEC decode):

```bash
pixi run -e slam-rs-cuda slam-rs-catalog-layer \
  --segment msd-index__MIO_others__MIO10_short_2_panorama --output-dir data/layers
```

**Live on iPhone or iPad.** SlamViewer runs slam-rs on the camera and IMU of an iPhone
or iPad and shows the result in the Rerun viewer in the same app. Build it with Xcode on a Mac:
[apple/README.md](apple/README.md).

<p align="center">
  <img src="docs/media/ipad-slamviewer-live.webp" alt="SlamViewer on an iPad in live mode: the camera frustum and landmarks in 3D, the camera image with its tracked keypoints, gyroscope and accelerometer plots, tracking at 59.6 fps" width="720" />
</p>

**From Python** (in the `slam-rs` environment, with the demo catalog up):

```python
from slam_rs.config import load_slam_config
from slam_rs.reference import load_benchmarks
from slam_rs.tracking import run_segment
from slam_rs.trajectory import ate

settings = load_slam_config()  # slam.toml: the catalog URL and one VIO config per dataset
segment = load_benchmarks(settings).by_id("msd-g2__MGO_others__MGO07_mapping_easy")
run = run_segment(settings, segment, backend="auto")  # "cpu" or "gpu" forces a lane
print(f"{run.framesets} framesets, {run.lost} lost, {ate(run.estimate, run.ground_truth).summary()}")
```

The frame-by-frame API (`Vio.push_imu_batch`, `Vio.track`):
[docs/design-notes.md](docs/design-notes.md#python-api).

**From another repo.** slam-rs is a pixi-build package. This `pixi.toml` compiles the
core once and installs `slam_rs`:

```toml
[workspace]
name = "my-project"
channels = ["https://prefix.dev/conda-forge"]
platforms = ["linux-64"]
preview = ["pixi-build"]

[dependencies]
python = "3.12.*"
slam-rs = { git = "https://github.com/rerun-io/examples-monorepo", subdirectory = "packages/slam-rs" }
```

Pin a commit with `rev = "<sha>"`. The second output, `slam-rs-catalog`, adds the
catalog readers and tools: [docs/guide.md](docs/guide.md#package-outputs).

## Results

<!-- MP4 slam-rs-speedup-euroc-mh01.mp4: drag-drop into GitHub, then put its user-attachments URL here in place of the <img>. -->
<p align="center">
  <img src="docs/media/speedup-poster.webp" alt="Two Rerun views of EuRoC MH_01 side by side: the GPU lane before the December 2026 speed work at 97 fps and after it at 1,114 fps, the same trajectory, ATE 1.43 and 1.45 cm" width="900" />
</p>

EuRoC MH_01, stereo + IMU, 3,682 framesets. Speed is end to end (frames divided by wall
time, with the final loop closing and global BA). ATE is the RMSE after SE(3) alignment.

| Chip (device) | CPU lane | GPU lane |
|---|---:|---:|
| NVIDIA RTX 5090 (desktop) | 683 fps · 1.59 cm | 1,114 fps · 1.45 cm |
| Apple M4 (Mac mini) | 555 fps · 1.53 cm | 636 fps · 1.65 cm |
| Apple A20 Pro (iPad mini) | 536 fps · 1.53 cm | 600 fps · 1.60 cm |
| Qualcomm QCS8550 / Adreno 740 (Booster K1 humanoid) | not measured ¹ | 181 fps · 1.37 cm |
| Rockchip RK3588 / Mali-G610 (head-worn capture rig) | not run | 108 fps · 1.38 cm |

Camera modes, MSD MGO07 (1,596 framesets), RTX 5090, end to end:

| Mode | CPU lane | GPU lane |
|---|---:|---:|
| Mono + IMU ² | 1,904 fps · 1.76 cm | 2,041 fps · 2.22 cm |
| Stereo + IMU | 1,356 fps · 1.85 cm | 1,940 fps · 1.70 cm |
| 4 cameras + IMU | 787 fps · 1.19 cm | 1,638 fps · 0.75 cm |

Measured on 2026-12-15 at `3fecc1662`, the top of the PR stack that merged as [#1048](https://github.com/rerun-io/examples-monorepo/pull/1048),
[#1049](https://github.com/rerun-io/examples-monorepo/pull/1049) and [#1050](https://github.com/rerun-io/examples-monorepo/pull/1050). Main has changed since. One warm-up and one timed run per cell.

- Before that work (`30a69f4c3`), the desktop ran MH_01 at 73 fps · 1.81 cm (CPU lane)
  and 97 fps · 1.43 cm (GPU lane).
- ¹ On the QCS8550 (Booster K1), the CPU-lane warm-up stopped at 97 °C, before the timed run.
- ² Mono tracks 1,471 of 1,596 framesets.
- The A20 Pro row adds an iOS timing patch to `3fecc1662`.

## Going further

- [docs/guide.md](docs/guide.md): more commands, lanes and profiles, decoding, masks,
  articulated rigs, data, macOS.
- [docs/benchmarks.md](docs/benchmarks.md): all 64 MSD recordings against Basalt, where the time goes, other hosts.
- [docs/reproduce.md](docs/reproduce.md): the whole dataset, EuRoC, TUM-VI, the gate, your own catalog.
- [docs/design-notes.md](docs/design-notes.md): core modules, the Python API, design decisions.
- [apple/README.md](apple/README.md): the iPad and iPhone apps.
- [crates/slam-rs-cli/README.md](crates/slam-rs-cli/README.md): the native replay CLI.
