# dataforge

One package for dataset work: **download → convert → register → view**.
Train and eval are the designed-for second half.

The full design — decisions, evidence from a 9-system study, and the ranked
work plan — is in **[docs/dataforge-design-report.html](docs/dataforge-design-report.html)**
(single self-contained file; open it in a browser).

Every dataset dataforge converts, what its source ships and what we log from it, is in
**[docs/datasets.md](docs/datasets.md)**.

## Run it

dataforge runs in one env, `dataforge` (`dataforge-dev` for tests), with CUDA torch on `linux-64` and `linux-aarch64`;
there is no CPU-only env and no macOS lane. Decoding is on NVDEC: without it a step stops with an error that names the
cause (no torchcodec, torch sees no CUDA device, an ffmpeg without `scale_cuda`/`transpose_cuda`, NVDEC failed). Only
steps that are CPU by design (gray tiles, JPEG, an Insta360 layer configured `cpu`) decode on the CPU.

From the repo root, with `<dataset>` one of `robocap`, `selfcap`, `wildcap`, `msd`, `lamaria`, `show3d`, `vslam-lab`, `euroc`, `tum-vi`, `arkitscenes`:

```bash
# 1. Catalog server, in a tmux session so it outlives your shell. Registrations
#    live in its memory only: if it restarts, repeat step 4 for each dataset.
tmux new -d -s dataforge-catalog 'pixi run -e dataforge --frozen dataforge-serve'   # rerun server on :51235

# 2. Fetch the raw corpus, or verify a local one (--root <dir> if it is not at the default).
#    Only a dataset that fetches per sequence takes --sequences here; the others refuse it
pixi run -e dataforge --frozen dataforge-download <dataset>

# 3. One rrd per sequence per layer; existing rrds are skipped. Convert reads only local raw files; once a sequence's layers
#    are written it deletes the raw files its download fetched (DataforgeDataset.raw_files; --keep-raw keeps them).
#    Our own captures and raw data that cannot be fetched again stay.
#    --sequences belongs to the dataset, so it goes AFTER the dataset subcommand, as one list:
#    <dataset> --sequences <key> <key>. An entry names a sequence key, a recording id or one
#    part; a dataset that downloads per sequence takes the keys its doc names instead
pixi run -e dataforge --frozen dataforge-convert <dataset>               # <dataset> --sequences <key> ... | --force

# 4. Register the rrds and the dataset's two blueprints
pixi run -e dataforge --frozen dataforge-register <dataset>              # --catalog-url <url>

# 5. Open one recording straight from disk
pixi run -e dataforge --frozen dataforge-view --rr-config.headless <dataset>   # <dataset> --sequences <key>: exactly one recording
```

Steps 2-4 take `--tier smoke|bench|small|full|<N>gb` before the dataset; iterate on `smoke` ([Tiers](#tiers)).

Open the catalog with `rerun rerun+http://127.0.0.1:51235`, or a web viewer
with `?url=rerun+http://<host>:51235`. Reload the viewer after re-registering;
it caches catalog entries. The `register` and `view` tasks set
`RERUN_INSECURE_SKIP_HOST_CHECK=1`, as every catalog task in this workspace
does: the local catalog and the rrds it is handed are served over plain
`rerun+http` on the loopback or the tailnet, with no certificate to check.

`view` opens **every** layer of the chosen recording — `base/` and, when msd has
written one, `gt/`. They share a recording id, so the viewer merges them.

### Your own footage (wildcap)

wildcap takes bare mp4s — no calibration, no metadata, no sync. Because one
catalog dataset holds one camera layout (see *Blueprints*), each corpus gets a
`--corpus` name:

```
data/raw/wildcap-<corpus>/<capture>/exo/*.mp4      one file per static camera
data/raw/wildcap-<corpus>/<capture>/ego/*.mp4      optional: one head-mounted device's streams
```

```bash
pixi run -e dataforge --frozen dataforge-convert  wildcap --corpus <corpus> --root data/raw/wildcap-<corpus>
pixi run -e dataforge --frozen dataforge-register wildcap --corpus <corpus> --root data/raw/wildcap-<corpus>
```

That registers dataset `dataforge.<tier>.wildcap-<corpus>`. `.mov` is skipped with a warning
(remux: `ffmpeg -i in.mov -c copy out.mp4`).

### Monado SLAM Datasets (msd)

[`collabora/monado-slam-datasets`](https://huggingface.co/datasets/collabora/monado-slam-datasets)
(CC-BY 4.0) ships each VR-headset sequence as a zip of PNG frames plus csv
sensor logs — about 350 GB in total. `download` lists the device on the Hub,
writes that listing to `<root>/M_monado_datasets/<device_dir>/sequences.json`
(so `discover` runs offline), and fetches the calibration and the archives of
the selected sequences (`--sequences`; every sequence of the device without it).
`convert` reads only those local files: it streams each sequence's PNGs straight
into the AV1 encoder, writes the rrds, and deletes the archive (`--keep-raw`
keeps it). A sequence whose archive is not on disk is refused with the
`dataforge-download msd --device <d> --sequences <key>` to run.

One sequence is **two** rrds plus **one** sidecar under one recording id, so the
catalog stacks the rrds as layers of one segment: `base/` holds the video, the
IMU and the magnetometer, and `gt/` holds the ground truth — the temporal
`world_T_rig` on the rig node at the archive's full ~1 kHz rate, the whole path
as a static `LineStrips3D` at `/world/runs/gt/trajectory`, a per-pose two-point
`LineStrips3D` at `/world/runs/gt/trail` that the default blueprint shows through
a −10 s cursor-relative window, and the root `ViewCoordinates`.

`sensor_metadata` holds the headset IMU's noise model, read from the device's
`extras/calibration.json` (basalt: per-axis densities that must be equal, else the
convert fails), as `ImuCalibration` on `/world/rig_00/imu_00`, and
`ImuTimeShift(applied_ns=0)`: every MSD stream shares one device clock, so nothing
is shifted. slam-rs's catalog feed needs both.

All three layers follow [the layer rule](#the-layer-rule). Only `base` needs the
archive, so the one member `gt` still needs afterwards — `gt/data.csv`, a few MB
at 1 kHz — is published verbatim to `sidecars/<recording_id>/gt.csv`, and `gt` is
built from that plus the accelerometer and clock origin read back out of the base
rrd. A whole-corpus gt rebuild is therefore `rm gt/*.rrd`, a `dataforge-convert`
and a `dataforge-register --replace`: seconds per sequence, no network, no
encode. `sensor_metadata` needs only the calibration, so `rm sensor_metadata/*.rrd`
and a convert rebuild it the same way. A full conversion stages the three rrds and
the sidecar and publishes them back to back, so a corpus never holds a base rrd
whose gt pass died halfway.

One headset is one catalog dataset, because a catalog dataset holds one default
blueprint and the three headsets have different camera counts:

| `--device` | catalog dataset | cameras | magnetometer |
| --- | --- | --- | --- |
| `index` | `dataforge.<tier>.msd-index` | 2 × 960×960 @ ~54 fps, `kb4` fisheye | no |
| `g2` | `dataforge.<tier>.msd-g2` | 4 × 640×480 @ ~30 fps, `pinhole-radtan8`, all four mounted rolled a quarter turn | yes |
| `odyssey` | `dataforge.<tier>.msd-odyssey` | 2 × 640×480, `pinhole-radtan8` | yes |

Every device keeps upstream's default calibration — `kb4` on the Index, the
`pinhole-radtan8` rational model on the G2 and Odyssey+ — so each camera node
states its `camera_model`, and a radtan8 camera also carries that model's
validity radius as `distortion_valid_radius`.

**Frames are encoded upright.** Each camera is rotated by the quarter turn that
aligns image-up with the headset up, both derived from the calibration, and its
calibration is rotated with it; the turn is stored as `image_rotation_cw_deg` on
the camera node. One uniform rule, so the Index's and the Odyssey+'s upright
cameras answer zero turns and are byte-for-byte unchanged, while all four of the
G2's rolled cameras (90°, 90°, 270°, 270°) stop showing the room sideways.

```bash
export DATAFORGE_OUTPUT_ROOT=<rrd dir>      # layer rrds (default data/dataforge/rrd): fast storage with room
pixi run -e dataforge --frozen dataforge-download msd --device index --sequences MIO09_short_1_updown MIO10_short_2_panorama
pixi run -e dataforge --frozen dataforge-convert msd --device index --sequences MIO09_short_1_updown MIO10_short_2_panorama
pixi run -e dataforge --frozen dataforge-convert msd --device index --sequences MIO_others   # an entry that names a part takes every sequence under it
pixi run -e dataforge --frozen dataforge-convert msd --device index   # every listed sequence; each needs its archive downloaded
pixi run -e dataforge --frozen dataforge-register msd --device index

# Regenerate just the gt layer across the corpus: no archive is read (sensor_metadata: same, its own folder)
rm <rrd dir>/gt/msd-index__*.rrd
pixi run -e dataforge --frozen dataforge-convert msd --device index
pixi run -e dataforge --frozen dataforge-register --replace msd --device index
```

`--root` is the raw tree (it defaults to `$DATAFORGE_RAW_ROOT/msd`,
`packages/dataforge/data/raw/msd` when that is unset): the listing, the
calibration and the downloaded archives, which stay until their sequence
converts. Put it on fast storage with room for the selection's archives — the
Index and G2 long sessions alone are 66 and 55 GB; `download` prints the
selection's total before it fetches. While a sequence converts, one camera's
extracted PNGs (split archives only) and the temp mp4s also live in `work/`;
they are removed after the sequence whether it converted or not.

Three of the corpus's sequences ship as Info-ZIP multi-volume sets
(`.z01 … .zip`), which Python's `zipfile` cannot read; those go through the `7zz`
CLI (the conda-forge `7zip` package), one camera directory extracted at a time.

Two of a device's claims are **not** in the corpus — its world up axis and its
follow frame — so both are measured or derived, written down in `MSD_DEVICES`,
and re-checked with a warning on every convert. The evidence, the per-device
answers, and the format decisions behind the clock, the camera models and the
ground-truth repair are in **[docs/msd.md](docs/msd.md)**.

### LaMAria (lamaria)

[LaMAria](https://github.com/cvg/lamaria) (ETH CVG) is an Aria Gen1 egocentric
SLAM benchmark served from a plain Apache-indexed archive at
[cvg-data.inf.ethz.ch/lamaria](https://cvg-data.inf.ethz.ch/lamaria/): one VRS
per sequence (897 MB to 10 GB), a published body-frame calibration, and — for
the training split — dense pseudo ground truth plus surveyed control points.

`download` reads the archive's index pages, resolves each selected sequence's
split and ground truth, writes `<root>/manifest.json`, and fetches the small
files and then each VRS (resuming, and retrying a stalled transfer up to four
times); `convert` encodes the three camera streams to AV1, writes the rrd,
removes its temp mp4s and deletes the VRS (`--keep-raw` keeps it). The raw tree is the *official*
layout, so the upstream evaluation tools run on it unchanged:

```
<root>/<split>/<seq>/raw_data/<seq>.vrs
<root>/<split>/<seq>/aria_calibrations/<seq>.json
<root>/<split>/<seq>/ground_truth/pGT/<seq>.txt
<root>/<split>/<seq>/ground_truth/control_points/<seq>.json
```

```bash
export DATAFORGE_OUTPUT_ROOT=<rrd dir>                               # layer rrds (default data/dataforge/rrd): fast storage with room
export DATAFORGE_FFMPEG=<ffmpeg with av1_nvenc>                       # see "Environment variables" below
pixi run -e dataforge --frozen dataforge-download lamaria                 # --sequences A B C
pixi run -e dataforge --frozen dataforge-convert lamaria --sequences R_01_easy
pixi run -e dataforge --frozen dataforge-convert lamaria                  # every sequence, one at a time
pixi run -e dataforge --frozen dataforge-register lamaria                 # --catalog-url <url> goes first
```

Unset, `--sequences` means the five training sequences worth 18.2 GB of VRS
(`R_01_easy`, `R_04_medium`, `R_11_5cp`, `sequence_1_19`, `sequence_4_11`) at
`download` — both upstream collections, all three difficulty tiers, one
low-light capture, and every ground-truth shape — and every sequence the
manifest holds at `convert`, so a narrower `download --sequences` needs no flag
at all afterwards. A name the archive does not list is a hard error at
`download`; a sequence whose ground-truth files are not on disk is announced and
skipped at `convert`. `--root` holds the raw VRS until each rrd exists: put it on
fast storage with room.

One sequence is one recording, `lamaria__<seq>`. The rig frame is **imu-right**,
which is what the published calibration uses as its body frame, so the rig node
states `reference = "imu_00"` and every logged `rig_T_sensor` is directly
comparable with that file's `T_b_s`. `cam_00` is camera-slam-left (480×640 gray,
20 fps), `cam_01` camera-slam-right, `cam_02` camera-rgb (1408×1408, 10 fps);
`imu_00` is imu-right (identity `rig_T_imu`, since it *is* the rig) and `imu_01`
imu-left, 129 mm away and rotated. Aria Gen1 records its cameras sideways, so
our frames and every pixel coordinate on them — the pinholes and the
control-point detections alike — are turned **90° clockwise** from LaMAria's
published files, and the calibration is turned with them
(simplecv's `fisheye624.rotate_cw90`, projectaria-tools'
[`rotate_camera_calib_cw90deg`](https://facebookresearch.github.io/projectaria_tools/docs/data_utilities/core_code_snippets/calibration)
repeated operation for operation, which swaps the image size, moves the principal point to `(h - 1 - cy, cx)` and
turns `device_T_cam` about the optical axis), so the scene is upright and the
calibration still describes it. The capture property `image_rotation_cw_deg`
records the turn; the pGT is *not* turned, because it poses the published,
unrotated camera. Everything comes out of the VRS device calibration (its `calib_json` tag, read by `dataforge.aria`): the
published JSON has no RGB camera and no imu-left, and is used to cross-check the
transform chain rather than to build it.

`video_time` is Aria's raw DEVICE clock in nanoseconds with **no shift**, so a
pseudo-GT row's own timestamp lands on its frame 1:1. The base layer therefore
logs no transform on the rig node and no root `ViewCoordinates`: the `gt` layer
establishes the world frame and owns both. The ground-truth files are downloaded
and kept for it.

#### The gt layer

One sequence is **two** rrds under one recording id, so the catalog stacks them
as layers of one segment: `base/` holds the video and the two IMUs, and `gt/`
holds everything the published ground truth establishes.

```
/                                      ViewCoordinates = RIGHT_HAND_Z_UP (static)
/world/rig_00                          Transform3D = world_T_rig, one row per pGT stamp
/world/runs/gt/trajectory              LineStrips3D, the whole path (static)
/world/runs/gt/trail                   Points3D, one per pose — the Follow view's −10 s window
/world/gt/control_points               Points3D, labelled, static (surveyed sequences only)
/world/rig_00/cam_MM/pinhole/cp_uv     Points2D at the detection stamps (SLAM pair only)
```

The pGT poses camera-slam-left, and the schema animates the rig, so every pose
is composed: `world_T_rig = world_T_cam0 @ inv(rig_T_cam0)`, with `rig_T_cam0`
straight out of the published `cam0.T_b_s` (which the VRS device calibration
agrees with to 5e-16, so this layer needs no VRS). The transform is logged
child-to-parent, i.e. the stored value *is* `world_T_rig`, so every camera
frustum rides it.

Both world frames are Z-up (MPS's own for `R_01`…`R_10`, Switzerland's LV95/LN02
grid for everything from `R_11` on; the gt properties record which as
`gt_world`), and the surveyed points follow §5 of
[`exoego_schema.md`](../simplecv/docs/exoego_schema.md). What `convert` measures
and what it refuses is stated once each, at `WORLD_UP_MIN_FRACTION_OF_G` and
`CONTROL_POINT_MAX_DISTANCE_M` in `datasets/lamaria.py`. Measured on the corpus:
all five default sequences read **+z** at 0.92 to 1.01 of |g|, and on the three
surveyed ones every levelled point comes within 0.7 m of the walk.

Both layers follow [the layer rule](#the-layer-rule) to the letter, which is why
lamaria is its reference implementation: the gt layer is built from the published
ground truth, the published calibration and imu-right's accelerometer read back
out of the base rrd, so a whole-corpus gt rebuild is seconds per sequence with no
network at all. A sequence the archive publishes no ground truth for (the whole
test split) writes no `gt` rrd and is done once its base rrd exists. `register`
then registers both layers under one dataset:

```bash
# --catalog-url belongs to the verb, so it precedes the dataset subcommand
OUT="$HOME/datasets/dataforge-rrd"   # the convert's DATAFORGE_OUTPUT_ROOT: fast storage with room
RERUN_INSECURE_SKIP_HOST_CHECK=1 DATAFORGE_OUTPUT_ROOT="$OUT" \
  pixi run -e dataforge --frozen dataforge-register --catalog-url rerun+http://127.0.0.1:9988 lamaria
```

### SHOW3D (show3d)

SHOW3D (Rim et al., CVPR 2026) is a back-rig plus Quest 3 hand-object capture; [docs/show3d.md](docs/show3d.md) opens with the papers, the capture system, how the labels were made and what ships. It converts one subject/scene into layers sharing the recording ID
`show3d__<subject>__<scene>`. `download` fetches the two indexes and subject
profiles, then prints the plan. `convert` fetches one scene bundle at a time,
atomically publishes base → hand_pose → captions → object_pose → object_mesh → hand_mesh, and removes only
the source MP4s unless `--keep-raw`. Each layer skips its own existing file unless
`--force` is set. Retained sidecars rebuild annotations without reading video.

```bash
export DATAFORGE_OUTPUT_ROOT="$HOME/datasets/dataforge-rrd"   # fast storage with room
export DATAFORGE_FFMPEG="$(command -v ffmpeg)"                 # it must offer av1_nvenc; see "Environment variables"
pixi run -e dataforge --frozen dataforge-download show3d
pixi run -e dataforge --frozen dataforge-convert show3d --sequences SPI102/keyboard_toss-away_83ef LYA722/birdhousetoy_shaking_8eca --keep-raw
pixi run -e dataforge --frozen dataforge-convert show3d --split train
pixi run -e dataforge --frozen dataforge-register show3d
pixi run -e dataforge --frozen dataforge-view --rr-config.headless show3d --sequences SPI102/keyboard_toss-away_83ef
```

Object scenes come first, followed by remaining train and test scenes. Seven
zero-frame AZH822 index rows are skipped with a reason. Scene metadata is the
source of truth after fetch. `--root` defaults to `data/raw/show3d`; work clips
are cleaned beneath its `work/` directory, including on failure.

| Layer | Status | Contents |
| --- | --- | --- |
| `base` | Available | Video, calibration, headset motion, frame metadata, face boxes (`boxes/face`), root AnnotationContext, `capture` census and `episode` metadata |
| `hand_pose` | Available | COCO-133 keypoints with per-joint confidence (`world/gt/coco133_xyz`), shipped headset pixels (`coco133_uv`), joint angles, wrist poses, confidence, verbatim profile |
| `object_pose` | Available | Sparse object transforms, every-frame confidence, coverage, headset FOV and nearest-palm census |
| `captions` | Available | Markdown instruction and all structured caption fields |
| `object_mesh` | Available for 22 aliases | Static HOT3D BOP GLB, matched by name; unsupported texture extension stripped |
| `hand_mesh` | Available | Translucent UmeTrack meshes, static topology and frame-aligned world vertices; ≈8× `hand_pose`; see [docs](docs/show3d.md) |

Consumers can leave `hand_mesh`
unregistered to avoid its storage cost; a follow-up can coarsen its clock.
HOT3D BOP models are renumbered across releases, so mesh IDs resolve by name.
Download discards `KHR_texture_transform` UV transforms so Rerun 0.38.1 can load
the GLBs, then deletes the raw GLBs after the stripped assets are saved.
The keyboard golden requires `in_ego_fov_fraction < 0.05`;
it is not always behind both cameras. Source poses remain unchanged.

`/world` is the moving back-rig frame, right-handed Y-up. `rig_00` holds
rig0…rig7 at fixed `cam_00`…`cam_07` indices; `rig_01` holds the two headset
cameras. Distances are metres. Every temporal column has `video_time` (source
seconds minus the first timestamp) and the upstream `frame_index` sequence.
The default layout is the shared exo/ego layout (see *Blueprints*): 3D with the
instruction under it, both headset views in the right column, and the eight back-rig
cameras along the bottom, face boxes hidden; table cards decode headset0 only.

Video uses ffmpeg NVDEC → AV1 NVENC with CPU grayscale decode as fallback at 60 fps, GOP 60,
no B-frames, then Mp4Reader remux. CQ 36 was chosen from the
[measured table](docs/show3d.md#video-measurement-and-encoder-decision).
Each recording records the Hub commit it was built from as
`property:capture:hf_revision`; the config defaults to a pinned commit and `--revision` accepts only a full SHA.

### Gen-HumanWholeBody (genrobot)

GenRobot's DAS-Ego corpus on the Hub (`genrobot2025/Gen-HumanWholeBody`, pinned commit):
15,943 MCAPs, 8.8 TB, each one episode of a worn six-camera fisheye rig with VIO, IMU, an
SMPL-X body22 skeleton, two MANO-tracked hands and task annotations. `download` writes the
pinned listing only; `convert` fetches one MCAP at a time, verifies its sha256, writes the
sidecar and five layers, and deletes the MCAP. The camera H.264 is passed through (one SPS flag
cleared), so the base layer is about the size of the MCAP.

```bash
# rrds go to data/dataforge/rrd in the package, on local disk (DATAFORGE_OUTPUT_ROOT overrides it); copy them to shared storage afterwards
pixi run -e dataforge --frozen dataforge-download genrobot
pixi run -e dataforge --frozen dataforge-convert --tier small genrobot   # 100 GB of rrds, stratified over the task domains (Tiers)
pixi run -e dataforge --frozen dataforge-register --tier small genrobot   # dataforge.small.genrobot
```

| Layer | Contents |
| --- | --- |
| `base` | Six H.264 fisheye video streams with per-frame exposure, the double-sphere calibration and `rig_T_cam`, `world_T_rig` from the VIO, the IMU, `/frames`, the task instruction, `capture` and `episode` properties |
| `pose` | COCO-133 from the body22 positions and both hands' 21 bones, the body22 skeleton, wrists, MANO parameters and the shipped hand flags |
| `actions` | Coarse segments and fine sub-segments as `StateChange` tracks (one lane each in a `StateTimelineView`) |
| `projections` | COCO-133 and body22 projected through each camera's double-sphere lens |
| `hand_mesh` | MANO meshes, written per hand only when its joints land within 2 mm of the shipped bones |

The conventions (solved from the data: GenRobot documents none of them), the clocks and every
shipped topic are in [docs/genrobot.md](docs/genrobot.md).

### Gen-HumanEgo (gen-humanego)

The hands release of the same DAS-Ego corpus (`genrobot2025/Gen-HumanEgo`, pinned commit): 44,632 MCAPs,
62 TB, 1,848 hours, no body track, plus camera2's metric depth. It shares the whole-body converter
(`DasEgoDataset` in `dataforge/das_ego/`: readers, lenses, clock, calibration, MANO check) and adds a `depth` layer.

```bash
RAW="$HOME/datasets/gen-humanego/raw"                           # raw MCAPs: fast storage with room
export DATAFORGE_OUTPUT_ROOT="$HOME/datasets/gen-humanego/rrd"   # pipeline output, same rule
pixi run -e dataforge --frozen dataforge-download gen-humanego --root "$RAW"
pixi run -e dataforge --frozen dataforge-convert --tier 1000gb gen-humanego --root "$RAW" \
  --shard-index 0 --num-shards 8   # one process per shard
pixi run -e dataforge --frozen dataforge-register --tier 1000gb gen-humanego   # dataforge.1000gb.gen-humanego; --catalog-url for a remote catalog
```

| Layer | Contents |
| --- | --- |
| `base` | As Gen-HumanWholeBody: six H.264 fisheye streams, double-sphere calibration, VIO `world_T_rig`, IMU, `/frames`, task |
| `depth` | camera2's Ego-Depth (512x416), decoded from GenRobot's PredZ float16 and stored as a 10-bit AV1 `DepthVideoStream`, on its own `cam_06` node |
| `depth_pinhole` | The same depth resampled onto a 120-degree pinhole grid (`cam_07`), which the 3D view back-projects correctly |
| `pose` | COCO-133 hand slots, wrists, MANO parameters, shipped flags and detector scores, the VIO path |
| `actions` | Coarse and fine `StateChange` tracks |
| `projections` | The hands projected through each camera's double-sphere lens |
| `hand_mesh` | MANO meshes per hand within 2 mm of the shipped bones; the left root convention is found per episode |

**The 1 TB set.** The release does not fit the NAS, so `--tier 1000gb` takes a task-stratified selection ([Tiers](#tiers)):
each of the 236 task folders in turn gives its next episode until the estimated rrds reach 1 TB. The run of
2026-11 used the retired `--budget-tb 1.0`, which counted MCAP bytes: 838 episodes covering all 4 domains, 38 scenes, 91 categories and 236 tasks, 1 to 4 episodes per
task (domestic_services 633, business 166, industry 35, agriculture 4). Tasks, not episodes, are the unit of
diversity: one task folder alone holds 11,297 episodes of the release, and an episode-proportional sample
would be a quarter "random daily work". Each MCAP is deleted once its layers are written and checked; only the
rrds stay: 835 episodes converted, 1.01 TB on the NAS SSD (1.01 times the MCAPs, 0.49 TB of it millimetre depth), registered
on the Spark catalog as `dataforge-gen-humanego-subset`. Three episodes ship a corrupt audio schema that Rerun's
MCAP reader cannot open; they are listed in `timing/unconverted.json`.

Differences from the whole-body release, the depth codec and the subset are in
[docs/gen-humanego.md](docs/gen-humanego.md).

### GSI RoboCap-10k (gsi-robocap)

GSI's public RoboCap-10k (1.38 M episodes, 128 TB, no sign-in) ships one rrd per episode: six H.265 views, SLAM, hands,
GSI's MANO parameters (no vertices), timed captions and provenance. `download` takes the named episodes from the public
manifest (sha256-checked, kept as shipped); `convert` writes base, pose, projections and actions (captions as
`StateChange` lanes, extras as typed properties) without decoding a video; the GPU step `dataforge-soma-x` (its
own `dataforge-soma-x` environment) poses GSI's MANO and fits SOMA-X hands to it, written as the `hand_mesh` layer at
XLO in EgoHand's look, with each frame's fit and joint errors.

`dataforge-ingest` runs all four as one overlapped pipeline per episode (raw episodes in RAM only, layers published to
`DATAFORGE_OUTPUT_ROOT` once, registration in batches); it is the recommended path:

```bash
pixi run -e dataforge-soma-x --frozen dataforge-ingest --catalog-url <url> gsi-robocap --episodes-file <ids.txt>   # or --sequences <episode_id> ...
```

The four steps, for a raw tree you keep or one step on its own:

```bash
R="$HOME/datasets/robocap-10k"
pixi run -e dataforge --frozen dataforge-download gsi-robocap --root "$R" --sequences <episode_id> ...
pixi run -e dataforge --frozen dataforge-convert gsi-robocap --root "$R" --sequences <episode_id> ...
pixi run -e dataforge-soma-x --frozen dataforge-soma-x --dataset gsi-robocap --sequences <episode_id> ...
pixi run -e dataforge --frozen dataforge-register --catalog-url <url> gsi-robocap --root "$R"
```

On 100 episodes `dataforge-ingest` takes 26.3 s against 74.8 s for the four steps (2.84x, medians of three alternating
runs, every run verified). The timing and verification harness lives on the unmerged branch `dataforge/e2e-bench` (closed
PR #976). GSI's MANO encoding, the fit, the errors, the layers and the timing are in
[docs/gsi-robocap.md](docs/gsi-robocap.md).

### SLAM benchmarks through VSLAM-LAB (vslam-lab)

[VSLAM-LAB](https://github.com/VSLAM-LAB/VSLAM-LAB) fetches some thirty SLAM
benchmarks and rewrites each sequence into one layout (`calibration.yaml`,
`rgb.csv`, `groundtruth.csv`, `rgb_<i>/`, `depth_<i>/`, `imu_0.csv`), so one
converter, `datasets/vslam_lab.py` over the readers in `vslam_lab_source.py`,
covers them all. `--benchmark` picks the VSLAM-LAB directory and the catalog
dataset, one per benchmark because each has its own sensor layout:

| `--benchmark` | VSLAM-LAB dir | dataset | streams | ground truth |
| --- | --- | --- | --- | --- |
| `rgbdtum` | `RGBDTUM` | `vslam-lab-rgbdtum` | RGB 640×480 @ 30 Hz + registered depth (`depth_factor` 5000) | motion capture, the camera's optical centre |
| `7scenes` | `7SCENES` | `vslam-lab-7scenes` | Kinect RGB + registered depth | KinectFusion camera poses (`pose.txt`) |
| `kitti` | `KITTI` | `vslam-lab-kitti` | stereo pair, no IMU | odometry `poses/NN.txt`, cam0 |

EuRoC MAV has its own converter, [`euroc`](#euroc-mav-euroc), from the raw
ASL tree: VSLAM-LAB writes EuRoC's `rgb.csv` by row count, which pairs frames
taken up to 20.6 s apart where one camera has frames the other lacks
(V2_03_difficult, MH_04_difficult). `--benchmark euroc` stays only for the
published `vslam-lab-euroc` layers; the EuRoC notes below describe it.

A further benchmark is one `BENCHMARKS` entry: its camera, depth and IMU
counts, its ground truth, and the two claims its files do not make, the world
up axis and where the rig looks (each entry's comment says what it was
measured on).

VSLAM-LAB fetches the tree (`pixi run -e vslamlab download-sequence <dataset>
<sequence>` in a VSLAM-LAB clone, whose `set-benchmark-path <dir>` writes to
`<dir>/VSLAM-LAB-Benchmark`, the default `--root` when
`DATAFORGE_RAW_ROOT=<dir>`); `download` verifies it and, on EuRoC, extracts the
ground truth described below.

```bash
export DATAFORGE_RAW_ROOT=<dir>                                # holds VSLAM-LAB-Benchmark/
export DATAFORGE_OUTPUT_ROOT=<rrd tree>
pixi run -e dataforge --frozen dataforge-download vslam-lab --benchmark rgbdtum
pixi run -e dataforge --frozen dataforge-convert vslam-lab --benchmark rgbdtum --sequences rgbd_dataset_freiburg1_xyz
pixi run -e dataforge --frozen dataforge-register vslam-lab --benchmark rgbdtum
```

One sequence is up to three layers under `vslam-lab-<benchmark>__<sequence>`:
`base` (one AV1 video per camera at its pinhole, `rig_T_cam` = the yaml's
`T_BS`; depth as a 10-bit AV1 `DepthVideoStream` of 6 mm codes, from the
sensor's 16-bit PNGs over `depth_factor`, on the RGB camera's pinhole, to which it is
registered, coloured by its video; the IMU), `gt` (world_T_body on
`rig_00`, its path and trail, the root `ViewCoordinates`) and, where
`calibration.yaml` carries an IMU noise model, `sensor_metadata` (simplecv's
`ImuCalibration` on the IMU node). The rig frame is VSLAM-LAB's body frame,
so `rig_00`'s `reference` names the sensor whose `T_BS` is the identity:
`cam_00` on TUM, `imu_00` on EuRoC.

vslam-lab is the one exception to [the layer rule](#the-layer-rule): it keeps no
sidecars. The converter never deletes the VSLAM-LAB tree, so `gt` and
`sensor_metadata` read the sequence's ground-truth csv and `calibration.yaml` in
place, the only copy there is: no layer can be rebuilt from a stale one. Delete
the frames (and EuRoC's zips, after `download`) once base is published; keep
those small files. `convert` reads and checks them before it writes any layer, so
a refused sequence leaves the published layers as they were, even under `--force`.

Other pipelines register their prediction layers on these segments: any run
source under `/world/runs/` other than `gt`. `dataforge-register` and
`dataforge-publish-blueprints` read the catalog's schema and lay out what it
holds: each prediction's path in a palette colour, taken in name order (`gt`
stays green), and one pane per depth or image entity a prediction logs. A
consumer that wants its own legend or layout subclasses `VslamLabDataset` and
overrides `catalog_blueprints` (`segment_blueprint` and `card_blueprint` take a
`path_colors` legend).

`video_time` carries the benchmark's own nanosecond stamps, **unshifted**
(Unix epoch on both), so a trajectory read back from the catalog lines up
1:1 with the upstream file and with any estimate stamped on the same clock;
`frame_index` is the row of `rgb.csv`. Two facts of VSLAM-LAB's conversion a
consumer should know: on TUM, `rgb.csv` pairs each RGB frame with the nearest
depth frame (within 20 ms) and gives both the RGB stamp; on EuRoC, VSLAM-LAB
writes `groundtruth.csv` from TUM's `supp_v2` files, cam0 positions at 20 Hz
with a constant placeholder quaternion, which is not a body pose. So each
`BENCHMARKS` entry names its ground truth and that file's reader explicitly:
TUM's is `groundtruth.csv`; EuRoC's is EuRoC's own
`mav0/state_groundtruth_estimate0/data.csv` (world_T_imu0, 200 Hz), which
`download` copies verbatim out of the sequence zip VSLAM-LAB keeps
(`<EUROC>/<room>/<seq>/<seq>.zip`, unless its retention is MINIMAL) to
`<seq>/state_groundtruth_estimate0.csv`, read by the same EuRoC reader as
msd's gt. After that the zip may go.

### TartanAir V2 (tartanair)

[`theairlabcmu/tartanair2`](https://huggingface.co/datasets/theairlabcmu/tartanair2)
(revision `0d2d145e`, the one COLMAP's benchmark pins) ships each environment
as one zip per camera that holds every trajectory. `download` reads each zip's
central directory and fetches only the chosen trajectories' members
(`--trajectories <Env>/<easy|hard>/P0NN ...`) of the IMU zip and the `--camera-set`'s
camera zips, so the default fisheye subset is about 5 GB instead of 35 GB of whole zips.
It can restart: a member already on disk at its size is skipped, and every member's CRC
is checked. `dataforge.hub_zip` resolves each zip once to its CDN URL and fetches the
members' byte spans as up to 32 parallel `Range` requests.

One trajectory converts three ways, one catalog dataset per `--camera-set`, so
the same motion runs through each camera model: `pinhole` (`lcam_front` +
`rcam_front`), `fisheye` (`lcam_fish` + `rcam_fish`, 195 deg equidistant as
`kannala_brandt` with zero coefficients) and `equirect` (`lcam_equirect`, as
`equirectangular`). The IMU (100 Hz, noise-free, from the pose spline) is the
rig reference; its synthetic noise model says so. The module docstring states
the NED-to-RDF axes, the Z-up world, the clock and the pixel-centre convention.

```bash
pixi run -e dataforge --frozen dataforge-download tartanair --camera-set fisheye --root <raw>
DATAFORGE_OUTPUT_ROOT=<rrd> pixi run -e dataforge --frozen dataforge-convert tartanair --camera-set fisheye --root <raw>
```

### Insta360 (insta360)

Local device captures: each `.insv` clip directly in `--root` is one sequence. The base is the chunk stream of
`insta360_io.InsvReader` (`packages/insta360-io`): the cameras, exposure and IMU as the reader gives them, and each
lens re-encoded to AV1 at most 1920 pixels wide (one halving of the X5's 3840; an Insta360 exception to the ~3 MP
cap, `dataforge/dual_fisheye_video.py`), its camera scaled to that size with `c' = (c + 0.5) s - 0.5`; lens `k` is
`cam_0k` whichever track holds it (`stream_id`). dataforge adds its exoego tags. The panorama and cube layers read
their pixels and their cameras from the base. Each lens is a
camera with its factory model, `mei_v6` (`mei_v3` without a V6 string), posed in the IMU frame through the device
profile. What the file does not carry (IMU-to-rig rotation, lever arm, frame-time model, readout, IMU noise) is a
measured record in insta360-io's `insta360_profiles.toml`, chosen by the clip's camera type, lens type, frame
rate and readout. A clip of an unmeasured body (or outside every measured mode) converts without one: the reader
warns and records why, the IMU gets no pose and no noise model, and slam-rs refuses the recording. One profile
serves every resolution of a body (the X4 Air at 1920 and 3840): the lens intrinsics come from the clip at its
track size. The reader's module docstring (`insta360_io/reader.py`) states the frames, the clock and the
rolling-shutter convention.

By default a conversion writes the `base` layer only. `--panorama` also writes the derived `panorama` layer: the RGB
equirectangular stitch of the two lens cameras at twice the lens width (3840x1920 at 1920; `--pano-width`), AV1 on
NVENC, on the frame times. On `--pano-device cuda` (default) the stage stays on the GPU (NVDEC, remap, NVENC) and
the two lenses meet across an optical-flow seam in a ±5 deg band (`--pano-band-deg`) on NVIDIA's flow engine (NVOF,
from the driver); on `cpu` the band is the plain feather (no NVOF there; NVENC still encodes). About 43 s for clip
B's 7,730 framesets on an RTX 5090. Run it again with the flag to add the layer beside bases already written; a
layer that exists is skipped, so a panorama written by an older converter (gray, 1920x960) stays until `--force`.

```bash
DATAFORGE_OUTPUT_ROOT=<rrd> pixi run -e dataforge --frozen dataforge-convert insta360 --root <dir with .insv clips>
DATAFORGE_OUTPUT_ROOT=<rrd> pixi run -e dataforge --frozen dataforge-convert insta360 --root <dir with .insv clips> --panorama
```

Viewer layout (`datasets/insta360_blueprint.py`): three tabs with one skeleton, an overview of the walk, a follow view
and the source's own pictures. **SLAM**: slam-rs's map and VIO path, both lenses with the tracked keypoints and the
people mask, the IMU as a strip. **colsfm**: the cloud growing with the walk and the six cube faces with their masks.
**Comparison**: both paths, rigs and clouds in one world, and the colsfm layer's `position_difference` (metres from
the slam-rs prior). Each path is a trail over the last 8 s of the cursor, and its whole path and slam-rs's loops show
only from the last frame on; the raw slam-rs run and colsfm run green to red along the walk, with start and end dots,
and in Comparison slam-rs is flat grey. The overviews turn slowly (one turn in 75 s). With the `--cube-view` layer the
colsfm tab plays the faces at every frame on colsfm's `rig_view`. A `--panorama` layer adds a fourth tab. Each follow
view is rooted at the level follow frame of the run its tab shows, `/world/runs/<run>/follow` (slam-rs writes one per
run: the run's position, turned about the world's up axis towards the walk), so the horizon holds while the stick
swings: the causal VIO in the SLAM tab, the final path (colsfm's prior) in colsfm and Comparison; on clip 007 the two
part by 16 m at 65 s. No view draws a grid or a floor. The runs draw their rigs in the dataset's own layout (camera,
`pinhole`, picture): slam-rs's live rig references the lens frames (its window frames show their frusta, not their
pictures), colsfm's cube rig the face frames (`VideoFrameReference` into the base's `VideoStream`s, nothing encoded
again). The overviews frame the walk when the catalog dataset holds one walked segment: run
`dataforge-publish-blueprints` after the SLAM layer is registered. Otherwise the viewer frames them.

Poses to the panorama (for colsfm / COLMAP `EQUIRECTANGULAR`). slam-rs tracks the two lens cameras and reports the
rig pose `T_world_imu` (the rig reference is `imu_00`). The panorama frame has camera 0's axes and its origin at the
midpoint of the two camera centres, so one rigid transform from the base statics takes a pose to the panorama
camera `C`: `T_world_C = T_world_imu * T_imu_cam0 * T_cam0_C`, with `T_imu_cam0` the inverse of the `cam_00`
`Transform3D` and `T_cam0_C = (Ry(+90 deg), c1 / 2)`: `c1` is camera 1's centre in camera 0 (from the `cam_00` and
`cam_01` `Transform3D`s), and `Ry(+90 deg) = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]` because COLMAP centres its image on
`+Z_C` while the panorama centres camera 0's hemisphere at a quarter of the width (`+Z_C` = camera 0's `+X`).
COLMAP's `cam_from_world` is `T_world_C` inverted. The panorama has one centre and ignores the lens-centre baseline
(33.3 mm on the X4 Air, 31.9 mm on the X5) outside the seam band: each half is read from its own lens. With the profiles' zero lever
arm the panorama centre is the IMU origin.

### ASL-format datasets: EuRoC MAV (euroc) and TUM-VI (tum-vi)

EuRoC MAV and TUM-VI ship each sequence as the same `mav0/` tree (ETH ASL's
format: `cam<N>/data.csv` + PNGs, `imu0/data.csv`, a pose csv), so one
converter, `datasets/asl.py`, writes both. Each dataset is an `AslLayout` on its
config: where its calibration is and how it reads, which csv is the ground
truth, its noise model, its world's up axis and the follow view. A third
dataset in this format is one more layout. Both keep only the frames the two
cameras took at the same stamp; a frame only one camera has is dropped and
counted in the capture properties (`unpaired_cam0`, `unpaired_cam1`). Every
stream keeps the dataset's own nanosecond stamps, unshifted. Like vslam-lab,
they keep no sidecars: the derived layers read the sequence's small files in
place.

#### EuRoC MAV (euroc)

`datasets/asl_euroc.py` converts the raw ASL tree, one directory per sequence
(`MH_01_easy` ... `V2_03_difficult`, extracted under `--root` by `download` from
ETH's room archives). One sequence is three layers under `euroc__<name>`:

- `base`: cam0 and cam1 as AV1 videos at their pinholes, radtan4 from each
  `cam<N>/sensor.yaml` (basalt's `pinhole-radtan8` with a zero tail and no
  validity radius), `rig_T_cam` = the file's `T_BS` (the body frame is the
  IMU's: `imu0`'s `T_BS` is the identity, and the converter refuses a file
  where it is not); the 200 Hz IMU;
- `gt`: `state_groundtruth_estimate0`, world_T_imu0 at 200 Hz, every sample
  (ASL's fit of the Vicon or Leica poses and the IMU). It starts 0.9-2.4 s
  after the first frame and ends about 1 s before the last; one span;
- `sensor_metadata`: Basalt's EuRoC IMU noise model (`euroc_ds_calib.json`) as
  `ImuCalibration` on the IMU node, with `ImuTimeShift.applied_ns` 0, not the
  values in `imu0/sensor.yaml`: an 11-sequence slam-rs A/B chose it
  ([docs/euroc.md](docs/euroc.md) has both value sets, the A/B and the
  follow-up).

Stereo pairs on the raw tree: eight sequences have the same stamps in both
cameras; MH_04_difficult drops 1 cam0 frame (2032 pairs), V1_02_medium 1 cam1
frame (1710), V2_03_difficult 1 cam0 and 415 cam1 frames (1921; cam0 runs at
10 Hz in stretches from 21.4 s on). Not converted: `leica0` and `vicon0` (the
raw tracker measurements the ground truth is fitted to) and `pointcloud0` (the
Vicon Room's laser scan, a static map a later layer can add).

```bash
export DATAFORGE_OUTPUT_ROOT=<rrd tree>
pixi run -e dataforge --frozen dataforge-download euroc --root <dir> --sequences V1_02_medium   # drop --sequences for all 11
pixi run -e dataforge --frozen dataforge-convert --jobs 2 euroc --root <dir>
pixi run -e dataforge --frozen dataforge-register euroc --root <same dir>
```

#### TUM-VI (tum-vi)

`datasets/asl_tumvi.py` converts the raw ASL tree of TUM-VI's 512x512 16-bit
release (`dataset-<name>_512_16/`, fetched and extracted under `--root` by `download`), with the
readers in `asl_tumvi_source.py`. One sequence is three layers under
`tum-vi__<name>` (`room1`, `magistrale4`, ...):

- `base`: cam0 and cam1 as AV1 videos at their KB4 pinholes (Kalibr's
  equidistant model; `rig_T_cam` = `T_cam_imu` inverted, the rig frame is
  the IMU's), only the frames both cameras share by stamp (the capture
  properties count the rest), the 200 Hz IMU. The PNGs carry ~12
  significant bits (steps of 16); the 8-bit video keeps the top 8;
- `gt`: mocap0, world_T_imu0, every sample. Outside the motion-capture room
  there is none, so corridor, magistrale and slides runs have ground truth at
  their start and end only; `property:gt:span_*` lists the spans between
  gaps over 1 s (in-room occlusions split them too: room2 has 6);
- `sensor_metadata`: `dso/imu_config.yaml` as `ImuCalibration` on the IMU node,
  with `ImuTimeShift.applied_ns` 0.

```bash
export DATAFORGE_OUTPUT_ROOT=<rrd tree>
pixi run -e dataforge --frozen dataforge-download tum-vi --root <dir> --sequences corridor4   # drop --sequences for all 28
pixi run -e dataforge --frozen dataforge-convert --jobs 2 tum-vi --root <dir>   # --processes N for converters that hold the GIL
pixi run -e dataforge --frozen dataforge-register tum-vi --root <dir>
```

### Environment variables

| variable | default | purpose |
| --- | --- | --- |
| `DATAFORGE_OUTPUT_ROOT` | `packages/dataforge/data/dataforge/rrd` | where rrds, blueprints and sidecars go; set it for convert **and** register |
| `DATAFORGE_RAW_ROOT` | `packages/dataforge/data/raw` | where raw corpora are fetched to; the exoego datasets default `--root` to `$DATAFORGE_RAW_ROOT/<dataset command>` (both HOT3D devices share `hot3d`), with source subfolders such as UmeTrack's `raw_data/` inside |
| `DATAFORGE_FFMPEG` | the env's ffmpeg | an ffmpeg with hardware encoding, used both to re-encode B-frame sources (most phone HEVC) and to encode image sequences. Without `av1_nvenc` the encoder refuses to start rather than falling back to a software encode that looks like a hang. Check yours with `ffmpeg -hide_banner -encoders \| grep av1_nvenc` |
| `DATAFORGE_NVENC_SLOTS` | `6` | Positive integer limiting machine-wide concurrent dataforge NVENC sessions. Use the same value across simultaneous jobs. |

Paths in `--root` and the defaults above are relative to
`packages/dataforge/` (the tasks run there).

## Tiers

Every dataset shares the same tiers, and `download`, `convert`, `register` and `ingest` take the same flag:

| `--tier` | segments | output root (NAS SSD `datasets/`) | catalog dataset |
| --- | --- | --- | --- |
| `smoke` | the dataset's 2 pinned `smoke_segments`, the same every run | `dataforge-smoke/<name>` | `dataforge.smoke.<name>` |
| `bench` | The stratified order up to the first row that would pass 25 GB of listed raw or 32 segments (whole archives); the smallest archive alone when the first already does | `dataforge-bench/<name>` | `dataforge.bench.<name>` |
| `small` | the smoke segments, then the stratified order up to 100 GB of final rrds | `dataforge-small/<name>` | `dataforge.small.<name>` |
| `<N>gb` | the same rule with an N GB budget (`1000gb`: a 1 TB training set) | `dataforge-<N>gb/<name>` | `dataforge.<N>gb.<name>` |
| `full` (default) | every segment | `dataforge-rrd/<name>` | `dataforge.full.<name>` |

Each dataset config pins its 2 smoke segments by hand (`smoke_segments`, one reason per id): cheap ones from different archives that still carry
the variants that break a converter, so smoke loops compare like for like and need no listing.

The budget counts the **final** layer rrds, not the raw download: raw is fetched per segment and deleted after convert.
A budget tier (`dataforge.tiers`) starts with the smoke segments, then reads the source's listing before downloading (`dataforge-download --list-remote`
prints it), estimates each segment's final bytes as its raw bytes times the dataset's measured `final_per_raw`, and
stratifies over the dataset's natural group (task, scene, subject, split): groups in hash order, segments in hash
order within a group, every group once before any group twice. It is deterministic, and each tier contains the
smaller ones. A selection estimated above 1 TB (GSI RoboCap full is ~128 TB raw) stops unless
`--confirm-over-1tb` is given. A dataset that cannot list its source before downloading has only `--tier smoke` and `--tier full`.

Iterate on the smoke tier: blueprint, download, convert, layer and preview changes each take a smoke loop of minutes.
Use small for performance tests of the batched pipelines and full only for the real corpus.

A verb refuses an output root inside another tier's folder, so tiers never mix. `dataforge-tier` runs steps 2-4 on
one tier (default `smoke`), with download and convert overlapped for every dataset: the tier's listed rows go in batches
of `--batch-gb` raw (8), one thread downloads batch after batch while `--processes` worker processes (8) convert each landed
batch, and a batch's raw is deleted once its segments are converted; at most `--ahead` batches (2) wait on the batched path, so the raw scratch
stays near `(ahead + 1) x batch-gb` however large the tier's raw is (MSD index small: 280 GB raw for 10 GB of layers). Keep the transient raw scratch on local disk: convert deletes it per segment, and over
NFS that costs minutes on small-file datasets (ARKitScenes' 41,616 depth PNGs for 3 scenes):

```bash
DATAFORGE_RAW_ROOT=$HOME/data/dataforge-scratch/smoke \
DATAFORGE_OUTPUT_ROOT=/mnt/nas/ssd-8tb/datasets/dataforge-smoke/<name> \
  pixi run -e dataforge --frozen dataforge-tier --catalog-url rerun+http://127.0.0.1:51235 --tier smoke <dataset>
```

## What exists

**Contracts** (`dataforge/`): `identity.py` (one `SequenceIdentity` derives the
sequence key, the Rerun recording id, and the rrd filename), `paths.py` (the
layer-major output tree: `base/` and its sibling `gt/`), `schema.py` (the
`exoego:v2` entity paths and the single `video_time` timeline, as code),
`writing.py` (atomic publication and the capture/convert recording properties),
`logging_toolkit.py` (the shared rig-node, video-stream, camera, IMU,
magnetometer and pose-track writers), `video_encoding.py` (the pipe-fed AV1
encoder, re-exported through `logging_toolkit`), `blueprints.py` (the
single-rig and exo/ego viewer layouts every dataset builds from), `archives.py` (reading
members out of a plain zip or an Info-ZIP volume set), `basalt.py` (basalt's
`calibration.json` as one validated `CalibratedCamera` per camera: model,
extrinsics, resolution, and the follow frame derived from them),
`transports.py` (`local_verify`, `hf_fetch`, and the resuming `http_fetch` plus
its Apache index parser), `vrs.py` (one VRS header scan, then the JPEG,
H.265 and IMU readers seek to their records), and `aria.py` (the Aria device
calibration, frame and IMU readers and the full-lens projection that hot3d, the
Gen2 pilot and LaMAria share; LaMAria's rig and ground-truth readers are
`datasets/lamaria_source.py`). `das_ego/` is the GenRobot DAS-Ego converter (MCAP source, base
layer, pose and MANO check, `DasEgoDataset`) that `genrobot` and `gen-humanego` share.

Two of those carry their weight for datasets that do not ship video.
`encode_frames_to_mp4` pipes PNG or raw frames straight into ffmpeg's stdin, so
an image-sequence dataset is encoded (AV1, NVENC, no B-frames) without an
intermediate frame tree on disk; `log_video_stream(..., times_ns=...)` then
stamps each sample with its real capture time, because the container's own PTS
is a nominal-rate fiction for such a file.

**Datasets** (`dataforge/datasets/`), one config + one dataset class each:

| dataset | one sequence | rrd contents |
| --- | --- | --- |
| `robocap` | one `(device, session)`; file-roll segments merge at convert | `base` with 6 fisheye video streams, the dev0 IMU, the cap mesh; `sensor_metadata` with the cap, its IMU noise model, the applied time shift and each camera's factory offset |
| `selfcap` | one cut episode | 4 phone exo rigs + the OAK ego rig + the Quest (9 cameras), the OAK IMU, the Quest head-pose track |
| `wildcap` | one capture directory | the videos only: no `Pinhole`, no `ViewCoordinates`, no transforms — calibration, sync and localization are later layers |
| `msd` | one Monado SLAM sequence, its archive fetched by download | **three** rrds: `base` with 2 or 4 grayscale video streams (AV1-encoded from the archive's PNGs), the IMU and on the G2/Odyssey+ the magnetometer; `gt` with the ~1 kHz `world_T_rig`, its path and trail, and the root `ViewCoordinates`; `sensor_metadata` with the IMU noise model and time shift |
| `lamaria` | one Aria Gen1 sequence, its VRS fetched by download | **two** rrds: `base` with 3 AV1 video streams (2 gray SLAM + 1 RGB, turned 90° clockwise so the scene is upright) and both raw IMUs (`imu_01` carrying its real `rig_T_imu`), on Aria's unshifted device clock; `gt` with the published `world_T_rig` (20 Hz on the controlled set, ~3 Hz on the surveyed ones), its path and trail, the surveyed control points and their 2D detections, and the root `ViewCoordinates` |
| `egoexo4d` | one Ego-Exo4D take with an Ego-Exo4D-HM fit; take files fetched on demand (licence keys) and deleted after base | **four** rrds: `base` with the localized GoPros (KB4, 1080p AV1), the Aria RGB/SLAM/eye cameras and its trajectory; `body_pose` (SMPL-H parameters, COCO-133 keypoints), `body_mesh` (SMPL-H, 10 Hz), `projections`; see [docs/egoexo4d.md](docs/egoexo4d.md) |
| `mamma` | one MAMMA sequence of the `--family` (eval, markerless-dance, markerless-multiple-people, markerless-iphones; syn and syn-bedlam: the MammaSyn renders and BEDLAM clips from their WebDataset shards), read in place from the release | **four to six** rrds: `base` with every camera (AV1, videos above 3.2 MP at half size, the Vicon radial lens as data); `body_pose` (SMPL-X parameters and COCO-133 keypoints per person, tagged `mosh_gt`, `mamma_pred` or `synthetic_gt`), `body_mesh` (SMPL-X, 10 Hz; syn: every 6 Hz frame), `projections` (through the Vicon lens; syn: pinhole); eval and syn add `masks` (palette PNGs at a quarter size) and, on Extra, `markers`; see [docs/mamma.md](docs/mamma.md) and [docs/mamma-syn.md](docs/mamma-syn.md) |
| `assemblyhands-x` | one labelled Assembly101 sequence whose `base` the tier's `assembly101` tree has: a sub-dataset (`SubDatasetConfig`) that keeps the parent's recording ids and registers its `base`, `hand_pose` and `actions` files by URI | **four** rrds of its own: `body_pose` (SMPL-X parameters as shipped, COCO-133 keypoints), `body_mesh` (SMPL-X, 10 Hz), `projections` (the 8 exo cameras, full lens), `soma` (our SOMA-X conversion, a GPU step); see [docs/assemblyhands-x.md](docs/assemblyhands-x.md) |
| `harmony4d` | one Harmony4D sequence, read in place from its release zip (one zip per scene and split, fetched from the Hub) | **four** rrds: `base` with ~20 GoPros (OPENCV_FISHEYE, 4K JPEG frames as 1080p AV1) and, when worn, both Aria glasses' rgb/slam cameras (upright) and per-frame poses; `body_pose` (SMPL parameters, SMPL-45 joints, COCO-17 keypoints in COCO-133 per person), `body_mesh` (shipped SMPL vertices, 10 Hz), `projections` (through each full lens, plus the shipped boxes); see [docs/harmony4d.md](docs/harmony4d.md) |
| `vslam-lab` | one VSLAM-LAB benchmark sequence, read from a local VSLAM-LAB tree | up to **three** rrds: `base` with one AV1 video per camera, depth as a 10-bit AV1 `DepthVideoStream` where the benchmark has it, the IMU where it has one; `gt` with world_T_body, its path and trail, and the root `ViewCoordinates`; `sensor_metadata` with the IMU noise model |
| `insta360` | one Insta360 dual-fisheye `.insv` clip in `--root` | `base` with both lenses as AV1 `VideoStream`s at most 1920 wide, each lens a `mei_v6` camera with its readout and exposure, the IMU as the rig reference; on a body with a device profile `sensor_metadata`, the IMU noise model and time shift; with `--panorama` also `panorama`, the RGB AV1 equirectangular panorama at twice the lens width (3840x1920 at 1920), flow seam on CUDA, on the frame times |

A config's `command` is its CLI subcommand; its `name` is the prefix of every
recording id, and `dataforge-register` names the catalog dataset `dataforge.<tier>.<name>`
(`--catalog-name` overrides). `command` and `name` are equal for robocap, selfcap and
lamaria; wildcap derives `wildcap-<corpus>`, msd `msd-<device>` and mamma `mamma-<family>`.
A sub-dataset (assemblyhands-x) keeps its parent's recording ids.

**Verbs**, each a thin `tools/apps/*.py` shim over `dataforge/apis/`.
`convert` writes `<DATAFORGE_OUTPUT_ROOT>/base/<recording_id>.rrd` through a
temp file that atomically replaces the target, so "exists = done" and a re-run
never truncates a file the catalog server holds open. Derived layers (slam,
pose, labels) stack onto the same entities as sibling layers; msd and lamaria
already write one, their `gt/` rrd, in the same convert. `register` walks
every layer directory it knows — `base`, which is required, then `gt` — and
registers each under its own layer name, so a corpus with no ground-truth pass
registers exactly as before. Duplicates are skipped, which keeps a re-register
idempotent; after regenerating a layer use `--replace`, because a skipped
duplicate leaves the server serving the old file and says nothing.


For a bounded replacement without `REPLACE`, supply one layer and explicit
files named `<recording_id>.rrd`:

```bash
pixi run -e dataforge --frozen dataforge-swap-layer --catalog-url <url> --catalog-name dataforge.full.selfcap --layer calib --files /stage/<recording_id>.rrd
```

Before any mutation, every file must contain exactly one recording whose ID
matches its file stem. Layer names must match `[a-zA-Z0-9][a-zA-Z0-9_-]*`;
spaces and path separators are rejected. Registration results must contain
exactly the batch's expected IDs, or the swap raises an error.

`--batch-size` defaults to 500. Each batch waits for a dataset listing under
10 seconds and, with `--local-catalog` (the default), a zero TCP listen backlog
on the catalog's port on this host. Run it on the catalog's host; from another
host pass `--no-local-catalog`. `--gate-timeout-s` defaults to 600
seconds per batch and raises `TimeoutError` if the gate stays busy; the wait
prints progress every 30 seconds. Each batch prints its layer and exact segment
IDs before unregistering, so an interrupted swap leaves a recovery record. With
`--nfs-mount <mount point>`, it also requires average NFS READ execute
time below 100 ms over 20 seconds. The swap drops only the named segment IDs
and layer, then registers with `SKIP`. It reads no segment table and does not
republish blueprints. Files must already be published at their final paths.
If registration fails after a drop, that batch can be rerun.

SelfCap base recordings include raw Quest hands in the COCO-133 hand slots,
with other joints absent (NaN). `capture_time` equals `video_time` at ingest
for videos, IMU, head pose, and hands. Time alignment, latency correction,
calibration, and inferred keypoints belong in the separate `selfcap-curate`
package; it preserves `capture_time` as the as-cut clock.

### The layer rule

Every dataset but vslam-lab (see its section) follows it; `lamaria` is the
reference implementation. **base** is a faithful conversion of the raw source and
the only layer that needs it: it skips on
its own rrd, and once it is published the bulk source is deleted, leaving only the
small sidecars (calibration, ground truth) on disk. A **derived** layer reads the
base rrd plus those sidecars — never the raw source — skips on its own rrd and
rebuilds under `--force`, so regenerating one across a corpus is `rm <layer>/*.rrd`,
a convert, and a `register --replace`. Capture properties live in base; a derived
layer is written with `send_properties=False` and carries only its own
`property:<layer>:*` beside its data, never a properties-only layer. Layers share
nothing but the recording id, which is what stacks them onto one segment.

## Blueprints

Every dataset provides two (abstract on `DataforgeDataset`; missing one fails
at `setup()`):

- **default** — applied when a segment is opened from the catalog. The catalog
  holds exactly one per dataset, so one dataset = one camera layout.
- **segment table** — the preview card the table renders for every visible row
  at once, so it decodes exactly one video stream.

A dataset may also offer further segment layouts (`extra_blueprints()`, default none), each
registered under its own short name (`with PromptDA`) and never as the default (the two defaults are named
`default` and `table`: names are per dataset, so none carries the catalog name); every register run republishes
them with the two defaults, so the retiring sweep keeps them.

A multi-camera exo/ego dataset builds its default from `blueprints.exoego_blueprint`,
simplecv's `view_exoego` arrangement: 3D top left (a task instruction, if the dataset
has one, in a strip under it), worn cameras in a column on the right, static cameras
in one strip along the bottom. Past `EXO_PANES_PER_TAB` (9) static cameras the strip
continues in further tabs, filled in camera order. Panes are titled `rig_NN/cam_MM`,
as in the entity tree.

**Trails: the blueprint limits them, never the data.** A moving rig shows its recent motion as a trail.
The layer that carries `world_T_rig` logs it once, one two-point segment per pose
(`logging_toolkit.log_trail_segments` at `schema.trail_path(source)`), and every 3D view that shows it
overrides that entity with `blueprints.trail_style(TRAIL_WINDOW_S)`: the last `TRAIL_WINDOW_S` (10 s) before the cursor
on `video_time`. Do not ship a rolling window precomputed on every row (each row of GSI's `/slam/trail` holds the last 29
segments, so every position is stored 29 times), and do not show the trail without the window (it is then the
whole path again). The whole path
stays a static strip at `schema.trajectory_path(source)`, drawn thin and dim under the trail.

Every `register` run republishes both blueprints from the current code. It writes
new stamped `.rbl` files (a live server holds the registered ones open, so they are
never overwritten), makes them the defaults, then unregisters every older blueprint
entry of the dataset, hand-registered ones included, and deletes the older files in
`blueprints/`. The dataset id and its segments stay, so links keep working.

For an existing dataset, use `dataforge-publish-blueprints` to refresh its
blueprints. Pass the dataset registry key, catalog URL, catalog name, and output
root explicitly. The catalog server must be able to read that output root.

The native viewer saves its own copy of each table layout on disk
(`~/.local/share/rerun/blueprints/tables/` on Linux,
`~/Library/Application Support/rerun/blueprints/tables/` on macOS) and can keep
showing that copy after a new default is registered, even after a restart; "Refresh
dataset" does not reload it. Clear that folder to see the new card.

The segment table carries every property a layer writes. A dataset's `table_fields()`
names the few columns the cards and the table show by default, under readable
headers; every other column is hidden by name (the viewer's Columns menu brings it
back). `register` takes the column names after it registers the layers, so the run
that adds a layer also hides that layer's columns.

Conventions this package follows — beartype under pytest only (pytest-beartype, `beartype_packages` in pyproject), thin `tools/`
shims, jaxtyping annotations, `pixi run -e dataforge-dev {lint,typecheck,deadcode,tests}` —
are the monorepo ones in the root `AGENTS.md`. The logging schema is
`packages/simplecv/docs/exoego_schema.md`.

## Conventions for exoego ports

Use the [dataset documentation template](docs/dataset-doc-template.md) for every
port. Apply these rules:

- Present joints retain shipped confidence; if none is shipped, use 1.0. Missing
  joints and uncovered COCO slots use NaN positions and confidence 0.0.
- `video_time` is the true timeline; `frame_index` is the second timeline. Keep
  each stream's native rate and record its clock origin in
  `property:capture:clock_source`.
- Write `<pinhole>/coco133_uv` only from shipped 2D measurements.
- Derived 2D goes to `<pinhole>/coco133_uv_projected` in the `projections` layer:
  `coco133_xyz` through the camera's own lens model, with
  `property:projections:derived_from` and `property:projections:camera_model`.
- Shared output helpers live in `dataforge.hands`, `dataforge.objects`, and
  `dataforge.meshes`; skinning and source format adapters stay dataset-specific.
- Conversion and registration append typed timing records under `timing/`.
  Converters time work with `self.timer.stage("fetch")`
  and `self.timer.stage("write:<layer>")`; nested stages overlap and must not be summed.
  Report the base `video_time` span in seconds through `self.timer.capture_s`.
  Read either JSONL file with `dataforge.timing.load_records(path, ConvertRecord)`
  or `load_records(path, RegisterRecord)`.
- Register review subsets with `--catalog-name <dataset>-sample <dataset> --sequences
  <recording_id> <recording_id> ...` (an entry may also be a sequence key or one part).
  File identities stay unchanged.
- Compare layer data with `python tools/dev/compare_layers.py <a.rrd> <b.rrd>`
  in the dataforge environment. Float tolerance defaults to 1e-6.
