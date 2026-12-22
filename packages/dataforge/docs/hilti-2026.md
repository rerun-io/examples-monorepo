# Hilti × Trimble 2026 (hilti2026)

![Hilti × Trimble 2026: the rig path, upright dual fisheye lenses with static masks, and 1 kHz IMU plots](media/datasets/hilti-2026.webp)

*`hilti2026__floor_6_2025-06-18_run_1` at 22.3 s (`video_time` 10,022.3 s): the LiDAR-SLAM ground-truth path (top left),
the rig following it (bottom left), both 180°-rotated Insta360 ONE RS 1-Inch 360 fisheye lenses with static corner masks
(right), and 1 kHz gyroscope and accelerometer (bottom).*

The Hilti × Trimble SLAM Challenge 2026 handheld visual-inertial benchmark, recorded on an active multi-storey
construction site with an Insta360 ONE RS 1-Inch 360 rig (two back-to-back ~200° fisheye lenses at 1472×1440 @ 30 Hz
with 31.05 ms rolling shutter, plus a 1000 Hz IMU) and dense 30 Hz 6-DoF LiDAR-SLAM ground truth across 30 sequences
(80.7 min total, 132.08 GB raw ROS 2 `.db3` bags). dataforge reads the `.db3` SQLite bags directly via stdlib `sqlite3`
and a minimal CDR parser (`datasets/hilti2026_source.py`, `datasets/hilti2026.py`) with no ROS 2 runtime dependencies.

## Source

- Hugging Face dataset [`Hilti-Research/hilti-trimble-slam-challenge-2026`](https://huggingface.co/datasets/Hilti-Research/hilti-trimble-slam-challenge-2026)
  pinned at commit `8c6404da6cec3d1e2a32bf3ab1bb2f7f9f483aa3` (30 ROS 2 `.db3` bags, 30 TUM ground-truth `.txt` files,
  `kalibr_imucam_chain.yaml`, `kalibr_imu_chain.yaml`, `SEQUENCES.md`).
- Companion GitHub repository [`Hilti-Research/hilti-trimble-slam-challenge-2026`](https://github.com/Hilti-Research/hilti-trimble-slam-challenge-2026)
  pinned at commit `655df637120786621be8ffb14c4ee367abfee85a` (`config/hilti_openvins/rs_config.yaml`,
  `config/hilti_openvins/mask_cam0.png`, `config/hilti_openvins/mask_cam1.png`, not shipped on Hugging Face).
- **License:** **CC BY-NC-SA 3.0** (non-commercial; recorded on every segment as `property:capture:license`).
- Catalog name `dataforge.<tier>.hilti2026` (`dataforge.small.hilti2026` holds all 30 sequences). Each sequence
  becomes `hilti2026__floor_<N>_<YYYY-MM-DD>_run_<k>`.
- Capture properties: `sequence`, `floor`, `capture_date`, `run`, `early_release`, `license`, `hf_revision`,
  `github_revision`, `num_frames`, `duration_s`, `unpaired_cam0`, `unpaired_cam1`, `clock_source`, `eucm_cam0`,
  `eucm_cam1`, and the five `SEQUENCES.md` flags (`dynamic_init`, `low_light`, `clutter`, `aggressive_motion`,
  `poor_texture`).

## Get the raw data

`download` fetches the small shared calibration, masks, ground truth, and `SEQUENCES.md` once plus the selected
sequences' `.db3` bags from Hugging Face (pinned by byte size and LFS SHA-256 in `hilti2026.SEQUENCES`; the four
optional calibration bags are skipped). `convert` reads each bag in place, writes `base`, `gt`, `sensor_metadata`, and
`cube`, and deletes the `.db3` bag once all four layers are written (`--keep-raw` keeps it).

```bash
export DATAFORGE_RAW_ROOT=/tmp/dataforge-raw
export DATAFORGE_OUTPUT_ROOT=/mnt/nas/ssd-8tb/datasets/dataforge-small/hilti2026
pixi run -e dataforge --frozen dataforge-download hilti2026 --sequences floor_6_2025-06-18_run_1
pixi run -e dataforge --frozen dataforge-convert --tier small --jobs 2 hilti2026 --sequences floor_6_2025-06-18_run_1
pixi run -e dataforge --frozen dataforge-register --tier small hilti2026
```

## Raw inventory

Raw bags mount the Insta360 camera upside down; `convert` rotates both lenses 180° clockwise on GPU during AV1 encoding,
rotates the KB4 calibration and static masks to match, logs `image_rotation_cw_deg = 180`, and negates
`rolling_shutter_readout_s` to `-0.03105122184753418` s so downstream visual-inertial pipelines read upright pixels and
bottom-to-top readout consistently.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `data/floor_<N>/<date>/run_<k>/rosbag/rosbag.db3` (`/cam{0,1}/image_raw/compressed`, 1472×1440 JPEG, inverted 180°) | 30 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_{00,01}/pinhole/video` rotated 180° CW on NVDEC→CUDA→NVENC. Only paired stereo stamps are logged; any unpaired frames are counted in `property:capture:unpaired_cam{0,1}` |
| ✅ | `data/floor_<N>/<date>/run_<k>/rosbag/rosbag.db3` (`/imu/data_raw`, gyro rad/s and accel m/s²) | 1000 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/imu_00/gyro` and `/accel`, shifted onto the camera clock by `-mean(timeshift_cam_imu)` (`+6,568,905` ns); identity `rig_T_imu` on `/world/rig_00/imu_00` |
| ✅ | `camera_calibration/kalibr_imucam_chain.yaml`: Kalibr KB4 (`equidistant`) intrinsics, `T_cam_imu`, `timeshift_cam_imu`, and commented EUCM parameters | static | base · sensor_metadata | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `CameraImuTimeOffset` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Rotated 180° KB4 intrinsics and `rig_T_cam` on `/world/rig_00/cam_{00,01}` (`base`); per-camera `CameraImuTimeOffset` and rig-wide `ImuTimeShift` (`sensor_metadata`); raw commented EUCM parameters on `property:capture:eucm_cam{0,1}` |
| ✅ | `camera_calibration/kalibr_imu_chain.yaml`: Kalibr IMU noise densities, random walks, and `update_rate` (1000 Hz) | static | sensor_metadata | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) | `/world/rig_00/imu_00` |
| ✅ | `camera_calibration/rs_config.yaml` (GitHub): `frame_readout_time` (`31.051 ms`, `top_to_bottom`) | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_{00,01}:rolling_shutter_readout_s` (`-0.03105122184753418` s after 180° CW image rotation) |
| ✅ | `camera_calibration/mask_cam{0,1}.png` (GitHub): 1472×1440 static circular lens masks | static | base · cube | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `SegmentationImage` · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `AnnotationContext` | Rotated 180° and logged static as class IDs (`0` = valid, `1` = masked) at `/world/rig_00/cam_{00,01}/pinhole/static_mask` (`base`) and projected onto `cam_{02..07}/pinhole/static_mask` (`cube`) |
| ✅ | `groundtruth/<sequence>.txt`: dense 6-DoF `cam0 -> map` poses in TUM format (`t tx ty tz qx qy qz qw`) | 30 Hz | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `ViewCoordinates` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Rebased to the IMU rig frame (`world_T_rig = world_T_cam0_raw @ cam0_raw_T_imu`) on `/world/rig_00`; path `/world/runs/gt/trajectory` and trail `/world/runs/gt/trail`; `+z` world up verified against IMU gravity (`property:gt:measured_world_up_*`); `property:gt:eval_start_ns` marks the challenge's evaluation start, `10,005 s` (see [Clocks](#clocks)) |
| ✅ | `SEQUENCES.md`: per-sequence challenge difficulty table | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Boolean capture properties `dynamic_init`, `low_light`, `clutter`, `aggressive_motion`, and `poor_texture` |
| ❌ | `data/floor_<N>/<date>/run_<k>/rosbag/metadata.yaml`: ROS 2 rosbag2 metadata | static | — | — | Bag container bookkeeping; stream counts and timing are read directly from `rosbag.db3` |
| ❌ | `camera_calibration/{cam0_cam1,cam0_imu,cam1_imu}/rosbag/*.db3`: four raw Kalibr AprilTag calibration bags | static | — | — | Not converted; the solved Kalibr chains are already shipped and logged |
| ❌ | `floorplans/`: map-frame-aligned architectural floor plans (DXF, PNG, binary masks) | static | — | — | Not converted (left out by decision; no floorplan layer) |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. The `AnyValues` are node tags, rolling-shutter/rotation
metadata, and recording properties.

## Clocks

Upstream shifts all sequence timestamps to start at `10,000.0 s` (`10_000_000_000_000` ns) for anonymization. `base`
keeps the camera timestamps verbatim on `video_time` (`frame_index` counts stereo pairs from `0`). The 1000 Hz IMU
timestamps are shifted onto the camera clock by subtracting the mean Kalibr camera–IMU offset
(`mean(timeshift_cam_imu) = -6,568,905` ns, i.e., `+6,568,905` ns added to raw IMU stamps; the 4.4 µs inter-lens spread
and per-camera offsets are recorded in `sensor_metadata`). Ground truth uses the same camera clock. The challenge does
not evaluate the first 5 seconds of a run, because the LiDAR starts after the camera
([rules](https://github.com/Hilti-Research/hilti-trimble-slam-challenge-2026/blob/655df637120786621be8ffb14c4ee367abfee85a/docs/challenge-evaluation.md#notes)).
`property:gt:eval_start_ns` records that as the fixed value `10,005 s` (`10_005_000_000_000` ns); all 30 sequences have their
first camera frame at exactly `10,000 s`.

## Layers and entities

Recording id `hilti2026__floor_<N>_<YYYY-MM-DD>_run_<k>`, one rig `rig_00` whose reference is `imu_00`:

- `base`: `cam_00`, `cam_01` (180°-rotated AV1 `VideoStream`, rotated KB4 `PinholeWithDistortion`, static circular
  `static_mask`, `rolling_shutter_readout_s = -0.031051 s`, `image_rotation_cw_deg = 180`), `imu_00` (1 kHz gyro and
  accel), and capture properties.
- `gt`: `world_T_rig` on `/world/rig_00`, `/world/runs/gt/trajectory`, `/world/runs/gt/trail`, `+z` world up,
  gravity-up verification properties, and `eval_start_ns`.
- `sensor_metadata`: `ImuCalibration`, `ImuTimeShift`, and per-camera `CameraImuTimeOffset`.
- `cube`: derived 6-face upright pinhole cubemap (`cam_02..cam_07`, `608×608`, full 30 Hz camera rate / stride 1, AV1 CQ 14 GOP 30,
  matching `insta360`'s cube layout for `colsfm`) plus projected static masks.
- `preview`: low-resolution card copy built by `dataforge-preview` for the catalog table view.

Not converted: the map-frame-aligned floor plans in `floorplans/` (DXF, PNG, binary masks) and the four raw calibration bags in `camera_calibration/{cam0_cam1,cam0_imu,cam1_imu}/rosbag/*.db3`.

## Known calibration bias

dataforge keeps Hilti's published `kalibr_imucam_chain.yaml` calibration verbatim (rotated 180° to match the upright
video) so `base`, `cube`, and `slam-rs` stay consistent with upstream. Upstream calibrated `cam0` and `cam1`
independently against `imu0` (`cam_overlaps: []`, no cross-lens overlap constraint), which leaves a systematic
~4–5 px (~0.8°) horizontal principal-point bias at the 90° lens equator where the `cube` layer joins the two lenses:

- **Physical FOV circle vs Kalibr `cx`:** Measuring the bright outdoor fisheye FOV circle symmetry on `floor_6` gives
  `cx = 735.50 ± 0.5 px` (exact `(1472 - 1) / 2` image centre) on both lenses, whereas upstream Kalibr reports
  `cx = 730.05` (`cam0`) and `733.44` (`cam1`) raw (`740.95` and `737.56` after 180° rotation).
- **Epipolar / parallax check (`floor_6`, 5 static outdoor keyframes, 643 SIFT seam matches):** Under verbatim Kalibr,
  the parallax-free epipolar error is `0.231°` median (`p90 = 0.451°`) and `39.3%` of matches show impossible negative
  baseline parallax (`p10 = -0.505°`, `right` face far-point `dx > 0`). Substituting `cx = 735.5` on both lenses cuts
  the epipolar error in half (`0.124°`, `p90 = 0.336°`), drops negative parallax to `11.2%` (`p10 = -0.012°`), and
  removes the uniform `+2–4 px` horizontal shift and `±1.2 px` top-to-bottom vertical slope across all four straddling
  faces. Running `dual_fisheye_cube` on unrotated raw frames + raw Kalibr yields the exact 180° mirror, confirming the bias
  is upstream rather than in the rotation or cube projector.
- **Cross-dataset seam summary (SIFT across 5 keyframes × 4 straddling faces per segment):**

| Dataset | Segments | Face size | `left` med `dx` / `dy` | `right` med `dx` / `dy` | `up` / `down` med `dx` | Median angular err |
| --- | --- | --- | --- | --- | --- | --- |
| `dataforge.small.hilti2026` | 30 | 608 px (`0.189°/px`) | `+7.5 px` (`+1.41°`) / `-0.7 px` (`-0.12°`) | `+2.4 px` (`+0.44°`) / `-0.9 px` (`-0.17°`) | `+2.2 px` / `+2.6 px` | `0.92°` |
| `dataforge.small.insta360` | 23 | 800 px (`0.143°/px`) | `-1.1 px` (`-0.15°`) / `-0.7 px` (`-0.10°`) | `-0.7 px` (`-0.10°`) / `-0.1 px` (`-0.02°`) | `-0.1 px` / `-0.8 px` | `0.27°` (`0.13°` outdoor) |

Close indoor ceilings (~1–1.5 m) combine the 40 mm inter-lens parallax (~8–10 px) with this ~5 px Kalibr `cx` bias;
when a cable tray or duct crosses the vertical seam at a steep angle (~55°), the ~15 px horizontal offset appears as a
~20–25 px vertical step across the seam.
