# SLAM benchmarks through VSLAM-LAB (vslam-lab)

![VSLAM-LAB: a TUM RGB-D sequence with the point cloud, RGB and depth](media/datasets/vslam-lab.webp)

*`vslam-lab-rgbdtum__rgbd_dataset_freiburg1_360` at mid-sequence: the points and path (left), the RGB and depth frames
(top right), and our own keyframe depth and normals layers on the same segment (bottom right).*

## Source

- [VSLAM-LAB](https://github.com/VSLAM-LAB/VSLAM-LAB) fetches some thirty SLAM benchmarks. It rewrites each sequence
  into one layout: `calibration.yaml`, `rgb.csv`, `groundtruth.csv`, `rgb_<i>/`, `depth_<i>/` and `imu_0.csv`.
  VSLAM-LAB's `download-sequence` task fetches the tree; `dataforge-download vslam-lab` only verifies it and, on EuRoC,
  extracts the ground truth.
- One converter, `datasets/vslam_lab.py`, reads that layout through the readers in `datasets/vslam_lab_source.py`.
  `--benchmark` picks the VSLAM-LAB directory and the catalog dataset `dataforge.<tier>.vslam-lab-<benchmark>`: `rgbdtum` (`RGBDTUM`),
  `7scenes` (`7SCENES`), `kitti` (`KITTI`) and `euroc` (`EUROC`). Each `BENCHMARKS` entry declares the camera,
  depth and IMU counts, the ground-truth file, the world up axis and where the rig looks.
- Recording identity: `vslam-lab-<benchmark>__<sequence>`. Layers: `base`, `gt` and, where `calibration.yaml` has
  an IMU noise model, `sensor_metadata`.
- Capture properties: `benchmark`, `sequence`, `has_depth`, `has_imu`, frame count, start and duration.
  `clock_source`: the benchmark's own `rgb.csv`, `imu_0.csv` and ground-truth nanosecond stamps, unshifted;
  `frame_index` is the row of `rgb.csv`.
- EuRoC MAV has its own converter from the raw ASL tree ([euroc.md](euroc.md)). `--benchmark euroc` stays only for
  the published `vslam-lab-euroc` layers.

## Raw inventory

Sequence files are relative to the sequence directory, `<BENCHMARK>/<seq>/`. Archives are the upstream downloads
that VSLAM-LAB keeps in `<BENCHMARK>/`; paths after an archive name are its members. The converter reads only the
VSLAM-LAB layout. It never reads an upstream archive, except the one EuRoC member that `download` extracts.

### Every benchmark: the VSLAM-LAB layout

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<seq>/calibration.yaml`: `cameras` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_<i>/pinhole` (radtan4 or radtan5 as Brown-Conrady; none on 7-Scenes and KITTI); `rig_T_cam` = `T_BS` on `/world/rig_00/cam_<i>`; name, kind and `camera_model` on the node. The rig node's `reference` is the sensor whose `T_BS` is the identity. The file is checked against the `BENCHMARKS` sensor layout; `cam_model` is not read |
| ✅ | `<seq>/calibration.yaml`: `depth_name`, `depth_factor` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `DepthVideoStream` | native units per metre of the depth PNGs (5000 on TUM, 1000 on 7-Scenes), which become 6 mm codes |
| ✅ | `<seq>/calibration.yaml`: `imus` | static | base, sensor_metadata | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) | `rig_T_imu` = `T_BS` on `/world/rig_00/imu_00`; `sigma_*_c` and `fps` as `ImuCalibration` in `sensor_metadata`, with a zero `ImuTimeShift` (OKVIS-style values, not datasheet densities). EuRoC only |
| ✅ | `<seq>/rgb.csv` | per frame | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | Stamps and paths of every image stream: the `video_time` and `frame_index` of each frame, the frame count, start and duration |
| ⚠️ | `<seq>/rgb_<i>/*.png` | 30 Hz TUM and 7-Scenes, 10 Hz KITTI, 20 Hz EuRoC | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_<i>/pinhole/video`; only the frames `rgb.csv` lists (TUM: VSLAM-LAB drops RGB frames without a depth pair, 17 of 613 on freiburg1_desk) |
| ⚠️ | `<seq>/depth_<i>/*.png` | 30 Hz, on the RGB stamp | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `DepthVideoStream` | `/world/rig_00/cam_<i>/pinhole/depth`: the sensor's 16-bit PNGs as 10-bit AV1 of 6 mm codes (QP 16; 0 and 65535 = no depth), on the registered RGB camera's pinhole, coloured by its video. On the TUM smoke pair (2026-12-09): 10x and 45x smaller than the PNGs, MAE 3.5 / 4.5 mm, p99 19 / 15 mm, no false-zero pixel, ~4,700 / 1,400 hole pixels a frame decode as 6-18 mm (points at the camera). Only the depth frame `rgb.csv` pairs with each RGB frame; on TUM that frame carries the RGB stamp, so its own stamp is lost |
| ✅ | `<seq>/groundtruth.csv` (TUM, 7-Scenes, KITTI) | 100 Hz TUM, per frame 7-Scenes and KITTI | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · `LineStrips3D` · `ViewCoordinates` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | world_T_body on `/world/rig_00`; path `/world/runs/gt/trajectory` and trail `/world/runs/gt/trail`; root `ViewCoordinates` from the declared world up; `property:gt` (pose count, length, source) |
| ✅ | `<seq>/imu_0.csv` | 200 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_00/imu_00/gyro` and `/accel`. EuRoC only |

### TUM RGB-D (`rgbdtum`)

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ❌ | `rgbd_dataset_<seq>.tgz` | — | — | — | The upstream archive; VSLAM-LAB rewrote it into the sequence directory |
| ❌ | `rgbd_dataset_<seq>.tgz: <seq>/rgb/*.png`, `<seq>/depth/*.png`, `<seq>/rgb.txt`, `<seq>/depth.txt`, `<seq>/groundtruth.txt` | 30 Hz frames, 100 Hz poses | — | — | Copies: the frames are `rgb_0/` and `depth_0/`; the lists and poses are `rgb.csv` and `groundtruth.csv` |
| ❌ | `rgbd_dataset_<seq>.tgz: <seq>/accelerometer.txt` | about 500 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | The Kinect accelerometer; VSLAM-LAB does not carry it, and `rgbdtum` declares no IMU |

### 7-Scenes (`7scenes`)

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ❌ | `{chess,fire,heads,office,pumpkin,redkitchen,stairs}.zip` | — | — | — | The upstream archive of one scene; VSLAM-LAB extracted its test sequences into `<scene>_seq-<NN>/` |
| ❌ | In each scene zip: `<scene>/seq-*.zip` (`frame-*.color.png`, `frame-*.depth.png`, `frame-*.pose.txt`) | 30 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* · *`EncodedDepthImage`* · <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | The test-split sequences are copies of `rgb_0/`, `depth_0/` and `groundtruth.csv`. The train-split sequences are not extracted, so they are not converted. VSLAM-LAB stamps the frames at 30 Hz from 1000 s |
| ❌ | In each scene zip: `<scene>/TestSplit.txt`, `<scene>/TrainSplit.txt`; VSLAM-LAB's `splits/<scene>_TestSplit.txt` | static | — | — | Split lists; they select which sequences VSLAM-LAB extracts |
| ❌ | In each scene zip: `<scene>/{chess,fire,heads,office,pumpkin,redkitchen,stairs}.png` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`EncodedImage`* | A picture of the scene, not a sensor stream |

### KITTI odometry (`kitti`)

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ❌ | `data_odometry_{calib,color,gray,poses}.zip` | — | — | — | The upstream archives; VSLAM-LAB rewrote the gray pair, the calibration, the stamps and the poses into `<NN>/` |
| ❌ | `data_odometry_gray.zip: <NN>/image_{0,1}/*.png` | 10 Hz | — | — | Copies: `rgb_0/` and `rgb_1/` |
| ❌ | `data_odometry_color.zip: <NN>/image_{2,3}/*.png` | 10 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | The colour pair; VSLAM-LAB converts the gray pair only. An extracted copy also sits in `color/dataset/sequences/` |
| ❌ | `<NN>/calib.txt`, `<NN>/times.txt` (in the calib, gray and colour zips) | static | — | — | Copies: the rectified `P0`/`P1` and the baseline are in `calibration.yaml`; the stamps are in `rgb.csv`. `P2`, `P3` and the Velodyne `Tr` are not carried |
| ❌ | `data_odometry_poses.zip: poses/<NN>.txt` | 10 Hz | — | — | Copies: `groundtruth.csv` of sequences 00 to 10 |

### EuRoC MAV (`euroc`)

No EuRoC tree was on disk to pin; these rows come from the converter and the README.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<room>/<seq>/{MH,V1,V2}_<NN>_<level>.zip: mav0/state_groundtruth_estimate0/data.csv`, extracted to `<seq>/state_groundtruth_estimate0.csv` | 200 Hz | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · `LineStrips3D` · `ViewCoordinates` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | world_T_imu0 on `/world/rig_00`, as in the `groundtruth.csv` row above; `download` copies the member out verbatim, then the zip may go |
| ❌ | `<seq>/groundtruth.csv` (EuRoC) | 20 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | VSLAM-LAB writes cam0 positions from TUM's `supp_v2` with a constant placeholder rotation: not a body pose |
| ❌ | `supp_v2/` | — | — | — | TUM's supplementary EuRoC files that VSLAM-LAB's `groundtruth.csv` comes from |
| ❌ | Every other member of the sequence zip | — | — | — | The raw ASL tree; the `euroc` converter reads it ([euroc.md](euroc.md)) |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. Most upstream archive rows are copies of what
VSLAM-LAB rewrote, so they need no archetype.

KITTI sequences 11 to 21 ship no `groundtruth.csv`. `convert` reads the ground truth before it writes any layer, so it
refuses those sequences.
