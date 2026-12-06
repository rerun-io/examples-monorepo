# LaMAria

![LaMAria: the rig in the control-point cloud, the SLAM and RGB cameras and IMU plots](media/datasets/lamaria.webp)

*`lamaria__R_01_easy` at mid-sequence: the rig and the points (top left), the rig that follows the path (bottom left),
the SLAM and RGB cameras (right), both IMUs (bottom).*

## Source

- [LaMAria](https://github.com/cvg/lamaria) (ETH CVG) is an Aria Gen1 egocentric SLAM benchmark. Its archive is a plain
  Apache index at [cvg-data.inf.ethz.ch/lamaria](https://cvg-data.inf.ethz.ch/lamaria/).
- The archive has two splits, `training` and `test`, and two collections: the `R_*` controlled set and the
  `sequence_<n>_<m>` additional set. Only the training split has ground truth.
- One sequence is one recording, `lamaria__<seq>`, with two layers: `base` (video and the two IMUs) and `gt` (the
  published ground truth).
- `download` reads the index pages, writes `<root>/manifest.json` and fetches the small files and then each VRS (resumed,
  size-checked). `convert` reads them, never fetches, and deletes the VRS once the layers exist (`--keep-raw` keeps it); the
  small files stay for the gt layer's rebuild. The local tree is the official layout:
  `<root>/<split>/<seq>/raw_data/<seq>.vrs`, `aria_calibrations/<seq>.json`, `ground_truth/pGT/<seq>.txt` and
  `ground_truth/control_points/<seq>.json`.
- The rig frame is imu-right, the body frame of the published calibration; the rig node states `reference = "imu_00"`.
  `cam_00` is camera-slam-left, `cam_01` camera-slam-right, `cam_02` camera-rgb; `imu_00` is imu-right and `imu_01`
  imu-left.
- Aria Gen1 records its cameras sideways. The converter turns every frame, pinhole and control-point detection 90°
  clockwise; the capture property `image_rotation_cw_deg` records the turn. The pGT is not turned.
- Capture properties: `split`, `set`, `challenge`, `control_point_count`, `has_pseudo_gt`, `start_time_ns`,
  `duration_s`, `vrs_bytes`, `num_frames`, `num_cameras`. The gt layer adds `gt` properties: `num_poses`,
  `trajectory_len_m`, `duration_s`, `world_up`, `world_up_fraction_of_g`, `control_point_count`, `num_detections`,
  `gt_world` (`mps` for `R_01` to `R_10`, `lv95` after).

The verbs, the entity layout, the two world frames and the control-point checks are in the README section "LaMAria".

## Raw inventory

Stream ids are VRS stream ids inside each `<seq>.vrs`. Rates are from `R_01_easy` and `sequence_1_19`; both carry the
same twelve streams.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `raw_data/<split>/<seq>.vrs`, stream 1201-1 camera-slam-left, 640×480 gray | 20 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_00/pinhole/video`, turned 90° clockwise to 480×640; device-clock stamps, unshifted |
| ✅ | Same VRS, stream 1201-2 camera-slam-right, 640×480 gray | 20 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_01/pinhole/video`, turned like `cam_00` |
| ✅ | Same VRS, stream 214-1 camera-rgb, 1408×1408 | 10 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_02/pinhole/video`, turned 90° clockwise |
| ⚠️ | Same VRS, file tag `calib_json` (factory device calibration) | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Three camera models, fitted to the stream size, turned 90° clockwise, as Fisheye62 on `cam_NN/pinhole`; `rig_T_cam` on `cam_NN` and `rig_T_imu` on `imu_NN`, rebased on imu-right; `name`, `kind`, `camera_model`, `image_rotation_cw_deg` on each node. Not used: the FISHEYE624 thin-prism terms, the IMU rectification, and the `camera-et-{left,right}`, `mag0`, `baro0` and `mic0..6` entries |
| ✅ | Same VRS, stream 1202-1 imu-right: gyro, accelerometer | 1 kHz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/imu_00/gyro` and `accel`; identity `rig_T_imu`, because imu-right is the rig. The gt layer reads `accel` back to measure world up |
| ✅ | Same VRS, stream 1202-2 imu-left: gyro, accelerometer | ≈800 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/imu_01/gyro` and `accel`; `rig_T_imu` 129 mm from imu-right, rotated |
| ❌ | Same VRS, stream 1203-1 magnetometer | 10 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | Not read; the SLAM benchmark uses cameras and IMUs only |
| ❌ | Same VRS, stream 247-1 barometer: pressure, temperature | 50 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | Not read |
| ❌ | Same VRS, stream 281-1 GPS | 1 Hz | — | *`GeoPoints`* (map view) | Not read; the surveyed `R_11` onwards carry an LV95 ground truth instead |
| ❌ | Same VRS, streams 282-1 WiFi beacons and 283-1 Bluetooth beacons | event-driven | — | — | Radio scans; no view uses them |
| ❌ | Same VRS, stream 285-1 time sync | 1 Hz | — | — | One device, one clock: nothing to synchronise |
| ❌ | Same VRS, stream 286-1 attention events | no data records | — | — | The stream holds a configuration record only |
| ❌ | Same VRS, file tags `device_serial`, `firmware_version`, `recording_profile`, `capture_time_epoch`, `session_id`, `rgb_eeprom_*` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* (properties) | Device and session facts; not copied to the capture properties |
| ⚠️ | `aria_calibrations/<split>/<seq>.json: cam0.T_b_s` | static | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `rig_T_cam0`, composed into `world_T_rig` on `/world/rig_00` (next row); not logged on its own |
| ❌ | Same file: `cam0`, `cam1` `model`, `params`, `resolution`; `cam1.T_b_s` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | The VRS calibration carries the same SLAM cameras and camera-rgb too; tests cross-check the two |
| ❌ | Same file: `imu0` noise densities, bias random walks, saturation, `gravity_magnitude`, `imu_rate` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`ImuCalibration`* (custom) | IMU noise model not logged |
| ✅ | `ground_truth/pseudo_dense/<seq>.txt` (training only; local `ground_truth/pGT/<seq>.txt`) | 20 Hz, slam-left frame times | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · `LineStrips3D` | `/world/rig_00` `world_T_rig = world_T_cam0 @ inv(rig_T_cam0)`, one row per pose, repeated rows kept; `/world/runs/gt/trajectory` static whole path; `/world/runs/gt/trail` one strip per camera frame. The gt layer also logs the root `ViewCoordinates` (Z up) |
| ⚠️ | `ground_truth/sparse/<seq>.json: control_points` (surveyed sequences only; local `ground_truth/control_points/<seq>.json`) | static | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3D` | `/world/gt/control_points`: LV95/LN02 minus the official origin, labelled; radius = largest published uncertainty, floored; unlevelled points tinted and labelled. `tag_id` and `image_names` not read |
| ✅ | Same file: `images` (detections) | detection stamps | gt | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2D` | `/world/rig_00/cam_00` and `cam_01` `/pinhole/cp_uv`, turned 90° clockwise with the frames, labelled by point name |
| ❌ | Same file: `timestamps`, `filename` | static | — | — | Frame times per camera and the sequence name; the detections carry their own stamps |
| ❌ | `pinhole_calibrations/<split>/<seq>.json` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Pinhole`* | Pinhole models of the undistorted ASL images; the converter logs the fisheye VRS frames |
| ❌ | `asl_folder/<split>/<seq>.zip`: `<seq>/aria/cam{0,1}/data/<ts>.png`, `aria/cam{0,1}/data.csv`, `aria/imu0/data.csv`, `aria/<seq>.txt` | 20 Hz, 1 kHz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | ASL export of the SLAM pair (undistorted) and imu-right; the VRS is the canonical raw |
| ❌ | `rosbag/<split>/<seq>.bag` | as the VRS | — | — | ROS 1 copy of the same streams |
| ❌ | `demo.zip`: `demo/<seq>/raw_data/<seq>.vrs`, `demo/<seq>/aria_calibrations/<seq>.json`, `ground_truth/pGT/<seq>.txt`, `ground_truth/control_points/<seq>.json` | as above | — | — | Files of three sequences in the official layout for the evaluation demo; copies of the rows above |
| ❌ | Same zip: `demo/estimate/<seq>.txt` | per estimate | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* · *`LineStrips3D`* | Example SLAM estimates of three sequences for the demo evaluator, not ground truth |
| ❌ | `packages/pyceres/*.whl`, `packages/pycolmap/*.whl` | — | — | — | Python wheels for the upstream tools, not data |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. The `AnyValues` on the rig, camera and IMU nodes hold
node metadata (names, kinds, camera model), not structured data.
