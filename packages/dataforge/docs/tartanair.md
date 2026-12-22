# TartanAir V2

![TartanAir V2: the rig path, stereo pinhole views and IMU plots](media/datasets/tartanair.webp)

*`tartanair-pinhole__ArchVizTinyHouseDay_easy_P003` at 7.5 s: the path (top left), the rig that follows it (bottom
left), the front stereo pair (right), gyroscope and accelerometer (bottom).*

## Source

- Upstream: the Hugging Face dataset [`theairlabcmu/tartanair2`](https://huggingface.co/datasets/theairlabcmu/tartanair2),
  revision `0d2d145e` (the revision that COLMAP's TartanAir V2 benchmark pins). No login is necessary.
- Each environment ships one zip per camera and data type, `<Env>/Data_{easy,hard}/<archive>.zip`. Each zip holds every
  trajectory of that environment and difficulty.
- One trajectory converts three ways, one catalog dataset per `--camera-set`: `dataforge.<tier>.tartanair-pinhole` (`lcam_front` +
  `rcam_front`), `dataforge.<tier>.tartanair-fisheye` (`lcam_fish` + `rcam_fish`) and `dataforge.<tier>.tartanair-equirect` (`lcam_equirect`). The same
  motion thus runs through each camera model. The recording identity is `<Env>_<easy|hard>_P<NNN>`.
- The default subset has five trajectories: `ArchVizTinyHouseDay/easy/P006`, `ArchVizTinyHouseDay/hard/P003`,
  `ArchVizTinyHouseDay/easy/P003`, `OldTownSummer/easy/P000` and `OldTownFall/hard/P001`.
- Capture properties: `environment`, `difficulty`, `trajectory`, `camera_set`, `hf_revision`, `start_time_ns` = 0 and
  `clock_source` = "synthetic: frame k at k * 0.1 s, IMU sample j at j * 0.01 s; frame_index: TartanAir frame number".
- Camera-source metadata: `source_width`/`source_height` are the shipped PNG sizes, `video_codec` = `av1`, `cq` = 24,
  `gop` = 10 (one second). dataforge re-encodes the PNG frames.
- The module docstring of `dataforge/datasets/tartanair.py` states the NED-to-RDF axes, the Z-up world, the clock and
  the pixel-centre convention.

## Get the raw data

```bash
pixi run -e dataforge --frozen dataforge-download tartanair --camera-set fisheye --root <raw>
DATAFORGE_OUTPUT_ROOT=<rrd> pixi run -e dataforge --frozen dataforge-convert tartanair --camera-set fisheye --root <raw>
```

- `download` reads the central directory of each zip, then fetches only the chosen trajectories' members
  (`--trajectories <Env>/<easy|hard>/P0NN ...`) of `imu.zip` and the camera zips of `--camera-set` (`pose_lcam_front.txt`
  comes with the set's left camera). Each zip is resolved once to its CDN URL; the members' byte spans of every zip go
  out as up to 32 parallel HTTP `Range` requests (`dataforge.hub_zip`): 200 MB/s for `OldTownFall_hard_P001`.
- For the default subset that is about 5 GB for `fisheye`, 2.4 GB for `pinhole` and 5.6 GB for `equirect`, of 13 GB
  for all three sets and 35 GB of whole zips. Converting another set later fetches that set's zips.
- A member already on disk at its size is skipped. Every member's CRC is checked.
- The default raw root is `<raw root>/tartanair-v2`; the tree is `<Env>/Data_<difficulty>/P<NNN>/`, as the zips name
  their members.

## Raw inventory

Paths are zip members after the zip's name; inside a zip every path starts with `<Env>/Data_<difficulty>/P<NNN>/`.
`download` fetches `imu.zip` and the `image_` zips of the `--camera-set`: `lcam_front` and `rcam_front`, `lcam_fish` and
`rcam_fish`, or `lcam_equirect`. The other zips are listed from the Hub revision; they are not downloaded.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `image_lcam_front.zip: image_lcam_front/<frame>_lcam_front.png`, `image_rcam_front.zip: image_rcam_front/<frame>_rcam_front.png`, 640×640 | 10 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `--camera-set pinhole`: `/world/rig_00/cam_{00,01}/pinhole/video`; frames outside the trimmed IMU span are dropped |
| ✅ | `image_lcam_fish.zip: image_lcam_fish/<frame>_lcam_fish_image.png`, `image_rcam_fish.zip: image_rcam_fish/<frame>_rcam_fish_image.png`, 1000×1000 | 10 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `--camera-set fisheye`: `/world/rig_00/cam_{00,01}/pinhole/video`; same frame window |
| ✅ | `image_lcam_equirect.zip: image_lcam_equirect/<frame>_lcam_equirect_image.png`, 2048×1024 | 10 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `--camera-set equirect`: `/world/rig_00/cam_00/pinhole/video`; pixels as shipped (panorama centre looks left) |
| ✅ | No calibration file: the published camera models (f = 320 px pinhole, 195° equidistant fisheye, full-sphere equirect, 0.25 m baseline) | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/cam_NN/pinhole` with `brown_conrady`, `kannala_brandt` or `equirectangular` coefficients; `rig_T_cam` on `/world/rig_00/cam_NN`; constants in the converter |
| ❌ | `image_rcam_equirect.zip` | 10 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | The equirect set is monocular; not downloaded |
| ❌ | `image_lcam_<face>.zip`, `image_rcam_<face>.zip` (face = back, bottom, left, right, top): `image_lcam_back/<frame>_lcam_back.png` and the like | 10 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | The other cube faces; no camera set uses them; not downloaded |
| ✅ | `pose_lcam_front.txt` (a copy in every left camera's zip) | 10 Hz | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `/world/rig_00` world_T_rig at the kept frames (NED world turned Z-up, rig = lcam_front RDF); `/world/runs/gt/trajectory` and `/world/runs/gt/trail`; `property:gt` with pose count, duration and path length |
| ❌ | `image_rcam_front.zip: pose_rcam_front.txt`; cube-face zips: `pose_lcam_back.txt` and the like | 10 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Each camera's own pose; the fixed `rig_T_cam` from `pose_lcam_front.txt` gives the same |
| ⚠️ | `imu.zip: imu/gyro.txt` | 100 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_00/imu_00/gyro`, rad/s, body NED turned into the RDF rig frame; `IMU_TRIM` = 10 samples dropped at each end |
| ⚠️ | `imu.zip: imu/acc.txt` | 100 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_00/imu_00/accel`, specific force in m/s² (g = 9.8), RDF rig frame; same trim |
| ✅ | `imu.zip: imu/imu_time.txt` | 100 Hz | base | `video_time` (timeline) | Checked to be j × 0.01 s; the IMU samples sit at that time on `video_time` |
| ✅ | Not shipped: the IMU noise model and g, as constants in the converter (TartanAir's IMU is noise-free) | static | sensor_metadata | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `Gravity` (custom) | Placeholder noise model and a zero `ImuTimeShift` on `/world/rig_00/imu_00`; `Gravity` (the g TartanAir synthesised its IMU with) on `/world` |
| ❌ | `imu.zip: imu/cam_time.txt` | 10 Hz | — | — | Frame times k × 0.1 s; the converter uses the same rule |
| ❌ | `imu.zip: imu/parameter.yaml` | static | — | — | `img_fps` and `imu_fps`; the converter fixes 10 Hz and 100 Hz, and the noise model carries `rate_hz` |
| ❌ | `imu.zip: imu/acc_nograv.txt`, `imu/acc_nograv_body.txt` | 100 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | Acceleration without gravity, world and body frames; an estimator reads specific force (`acc.txt`) |
| ❌ | `imu.zip: imu/pos_global.txt`, `imu/ori_global.txt`, `imu/vel_global.txt`, `imu/vel_body.txt` | 100 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | The spline state the IMU was synthesised from; ground truth is `pose_lcam_front.txt` at frame rate |
| ❌ | `imu.zip: imu/acc.npy`, `imu/gyro.npy`, `imu/imu_time.npy`, `imu/cam_time.npy`, `imu/acc_nograv.npy`, `imu/acc_nograv_body.npy`, `imu/pos_global.npy`, `imu/ori_global.npy`, `imu/vel_global.npy`, `imu/vel_body.npy` | 100 Hz, 10 Hz | — | — | NumPy twins of the `.txt` files; the converter reads the text |
| ❌ | `depth_<cam>.zip` (16 cameras): `depth_lcam_front/<frame>_lcam_front_depth.png`, `depth_lcam_fish/<frame>_lcam_fish_depth.png` and the like | 10 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`DepthImage`* | Depth deferred; not downloaded |
| ❌ | `seg_<cam>.zip` (16 cameras): `seg_lcam_front/<frame>_lcam_front_seg.png`, `seg_lcam_equirect/<frame>_lcam_equirect_seg.png` and the like | 10 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`SegmentationImage`* | Segmentation deferred; not downloaded |
| ❌ | `flow_lcam_front.zip: flow_lcam_front/<frame>_<frame>_flow.png`, `flow_lcam_front/flow.log`, `flow_lcam_front/Report.csv` | 10 Hz | — | — | Optical flow between frame pairs and its generation log; no flow archetype; not downloaded |
| ❌ | `events_lcam_front.zip: events_lcam_front.h5`, `events_rcam_front.zip` (not in every `Data_<difficulty>`) | event stream | — | — | Simulated event camera; not downloaded |
| ❌ | `lidar.zip: lidar/<frame>_lcam_front_lidar.ply` | 10 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Points3D`* | Simulated LiDAR scans; not downloaded |
| ❌ | `README.md`, `.gitattributes` at the repository root | static | — | — | Hub repository files, no data |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

Beside the rows, the converter writes static tags: the rig node (`AnyValues`: reference `imu_00`, camera count),
each camera node (`AnyValues`: `name`, `kind`, `camera_model`, camera-source metadata) and the IMU node
(`ImuCalibration` (custom): a synthetic placeholder noise model, since the shipped IMU is noise-free; `AnyValues`:
`applied_time_shift_ns` = 0, `gravity_ms2` = 9.8).

**Archetype check:** every row uses a matching typed archetype. One limit: the fisheye and equirect cameras log a
`Pinhole` plus custom `CameraDistortion` components, and the viewer's `Pinhole` cannot apply the `kannala_brandt` or
`equirectangular` model, so 3D content projected into those views is not where the pixels are.

## Clocks

- `video_time` is synthetic and starts at 0: frame k is at k × 0.1 s and IMU sample j at j × 0.01 s.
- `frame_index` is the TartanAir frame number.
- The IMU is synthesised from a pose spline whose ends swing (|accel| up to 94 m/s²). The converter drops 10 samples at
  each end. It keeps only the frames that have a remaining IMU sample at or before them and one strictly after them.
- Ground truth is `pose_lcam_front.txt` at the kept frames.
