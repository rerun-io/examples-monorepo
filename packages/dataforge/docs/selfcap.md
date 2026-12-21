# SelfCap

![SelfCap: Quest hands in 3D, the OAK and Quest views, and the four phones](media/datasets/selfcap.webp)

*`selfcap__2025-11-24__027d8215__ep001` at 61 s: the Quest hands and the OAK frustum in 3D (top left); the OAK RGB and
stereo pair and the Quest pair (top right); the four phones (bottom).*

## Source

- Self-collected captures. Up to four iPhones film the scene (exo). A head-worn OAK-D Pro W (ego) and a Quest 3S
  record the wearer's view. The data is private.
- The converter reads the `cut` subset: `<date>/<session>/episodes/episode-<NNN>/`. One episode is one segment.
- `dataforge-download selfcap` fetches the `cut` tree from a private Hub mirror at a pinned commit, then verifies it.
  The mirror holds the 26-episode hard set for now.
- Catalog name `dataforge.<tier>.selfcap`. Recording identity: `(date, first 8 characters of the session id, ep<NNN>)`.
- `--tier smoke|small|<N>gb` (`dataforge.tiers`) lists the readable episodes on the local root with their folder bytes,
  grouped by capture day; the base is about 0.88 of the raw episode. Download fetches the whole mirror, so narrow
  `dataforge-convert`, not the download. The full corpus is in `/mnt/nas/datasets/exoego-self-collected/main` (`--root`).
- Layers written at ingest: `base` (every raw stream as recorded) and `gt` (the Quest hands as COCO-133 keypoints).
  Time alignment, latency correction, calibration and inferred keypoints belong to the separate `selfcap-curate`
  package. At ingest `capture_time` equals `video_time`; curate later shifts `video_time` only.
- Rigs: the phones, sorted by device name, take `rig_00..rig_03`. The OAK is `rig_04` and the Quest is `rig_05`,
  also when fewer phones are present. Only the Quest rig has a measured pose (its left-eye track, Y-up world).
- The converter skips an episode when a core ego or Quest file is unreadable, or when no exo device has both a video
  and a calibration file.

## Raw inventory

Paths are relative to a session directory; `<ep>` is `episodes/episode-<NNN>`, `<Device>` an iPhone name such as
`Tiger-<id>`.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<ep>/exo/<Device>/<Device>.mp4`: video | video PTS, episode clock | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_00..03/cam_00/pinhole/video`, through `Mp4Reader`; container start restores the episode clock |
| ✅ | Same file: audio track | audio rate | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `AssetAudio` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_NN/audio_00` as FLAC, and its loudness curve at `/world/rig_NN/audio_00/loudness` |
| ⚠️ | `<ep>/exo/<Device>/calibration.json` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | Only the capture resolution is used. The phones measured no lens (`available: false`) and no pose, so the pinhole is assumed: 90° field of view, no distortion, `lens_source = assumed`. The file is kept verbatim as `raw_calibration_json` on the rig node |
| ❌ | `<ep>/exo/multiCam-<Device>._multicam._tcp.local./multiCam-<Device>._multicam._tcp.local..mp4` | video PTS | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Split device directory in 5 episodes: the video and its `calibration.json` sit in two directories, so the device is dropped |
| ✅ | `<ep>/ego/{rgb,left,right}.mp4`, 1280×720 | near-CFR episode grid | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_04/cam_00..02/pinhole/video` (rgb, left, right) |
| ⚠️ | `<ep>/ego/{rgb,left,right}.csv` | OAK native rate | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `num_native_frames`, `native_duration_ns`, `first_frame_idx` on each OAK `cam_NN`. The per-frame stamps are not logged: the MP4s hold duplicate packets, so CSV rows cannot index video samples |
| ⚠️ | `<ep>/ego/calibration.json` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | Factory pinholes with 14 Brown-Conrady coefficients on `cam_00..02/pinhole`; `rgb_T_left`, `rgb_T_right` (cm to m) on `cam_01`, `cam_02`; with the Quest file, a nominal OAK mount on `/world/rig_04`, parent `rig_05`, just before the first head pose. Verbatim JSON as `raw_calibration_json`. IMU extrinsics are not logged |
| ⚠️ | `<ep>/ego/imu.csv`: gyro and accel columns | ~100 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_04/imu_00/gyro` (rad/s) and `/accel` (m/s²); one shared `ts_ns` per row. The magnetometer and `rot` attitude columns are dropped (*`Scalars`*, *`Transform3D`*) |
| ❌ | `<ep>/ego/recording_stats.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* (properties) | Recorder statistics; the converter does not read it |
| ✅ | `<ep>/quest/{left,right}.mp4` | video PTS, episode clock | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_05/cam_00..01/pinhole/video`, grayscale |
| ⚠️ | `<ep>/quest/calibration.json` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | Factory pinholes on `rig_05/cam_00..01/pinhole`, `cy` moved to the 1280×960 video crop of the 1280×1280 sensor; `left_T_right` on `cam_01`; the model frame on `/world/rig_05/device` for headsets whose eye-track frame is turned. Verbatim JSON as `raw_calibration_json` |
| ⚠️ | `<ep>/quest/head_pose.csv` | CSV stamps | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | Left-eye track as temporal `world_T_rig` on `/world/rig_05`, xyzw. The right-eye pose is not logged |
| ✅ | `<ep>/quest/{left,right}_hand_poses.csv`, 26 OpenXR joints | CSV stamps | base, gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `InstancePoses3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `TransformAxes3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | base: all 26 joints as recorded (positions, xyzw when shipped) at `/world/gt/quest_hands/{left,right}`, joint names as static `AnyValues`; untracked rows are empty. gt: 21 joints per hand in the COCO-133 hand slots at `/world/gt/coco133_xyz`, other slots NaN |
| ❌ | `<ep>/quest/body_poses.csv` | CSV stamps | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`InstancePoses3D`* | Quest body tracking; the converter does not read it |
| ✅ | `metadata.json` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `task` and `collector` capture properties; left off when the file is unreadable |
| ❌ | `calibration_manifest.json`, `episode_info.json`, `synced/metadata.json`, `synced/episode_info.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* (properties) | Session-level cutting and sync records; the converter does not read them |
| ❌ | `manifest.json` at the subset root | static | — | — | Subset index; discovery walks the date directories instead |
| ❌ | `<ep>/episode-<NNN>.rrd` | — | — | — | Prior-art recordings in a few episodes; deliberately ignored, not pinned |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

The device display meshes (OAK, Quest, iPhone) are not raw data. They ship with dataforge and are registered as catalog
assets at `/world/rig_NN/device` (phones: `/world/rig_NN/cam_00/device`).

**Archetype check:** the three `calibration.json` rows keep the whole vendor file as one untyped `AnyValues` string
(`raw_calibration_json`). The typed parts (pinholes, distortion, stereo extrinsics) are already logged; the rest
(IMU extrinsics, sensor info) needs typed fields or a documented property schema. Every other row uses a matching
typed archetype.
