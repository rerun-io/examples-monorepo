# Gen-HumanWholeBody (GenRobot DAS-Ego)

![Gen-HumanWholeBody: six fisheye views, the body and hands](media/datasets/genrobot.webp)

*`genrobot__000e6aac95f54aad8bdcd119606a8fde` at 90 s: the wearer's body, hands and head rig in 3D (top left), the task
and the action lanes (bottom left), the six fisheye views with the projected body and hands (right).*

## Source

- Hugging Face dataset `genrobot2025/Gen-HumanWholeBody`, pinned at commit
  `22a037591598f07992b2488e5eacc62b06a1036d` (`dataforge.das_ego.source.REVISION`). The repository
  changed on the day of the port, so `--revision` accepts only a full commit sha. The publisher later rewrote its history:
  the first pin, `79fa81bf`, no longer exists. The 48 pilot rrds still name it in `hf_revision`; checked 2026-10-26, the 46
  pilot MCAPs fetched at it have the same SHA-256 at `22a03759`, and the release has the same 15,943 files and 8.79 TB.
- 15,943 MCAP files, 8.79 TB, one per episode, under two path layouts:
  `data/<a>/<b>/<shard>/<uuid>.mcap` (17 top-level domains) and
  `data/<a>/<b>/<c>/<d>/<shard>/<uuid>.mcap` (6). The shard is the uuid's first two characters.
  There are no calibration or annotation sidecars: everything is inside the MCAP.
- Catalog name `dataforge.<tier>.genrobot`; review subsets register with `--catalog-name dataforge.full.genrobot-sample`.
  The recording id is `genrobot__<uuid>`. The domain directories are properties, so a later
  change to the folder tree does not change an id.
- `property:capture:*`: `hf_revision`, `clock_source`, `source_resolution`,
  `source_start_time_ns` (the `video_time` origin), `reference_camera`, `num_reference_frames`,
  `duration_s`, `sps_constraint_set3_cleared`, `accelerometer_source_unit`.
- `property:episode:*` (null when the episode lacks the topic it comes from: older firmware ships
  `system_info` without `uuid`, for example): `task` (the shipped instruction), `sst` (the domain path as GenRobot
  spells it), `domain_0` … `domain_3` (null below the depth of a short path), `video_id` (the
  device recording uuid), `num_segments`, `num_sub_segments`, `is_success` (every sub-segment
  succeeded; null without sub-segments), `firmware`, `hardware_version`, `device` (for example
  `DAS Ego V7`), `device_name`, `product_model_id`, `recording_start_trigger` and `abnormal_reason` (firmware 2.2 and
  later), `calibration` (the reference camera's calibration name and version), and the invalid
  stretches as `invalid_codes`, `invalid_start_s`, `invalid_end_s`, `invalid_messages`.
- Every camera node carries `source_width` 1600, `source_height` 1300, `video_codec` `h264` and
  `source_num_frames` (the cameras differ by a frame or two), through `log_camera_source`. There
  is no `cq` or `gop`: the source bitstream is remuxed. Beside it the node carries the calibration
  as shipped: `camera_model` `ds`, `ds_coefficients` `[fx, fy, cx, cy, xi, alpha]`,
  `calib_T_cam` (`T_b_c`), `calibration_frame_id`, and `skipped_leading_samples`.

## Get the raw data

### Access

Manual; Hugging Face grants access per account, sometimes after a review.

1. Open <https://huggingface.co/datasets/genrobot2025/Gen-HumanWholeBody> while signed in with the account whose token
   dataforge uses, and request access.
2. Log that account in on the machine: `hf auth login` (or `HF_TOKEN` in `~/.secrets.env`).
3. Check: `hf download genrobot2025/Gen-HumanWholeBody README.md --repo-type dataset` succeeds, and one MCAP does not
   answer 403 "not in the authorized list" (listing works without access; the MCAPs do not).


```bash
pixi run -e dataforge --frozen dataforge-download genrobot      # writes data/raw/genrobot/manifest.json
# rrds go to data/dataforge/rrd in the package, on local disk, never the NAS; DATAFORGE_OUTPUT_ROOT overrides it.
pixi run -e dataforge --frozen dataforge-convert --tier small genrobot   # or --tier <N>gb, --sequences <uuid> ...
pixi run -e dataforge --frozen dataforge-register --catalog-name dataforge.full.genrobot-sample genrobot
```

- `download` reads only the pinned listing and writes `manifest.json` (path, size and LFS
  sha256 of every episode). It fetches no MCAP.
- `convert` fetches one MCAP at a time into the raw root, the next one on a background thread,
  checks each against its LFS sha256 (`transports.hf_fetch_verified`), converts it, and deletes
  it once its base layer is published. `--keep-raw` keeps it. The raw root is scratch; at most
  two MCAPs (up to 2.3 GB each) are on it at once.
- `--tier <N>gb` (e.g. `dataforge-convert --tier 1000gb genrobot`; `smoke` and `small` too) takes a task-stratified
  sample by the shared tier rule (`dataforge.tiers`): the groups are the task folders (the full domain path), read from
  the pinned Hub listing before anything is fetched. `--sequences <uuid> ...` converts only the named episodes.
  `download` refuses `--sequences`: it fetches only the listing.
- Write the rrds to local disk and copy them to the NAS afterwards, paced, as one step. Do not
  convert straight onto the NAS while catalogs read from it.

## Raw inventory

Each episode is one MCAP, `data/<domain…>/<shard>/<uuid>.mcap`. Every episode has the same 26 topics, and the rows
below name them. All of them share one clock (see *Clocks*).

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<shard>/<uuid>.mcap: /robot0/sensor/camera{0..5}/compressed` (`foxglove.CompressedImage`, H.264, 1600×1300): pixels | 30 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (H.264) | `rig_00/cam_0N/pinhole/video`, bitstream passed through, SPS flag cleared |
| ✅ | Same message: exposure fields (`integration_time`, `analog_gain`, `aperture`, `wb_rgain`, `wb_bgain`, `wb_ct`, `metadata`) | 30 Hz | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `rig_00/cam_0N/exposure`, as shipped; only the fields the schema carries |
| ✅ | `/robot0/sensor/camera{0..5}/camera_info` (double sphere, plus `T_b_c`) | once | base, sidecar | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `rig_00/cam_0N`: `rig_T_cam`, a frustum `Pinhole`; `ds_coefficients`, `calib_T_cam` and `calibration_frame_id` as shipped |
| ❌ | `/robot0/sensor/camera{2,3}/camera_info_resize` | once | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Pinhole`* | Describes a 960×780 image the file does not contain |
| ✅ | `/robot0/vio/eef_pose` (`foxglove.PoseInFrame`) | 30 Hz | base, sidecar | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `rig_00` = `world_T_rig` |
| ❌ | `/robot0/vio/relative_eef_pose` | 30 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Identity on every frame |
| ⚠️ | `robotx/motioncapture/human_pose_fuse_smooth_concat` (`foxglove.PosesInFrame`, SMPL-X body22) | 30 Hz | pose, projections (sidecar) | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2D` | Positions: `world/gt/body/smplx22` with its own `AnnotationContext`, COCO-133 body slots 5–16 in `world/gt/coco133_xyz`, `pinhole/smplx22_uv_projected`; rotations stay in the sidecar (see *Layers*) |
| ✅ | `/robot0/handtracking/{left,right}`: 21 bones | 30 Hz | pose, projections (sidecar) | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | COCO-133 hand slots in `world/gt/coco133_xyz`, `pinhole/coco133_uv_projected`; `world/gt/hands/<side>/{wrist,confidence}` |
| ✅ | Same message: MANO parameters | 30 Hz | pose, hand_mesh (sidecar) | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `world/gt/hands/<side>/mano` (`betas`, `global_orient_rotmat`, `hand_pose_rotmat`, `global_transl`); `world/gt/hands/<side>/mesh` when the hand passes its MANO check |
| ✅ | Same message: flags `is_valid`, `reproj_loss`, `bbox_touches_edge` | 30 Hz | pose (sidecar) | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `world/gt/hands/<side>/quality`, verbatim; not used as confidence |
| ✅ | `/robot0/sensor/imu` | 200 Hz | base, sidecar | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `rig_00/imu_00/{gyro,accel}` (accel in m/s², from g); static `rig_T_imu` |
| ❌ | `/robot0/sensor/audio` (16 kHz stereo PCM16, 64 ms chunks) | 15.6 Hz | sidecar | — | Not in the recording: exoego:v2 has no audio slot and Rerun 0.44 has no streamed-audio archetype; the sidecar keeps it for a later layer |
| ✅ | `/robot0/annotation_v2` | once | base, actions (sidecar) | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `TextDocument` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `StateChange` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `task/instruction`; `task/actions/{coarse,fine}`; `property:actions:*`, `property:episode:*` |
| ✅ | `/robot0/frame_validity` | 30 Hz | base, sidecar | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/frames`: `source_frame_id`, `source_timestamp_{s,ns}`, `is_valid`, `failures`, `missing_cameras`; also the `frame_index` timeline |
| ✅ | `/robot0/time_range_validity` | once | base, sidecar | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:invalid_*` |
| ⚠️ | `/robot0/sim/robot_info` | 30 Hz | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `robot_name` → `property:episode:device_name` and the `rig_00` name; its `base_link` is the VIO pose, bit for bit |
| ⚠️ | `/robot0/system_info` | ~1 Hz | base, sidecar | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:*` from the first message; only the CPU load varies |
| ❌ | `README.md`, `assets/overview.jpg` | static | — | — | Dataset card and its picture |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** five rows log untyped `AnyValues` for structured data. The MANO parameters need a typed archetype
with named fields. The camera exposure fields, the hand flags and the `/frames` columns need `Scalars` (or a typed
frame-table archetype). The double-sphere `ds_coefficients` need a typed lens component; `calib_T_cam` repeats the
`Transform3D`. Every other row uses a matching typed archetype.

The sidecar (`sidecars/<recording_id>/source.rrd`, about a tenth of the MCAP) keeps every
ingested non-camera topic protobuf-decoded, with each topic's schema and the MCAP's
statistics. The derived layers are built from it alone.

## Clocks

- `log_time`, `publish_time` and `header.timestamp` are equal on every message of every topic.
- `video_time` = `log_time` minus the MCAP's first message (`McapStatistics:message_start_time`,
  kept in the sidecar), in nanoseconds; the origin is `property:capture:source_start_time_ns`.
- `frame_index` is the shipped `frame_validity.frame_index` of camera2, the reference camera
  `frame_validity` names. Every other stamp takes the number of the nearest reference frame plus the
  whole frames, at 30 Hz, between them: a stamp on a reference frame gets its number (the six
  cameras fire within 0.16 ms of each other), a stamp in a gap of `frame_validity` gets the number
  the gap skipped, and a camera that starts a frame early gets `first - 1`. Body, hands and
  `frame_validity` are on camera2's stamps exactly; the VIO pose is within 0.4 µs and often misses
  the first and last frame. Action bounds are frame numbers on the same clock.
- The IMU keeps its own 200 Hz stamps and gets no `frame_index`.
- `/frames:source_timestamp_s` is the schema's float column; the exact stamp is beside it as
  `source_timestamp_ns`.

## Layers and entities

| Layer | Entities |
| --- | --- |
| `base` | Root `ViewCoordinates` (`RIGHT_HAND_Z_UP`) and the COCO-133 annotation context; `rig_00` (`das_ego`, `reference = imu_00`) with temporal `world_T_rig`; six cameras; `imu_00`; `/frames`; `task/instruction` |
| `pose` | `world/gt/coco133_xyz`; `world/gt/body/smplx22` with its own annotation context; per hand `wrist`, `confidence`, `mano` (`betas`, `global_orient_rotmat`, `hand_pose_rotmat`, `global_transl`), `quality` (`is_valid`, `reproj_loss`, `bbox_touches_edge`) |
| `actions` | `task/actions/coarse` (segments) and `task/actions/fine` (sub-segments) as `StateChange` tracks: one state per lane, an empty state where no label is active; every field as `property:actions:*` |
| `projections` | per camera `pinhole/coco133_uv_projected` and `pinhole/smplx22_uv_projected` |
| `hand_mesh` | per hand `world/gt/hands/<side>/mesh`, MANO skinned per frame |

A derived layer with nothing to carry is not published: `actions` without annotated segments,
`pose` without body or hand data, `hand_mesh` when no hand passes its MANO check. The next
convert checks again. The reference frames and the six calibrations are the only required topics;
an episode without them fails and is reported in `timing/convert.jsonl`, as does one whose camera
has no keyframe at all. A camera that starts late is read from its first keyframe, however late.

Conventions solved from the data (no GenRobot document describes them):

- Quaternions are `xyzw`. The VIO body frame is forward-left-up; the world is Z up, metres, and
  starts at the device's first pose with the wearer's first heading.
- `world_T_cam = world_T_rig · RIG_FROM_CALIB · T_b_c`, with `RIG_FROM_CALIB =
  [[0,0,-1],[1,0,0],[0,-1,0]]`. The cameras fan out at +42, +23, 0, 0, −22 and −43 degrees;
  camera2 and camera3 are a front stereo pair 6 cm apart. A test checks the fan on both samples.
- The IMU frame is the calibration body frame: on devices V3 to V7 (six pilot episodes) the gyro
  matches the VIO angular rate under `RIG_FROM_CALIB` within 0.7 degrees with no time offset, and
  the accelerometer reads gravity within 0.6 degrees of +z. So `rig_T_imu` is `RIG_FROM_CALIB` at the rig
  origin, and the rig node names `imu_00` as its reference. The accelerometer ships in g; dataforge
  multiplies by 9.80665.
- The camera bitstream is passed through. Two source faults are handled: the SPS
  `constraint_set3_flag` toggles between keyframes (the viewer rejects a changing codec
  string), so the flag is cleared; and some streams start before their first keyframe, so those
  samples, which no decoder can show, are skipped and counted.
- Body and hand rows may be null or empty, and a few frames ship a hand's bones with null MANO
  lists (seen on 34 of the 48 pilot episodes). Such a frame is absent for what it lacks: the
  bones still fill COCO-133, and the mesh skips the frame. Each frame is skinned with its own
  shipped betas.

Body: the track is an SMPL-X-shaped skeleton, not SMPL-X parameters. The joint positions are
good. The rotations are not: no forward-kinematics convention keeps a constant rest skeleton
(bones drift 4 cm median, 15 cm worst), and there are no betas or translation. The layers
therefore carry the positions only; the rotations stay in the sidecar. The body's wrists are the
hand tracker's wrists exactly.

COCO-133: body22 fills slots 5–16 (shoulders to ankles) through simplecv's
`smplx_joints_to_coco133_xyzc`; the face (0–4) and feet (17–22) slots stay empty. Each hand's
21 bones fill its 21 hand slots (the bones ship in COCO hand order). Confidence is 1.0 where the
source has a point: no confidence is shipped. Per-hand `confidence` is 1.0 on frames with the
hand's message. The shipped `is_valid` is False on every frame seen and `reproj_loss` is 0, so
they are kept verbatim under `quality` and not used.

MANO: full-pose MANO (no PCA) with `global_orient`, the 15 finger rotations and `global_transl`
lands on the shipped bones. The left hand needs the known MANO left-model shape fix (the first
shape direction's x negated: simplecv's `MANOLayerNP(..., fix_left_shapedirs=True)`) and its finger rotations
mirrored (`M·R·M`, `M = diag(-1, 1, 1)`). EPFL and HO-Cap pose their left hands without the fix; whether
their fits need it is not checked.
`hand_mesh` checks each hand of each episode and writes its mesh only when the median distance
from the MANO joints to the shipped bones is under 2 mm; `property:hand_mesh:*` records both
distances. On the 48 pilot episodes the right hand is 0.00 mm on every episode; the left median is
0.07 to 2.99 mm, so one left mesh fails the gate and is not written. On both hands the
fingertips are 1 to 4 mm off.

2D: the source ships no 2D keypoints, so there is no `coco133_uv`. The `projections` layer
projects `coco133_xyz` and the body22 skeleton through each camera's double-sphere model
(`property:projections:camera_model = "ds"`); points outside the image are dropped. The cameras
are fisheye, so their panes show the projected 2D and leave out `coco133_xyz`, which a Rerun
`Pinhole` would draw through the wrong projection.

Default blueprint: the 3D view on the world, with an upright three-quarter eye on the wearer, over
the task and a state timeline of the coarse and fine actions (hover a segment for its full label and
frames); the six cameras on the right in a two-column grid, in yaw order. Table card: the wearer in 3D without video, beside camera2.

## Differences from simplecv

simplecv has no loader for this dataset, so there is nothing to differ from.

## Parity with simplecv

Not applicable (see above). Pixel evidence for the conventions is in the PR.

## Timing

Read `<output_root>/timing/convert.jsonl` with `load_records(path, ConvertRecord)`.
Prod environment, 2026-10-23:

| Episode | Capture | MCAP | Fetch | Convert (all layers) | Output |
| --- | --- | --- | --- | --- | --- |
| barber shop (8 s) | 8.1 s | 26 MB | local | 2.3 s | 31 MB |
| ping-pong (3 min) | 179 s | 1.47 GB | 74 s | 12.5 s | 1.57 GB |
| pilot, 48 episodes | 1.91 h | 27.0 GB | overlapped | 2.7 s per capture minute | 30 GB |

The Hub fetch (about 20 MB/s) dominates; the next episode is fetched while the current one
converts. The base layer is collected for the object-store optimization, which peaks at about
14 GB of memory for a 3-minute episode; run long jobs under a memory cap.

Pilot output by layer: base 25 GB (about 225 MB per capture minute), hand_mesh 3.6 GB,
projections 0.7 GB, pose 0.6 GB, actions under 1 MB; the sidecars add 2.0 GB.

## Known gaps

- Audio is in the sidecar only.
- No SMPL-X body fit, so no body mesh; the face and feet COCO slots are empty.
- The hand flags (`is_valid`, `reproj_loss`, `bbox_touches_edge`) look unpopulated; revisit if a
  later release fills them.
- The full corpus is 8.8 TB raw and about the same converted (the video is passed through); only
  a subset fits the NAS.
