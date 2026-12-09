# Gen-HumanEgo (GenRobot DAS-Ego, hands)

![Gen-HumanEgo: six fisheye views, depth and hands](media/datasets/gen-humanego.webp)

*`gen-humanego__0003946848af465d9544e451b165fddc` at 87 s: the depth point cloud and the rig in 3D (top left), the task
and the action lanes (bottom left), camera2 with the hands and its depth (top right), the other five fisheye views.*

The hands release of GenRobot's DAS-Ego corpus. It is the same six-camera rig and MCAP topic family as
[Gen-HumanWholeBody](genrobot.md), without the body track and with metric depth. dataforge converts both
with one converter (`DasEgoDataset` in `dataforge/das_ego/dataset.py`); this page lists only what differs. Read
[genrobot.md](genrobot.md) for everything shared: the double-sphere lens, `RIG_FROM_CALIB`, the clocks,
the IMU mounting, the H.264 pass-through and the MANO check.

## Source

- Hugging Face dataset `genrobot2025/Gen-HumanEgo` (gated), pinned at commit
  `3cca54aeba0d9af3ebf4995b035d23b41f9387da` (`gen_humanego.REVISION`, last modified 2026-09-25).
- 44,632 MCAPs, 62.0 TB, median 1.55 GB (0.09 to 4.07 GB), 1,848 hours. Every path has four domain levels:
  `data/<domain>/<scene>/<category>/<task>/<shard>/<uuid>.mcap`: 4 domains, 38 scenes, 91 categories,
  236 task folders. Two task folders have a space or capitals (`organize sewing supplies`,
  `Sewing_kit_assembly`); the shared path pattern accepts both.
- Besides `data/`: `README.md`, `assets/banner.jpg` and `egov4_urdf.zip` (the DAS-Ego link structure;
  not ingested: the shipped `T_b_c` already places every camera).
- Catalog name `dataforge-gen-humanego`; the subset registers as `dataforge-gen-humanego-subset`. The recording id is
  `gen-humanego__<uuid>`. Properties are the whole-body ones (`property:capture:*`, `property:episode:*`).

## Access

Manual; Hugging Face grants access per account.

1. Open <https://huggingface.co/datasets/genrobot2025/Gen-HumanEgo> while signed in with the account whose token dataforge
   uses, and request access.
2. Log that account in on the machine: `hf auth login` (or `HF_TOKEN` in `~/.secrets.env`).
3. Check: `hf download genrobot2025/Gen-HumanEgo README.md --repo-type dataset` succeeds.

## What differs from Gen-HumanWholeBody

| | Gen-HumanWholeBody (`genrobot`) | Gen-HumanEgo (`gen-humanego`) |
| --- | --- | --- |
| Size | 15,943 MCAPs, 8.8 TB | 44,632 MCAPs, 62.0 TB |
| Path depth | 2 or 4 domain levels | always 4 |
| Body | SMPL-X body22 skeleton (`robotx/motioncapture/...`) | none |
| Depth | none | camera2 Ego-Depth, 512x416, shipped float16, stored as millimetre PNG (`depth` layer) |
| Hand topics | `handtracking/{left,right}` | the same, plus `handtracking_raw/{left,right}` and `handtracking/scores_debug` |
| Hand flags | `is_valid` False on every frame seen | `is_valid` True wherever MANO is shipped |
| Left MANO root | as shipped | as shipped on some episodes, mirrored on others (found per episode) |
| Layers | base, pose, actions, projections, hand_mesh | base, **depth**, **depth_pinhole**, pose, actions, projections, hand_mesh |

The README lists `camera[0-6]`; every episode seen has six cameras, `camera0` to `camera5`, as in the
whole-body release. The vendor page (docs.genrobot.ai, "DAS-Ego data introduction") documents the topics and
frames but not depth, the raw hands or the MANO conventions; those were solved from the data and from
GenRobot's `das-datakit` decoder.

## Raw inventory

Each episode is one MCAP, `data/<domain>/<scene>/<category>/<task>/<shard>/<uuid>.mcap`. It ships the whole-body
topics without the body topic, plus the depth, raw-hand and score topics; [genrobot.md](genrobot.md#raw-inventory)
gives the details of the shared rows. Every hand, score and depth message is stamped on a reference (camera2) frame.
Paths in `egov4_urdf.zip` are zip members, after the zip's name.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<shard>/<uuid>.mcap: /robot0/sensor/camera{0..5}/compressed` (H.264, 1600×1300): pixels | 30 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (H.264) | `rig_00/cam_0N/pinhole/video`, passed through |
| ✅ | Same message: exposure fields, where the firmware ships them | 30 Hz | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `rig_00/cam_0N/exposure`, as shipped |
| ✅ | `/robot0/sensor/camera{0..5}/camera_info` (double sphere, plus `T_b_c`) | once | base, sidecar | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `rig_00/cam_0N`: `rig_T_cam`, a frustum `Pinhole`; `ds_coefficients`, `calib_T_cam` as shipped |
| ❌ | `/robot0/sensor/camera{2,3}/camera_info_resize` | once | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Pinhole`* | Describes a 960×780 image the file does not contain |
| ✅ | `/robot0/sensor/camera2/depth` (`foxglove.CompressedImage`, `predz_i_zstd;dtype=float16`) | 30 Hz | depth, depth_pinhole | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `EncodedDepthImage` | `rig_00/cam_06/pinhole/depth` (uint16 mm PNG, `meter = 1000`); resampled onto a pinhole grid at `rig_00/cam_07/pinhole/depth` |
| ✅ | `/robot0/sensor/camera2/depth_info` (`foxglove.DepthInfo`) | once | depth, depth_pinhole, sidecar | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `rig_00/cam_06`: `kind = depth`, a frustum from `K`, its own lens (`ds_coefficients`), the codec; `rig_00/cam_07`: the ideal pinhole grid |
| ❌ | `/robot0/sensor/camera2/conf_vis_compressed` (H.264) | 30 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | A picture of the depth confidence over the image, not data |
| ❌ | `/robot0/sensor/depth/vis_compressed` (H.264) | 30 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | A colour-mapped rendering of the depth topic |
| ✅ | `/robot0/vio/eef_pose` (`foxglove.PoseInFrame`) | 30 Hz | base, pose, sidecar | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` | `rig_00` = `world_T_rig`; the whole path as one static strip at `world/runs/vio/trajectory` |
| ❌ | `/robot0/vio/relative_eef_pose` | 30 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Identity on every frame |
| ✅ | `/robot0/handtracking/{left,right}`: 21 bones | 30 Hz | pose, projections (sidecar) | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | COCO-133 hand slots in `world/gt/coco133_xyz`, `pinhole/coco133_uv_projected`; `world/gt/hands/<side>/{wrist,confidence}` |
| ✅ | Same message: MANO parameters | 30 Hz | pose, hand_mesh (sidecar) | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `world/gt/hands/<side>/mano`; `world/gt/hands/<side>/mesh` when the hand passes its MANO check (left root mirrored or not, per episode) |
| ✅ | Same message: flags `is_valid`, `reproj_loss`, `bbox_touches_edge` | 30 Hz | pose (sidecar) | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `world/gt/hands/<side>/quality`, verbatim |
| ✅ | `/robot0/handtracking/scores_debug` | 30 Hz | pose, sidecar | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `world/gt/hands/<side>/scores`: `pred_score`, `pred_score_quality`, `pred_quality` (3) |
| ❌ | `/robot0/handtracking_raw/{left,right}` | 30 Hz | sidecar | — | Not in a layer: its MANO parameters land 0.26-0.29 m from its own bones under every convention tried |
| ✅ | `/robot0/sensor/imu` | 200 Hz | base, sidecar | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `rig_00/imu_00/{gyro,accel}`; static `rig_T_imu` |
| ❌ | `/robot0/sensor/audio` | 15.6 Hz | sidecar | — | Not in the recording, as in whole-body; some episodes ship a corrupt `AudioData` schema (see below) |
| ✅ | `/robot0/annotation_v2` | once | base, actions (sidecar) | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `TextDocument` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `StateChange` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `task/instruction`; `task/actions/{coarse,fine}`; `property:actions:*`, `property:episode:*` |
| ✅ | `/robot0/frame_validity` | 30 Hz | base, sidecar | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/frames`; also the `frame_index` timeline |
| ✅ | `/robot0/time_range_validity` | once | base, sidecar | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:invalid_*` |
| ⚠️ | `/robot0/sim/robot_info` | 30 Hz | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `robot_name` only; its `base_link` repeats the VIO pose |
| ⚠️ | `/robot0/system_info`, where the firmware ships it | ~1 Hz | base, sidecar | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:*` from the first message |
| ❌ | `egov4_urdf.zip: egov4_urdf/urdf/egov4_urdf.urdf`, `meshes/{base_link,imu_link,camera<N>_Link}.STL` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* · <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Asset3D`* | The DAS-Ego link structure and part meshes; not ingested: the shipped `T_b_c` already places every camera |
| ❌ | `egov4_urdf.zip: urdf/egov4_urdf.csv`, `config/joint_names_egov4_urdf.yaml`, `launch/{display,gazebo}.launch`, `egov4_urdf/{CMakeLists.txt,package.xml,export.log}` | static | — | — | ROS package files of the URDF export: build, launch and joint-name files |
| ❌ | `README.md`, `assets/banner.jpg` | static | — | — | Dataset card and its picture |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** seven rows log untyped `AnyValues` for structured data. The MANO parameters need a typed
archetype with named fields. The camera exposure fields, the hand flags, the hand scores and the `/frames` columns
need `Scalars` (or a typed frame-table archetype). The double-sphere `ds_coefficients` of the cameras and of the depth
node need a typed lens component. Every other row uses a matching typed archetype.

Firmware differences seen in the subset run (dataforge handles both):

- Some episodes ship `CompressedImage` without any exposure field (`integration_time` ... `metadata`) and no
  `system_info` topic. The base layer derives only the exposure fields the schema carries (`exposure_fields`):
  a selector on an absent field yields no rows and Rerun 0.42 then builds a malformed chunk instead of failing
  clearly.
- Some episodes ship a corrupt `foxglove.AudioData` schema (its `FileDescriptorSet` does not parse). Rerun's
  `McapReader` parses every schema of the file before reading any topic, even topics it was told to skip, so
  no topic of such a file can be read and the episode is not converted. The run summary lists them.

## Depth

- `depth_info` gives the size (512x416, camera2's 1600x1300 scaled by 0.32), intrinsics `K`, and its own
  double-sphere `xi` and `alpha`; `codec = float16_predz_i_frame_zstd`.
- The codec, read from `das-datakit` (`utils/topic_parser.py`): one zstd frame per image holding
  `u32 mode_bytes, u32 size` (`size` counts the mode bytes too), `mode_bytes` bytes the decoder skips, then one
  zigzag varint per pixel, row-major: the residual of the float16 bit pattern against `left + up - up_left`.
  That predictor inverts to a 2D prefix sum, so dataforge decodes a frame with two `cumsum` calls in about
  5 ms instead of the reference's per-pixel loop (`gen_humanego_depth.decode_predz`). It matches a scalar
  transcription of the reference bit for bit on real frames.
- The zstd frames carry their decompressed size, so pyarrow's zstd codec decodes them; no new dependency.
- Values are metres along the optical axis (z-depth). The fisheye border ships as NaN; the layer writes it as
  0, the viewer's "no depth". Checked on three smoke episodes: the shipped hand joints, projected through the
  depth lens at camera2's pose, lie a median 20-33 mm behind the depth surface (a hand's thickness); read as
  range instead, the offset spreads from 41 to 123 mm.
- The depth image gets its own camera node, `rig_00/cam_06` (`kind = "depth"`, name `camera2_depth`), at
  camera2's `rig_T_cam` with its own lens, so it never pretends to be camera2's 1600x1300 image.
- 3D views leave this image out: a `Pinhole` back-projection would ignore the double-sphere lens and bend
  the cloud. The `depth_pinhole` layer resamples every frame onto an ideal pinhole grid (192x156, 120 degrees
  across) on node `rig_00/cam_07`, at camera2's pose: each grid pixel takes the depth of the double-sphere pixel
  its ray passes through (nearest). A point's z does not depend on the lens model, so the values stay exact; only
  the pixel grid changes. The viewer back-projects it natively. It is built from the depth layer and the
  sidecar's `depth_info`, never from the MCAP, so it can be added to converted episodes. About 20 % of the depth
  layer's size.
- Checked in 3D: on a living-room episode the table below camera2, fitted as a plane in world coordinates from
  `depth_pinhole`, is a median 2.1 degrees from world up (13 frames, 1.4 to 8.0): the depth, camera2's
  `rig_T_cam` and the VIO's gravity agree.
- Stored as `EncodedDepthImage`: uint16 millimetres (`meter = 1000`) in a 16-bit greyscale PNG (zlib level 4, "up" filter, written by `depth_png`),
  0 for no depth, full resolution, 30 fps (`millimetres`, `depth_png`). float16 itself resolves only 0.24 mm at
  the 0.46 m median depth and 0.5 mm at 1 m, so rounding adds at most 0.5 mm (p50 0.26 mm). Float16 frames took
  306 KB in the rrd (lz4), two thirds of an episode's output; a PNG takes 123 KB, the pinhole frame 25 KB.
  `depth_pinhole` resamples the millimetre layer: nearest-pixel resampling only picks values, so it commutes
  with the rounding and the pinhole layer is quantised once (`test_the_pinhole_grid_quantises_once`).
- PNG over RVL, measured on three episodes (11,782 frames, depth to 10 m in a field): the sizes tie (RVL 1.2 %
  smaller in total; either wins an episode by 5-8 %); both decode in 0.7-1.1 ms a 512x416 frame in Rerun
  0.42's own decoders (re_rvl; image 0.25 for PNG), bit-exact; PNG level 6 encodes in 20 ms (RVL 3 ms). PNG reads in any
  image library and needs no encoder of ours; Rerun reads RVL only in the ROS `compressedDepth` framing.
- PNG settings, one episode (1,187 frames): zlib level 4 with the "up" row filter encodes a fisheye frame in 3.8 ms
  at 105 KB; level 6 with adaptive filters takes 20 ms at 103 KB (+1.8 %; the pinhole frame +3.1 %). The subset was
  re-encoded at level 6; later conversions use level 4 + up. The millimetres are the same either way.
- `depth_png` (packages/depth-png: Rust, the `png` crate on zlib-rs, "up" on every row) encodes and decodes the
  frames instead of OpenCV. On episode `0003946848af465d9544e451b165fddc` (5,224 frames, one thread) a fisheye frame
  encodes in 2.9 ms at 111.4 KB (OpenCV level 4 + up: 3.8 ms, 112.6 KB) and decodes in 0.41 ms (OpenCV: 1.0 ms);
  re-converting its `depth_pinhole` from the stored depth layer gives the stored millimetres frame for frame.
  The subset stays as written (OpenCV, level 6); `depth_png` reads any 16-bit greyscale PNG.
- `EncodedDepthImage` is marked unstable in Rerun 0.42. Its Python docstring gives `meter = 0.001` for
  millimetres, but the viewer reads `meter` as units per metre, as `DepthImage` does (its fallback for integer
  depth is 1000), so the layers set 1000. The 3D view back-projects it under a `Pinhole` as it does a `DepthImage`.

## Hands

- The pose layer is the whole-body one without the body (`with_body = False`): COCO-133 hand slots, wrists,
  MANO parameters, `quality` flags, per-hand confidence 1.0 where the hand message exists. It adds the
  shipped `scores` and the VIO path as one static strip at `/world/runs/vio/trajectory`.
- `is_valid` is True on every frame that ships MANO parameters (99.1-100 % of frames on the smoke episodes);
  `reproj_loss` is 0 and `bbox_touches_edge` False everywhere seen. `pred_score` is 1.0 on almost every
  frame; `pred_score_quality` varies (0.69 to 0.99), so it is kept as shipped and not used as confidence.
- **Left MANO root.** The fingers of the left hand are always in the right-hand convention (mirrored, as in
  the whole-body release). The root rotation is not consistent: on some episodes it is as shipped (the
  whole-body convention), on others it must be mirrored too (`M·R·M`, `M = diag(-1, 1, 1)`). Each convention
  lands at 0.00-0.16 mm median on its episodes and 37-120 mm on the others, so `check_mano` tries both for the
  left hand and keeps the closer; `property:hand_mesh:left_root_mirrored` records which. On the 835-episode
  subset it is mirrored on 568 and as shipped on 267, and it follows the firmware: 2.1.1 to 2.1.10 almost always
  mirrored (2.1.10: 320 of 346), 2.1.18 and later never (2.1.21: 0 of 175, 2.1.26: 0 of 49). Every hand of every
  subset episode passes the 2 mm check under its convention (1,670 of 1,670; the worst left median is 0.71 mm).
- `handtracking_raw` is the unsmoothed track: its bones are within a few millimetres of the smoothed ones, but
  its MANO parameters fit nothing (0.26-0.29 m under all eight conventions tried), so it stays in the sidecar.

## Layers and entities

| Layer | Entities |
| --- | --- |
| `base` | As whole-body: root `ViewCoordinates`, COCO-133 context, `rig_00` with `world_T_rig`, six cameras, `imu_00`, `/frames`, `task/instruction` |
| `depth` | `rig_00/cam_06` (depth camera node, frustum) and `rig_00/cam_06/pinhole/depth` (`EncodedDepthImage`, PNG, `meter = 1000`, turbo) |
| `depth_pinhole` | `rig_00/cam_07` (pinhole node at camera2's pose) and `rig_00/cam_07/pinhole/depth` (`EncodedDepthImage`, PNG, 192x156), shown in 3D |
| `pose` | `world/gt/coco133_xyz`; per hand `wrist`, `confidence`, `mano`, `quality`, `scores`; `world/runs/vio/trajectory` |
| `actions` | `task/actions/coarse` and `task/actions/fine` as `StateChange` tracks |
| `projections` | per camera `pinhole/coco133_uv_projected` (hands only) |
| `hand_mesh` | per hand `world/gt/hands/<side>/mesh`, written when its MANO joints land within 2 mm of its bones |

Default blueprint: the hands and the depth in 3D from a high eye that tracks the rig (`HANDS_EYE`; the VIO world's
heading is the wearer's first, so no fixed eye is behind every wearer), over the task and the coarse and fine
action lanes; on the right camera2 with its projected hands beside its depth, above the other
five cameras in yaw order. The table card is the whole-body one without the body.

## Subset

The release is 62 TB; the NAS SSD holds a subset. `--tier <N>gb` selects one by the shared tier rule
(`dataforge.tiers`; e.g. `dataforge-convert --tier 1000gb gen-humanego`): the groups are the 236 task folders (the
full domain path), every task in turn, the next episode by a hash of its uuid (a random draw), task order fixed by
a hash of the path, until the next episode's estimated output (MCAP bytes x `final_per_raw`, 0.93) would pass the
budget. Every task gets an episode before any task gets a second. The table is the 1 TB-of-MCAP sample taken this
way before the tier rule (same strata, uuid order within a task):

| | Subset | Release |
| --- | --- | --- |
| Episodes | 838 | 44,632 |
| MCAP size | 0.999 TB | 62.0 TB |
| Domains | domestic_services 633, business 166, industry 35, agriculture 4 | 31,708 / 8,279 / 4,636 / 9 |
| Scenes, categories, tasks covered | 38, 91, 236 (all) | 38, 91, 236 |
| Episodes per task | 1 to 4 (22 tasks have one) | 1 to 11,297 (`domestic_services/random/daily_work/daily_work`) |

The subset is task-balanced, not episode-balanced: industry has few task folders, so it holds 4 % of the
subset against 10 % of the release.

## Run

```bash
pixi run -e dataforge --frozen dataforge-download gen-humanego   # raw data: data/raw/gen-humanego in the package
# rrds go to data/dataforge/rrd in the package. To use fast storage with room, set DATAFORGE_RAW_ROOT and DATAFORGE_OUTPUT_ROOT first.
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0     # no hf_xet chunk cache under ~/.cache/huggingface
for i in 0 1 2 3 4 5 6 7; do              # one transient user unit per shard, each with MemoryMax=24G
  pixi run -e dataforge --frozen dataforge-convert gen-humanego \
    --tier 1000gb --shard-index $i --num-shards 8
done
pixi run -e dataforge --frozen dataforge-register --catalog-url <catalog-url> --catalog-name dataforge-gen-humanego-subset gen-humanego
```

- Each worker fetches one MCAP (the next in the background) into the scratch root with `local_dir`, so the
  Hugging Face hub cache does not grow; checks its LFS sha256; writes the sidecar, the base and depth layers
  from it, then the derived layers from the sidecar (`depth_pinhole` from the depth layer); checks that every written layer file exists and is not
  empty; and only then deletes the MCAP. A failure after the fetch deletes the episode's layers and sidecar
  and keeps the MCAP for the retry, which is the same command.
- The SSD tier takes the output directly (`atomic_write` publishes each file 0644 by rename).

## Timing and size

Smoke, prod environment, idle host: 0.25 s of conversion per second of capture; depth decoding
is 60 % of it. A 179 s episode (1.59 GB MCAP) writes base 559 MB, depth 1.70 GB, hand_mesh 102 MB, pose 15 MB,
projections 12 MB and a 0.1 GB sidecar in 45 s.

The subset run, 2026-11-07, 8 workers on a host shared with other jobs (BLAS limited to 2 threads per
worker; without that limit the MANO check ran 20 times slower):

| | |
| --- | --- |
| Episodes | 835 of 838 converted, all seven layers checked; 3 unconvertible (corrupt audio schema, `timing/unconverted.json`) |
| Capture | 30.4 hours |
| Wall clock | 2.9 h, download + convert + retry (00:44 to 03:38 CST) |
| Worker time | 0.71 s per second of capture |
| Output | 1.01 TB with millimetre depth: depth 0.41, base 0.38, depth_pinhole 0.08, hand_mesh 0.06, sidecars 0.06, pose and projections 0.02 (1.74 TB with the first, float16 depth: depth 1.03, depth_pinhole 0.19) |
| Ratio | 1.01 times the 0.996 TB of MCAPs (1.75 with float16 depth) |
| Raw MCAPs left | 0 |
| Registration | 835 segments x 7 layers on the Spark catalog in 32 s |

The subset was converted with float16 depth and re-encoded on 2026-11-07, RRD to RRD, without the MCAPs: every
old chunk passed through and each frame became a millimetre PNG (`millimetres`, `depth_png`), `depth_pinhole`
was rebuilt from the new layer, and every frame was checked against round(float16 x 1000). 3,287,625 frames, 12
workers, 33.5 worker-hours, 0 failures; the fisheye layer shrank 2.54 times (313 to 123 KB a frame), the pinhole
2.32 times (59 to 25 KB); error p50 0.26 mm, p99 0.50 mm, max 0.5 mm. The catalog moved to the new files with
`dataforge-swap-layer` before the float16 files were deleted.

## Known gaps

- `conf_vis_compressed` and `depth/vis_compressed` are renderings and are not ingested; the depth confidence
  itself is not shipped as data.
- `depth_pinhole` covers 120 degrees across; the fisheye depth's outer ring is only in the 2D pane.
- `handtracking_raw` stays in the sidecar.
- Audio stays in the sidecar, as in the whole-body release.
