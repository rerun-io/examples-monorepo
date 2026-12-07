# GSI RoboCap-10k

![GSI RoboCap-10k: SOMA-X hands, the rig path, six views and the caption lanes](media/datasets/gsi-robocap.webp)

*`gsi-robocap__ep_017a6f1bd37d9bec5d0f88c2` at 19 s: the hands and the rig path in 3D (left), the caption lanes
(bottom left), the six views with the projected hands (right).*

## Source

- GSI's public RoboCap-10k release (`oss-10k/v1`, 2026-11-19): 1,378,462 episodes, about 10,140 h and 128 TB, no
  sign-in. `https://public.rrd.store/RoboCap-10k/manifest.parquet` (202 MB) lists every episode with its
  `rrd_key`, `rrd_bytes`, `rrd_sha256`, `duration_s`, `task`, `hf_shard` and `hf_episode_index`; each episode is one
  rrd at `https://public.rrd.store/<rrd_key>` (plain GET; the bucket cannot be listed).
- Catalog dataset `dataforge-gsi-robocap`; one segment per episode, recording id `gsi-robocap__<episode_id>`.
- An episode rrd (rerun-sdk 0.38, application `gsi-oss-six-view`, recording id = episode id) holds six H.265 views
  with their pinholes and rig extrinsics, GSI's SLAM pose, both hands' keypoints and MANO parameters (no vertices),
  timed captions, a dense-caption record, a per-frame yield index, provenance and calibration JSON and a SLAM clip
  report. Convert repacks it into the exoego:v2 layout without decoding a video: GSI's cameras, pinholes, H.265 samples
  and SLAM pose are moved as chunks, and the hands are read column-wise and moved to the world frame. The GPU
  `dataforge-soma-x` step fits the hands' mesh from GSI's MANO parameters.
- `property:capture:*` on base: `category` (the manifest's `task`), `gsi_release`, `rrd_sha256`, `gop` (the videos'
  GOP length), plus what every GSI release states (`num_cameras`, `num_frames`, `camera_names`, `source_resolution`,
  `slam_missing_frames`). GSI's `property:episode:*` (caption, duration, device, asset, source frame range, `start_ns`,
  `view_set`) and its `RecordingInfo` start time are kept as shipped.
- `property:gsi_calibration:*` on base: the `/meta/calibration` fields no camera entity states: the eye and front
  stereo rectification (`*_P1`, `*_P2`, `*_R1`, `*_R2`, `*_Q`, `*_T_1_0`, `*_baseline`, `Q_frame`), the IMU
  extrinsics and time shifts (`*_T_cam_imu`, `*_timeshift_cam_imu`, `side_extrinsic_source`), `body_frame` and
  `frame_version`. `K`, `resolution`, `views`, `flu_from_opt`, `P_view_from_left_front`, `T_view_from_left_front` and
  `T_view_optical_from_left_front` are left out: the pinholes, `rig_T_cam` and `camera_names` carry them.
- Typed extras on base: `property:dense_captions:*` (`schema`, `caption_mode`, `caption`, `scene`, `task_ids`,
  `high_level_tasks`, `n_units`), `property:gsi_provenance:*` (`release`, `hf_shard`, `hf_episode_index`, GSI's
  `converter_script` and its sha256, and the upstream `source_files` with their `source_sha256` and `source_bytes`),
  `property:gsi_slam:*` (the clip report's `schema`, `policy` and coverage: `cover_frac`, `matched_frac`,
  `frames_with_pose`, `frames_without_pose`, `n_gaps`, `gap_max_s`).

## Get the raw data

```bash
R="$HOME/datasets/robocap-10k"   # raw root: manifest.parquet and episodes/<episode_id>.rrd, kept as shipped
pixi run -e dataforge --frozen dataforge-download gsi-robocap --root "$R" --sequences <episode_id> ...
pixi run -e dataforge --frozen dataforge-convert --processes 8 gsi-robocap --root "$R" --sequences <episode_id> ...   # CPU layers
pixi run -e dataforge-soma-x --frozen dataforge-soma-x --dataset gsi-robocap --sequences <episode_id> ...  # GPU: hand_mesh
pixi run -e dataforge --frozen dataforge-register --catalog-url <url> gsi-robocap --root "$R"
```

`DATAFORGE_OUTPUT_ROOT` sets where the layers go (default `data/dataforge/rrd` in the package). Download fetches the
manifest once, then the named episodes, `--download-jobs` (16) at once; it refuses to run without `--sequences` (the
release is 128 TB). Every file streams to a `.part` beside its name, hashed on the way in (no read-back), gets mode 644,
and takes its name only once its size and sha256 match the manifest; a file already on disk and matching is not fetched
again. Convert's `--processes` runs that many spawned workers with one BLAS thread each; threaded `--jobs` stall on the
GIL here. `--list-remote` reads the manifest. Convert reads
the raw episodes and deletes each one, and the manifest after the last, once its layers are written (`--keep-raw` keeps them).

## Raw inventory

The release ships `manifest.parquet` and one Rerun recording per episode. Paths after the recording's name are its
entity paths. `<view>` is one of `left_front`, `right_front`, `left_eye`, `right_eye`, `left_side`, `right_side`.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ⚠️ | `manifest.parquet` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `task` → `property:capture:category`, `rrd_sha256` → `property:capture:rrd_sha256`, `hf_shard` and `hf_episode_index` → `property:gsi_provenance:*`; `rrd_key` and `rrd_bytes` only drive the download; `duration_s` repeats `property:episode:duration_s` |
| ✅ | `episodes/ep_<id>.rrd: /camera/<view>/image`, `VideoStream` | H.265, 30 fps | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (H.265) | `/world/rig_00/cam_NN/pinhole/video`, samples unchanged; the retime map nulls GSI's `is_keyframe=false` cells |
| ✅ | `episodes/ep_<id>.rrd: /camera/<view>/image`, `Pinhole` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Pinhole` | `/world/rig_00/cam_NN/pinhole` as shipped, `camera_xyz` FLU → RDF |
| ✅ | `episodes/ep_<id>.rrd: /camera/<view>`, `Transform3D` | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/cam_NN`: `rig_T_cam` between RDF frames |
| ✅ | `episodes/ep_<id>.rrd: /slam/rig`, `Transform3D` | 30 Hz, per frame | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` | `/world/rig_00` `world_T_rig` (the rig frame turned to RDF); the whole path at `/world/runs/slam/trajectory` and the trail at `/world/runs/slam/trail` are drawn from it, a point per camera frame |
| ❌ | `episodes/ep_<id>.rrd: /camera`, `/hand`, `Transform3D` | 30 Hz, per frame | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | The same pose as `/slam/rig` (convert checks it) |
| ❌ | `episodes/ep_<id>.rrd: /slam/path`, `LineStrips3D` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`LineStrips3D`* | The whole path comes from the pose track (Frames) |
| ❌ | `episodes/ep_<id>.rrd: /slam/trail`, `LineStrips3D` | 30 Hz, per frame | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`LineStrips3D`* | A precomputed rolling window; base logs a row per camera frame instead |
| ✅ | `episodes/ep_<id>.rrd: /slam/index`, `/slam/meta` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/runs/slam/{index,meta}` as shipped |
| ⚠️ | `episodes/ep_<id>.rrd: /slam/clip_manifest` (JSON) | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:gsi_slam:*`: schema, policy and coverage; the rest is GSI's alignment log |
| ✅ | `episodes/ep_<id>.rrd: /hand/<side>/keypoints3d` | 30 Hz, per frame | pose · projections | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/gt/coco133_xyz` slots 91-132 in the world; `<pinhole>/coco133_uv_projected` per view; joint 0 places `/world/gt/hands/<side>/wrist` |
| ✅ | `episodes/ep_<id>.rrd: /hand/<side>/mano` | 30 Hz, per frame | pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/gt/hands/<side>/mano` as shipped (rig frame), its encoding in `property:pose:mano_*`; `is_usable` → `/world/gt/hands/<side>/confidence`; `global_orient` → the wrist rotation |
| ✅ | Same `/hand/<side>/mano`, fitted to SOMA-X by `dataforge-soma-x` | 30 Hz, per frame | hand_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/gt/hands/<side>/mesh` (XLO); `soma_x/joints`; `soma_x/params` (identity, rotations, root translation, errors) and `soma_x/source` (GSI's MANO record) |
| ✅ | `episodes/ep_<id>.rrd: /captions` (timed units, `TextLog`) | per unit | actions | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `StateChange` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `/task/actions/{high_level,low_level}` lanes; the unit fields as `property:actions:*` |
| ✅ | `episodes/ep_<id>.rrd: /__properties/dense_captions` (JSON) | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:dense_captions:*`; the JSON is dropped after convert checks that its units equal `/captions` |
| ⚠️ | `episodes/ep_<id>.rrd: /meta/yield_index` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:capture:gop` only; its per-frame columns repeat `frame`, `capture_time`, `source_frame` and `is_usable` (convert checks them) |
| ✅ | `episodes/ep_<id>.rrd: /episode/provenance` (JSON) | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:gsi_provenance:*` |
| ❌ | `episodes/ep_<id>.rrd: /episode/calibration_six_view` (JSON) | static | — | — | The side cameras of `/meta/calibration`; convert checks that they are equal |
| ⚠️ | `episodes/ep_<id>.rrd: /meta/calibration` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:gsi_calibration:*`; what the cameras already state is left out |
| ✅ | `episodes/ep_<id>.rrd: /__properties/episode`, `RecordingInfo` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:*` and the start time as shipped |
| ❌ | `episodes/ep_<id>.rrd: /` `AnnotationContext`, embedded blueprint `gsi-oss-six-view` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`AnnotationContext`* | Replaced by the shared COCO-133 context and dataforge's blueprints |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** GSI's MANO record (`/hand/<side>/mano`, and its copy at `soma_x/source`) and the SOMA-X fit
parameters (`soma_x/params`) are untyped `AnyValues`; they need typed archetypes with named fields. `/slam/index` and
`/slam/meta` are untyped `AnyValues`; the index needs a typed table, the metadata typed properties. Every other row uses
a matching typed archetype.

## Clocks

`video_time` = GSI's `capture_time` minus the episode's `start_ns` (its first frame), so 0 at frame 0. `capture_time`
(GSI's device duration, ns) stays on the video samples streamed from GSI's file; `frame` becomes `frame_index`;
`source_frame` is dropped (it is `frame_index` plus `property:episode:source_frame_start`). The rig pose, path and trail,
which base logs from the pose track, and the derived layers carry `video_time` and `frame_index`. Caption lanes start at each unit's `start_ns` and end at its
`end_ns` (half-open), on the same clock; the hand_mesh layer carries the pose layer's `video_time` and `frame_index`.

## Frames

- GSI's rig frame is left_front's FLU body frame (`/camera/left_front` is the identity), and its cameras are FLU too
  (`Pinhole:camera_xyz` = FLU). exoego:v2 asks for RDF cameras and an identity reference camera, so the rig frame
  becomes left_front's RDF frame: `world_T_rig` = GSI's pose · `FLU_R_RDF`, `rig_T_cam` = `FLU_R_RDF`ᵀ · GSI's ·
  `FLU_R_RDF`, `camera_xyz` = RDF. Every camera keeps its world pose (`test_every_camera_keeps_gsis_world_pose_in_an_rdf_frame`).
- The episode gives `/camera` and `/hand` the same pose as `/slam/rig` on every frame, so GSI's hands live in its rig
  frame; convert moves them to the world with that pose and refuses an episode where `/hand` and `/slam/rig` differ.
- GSI's SLAM can skip a single frame while the video and hands go on. Per exoego:v2 that frame gets a NaN
  `world_T_rig`, so the rig and its frustums disappear for it (the follow view, rooted at the rig, is blank for that
  frame); it has no world keypoints, wrist or trail segment, but keeps its `projections`, which need no SLAM. The count
  is `property:capture:slam_missing_frames`.
- Each pinhole is the calibration's `K` for its view, not the rectified `P1`/`P2`, and the shipped videos are
  undistorted (straight lines stay straight), so the panes draw the hands live through the pinholes and the
  `projections` layer uses the same pinholes.

The whole path follows the shared camera-frame rule (`simplecv.rerun_walk_path.path_indices` with the video frame
times), and so does the trail (`log_trail_segments`). GSI's SLAM pose is per video frame, so the path keeps every pose
and the trail has one row per pose. GSI's own `/slam/path` is the same per-frame track as two-point segments (every
point twice): on ten random episodes its points sit exactly on the frame poses in nine; in the tenth, whose SLAM has 569
poses for 510 frames, 118 of its points lie between frame poses, at most 14.2 mm from the track, and both paths are
1.77-1.78 m long. Nothing is lost by drawing the path from the pose track.

## GSI's MANO, and the hand mesh

GSI ships no vertices; MANO with these rules lands on GSI's `keypoints3d` within 0.0004 mm on every frame of ten random
episodes (`gsi_robocap_hands`):

- `global_orient` is one 3x3 rotation matrix and `hand_pose` fifteen, row-major; full pose, no PCA, flat hand mean.
- `transl` is the wrist joint's position in the rig frame, not MANO's translation (that reading is 95 mm off).
- The left hand uses simplecv's `fix_left_shapedirs` and mirrors its finger rotations (M R M, M = diag(-1, 1, 1)), not
  its root (dataforge's DAS-Ego convention).
- The fingertips are MANO vertices 744, 320, 443, 554 and 671.

`dataforge-soma-x` (`apis/soma_x.py`, `soma_x_fit.py`, environment `dataforge-soma-x`) reads that MANO's parameters
in the world from the pose layer (`gsi_robocap_hands.py`: the rotation matrices as shipped, the wrist pose world_R_rig ·
`global_orient` at the world wrist; it poses nothing), and `somafit` poses MANO on the device and fits SOMA-X with
upstream's own MANO conversion (SOMA-X `tools/hand/mano2soma`): the MANO betas are the identity (one per hand and episode, the
median of GSI's per-frame betas; the left with the same shape fix), the wrist-centred mesh is carried to SOMA's topology
by the MANO backend's interpolator, and `PoseInversion` (one analytical pass, three Gauss-Newton iterations) recovers
the rotations at the mid level of detail; the mesh is posed again at XLO (134 vertices) and logged. The fit runs in
`somafit` (packages/somafit), that algorithm in Mojo on the GPU (`--device gpu`, the default) or the CPU
(`--device cpu`), inside an accuracy band of py-soma-x's own `PoseInversion` (somafit's README).

- `fit_error_mm`: median distance per vertex between the fitted mid mesh and the carried MANO mesh, without the wrist
  cut. A frame is trusted at 3 mm or less (the wrap alone leaves about 1.8 mm); an untrusted frame keeps its
  parameters and error and gets a `Clear` instead of vertices.
- `joint_error_mm`: mean distance of SOMA-X's joints at MANO's 21 to GSI's `keypoints3d`, after removing each joint's
  constant offset in its bone's frame: the rigs place the wrist and knuckles 10-25 mm apart on every frame of a good
  fit. A frame over 5 mm is counted as flagged; it does not gate the mesh.
- Ten random episodes (RTX 5090): fit error 1.0-2.1 mm median per hand, worst frame 2.7 mm, every
  frame trusted; joint error 0.2-0.7 mm median per hand, worst 1.5 mm, none flagged; XLO vertices 0.6 mm from the MANO
  surface (median per frame).

## Layers and entities

- `base`: the rig node (`schema_version`, `reference` = `cam_00`, `num_cameras`), six cameras (`name` = GSI's view,
  `kind`, `camera_model` = `pinhole`, source keys), pinholes, H.265 samples, `world_T_rig`, the whole path and the
  trail (both from the pose track by the camera-frame rule) and RoboCap-10k's typed extras. The base streams GSI's
  chunks in one pass, in GSI's own layout (already GOP-sized): nothing is materialized or re-chunked, so each video byte
  is read once and written once. GSI logs `is_keyframe=false` on every non-key sample, which Rerun rejects (the flag is
  a sparse marker); the retime map nulls those cells, so only the keyframes carry the flag. The retime is a chunk map
  rather than a lens: in Rerun 0.44 no lens or chunk call reads, renames or drops a timeline. GSI's H.265 makes ffmpeg
  skip SEI NALUs (type 39) and, after a seek, an IDR slice header (type 5); GSI's untouched files log the same
  warnings, and every view still renders.
- `pose`: `/world/gt/coco133_xyz` (GSI's 21 joints per hand in COCO-133 slots, nothing derived, confidence 1.0 for
  every finite joint: GSI ships no score), `/world/gt/hands/<side>/{confidence,wrist,mano}`. `confidence` is GSI's
  `is_usable`; `wrist` puts joint 0 at the MANO `global_orient`; `mano` keeps GSI's record (rig frame). Plus
  `property:pose:mano_*` (the encoding above).
- `projections`: `coco133_uv_projected` of every view, through its pinhole, NaN off the image.
- `actions`: `/task/actions/high_level` (one lane per task across its units) and `/task/actions/low_level` (one lane
  per unit) as `StateChange`; `property:actions:unit_{task_ids,start_frames,end_frames,low_level_tasks,high_level_tasks}`.
- `hand_mesh` (written by `dataforge-soma-x`): per side, `schema.hand_mesh_path(side)` = `/world/gt/hands/<side>/mesh`
  (triangles and EgoHand colour static: blue left, orange right, alpha 60), and under `/world/gt/hands/<side>/soma_x/`
  the joints (green, linked white by the annotation context on `soma_x`), `params` (identity, rotations, root
  translation, LOD, assets revision, both errors per row) and `source` (GSI's MANO record as shipped). The model and
  its level are the `property:hand_mesh:*` group: `model` `SOMA-X`, `lod` `xlo`, `fit_lod` `mid`, `num_vertices`,
  `num_faces`, `assets_repo`, `assets_revision`, the trust bars, and per side the error percentiles and trusted and
  flagged rows. The level is a property, not an entity-path part: one layer logs one level.
- Default blueprint: the hands, frustums with their videos, the path and the last 10 s of trail in a view that rides the
  rig, over the caption lanes, beside the six views in eye, front and side pairs; each pane shows its video, GSI's
  projected keypoints and both SOMA-X hands (mesh, joints, links) drawn through its pinhole. Views say
  "SOMA-X hands (XLO)". Table card: the same 3D view without videos beside left_front.

## Differences from simplecv

None: simplecv never read this dataset.

## Parity with simplecv

Not applicable.

## Timing

One host (32 cores, RTX 5090, 10 GbE to the NAS SSD over NFS, a shared host), 100 random episodes (9.52 GB, 45.5
min of video), wall time per command including its ~3 s of imports:

| Step | Before | After | What changed | Limit now |
|---|---|---|---|---|
| download | 287 s (33.9 MB/s) | 45 s (263 MB/s in the tool) | 16 streams; sha256 on the way in, no read-back | NAS SSD writes |
| convert | 113 s | 41 s | `--processes 8`, one BLAS thread each; no copy of the video in the retimer | NFS read + write of the base layer |
| dataforge-soma-x | 81 s | 7.5 s (`--device cpu` 7.1-7.6 s) | the fit in somafit (Mojo; py-soma-x took 34 s of the 44 s step), which also poses MANO from GSI's parameters (the readers did, 20 s over 4 threads); 4 reader threads; one run record per step; no dataset registry import; both fitters built side by side; no interpreter teardown | start-up: pixi 1.7 s, imports 1.8 s, fitter setup 1.8 s (py-soma-x's loaders); then 1.4 s of fits on one thread; reading (0.17 GB, 1.4 s on one thread) and writing (0.48 GB, 1.1 s) overlap them |
| register | 5.6 s | 7.4 s | (into a 110-segment dataset) | |

Threaded convert `--jobs 8` gave 1.55x (GIL). Several fit processes do not help: CUDA contexts take turns on the GPU,
and four of them ran out of its 32 GB. One stream from the public bucket moves ~100 MB/s; 32 streams ~470 MB/s.
