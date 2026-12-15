# GSI RoboCap-10k

![GSI RoboCap-10k: SOMA-X hands, the rig path, six views and the caption lanes](media/datasets/gsi-robocap.webp)

*`gsi-robocap__ep_017a6f1bd37d9bec5d0f88c2` at 19 s: the hands and the rig path in 3D (left), the caption lanes
(bottom left), the six views with the projected hands (right).*

## Source

- GSI's public RoboCap-10k release (`oss-10k/v1`, 2026-11-19): 1,378,462 episodes, about 10,140 h and 128 TB, no
  sign-in. `https://public.rrd.store/RoboCap-10k/manifest.parquet` (202 MB) lists every episode with its
  `rrd_key`, `rrd_bytes`, `rrd_sha256`, `duration_s`, `task`, `hf_shard` and `hf_episode_index`; each episode is one
  rrd at `https://public.rrd.store/<rrd_key>` (plain GET; the bucket cannot be listed).
- Catalog dataset `dataforge-gsi-robocap`; one segment per episode, recording id `<episode_id>` (`ep_<id>`, GSI's own: a bucket
  prefix of any layer registers into the same segments as GSI's `episodes/`). Layers written before 2026-12-14 carry `gsi-robocap__<episode_id>`.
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

The recommended path is one command, `dataforge-ingest`: download, convert, SOMA-X and register as one overlapped
pipeline per episode, with the raw episodes in RAM only (100 episodes: 27 s against 76 s for the four steps, see
[Timing](#timing)).

```bash
pixi run -e dataforge-soma-x --frozen dataforge-ingest --catalog-url <url> gsi-robocap --episodes-file <ids.txt>   # or --sequences <episode_id> ...
```

- As every dataforge verb, it takes the dataset as a subcommand: the command's own flags (`--processes`,
  `--staging-budget-gb`, ...) before `gsi-robocap`, the dataset's after it (`--sequences` or `--episodes-file`,
  `--download-jobs`, `--url`, `--manifest-cache-dir`, as `dataforge-download gsi-robocap` takes them). A dataset without a
  per-episode download from a manifest is refused, naming what it lacks.
- The manifest is fetched once (in parallel 32 MiB ranges, each bound to the manifest's ETag, cached by that ETag under `~/.cache/dataforge/gsi-robocap`;
  `DATAFORGE_MANIFEST_CACHE_DIR` moves the cache, an empty value turns it off) and parsed once, for the selected rows
  only. Each convert task carries its episode's row, so no worker opens the manifest.
- The episodes download largest first over `--download-jobs` (32) streams into a fresh `dataforge-ingest-*` directory
  under `--staging-root` (`/dev/shm`), never to the NAS; at most `--staging-budget-gb` (18) of raw and staged bytes sit
  in RAM, and the next episode waits below that.
- `--processes` (12) convert workers convert each episode as it lands, into RAM, and delete it: exactly the layers the
  command's plan found missing on the output root, at the staged paths it names. `--fit-processes` (2) GPU fit processes
  write its `hand_mesh` (`--device cpu` fits on the CPU) from the pose layer this run staged, or else the published one; `--publish-jobs` (6) threads copy each
  layer to `DATAFORGE_OUTPUT_ROOT` once (temp file, mode 644, rename). Finished episodes register in batches
  (`--register-batch`, base first); the blueprints are published after the first batch and published again at the end
  only if the segment table's columns changed. Existing layers are skipped (`--force` writes a new
  version, `--replace` re-registers).
- One bad episode fails alone: a download that fails for good, a convert error, a convert worker that crashes (the
  worker is replaced) or a failed fit. The others go on and the command exits non-zero with the failed recording ids.
  Workers that cannot start (no GPU, a missing model) stop the run at once; so does an error of the command itself, which
  first stops the download and waits for its transfers. A layer file is never replaced: one another run published
  meanwhile fails the episode, and a rerun registers it. A failed blueprint publication fails no episode.
- Records: `timing/{convert,soma_x,register}.jsonl` as the four steps write them, `timing/ingest.jsonl` (each episode's
  download, convert, fit, publish and register spans) and `timing/ingest_run.jsonl` (the run: wall time, start-up steps,
  stage spans, RAM peak, worker restarts). The layers are the ones the four steps write.

The four steps stay for a raw tree you keep, or for one step on its own:

```bash
R="$HOME/datasets/robocap-10k"   # raw root: manifest.parquet and episodes/<episode_id>.rrd, kept as shipped
pixi run -e dataforge --frozen dataforge-download gsi-robocap --root "$R" --sequences <episode_id> ...
pixi run -e dataforge --frozen dataforge-convert --processes 8 gsi-robocap --root "$R" --sequences <episode_id> ...   # CPU layers
pixi run -e dataforge-soma-x --frozen dataforge-soma-x --dataset gsi-robocap --sequences <episode_id> ...  # GPU: hand_mesh
pixi run -e dataforge --frozen dataforge-register --catalog-url <url> gsi-robocap --root "$R"
```

`DATAFORGE_OUTPUT_ROOT` sets where the layers go (default `data/dataforge/rrd` in the package). Download fetches the
manifest once (ranged, ETag-cached as above), then the named episodes over `--download-jobs` (32) keep-alive streams; it
refuses to run without `--sequences` (the release is 128 TB). No episode gets a HEAD (size and sha256 come from the
manifest); an episode over 32 MiB is fetched as parallel 32 MiB ranges, largest episodes first. A range that runs below
2 MB/s after 2 s is cancelled and retried, and a range still running after 2.5 s (or 2.5 times the median range time)
gets a second, racing request from an idle stream, so one slow stream no longer holds the run. Every file is written to
a `.part` beside its name, hashed on the way in (no read-back), gets mode 644, and takes its name only once its size and
sha256 match the manifest; a file already on disk and matching is not fetched again. Convert's `--processes` runs that many spawned workers with one BLAS thread each; threaded `--jobs` stall on the
GIL here. `--list-remote` reads the manifest. Convert reads
the raw episodes and deletes each one, and the manifest after the last, once its layers are written (`--keep-raw` keeps them).
The parent reads the manifest rows of the selected episodes once and hands each worker its episode's row. A worker opens
each episode once, through the rrd's footer: the small columns (every static chunk, the hands, the SLAM rig and the
captions, about 3 % of the bytes) load into memory once for every reader, and the videos stream once into the base layer.
An rrd without a footer falls back to full streams. The pose, projections and actions layers are compacted from a copy in
the local temp directory (`TMPDIR`), so each one is written to the output root once.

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
- `pose`: `/world/gt/coco133_xyz` (GSI's 21 joints per hand in COCO-133 slots, nothing derived; GSI ships no joint
  score, so every joint's confidence is its hand's `is_usable`: 1.0 usable, 0.0 not, and the same in `projections`),
  `/world/gt/hands/<side>/{confidence,wrist,mano}`. `confidence` is GSI's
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
  "SOMA-X hands (XLO)". Table card: the same 3D view, with both SOMA-X hands (mesh and joints) but no videos and no
  GSI keypoints, beside left_front with the hands projected.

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
| download (2026-12-07) | 28.9-34.4 s (16 streams, one per file, a HEAD each) | 16.0 s in the process (~595 MB/s) | 32 keep-alive streams, no HEAD, parallel 32 MiB ranges, a rate floor and hedged requests, zero-copy writes | the internet uplink (~600-630 MB/s) |
| convert | 113 s | 41 s | `--processes 8`, one BLAS thread each; no copy of the video in the retimer | NFS read + write of the base layer |
| convert (2026-12-07) | 42.1 s raw on the NAS; 28.8 s raw in `/dev/shm` | 35.4 s; 25.8 s (CPU 105 → 70 and 107 → 79 CPU-s) | footer-indexed reads (one open per episode, videos read once), the manifest read once by the parent, optimized layers staged in the local temp directory | NAS writes of the 9.6 GB of layers |
| dataforge-soma-x | 81 s | 7.5 s (`--device cpu` 7.1-7.6 s) | the fit in somafit (Mojo; py-soma-x took 34 s of the 44 s step), which also poses MANO from GSI's parameters (the readers did, 20 s over 4 threads); 4 reader threads; one run record per step; no dataset registry import; both fitters built side by side; no interpreter teardown | start-up: pixi 1.7 s, imports 1.8 s, fitter setup 1.8 s (py-soma-x's loaders); then 1.4 s of fits on one thread; reading (0.17 GB, 1.4 s on one thread) and writing (0.48 GB, 1.1 s) overlap them |
| register | 5.6 s | 7.4 s | (into a 110-segment dataset) | |

The 2026-12-07 convert row: medians of 3-4 interleaved runs per cell on a shared host, runs with ark-depth-migrate
frozen and the NAS load under 6. The read stage fell from 110 to 16 worker-s (raw on the NAS) and from 17 to 10 (raw in
RAM); the one cold NFS read of each raw episode moved into `write:base`. Every layer of the 100 episodes compared equal
with `dataforge-compare-layers`, with the same chunk counts. Threaded convert `--jobs 8` gave 1.55x (GIL). Several fit processes do not help: CUDA contexts take turns on the GPU,
and four of them ran out of its 32 GB. One stream from the public bucket moves ~90-100 MB/s; 16 streams ~585 MB/s, 32
streams ~610 MB/s.

### End to end: `dataforge-ingest` against the four steps

The timing and verification harness on the unmerged branch `dataforge/e2e-bench` (closed PR #976: fresh roots, a cold
manifest cache, a throwaway catalog, every segment and layer verified), the same 100 episodes, 2026-12-07 14:33-14:41
UTC, before the review fixes, interleaved, ark-depth-migrate frozen and the GPU lock held for each timed pipeline (no
lock wait). Wall time from the first command's start to the last one's end, `pixi run` and imports included. `stages` =
`dataforge-download --download-jobs 32`, `dataforge-convert --processes 8`, `dataforge-soma-x --device gpu`,
`dataforge-register`; `ingest` = `dataforge-ingest` with its defaults (in-command spans are seconds from the command's
start).

| Run | e2e | Phases | Host load (1 min) | NAS load |
|---|---:|---|---|---|
| stages 1 | 75.9 s | download 27.8, convert 32.5, soma-x 8.8, register 6.7 | 63.0 → 23.1 | 3.3 → 3.9 |
| ingest 1 | 27.1 s | 3.2 outside the command; manifest parsed 1.1; download 1.2-16.9, convert 3.7-17.1, fit 4.1-17.1, publish 4.1-20.9, register 20.9-23.3, blueprints -23.4 | 29.3 → 21.3 | 3.6 → 4.1 |
| ingest 2 | 26.9 s | 3.6 outside; manifest 1.1; download 1.1-17.4, convert 4.2-17.6, fit 4.6-17.6, publish 4.6-20.3, register 20.3-22.6, blueprints -22.8 | 29.7 → 21.3 | 4.6 → 5.1 |
| stages 2 | 75.0 s | download 28.1, convert 32.4, soma-x 8.3, register 6.2 | 42.6 → 16.5 | 3.1 → 4.7 |
| stages 3 | 76.9 s | download 28.8, convert 33.0, soma-x 8.8, register 6.3 | 26.6 → 12.5 | 4.3 → 5.4 |
| ingest 3 | 31.3 s | 3.8 outside; manifest 2.9; download 2.9-19.0, convert 5.5-19.3, fit 5.9-19.3, publish 5.9-24.4, register 24.4-26.8, blueprints -26.9 | 23.2 → 17.5 | 4.7 → 5.8 |

Medians: four steps 75.9 s, `dataforge-ingest` 27.1 s (2.8x). Inside `dataforge-ingest` the download runs at the
internet floor (9.52 GB in 15.7-16.3 s, 585-605 MB/s), convert and the fit keep up with it, and what is left is the
start-up (3.2-3.8 s of pixi and imports, 1.1-2.9 s for the manifest), the last layers' publication (3.4-5.4 s after the
last episode lands) and registration (2.3-2.4 s). RAM staging peaked at 7.5-7.8 GB. The CPU layers of both paths are
equal on all 400 files (`dataforge-compare-layers`, the run records' command, environment and timing fields aside);
the four steps write the run record of each derived layer as two chunks, `dataforge-ingest` as one. `hand_mesh` differs
by the GPU fit's run-to-run noise (vertices and joints within 0.001 mm; two runs of the four steps differ the same way).

After the review fixes (the code of this change, 2026-12-07 18:26-18:34 UTC, the same 100 episodes interleaved S I I S S
I, the GPU lock held, ark-depth-migrate no longer running): four steps 75.9, 74.8 and 74.7 s, `dataforge-ingest` 26.7,
24.7 and 26.3 s (22.2-23.3 s in the command). Medians 74.8 s and 26.3 s (2.84x), every run verified, no worker restart,
RAM staging peak 6.6-7.4 GB. Ten episodes with every stream throttled to 0.26 MB/s through a proxy for 12 s and for 30 s
all landed (21 and 31 rate-floor aborts; in the 30 s case 26 ranges finished without the floor).

The floors on this host: the internet uplink moves ~600-630 MB/s from the bucket, shared by every host behind the same
uplink (two hosts downloading at once split it), so 9.52 GB takes at least ~15.5 s; NFS writes to the NAS SSD reach
~450-700 MB/s, so the 10.1 GB of layers take at least ~14-22 s. `dataforge-ingest` overlaps the two, so its in-command
time is about the download plus the publication and registration tail.
