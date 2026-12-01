# GSI RoboCap-10k

## Source

- GSI's public RoboCap-10k release (`oss-10k/v1`, 2026-11-19): 1,378,462 episodes, about 10,140 h and 128 TB, no
  sign-in. `https://public.rrd.store/RoboCap-10k/manifest.parquet` (202 MB) lists every episode with its
  `rrd_key`, `rrd_bytes`, `rrd_sha256`, `duration_s`, `task`, `hf_shard` and `hf_episode_index`; each episode is one
  rrd at `https://public.rrd.store/<rrd_key>` (plain GET; the bucket cannot be listed).
- Catalog dataset `gsi-robocap`; one segment per episode, recording id `gsi-robocap__<episode_id>`.
- An episode rrd (rerun-sdk 0.38, application `gsi-oss-six-view`, recording id = episode id) holds what the partner
  release (`docs/gsi-six-view.md`) split into `hands.rrd` and `slam.rrd`, minus the hand vertices, plus timed captions,
  a dense-caption record, a per-frame yield index, provenance and calibration JSON and a SLAM clip report. The
  six-view reader reads the one file as both; this converter adds the download, the captions, the typed extras, and the
  hands' mesh, which the GPU `dataforge-soma-x` step fits from GSI's MANO parameters.
- `property:capture:*` on base: `category` (the manifest's `task`), `gsi_release`, `rrd_sha256`, `gop` (the videos'
  GOP length), plus what every GSI release states (`num_cameras`, `num_frames`, `camera_names`, `source_resolution`,
  `slam_missing_frames`). GSI's `property:episode:*` (caption, duration, device, asset, source frame range, `start_ns`,
  `view_set`) and its `RecordingInfo` start time are kept as shipped; `property:gsi_calibration:*` as in gsi-six-view.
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
the raw episodes and never deletes them.

## Raw inventory

| Shipped stream | Rate / clock | Layer | Entity or not ingested: reason |
| --- | --- | --- | --- |
| `/camera/<view>/image` `VideoStream`, `Pinhole`; `/camera/<view>` `Transform3D` | H.265, 30 fps; static | base | as gsi-six-view: `/world/rig_00/cam_NN/...`, FLU to RDF |
| `/slam/rig` | per frame | base | `/world/rig_00` `world_T_rig` (RDF rig frame); the whole path and the trail are drawn from it |
| `/camera`, `/hand` | per frame | — | not ingested: the same pose as `/slam/rig` (convert checks it) |
| `/slam/path` | static | — | not ingested: the whole path comes from the pose track, a point per camera frame (below) |
| `/slam/trail` | per frame | — | not ingested: a precomputed rolling window; base logs a row per camera frame |
| `/slam/index`, `/slam/meta` | static | base | `/world/runs/slam/{index,meta}` as shipped |
| `/slam/clip_manifest` (JSON) | static | base | `property:gsi_slam:*` (coverage); the rest is GSI's alignment log |
| `/hand/<side>/keypoints3d` | per frame | pose, projections | as gsi-six-view: COCO-133 slots 91-132 in the world; `coco133_uv_projected` per view |
| `/hand/<side>/mano` | per frame | pose | `/world/gt/hands/<side>/mano` as shipped (rig frame), encoding in `property:gsi_mano:*`; posed again by `dataforge-soma-x` |
| `/captions` (timed units, `TextLog`) | per unit | actions | `/task/actions/{high_level,low_level}` `StateChange` lanes; unit fields as `property:actions:*` |
| `/__properties/dense_captions` | static | base | typed `property:dense_captions:*`; the JSON blob is dropped after convert checks that its units equal `/captions` |
| `/meta/yield_index` | static | base | `gop` only; the per-frame columns repeat `frame`, `capture_time`, `source_frame` and `is_usable`, which convert checks |
| `/episode/provenance` (JSON) | static | base | `property:gsi_provenance:*` |
| `/episode/calibration_six_view` (JSON) | static | — | not ingested: the side cameras of `/meta/calibration`, which convert checks it equals |
| `/meta/calibration`, `/__properties/episode`, `RecordingInfo` | static | base | as gsi-six-view |
| `/` `AnnotationContext`, embedded blueprint `gsi-oss-six-view` | static | — | replaced by the shared COCO-133 context and dataforge's blueprints |

## Clocks

As gsi-six-view: `video_time` = `capture_time` minus the episode's `start_ns` (0 at frame 0), `frame` becomes
`frame_index`, `capture_time` stays on base rows. Caption lanes start at each unit's `start_ns` and end at its
`end_ns` (half-open), on the same clock; the hand_mesh layer carries the pose layer's `video_time` and `frame_index`.

## Frames

As gsi-six-view (left_front's RDF frame is the rig frame; the hands move to the world by each frame's SLAM pose).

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

`dataforge-soma-x` (`apis/soma_x.py`, `soma_x_fit.py`, environment `dataforge-soma-x`) poses that MANO in the world
from the pose layer (the wrist pose is world_R_rig · `global_orient` at the world wrist), and fits SOMA-X with upstream's
own MANO conversion (SOMA-X `tools/hand/mano2soma`): the MANO betas are the identity (one per hand and episode, the
median of GSI's per-frame betas; the left with the same shape fix), the wrist-centred mesh is carried to SOMA's topology
by the MANO backend's interpolator, and `PoseInversion` (one analytical pass, three Gauss-Newton iterations) recovers
the rotations at the mid level of detail; the mesh is posed again at XLO (134 vertices) and logged.

- `fit_error_mm`: median distance per vertex between the fitted mid mesh and the carried MANO mesh, without the wrist
  cut. A frame is trusted at 3 mm or less (the wrap alone leaves about 1.8 mm); an untrusted frame keeps its
  parameters and error and gets a `Clear` instead of vertices.
- `joint_error_mm`: mean distance of SOMA-X's joints at MANO's 21 to GSI's `keypoints3d`, after removing each joint's
  constant offset in its bone's frame: the rigs place the wrist and knuckles 10-25 mm apart on every frame of a good
  fit. A frame over 5 mm is counted as flagged; it does not gate the mesh.
- Ten random episodes (pablo-dl-server, RTX 5090): fit error 1.0-2.1 mm median per hand, worst frame 2.7 mm, every
  frame trusted; joint error 0.2-0.7 mm median per hand, worst 1.5 mm, none flagged; XLO vertices 0.6 mm from the MANO
  surface (median per frame).

## Layers and entities

- `base`: as gsi-six-view, with the path and trail drawn from the pose track and RoboCap-10k's typed extras.
- `pose`: as gsi-six-view, plus `property:gsi_mano:*` (the encoding above).
- `projections`: as gsi-six-view.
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

pablo-dl-server (32 cores, RTX 5090, 10 GbE to the NAS SSD over NFS, a shared host), 100 random episodes (9.52 GB, 45.5
min of video), wall time per command including its ~3 s of imports:

| Step | Before | After | What changed | Limit now |
|---|---|---|---|---|
| download | 287 s (33.9 MB/s) | 45 s (263 MB/s in the tool) | 16 streams; sha256 on the way in, no read-back | NAS SSD writes |
| convert | 113 s | 41 s | `--processes 8`, one BLAS thread each; no copy of the video in the retimer | NFS read + write of the base layer |
| dataforge-soma-x | 81 s | 44 s | batch 1024; XLO posed from the fit's matrices; read ahead, write behind | the fit's host-side Python (GPU 77 % busy) |
| register | 5.6 s | 7.4 s | (into a 110-segment dataset) | |

Threaded convert `--jobs 8` gave 1.55x (GIL). Several fit processes do not help: CUDA contexts take turns on the GPU,
and four of them ran out of its 32 GB. One stream from the public bucket moves ~100 MB/s; 32 streams ~470 MB/s.
