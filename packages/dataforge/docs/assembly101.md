# Assembly101

![Assembly101: camera frustums and hand keypoints in 3D, four ego views and eight exo views](media/datasets/assembly101.webp)

*`assembly101__nusar-2021_action_both_9022-b06c_9022_user_id_2021-02-23_112257` at 122 s: the camera frustums and both
hands' keypoints in 3D (top left), the current fine action (left), the four ego views (right), the eight exo views
(bottom).*

## Source

Three pinned Hugging Face sources, all fetched by `dataforge-download`:

- `pablovela5620/assembly101-720p` @ `001839131530cee9b2deb9ca66c025998d10cba4` (public): the
  12 AV1 videos per sequence (`videos/av1-720-new/<seq>/`), `manifests/sequences.csv` and the 20
  `assemblyhands-toolkit/calib/nimble_json_calib/*.json` calibration files.
- The same mirror's `AssemblyPoses.zip` (72 GB): only single members are read, over HTTP range
  requests; the archive itself is never downloaded. Members land in the zip's own layout,
  `assembly101_camera_and_hand_poses/<member>/<seq>.json`.
- `cvml-nus/assembly101` @ `bfc15ea5e3f0bc8f8c232af6c1b45aa137a9d967`, `annotations/` only.
  **Gated:** accept the terms on the dataset page and run `hf auth login`. Without access the
  download prints a warning and continues; conversion then writes no actions layer.

The separate AssemblyHands annotation product is not ingested. SMPL-X body and hand labels for 20 of these sequences are a
sub-dataset of their own, which shows the files of this one: [assemblyhands-x.md](assemblyhands-x.md).

Recordings use `assembly101__<sequence>` identities. The catalog name is
`dataforge.<tier>.assembly101`; registration supports `--catalog-name assembly101-sample` without
changing those identities. Conversion requires all 12 source views. The 88 sequences from the eight
calibration sessions without a nimble file download and convert like the others; their exo cameras
have no Pinhole (`calibration_source = "none"`).

Each camera stores the shared camera-source keys (`source_width`/`source_height`,
`stored_width`/`stored_height`, `source_num_frames`, `video_codec`; no `cq`/`gop` because
the released AV1 is remuxed unchanged) and its lens source `calibration_source`. Capture properties include
`source_revision`, `source_resolution`, `timestamp_t0`, `clock_source`, calibration
coverage and action/hand availability. Exo source images are 1920×1080, stored at
1280×720; ego source and stored images are 636×480. The mirror reduces source
10-bit mono to 8-bit yuv420p. No further color or bit-depth conversion is done.

## Get the raw data

### Access

Manual, once; only the annotations are gated.

1. Open <https://huggingface.co/datasets/cvml-nus/assembly101> while signed in to Hugging Face and accept the terms.
2. Log that account in on the machine: `hf auth login` (or `HF_TOKEN` in `~/.secrets.env`).
3. Check: `hf download cvml-nus/assembly101 README.md --repo-type dataset` succeeds (without access `dataforge-download` prints `no annotations` and conversion writes no actions layer).


```bash
export DATAFORGE_RAW_ROOT=/path/to/raw      # the dataset lands in $DATAFORGE_RAW_ROOT/assembly101
pixi run -e dataforge dataforge-download --list-remote assembly101        # JSON lines: key, size_bytes, files
pixi run -e dataforge dataforge-download assembly101 --sequences <seq> ... # a subset (plus the shared files)
pixi run -e dataforge dataforge-download assembly101                      # everything
```

Sizes at the pinned revisions: 354 sequences, 579.4 GB of per-sequence files (369.3 GB of video and
210.2 GB of uncompressed pose members; 117 MB to 7.1 GB per sequence), plus 185 MB of shared files. The
337 sequences with poses have 17 files each (12 videos plus `camera_extrinsics_ego`, `landmarks3D`, `landmarks2D`,
`hand_confidences`, `timestamp`); the 17 video-only sequences have 12. The `size_bytes` of `--list-remote`
counts bytes on disk (uncompressed members). Shared files are the manifest, the nimble files, the
official annotations, and `camera_extrinsics_fixed` of all 337 sequences: calibration finds a
sequence's session by matching those extrinsics against the nimble donors, so they stay after a
sequence's own `files` are deleted. `hand_bboxes`, `xf_transf` and `camera_position_*` are not fetched.

A rerun skips every file whose size already matches the listing; resumption is per file. An
interrupted hub file restarts (`hf_hub_download` writes each attempt to a fresh `.incomplete` file,
and a rerun deletes the ones a killed run left behind); a wrong-size file is fetched again. Zip
members are written to `<name>.part` and renamed after the zip's CRC-32 and size check; a partial
member restarts. The pose-member stream runs beside the eight-file hub pool. Sizes and the hash the
Hub ships (the LFS sha256, else the git blob sha1 of a file stored in git) are checked after each fetch; a file that fails the check is deleted and the download
stops, and the first failure cancels the queued files. Transfer errors name the file and the HTTP
status only, never the signed CDN URL. Apart from rejected files and stale temp files the download
deletes nothing, and it refuses a root on an HDD share of the NAS (`paths.NAS_RAW_ROOTS`); the SSD tier is fine. It ends with a one-line summary: files
fetched and skipped, bytes, MB/s, seconds, and `no annotations` when the gated repo refused access.

`--root` and `--annotations-root` override the two locations (`annotations_root` must end in
`annotations/`; left unset it follows `--root`, as `<root>/official/annotations`). Conversion refuses destinations
below either input root or a protected raw NAS share (`paths.NAS_RAW_ROOTS`). `--frame-limit N` writes under `preview-firstN`, keeping
previews separate from full recordings.

Discovery lists, in sorted order, only the sequences whose raw files are all present: 12 videos
plus every pose member, or 12 videos and an explicit `video_only=True` manifest row. Sequences that
are not fetched, or were pruned after conversion, are left out; naming one in `--sequences` is an
error. Partial pose trees always fail verification.

## Raw inventory

Three sources ship the files below: the 720p mirror, the members of its `AssemblyPoses.zip`, and the official
repository. Paths of zip members follow the zip's name; each member lies below `assembly101_camera_and_hand_poses/`.
The mirror also ships loose copies of `camera_extrinsics_ego`, `camera_extrinsics_fixed` and `landmarks3D`, and the
official repository ships the same `AssemblyPoses.zip`. These copies are not separate streams.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `videos/av1-720-new/<seq>/C*_rgb_low.mp4`, 8 exo, 1280×720 AV1 | 60 Hz, start-aligned | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00..07/cam_00/pinhole/video`, fixed serial order; packets remuxed, never transcoded |
| ✅ | `videos/av1-720-new/<seq>/HMC_*_mono10bit_low.mp4`, 4 ego, 636×480 AV1 | 60 Hz, start-aligned | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_08/cam_00..03/pinhole/video`, serials sorted numerically; 8-bit yuv420p as the mirror ships it |
| ✅ | `AssemblyPoses.zip: camera_extrinsics_fixed/<seq>.json` | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | Eight exo camera transforms on `/world/rig_00..07/cam_00`, mm → m; also the calibration-session identity |
| ✅ | `AssemblyPoses.zip: camera_extrinsics_ego/<seq>.json` | 60 Hz, real frame keys | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | Temporal `/world/rig_08` (smallest headset serial is the reference); four static `rig_T_cam` offsets |
| ✅ | `assemblyhands-toolkit/calib/nimble_json_calib/<seq>.json`, 20 files | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Per-camera K scaled to the stored size and the distortion model/coefficients on each `cam_00/pinhole`; `name`, `kind`, `camera_model`, `calibration_source` on the camera node. Sessions without a nimble file get no exo Pinhole (`calibration_source = "none"`) |
| ⚠️ | `AssemblyPoses.zip: timestamp/<seq>.json` | 60 Hz, 1 ms rounded device seconds | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | Only `property:capture:timestamp_t0` and clock evidence; the per-frame values are too coarse for video timing, so `video_time = frame_index / 60` |
| ✅ | `AssemblyPoses.zip: landmarks3D/<seq>.json` | 60 Hz, real keys | hand_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) | `/world/gt/coco133_xyz`, mm → m; Assembly-21 mapped to COCO-133 |
| ✅ | `AssemblyPoses.zip: landmarks2D/<seq>.json` | 60 Hz, real keys | hand_pose | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) | All 12 `<pinhole>/coco133_uv`; exo ×2/3, ego ×1 |
| ✅ | `AssemblyPoses.zip: hand_confidences/<seq>.json` | 60 Hz, per hand | hand_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) | Confidence of every present joint of that hand, including derived slots, in 3D and 2D |
| ✅ | `annotations/fine-grained-annotations/{train,validation,test}.csv` | 30 Hz segment boundaries | actions | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `TextDocument` | `/task/actions/fine`: all active labels, union across views |
| ✅ | `annotations/coarse-annotations/coarse_labels/{assembly,disassembly}_<seq>.txt` | 30 Hz segment boundaries | actions | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `TextDocument` | `/task/actions/coarse`; labels keep their assembly/disassembly part |
| ❌ | `manifests/sequences.csv` | static | — | — | Verifies pose coverage and marks video-only sequences; not a stream |
| ❌ | `manifests/smoke_test_sequences_*_seed_*.txt`, `manifests/upload_payload.txt`, `README.md`, `annotations/README.md` | static | — | — | Mirror provenance and documentation; not sensor data |
| ❌ | `fine-grained-annotations/{actions.csv,head_actions.txt}`, `coarse-annotations/{actions.csv,tail_actions.txt}`, `coarse-annotations/coarse_seq_views.txt` | static | — | — | Action vocabularies and view lists; the segment rows already hold the labels |
| ❌ | `coarse-annotations/coarse_splits/{train,val,test}_coarse_*.txt` | static | — | — | Benchmark splits, not streams |
| ❌ | `AssemblyPoses.zip: camera_position_fixed/<seq>.json`, `camera_position_ego/<seq>.json` | static / 60 Hz | — | — | Exact duplicate of the extrinsic translation |
| ❌ | `AssemblyPoses.zip: hand_bboxes/<seq>.json` | 60 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Boxes2D`* | Derived from the shipped 2D landmarks; not fetched |
| ❌ | `AssemblyPoses.zip: xf_transf/<seq>.json` | 60 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Wrist frame derived from 3D; axes are undocumented; not fetched |
| ❌ | `assembly-hands/annotations/{train,val}/assemblyhands_*.json` | separate benchmark | — | — | Separate AssemblyHands annotation product (calibration, ego data, 3D joints); decision pending |
| ❌ | Official `poses@60fps/<seq>.json` | 60 Hz | — | — | Alternate representation of the same poses; outside the agreed source scope |
| ❌ | Official `TSM_features/{C*_rgb,HMC_*_mono10bit}.zip`, `TSM_features/read_lmdb.py`, `DINOv2_features/C*_rgb.zip` | per frame | — | — | Model features, not sensor data; outside the agreed source scope |
| ❌ | Official `skill_labels.zip` | static | — | — | Skill labels; outside the agreed source scope |
| ❌ | Official `recordings/<seq>/C*_rgb.mp4`, `recordings/<seq>/HMC_*_mono10bit.mp4` | 60 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Full-resolution recordings; this port uses the pinned AV1 mirror |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** the two action rows log `TextDocument` tracks (`actions.log_actions`). Action segments need
`StateChange` tracks (`actions.log_action_states`, as genrobot does) and a state timeline view in the blueprint. Every
other row uses a matching typed archetype.

## Clocks

All videos and pose rows use `video_time = frame_index / 60`, rounded to the
nearest nanosecond, plus `frame_index` as a sequence timeline. Source timestamps
are `t0 + k/60` rounded to milliseconds; `t0` is a device origin, not wall clock.
When a sequence's pose keys start after 0 (e.g. 9026-b04b starts at 2), `t0` is derived from the first key.
Mirror PTS are synthetic CFR. `property:capture:clock_source` records this evidence.
Streams are start-aligned and retain their own lengths; neither video nor labels
are trimmed to a common shortest stream. Official action indices are at 30 Hz:
an action frame `f` maps to video frame `2f` and time `f/30`.

## Layers and entities

**Base.** Exo rigs follow the fixed serial order C10095, C10115, C10118, C10119,
C10379, C10390, C10395, C10404. Ego cameras are sorted numerically. The smallest
headset serial defines the moving rig frame. Static `rig_T_cam` is
`inv(world_T_reference[0]) @ world_T_cam[0]`; only the reference pose is temporal.
The measured source facts establish rigidity. All translations are converted from
mm to m. World up is +Y, using `world_up.WORLD_UP_VIEW_COORDINATES`; Assembly101
has no ingested accelerometer for the gravity estimator. The source measurement
(headset above wrists in +Y) supports this choice; pixel validation remains required.

**One session lies in another world.** The 18 recordings of 2021-02-08 are turned by 134.3 degrees and shifted by about 1 m against
all others (their up is (-0.72, -0.69, -0.02), so no signed axis can state it). The converter fits the eight exo camera centres to
the common rig (`assembly101_world.py`; 3 mm residual for that session). Where the turn exceeds 10 degrees it logs a static
`Transform3D` on `/world` into the common rig frame, and `property:world:*` (`note`, `turned_deg`, `fit_residual_mm`). Every pose below
`/world` stays as shipped, so a reader of the numbers gets the turned frame. The 3D views have the origin `/`, so the transform applies.

Exo lenses resolve only through matching `camera_extrinsics_fixed` sets (absolute
tolerance 1e-3 in source mm, zero relative tolerance). Each camera uses its own
nimble record. The 20 nimble files cover 11 sessions / 249 pose sequences; 88 pose
sequences have no exo intrinsics. They retain transforms and video, with no exo
Pinhole and `calibration_source="none"`. Ego lenses resolve by serial across all
nimble files. The 17 video-only sequences have no transforms or Pinholes.

K is scaled once from nimble source dimensions to the stored video dimensions.
Calibration goes through simplecv camera types and `log_camera_node`, with distortion
stored as `CameraDistortion` on the pinhole entity. Nimble coefficients enter
simplecv's Brown-Conrady and Kannala-Brandt models unchanged; the golden test uses
those projection functions. Rerun 0.38.1 does not apply the distortion in its Viewer.
Pinhole-only residuals measured
by the driver are roughly 0.6–4.9 px median exo and 4–105 px ego in source pixels.
The blueprint therefore shows shipped 2D in camera panes without overlaying
undistorted 3D projections. 2D is measured only: all 12 cameras carry the shipped
`landmarks2D` at `<pinhole>/coco133_uv`; Assembly101 has no `projections` layer. AV1 packets are remuxed, never transcoded, including
prefix clips.

**Hand pose.** The shared `hands.coco133_from_hands` adapter keeps the Assembly-21
mapping. Source hand 0 is left and 1 is right. Body wrists 9/10 copy hand wrists
91/112; thumb bases 92/113 are wrist/CMC midpoints; source palm 20 is dropped.
Uncovered or missing slots have NaN coordinates and confidence 0.0. Present slots
keep the shipped per-hand confidence, including exact zero. No 2D is reprojected,
clipped to the image, or removed for being behind a camera. Numeric JSON keys
are sorted; their values, not positions in a dictionary, define the timeline.
Members are read once each, with only one large decoded hand member held at a
time; consumed frames are released and output is sent in 256-frame column batches.
The 2D JSON itself can be large, so peak memory still scales with one decoded member.

**Actions.** Fine rows are deduplicated across all views by start, end and label.
At every boundary, the text contains all active segments sorted by start, with
end treated as exclusive. An empty document clears the track when none remain.
Coarse labels include their assembly/disassembly part. No actions file is written
when both sets are absent. A prefix before the first segment gets an empty row.
There are no MANO parameters, hand meshes or object layers in this source scope.

The default `exoego_blueprint` contains eight exo panes, a four-camera ego column,
a 3D scene with orbital controls and a fine-action strip. The table preview decodes
one exo video, with calibration/hand/coarse/fine availability fields.

## Differences from simplecv

| Old behavior / audit defect | This port and raw-source evidence |
| --- | --- |
| First AssemblyHands capture K reused globally | Match fixed-extrinsic sessions, use each nimble camera record; never borrow between days |
| First nimble file / last ego record used for every camera | Resolve the constant lens by each headset serial |
| Exo K scaled twice | One source-to-stored scale, exactly 2/3; ego factor 1 |
| Lens model absent | Preserve all coefficients; golden tests use both measured projection models; Viewer limitation is explicit |
| JSON dictionary position used as frame number; failures swallowed | Sort numeric keys and log the actual indices; errors propagate |
| Fabricated or missing confidence | Shipped per-hand values; NaN/0 only for missing joints |
| 2D produced by reprojection | Read shipped `landmarks2D` for all 12 cameras |
| Labels trimmed to the shortest stream | Each video and pose track retains its own start-aligned length |
| Ego cameras treated separately | One moving rigid headset, four static camera offsets |
| Actions not preserved as overlapping intervals | Union views and display every active coarse/fine segment |
| Fixed video subdirectory | The pinned mirror layout is explicit beneath an overridable root; no speculative layout search |

The golden test checks median ≤0.1 stored pixel on all 12 cameras over every 97th frame of
9011-c03f, using its 9012-c07c calibration session. It excludes derived thumb-base midpoints because
perspective projection and midpoint construction do not commute.

## Parity with simplecv

Measured 2026-09-25. The reference is simplecv's own rrds
(`<simplecv reference root>/assembly101/all/<seq>.rrd`). A fresh run of
`tools/batch_raw_to_rrd.py assembly101` from simplecv `main` @ 34ee7f4c (prod env, local layout) gives the
same values. dataforge ran `dataforge-convert assembly101` @ bef78372 in its prod env. Rows match by
frame k = round(video_time · 60): simplecv's `video_time` comes from the mirror's CFR PTS, dataforge's from
`frame_index / 60`, and both are k/60. The full report, with every difference mapped to an audit defect,
is `/tmp/fleet-artifacts/exoego-migration/runs/assembly101-parity.md`.

| sequence | coco133_xyz rows sc / df | max joint distance | present conf sc / df | missing conf sc / df | exo cameras | ego cameras (world, per serial) | exo 2D sc reprojected vs df shipped | ego 2D, per serial |
|---|---|---|---|---|---|---|---|---|
| 9011-c03f (843 headset) | 13,818 / 13,820 | **0.0 m** | 1.0 / shipped | NaN / 0.0 | ≤ 1e-7 m, 0° | ≤ 8.1e-8 m, 4.2e-6° | median 1.96–6.40 px | 3e-5 px (84355350) … 1.48 px |
| 9013-a28 (211 headset) | 13,936 / 13,936 | **0.0 m** | 1.0 / shipped | NaN / 0.0 | ≤ 1e-7 m, 0° | ≤ 3.5e-7 m, 1.1e-5° | median 3.09–4.60 px | 6.1–17.2 px |

The 3D keypoints are bit-identical. The differences, each mapped in the report: simplecv's fabricated
confidence (1.0 present, NaN missing); its trim to the shortest video (2 rows on 9011-c03f); one exo K for
every sequence and no exo lens model; one ego lens record for all four cameras (it matches only serial
84355350, where the reprojection agrees with the shipped 2D to 3e-5 px); its reprojected 2D, which also
turns off-image points into NaN with confidence 1.0; no `frame_index`; no actions. One ordering
difference is not in the audit: on the 211 headset simplecv names the cameras through a fixed alias table
(e1 = 21176875 … e4 = 21179183) and uses e1 as the rig reference, while dataforge sorts serials and uses the
smallest. The `rig_08` track and camera slots differ by that permutation; every world-from-camera pose agrees.

## Timing

Read `<output_root>/timing/convert.jsonl` with `dataforge.timing.load_records(path, ConvertRecord)` and
`timing/register.jsonl` with `load_records(path, RegisterRecord)`. Conversion records `fetch`, `remux`,
`write:base`, `write:hand_pose` and `write:actions`; `remux` is nested in base. No transcode stage runs.
Capture length is the longest stream / 60.

**Baseline vs dataforge**, 2026-09-25, prod envs, one process per sequence (dataforge: one
process for both), inputs on local NVMe. simplecv has no preprocessing step for Assembly101: its loaders
read the 720p mirror directly (the mirror was built outside the repo), so the baseline is its conversion
alone. simplecv time = its batch timer ("Total time taken"), dataforge time = `total_s`; neither includes
Pixi or interpreter start-up (about 2.7 s for simplecv).

| sequence | capture | simplecv | dataforge | simplecv s / capture-min | dataforge s / capture-min |
|---|---|---|---|---|---|
| 9011-c03f | 230.4 s | 6.30 s | 7.58 s | 1.64 | **1.97** |
| 9013-a28 | 232.3 s | 6.31 s | 6.25 s | 1.63 | **1.61** |

Soft gate: dataforge is 20 % slower on 9011-c03f and equal on 9013-a28. Most of the gap on 9011-c03f is
`fetch` (1.68 s against 0.27 s on 9013-a28): the first sequence of each process pays a one-time load, the
cause of which was not measured further. The rest of the cost is the shipped 2D: `write:hand_pose` (5.3 s of
the total) decodes the 283 MB `landmarks2D` member and writes 12 shipped 2D tracks, which simplecv never
opens. It reprojects the 3D instead, which is cheaper and wrong by 2–17 px.

**assembly101-sample** (the 8 sample sequences, one process, same host, local raw root; 96 s wall for all
eight including start-up):

| sequence | capture | fetch | remux | write:base | write:hand_pose | write:actions | total | MB base / hand_pose / KB actions | s / capture-min |
|---|---|---|---|---|---|---|---|---|---|
| 9012-a17 | 358.9 s | 2.02 | 0.67 | 1.03 | 8.64 | 0.02 | 11.71 | 964 / 123 / 20 | **1.96** |
| 9031-c12d | 453.2 s | 0.89 | 0.67 | 0.97 | 10.39 | 0.00 | 12.25 | 1118 / 150 / 18 | **1.62** |
| 9033-b04d | 570.5 s | 0.81 | 0.92 | 1.25 | 13.47 | 0.00 | 15.53 | 1233 / 193 / 18 | **1.63** |
| 9042-a02 | 318.2 s | 0.39 | 0.50 | 0.73 | 7.43 | 0.00 | 8.55 | 829 / 108 / 12 | **1.61** |
| 9045-b05d | 630.5 s | 1.14 | 0.89 | 1.32 | 14.63 | 0.00 | 17.09 | 1534 / 216 / 22 | **1.63** |
| 9053-c08b | 360.4 s | 0.66 | 0.53 | 0.77 | 8.37 | 0.00 | 9.80 | 914 / 122 / 16 | **1.63** |
| 9064-a20 | 260.1 s | 0.31 | 0.31 | 0.54 | 6.01 | 0.00 | 6.86 | 595 / 89 / 15 | **1.58** |
| 9085-c01c | 436.0 s | 0.78 | 0.61 | 0.90 | 10.18 | 0.00 | 11.86 | 1057 / 148 / 21 | **1.63** |

Registration time is added when `assembly101-sample` is registered.

## Known gaps

- Native AV1 pixel decoding still needs driver evidence.
- Rerun 0.38.1 does not apply the logged lens distortion, so camera panes show no 3D
  content or projected 2D.
- The 88 sequences of the eight sessions without a nimble file have no exo Pinhole.
- The AssemblyHands annotation product is not ingested, pending a decision.
- The exo and ego videos drift apart in many sequences, because the exo videos lack frames: up to 11 frames in the six labelled
  sequences of the small tier, 96 (1.6 s) in 9026-c12b. The ego poses and hand poses follow the ego videos. See
  [assemblyhands-x.md](assemblyhands-x.md#clocks).
- The registered `dataforge.small.assembly101` and the full tree were converted before the `/world` transform below: their recordings of
  2021-02-08 (5 of 75, 18 of 354) still open turned.
