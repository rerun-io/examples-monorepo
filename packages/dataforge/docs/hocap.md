# HO-Cap

![HO-Cap: eight RealSense cameras and the HoloLens around a table, with MANO hands and the object meshes in 3D](media/datasets/hocap.webp)

*`hocap__subject_1__20231025_165502` at 12 s: the 3D world with the nine camera frustums, the right hand's MANO mesh and
the object meshes (top left); the HoloLens view (top right); the eight RealSense views (bottom).*

## Source

Original archive mirror: `pablovela5620/hocap-original` at
`d9a562638bc4eda48451ce1211385371bbd17be0` (upstream IRVLUTD/HO-Cap).
Upstream project: https://irvlutd.github.io/HOCap/ .
Capture properties retain `source_revision`, per-camera
`source_resolution`, full `source_num_frames`, and converted `num_frames`.

## Get the raw data

No login and no URL file: the mirror is public. `download` fetches the archives
at the pinned commit into `HocapConfig.root` (default `paths.raw_root() / "hocap"`;
`DATAFORGE_RAW_ROOT` or `--root` override it). It never extracts or deletes anything; `convert` deletes a subject archive after its last selected sequence and the
shared archives after the selection's last (`--keep-raw` keeps them).

```bash
# every sequence: 4 shared archives (1.65 GB) + 9 subject archives, 109 GB in total
pixi run --frozen -e dataforge dataforge-download hocap --root /data/hocap
# a subset: the shared archives + only the subject archives the keys need
pixi run --frozen -e dataforge dataforge-download hocap --root /data/hocap --sequences subject_5/20231027_113202
# a whole subject archive (all of its sequences)
pixi run --frozen -e dataforge dataforge-download hocap --root /data/hocap --sequences subject_5
# the nine subject archives as JSON lines (key, size_bytes, files); fetches nothing
pixi run --frozen -e dataforge dataforge-download --list-remote hocap --root /data/hocap
```

| Archive | Size | Used by |
| --- | --- | --- |
| `calibration.zip`, `models.zip`, `poses.zip`, `labels.zip` | 10 kB, 55 MB, 25 MB, 1.57 GB | every sequence (shared) |
| `subject_1.zip` … `subject_9.zip` | 3.4–22 GB each, 107 GB together | that subject's 3–12 sequences |

A `--sequences` entry is either a key `subject_<n>/<sequence>` or a whole
subject `subject_<n>`. `download` reads `poses.zip` first, so an unknown entry
fails before anything big is fetched. A file is skipped when its size and LFS
sha256 match the pinned revision (one sequential hash, about 1 s per 1.6 GB here).
Anything else is fetched into `<root>/.dataforge-staging/`, checked for size and
sha256 there, and only then renamed into place, so an archive at its final path
always holds the shipped bytes. A file at the destination that does not match
is kept as `<name>.stale-<n>`, and a fetched file that fails the check is kept as
`.dataforge-staging/<name>.sha256-mismatch-<n>`. Nothing is deleted; the next run
fetches again.

huggingface_hub 1.28 does not resume: an interrupted archive (up to 22 GB) is
fetched again from the start. hf_xet's chunk cache (`HF_XET_CACHE`, default
`~/.cache/huggingface/xet`, bounded by `HF_XET_CHUNK_CACHE_SIZE_BYTES`) can make
a quick retry cheap. It lives outside the raw root, so budget its disk space too.

`--list-remote` returns one row per subject archive, because each archive holds
all of its subject's 3–12 sequences:
`{"key": "subject_5", "size_bytes": 3427758110, "files": ["subject_5.zip"]}`.
To batch on a small disk, download and convert with `--sequences subject_<n>`,
then delete that row's `files`. The shared archives stay for the next batch and
for `register`, which needs no raw files at all.

Only zip members are read. Discovery sorts the sequence keys in `poses.zip` and
skips subjects without their image zip, so sequences whose subject archive is
deleted after conversion drop out quietly. An explicit `--sequences` selection
whose subject zip is absent raises an error naming that zip.

Write conversions to fast local storage with room: set
`DATAFORGE_OUTPUT_ROOT` (default `data/dataforge/rrd`). Temporary AV1 files live
under that output root and are removed even on failure. A target beneath the
resolved raw root is rejected. Never extract or bulk-write on the NAS; only the
orchestrator copies finished files there, once, and makes them readable before
registration. No raw file is modified or removed.

## Raw inventory

Paths are zip members, after the zip's name.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `subject_<N>.zip: <seq>/meta.yaml` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | Capture and episode properties: subject, object IDs, task integer, sides, counts; selects extrinsics and cameras |
| ✅ | `subject_<N>.zip: <seq>/<serial>/color_*.jpg`, 8 RealSense, 640×480 | 30 Hz, inferred | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00..07/cam_00/pinhole/video`, serial-sorted |
| ✅ | `subject_<N>.zip: <seq>/hololens_kv5h72/color_*.jpg`, 1280×720 | 30 Hz, same index | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_08/cam_00/pinhole/video` |
| ✅ | `subject_<N>.zip: <seq>/<serial>/depth_*.png` | 30 Hz, same index | depth | <img src="media/icons/view_2d.svg" width="14" alt="2D"> <img src="media/icons/view_3d.svg" width="14" alt="3D"> `DepthVideoStream` (custom) | `<pinhole>/depth`: 10-bit AV1 NVENC qp 16, 1.955 mm codes up to the 2 m clip, coloured in 3D by that camera's video |
| ✅ | `calibration.zip: intrinsics/<serial>.yaml: color`, also `hololens_kv5h72.yaml` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Colour pinholes and source resolution on each `cam_00/pinhole`; the shipped pixels match the undistorted pinhole |
| ❌ | Intrinsics `coeffs`, `depth`, `depth2color` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Distortion would worsen the label fit; the depth PNGs are already registered to the colour camera, so `depth` and `depth2color` describe the raw sensor and nothing reads them |
| ⚠️ | `calibration.zip: extrinsics/extrinsics_<date>.yaml` | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `inv(tag_1) @ master_T_cam` on each RealSense camera; `tag_0` not used |
| ✅ | `calibration.zip: mano/subject_<N>.yaml` | static | hand_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | Betas at `/world/gt/hands/<side>/mano`, shared by both hands |
| ✅ | `poses.zip: <seq>/poses_pv.npy` | 30 Hz, same index | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_08` world-from-PV; repeated rows kept; invalid rows NaN, no carry-forward |
| ✅ | `poses.zip: <seq>/poses_m.npy` | 30 Hz, same index | hand_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/gt/hands/<side>/mano`: global orientation, 45 PCA coefficients, translation; −1 sentinel rows become NaN |
| ✅ | `poses_m.npy` + betas + local MANO assets | 30 Hz, same index | hand_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/hands/<side>/mesh`, metres; absent sides omitted, invalid frames empty |
| ✅ | `poses.zip: <seq>/poses_o.npy` | 30 Hz, same index | object_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/objects/<id>` and its `/confidence`; xyzw + metres, metadata slot order |
| ✅ | `labels.zip: <seq>/<serial>/label_*.npz: hand_joints_3d` | 30 Hz, same index | hand_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) | `/world/gt/coco133_xyz`; camera-to-world transform from an available camera per index |
| ✅ | Same label: `hand_joints_2d` | 30 Hz, same index | hand_pose | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) | `<pinhole>/coco133_uv` on the 8 RealSense cameras; no HoloLens 2D labels are invented |
| ❌ | Same label: `cam_K`, `obj_poses` | 30 Hz, same index | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Pinhole`* · <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Copies of the calibration and the object poses, in camera frame |
| ✅ | Same label: `seg_mask` | 30 Hz, same index | masks | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `EncodedSegmentationImage` (custom) | `<pinhole>/segmentation` at 640×480 as lossless 8-bit greyscale PNGs (renderings of the fitted meshes: no smaller exact mask exists), dataset-wide class ids |
| ⚠️ | Same label: `obj_class_inds`, `obj_class_names` | 30 Hz, same index | masks | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `AnnotationContext` | One dataset-wide context on each segmentation entity instead: models.zip's 64 objects sorted, then the hands; each label's names check its mask |
| ✅ | `models.zip: <id>/textured_mesh.obj`, `textured_mesh.mtl`, `textured_mesh_0.png` | static | object_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Asset3D` (GLB) · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/objects/<id>/mesh`: GLB built in memory from OBJ, MTL and PNG; confidence on the mesh entity |
| ❌ | `models.zip: <id>/cleaned_mesh_{10000,2000}.obj` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Asset3D`* | Untextured copies; the textured mesh is used |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** the MANO betas and pose (`poses_m.npy`, `mano/subject_<N>.yaml`) are untyped `AnyValues`. They need
a typed archetype with named fields. Every other row uses a matching typed archetype.

## Clocks

All nine streams share the shipped frame index. No timestamps or frame rate are
shipped. `video_time = frame_index / FRAME_RATE`, rounded to the nearest
nanosecond; `FRAME_RATE = 30` is the one named source-rate constant in
`hocap_source.py`. The capture property
`clock_source` is exactly:

> no timestamps shipped; 30 Hz inferred from HO-Cap paper §5.1 (10 FPS subsample = mean frame step 3.0 in the released hpe benchmark GT)

`frame_index` is the second timeline on every temporal row. Container PTS does
not define the clock.

## Layers and entities

Layers are `base`, `hand_pose`, `hand_mesh`, `object_pose`, `object_mesh`, `depth`, `masks`.
They share `hocap__<subject>__<sequence>` recording IDs. Annotation layers suppress
automatic recording properties. Base owns the root COCO AnnotationContext and
right-handed Z-up world coordinates. Eight world-anchored exo rigs have one
camera each; the ninth rig follows the shipped HoloLens PV pose with an identity
rig-to-camera transform. Camera axes are OpenCV RDF.

JPEG sequences become color AV1 NVENC, CQ 36, GOP 60, no B-frames, through the
shared bounded-parallel encoder (3 workers). Clips are logged in camera order
while later encodes run. Both its sample-count check and the Rerun reader's count check
remain enabled. There is no CPU fallback. Full image-index and pose counts must
match metadata before the optional test-only `frame_limit` selects a prefix.
Limited outputs go under `<output_root>/preview-first<N>/`, separate from full
recordings. Archives and member indexes are opened once per dataset instance.

**Depth** (`depth` layer): each RealSense camera's shipped depth PNGs (uint16 mm, 0 = none, at most 2000)
become `DepthVideoStream` at `<pinhole>/depth`: codes `round(mm / 1.955)` in the luma of 10-bit AV1 NVENC
(constant QP 16, GOP 10, no B-frames, one sample per frame), `meter = 511.5`, and `color_reference` naming
`<pinhole>/video`, so rerun-canonical colours the 3D cloud with that camera's frame. qp 16 stores about 11 % of
the PNG bytes (about 60 MB per sequence) with a median error under one code. Two cameras at a time decode all
their PNGs on 4 threads each before taking an NVENC slot, so a slot is held only while the encoder runs. (Reserving every
slot, so each depth encode ran alone on the GPU, was slower: each encode first waited for the colour encodes to drain.) The
samples go in chunks of 20 whole GOPs (200 frames, about 2 MB, the size of the colour video's chunks), so a seek fetches
one chunk and never a second one for its keyframe. Only rerun-canonical draws the archetype; the stock viewer skips the layer.
The descriptors are repeated in `simplecv/depth_video.py` (source of truth: `packages/depth-video-viewer`).

**Masks** (`masks` layer): each label file's `seg_mask` becomes a lossless 8-bit greyscale PNG
`EncodedSegmentationImage` (`EncodedSegmentationImage:blob` + `EncodedSegmentationImage:media_type = "image/png"`)
at `<pinhole>/segmentation`, drawn over the video in `rerun-canonical` (the stock viewer skips the custom
archetype). Mask values are fixed slots: 1–4 the sequence's objects in `meta.yaml` order, 5 the right hand,
6 the left hand, 0 background. Each slot maps to class `1 + index` in the dataset-wide list (`models.zip`'s
objects sorted, then `RIGHT_HAND`, `LEFT_HAND`), and background to 255, transparent. Each segmentation entity
carries these classes itself (a static `AnnotationContext`), so the layer draws over any base; the hands take
dataforge's side colours (`hands.HAND_ALBEDO`), the same as their meshes. Every mask is checked against its
label's `obj_class_names`; a value outside the slots or a class the label does not list fails the sequence.
A missing label file is a missing row, and a non-recursive `Clear` on the first such frame after a mask, so
the previous mask does not stay over it. Masks are sent in 64-frame `send_columns` batches
(`CLASS_ID_BATCH_FRAMES = 64`).

**Upgrading existing deployments**: the layer name stays `masks`, so a normal rerun skips existing `masks`
files and already-registered catalog layers. Rebuild all seven layers for a sequence locally (preserving
raw archives) and replace all available layers for that sequence on a private catalog:

```sh
dataforge-convert --force --keep-raw hocap --sequences subject_5/20231027_112303
dataforge-register --catalog-url "$PRIVATE_CATALOG_URL" --replace hocap --sequences subject_5/20231027_112303
```

On the shared server, use the gated swap in place of registration, pointing `--files` at the newly written
version while keeping the layer name `masks`:

```sh
dataforge-swap-layer --catalog-url "$CATALOG_URL" --catalog-name dataforge.full.hocap --layer masks --files "$NEW_MASK_RRD"
```

After replacement, verify the registered `masks` layer holds `EncodedSegmentationImage:blob` rather than
legacy `SegmentationImage:buffer`.

The hand meshes log their triangle list once, statically, and a Clear on frames without a hand (`meshes.log_mesh_topology`
and `log_mesh_frames`); with the triangle list on one row per chunk, the 0.44 viewer warned
`num_positions % 3 == 0` when it met a chunk's vertices before its triangles.

The camera threads of `base`, `depth` and `masks` read through `archives.ParallelZipReader` (a `MemberReader` that
reads with `os.pread`): `ZipFile.read` moves one shared file position under a lock, so threads reading one `ZipFile`
take turns.

The default blueprint is `exoego_blueprint` with `more_strips`: the 3D world (tabs: the labelled scene, and the
depth clouds without the videos) and the HoloLens on top, and the eight RealSense cameras in one row below, in
three tabs: colour with 2D labels, depth, and segmentation.

2D is measured only: eight RealSense `<pinhole>/coco133_uv` tracks from the shipped
`hand_joints_2d`. HO-Cap has no `projections` layer and no HoloLens 2D.

HOCap hand order is already wrist, thumb, index, middle, ring, little. Right
joints copy directly to COCO slots 112–132, left to 91–111. **No Assembly mapping,
thumb midpoint or body wrist copy is used.** All other slots are NaN/0.0.
Present joints have confidence 1.0 because none is shipped; missing joints and
out-of-image pixels have NaN positions and confidence 0.0. The shared hand
writers enforce this rule. Missing label files produce missing 2D rows. 3D uses
the first available serial-sorted camera for each frame, so the known 369-file
master-camera gap in subject_2/20231022_200657 does not erase valid world joints.

Objects use the shared pose and mesh writers. Finite poses with nonzero
quaternions are trusted (confidence 1.0); invalid poses have confidence 0.0.
Mesh albedo alpha is 0 on invalid rows and 1 on valid rows. Meshes do not
duplicate object transforms. The adapter builds an Asset3D GLB in memory from
the shipped OBJ/MTL/PNG, with unique (position, UV, normal) corners to preserve
seams, normalized normals, flipped vertical UVs, and unchanged embedded PNG
bytes. The material has metallic factor 0.0 and roughness 1.0. The shared
`objects.log_object_mesh` writer adds confidence Scalars on the mesh entity.
No model file is written to disk. The textures render in the 0.38.1 viewer: see the pixel evidence under "Parity with simplecv".

The default blueprint has 3D, eight exo panes, and HoloLens. Each exo pane shows
its shipped 2D points. The table has 3D without video plus one HoloLens stream,
and subject/object/frame columns.

## Differences from simplecv

The source explorer's facts and audit identify these corrections:

- Use original zip paths and per-sequence metadata, not the hand-repacked sample.
- Use all shared frame indices, not the shortest video length (the sample audit
  dropped 511 of 741 labels). No stream-derived truncation or frame resampling.
- State the inferred clock instead of recovering a fabricated clock from an
  encode. Keep `frame_index`. Original PV has one distinct JPEG per index.
- Select the extrinsics filename from metadata, sort cameras by serial, and
  validate full pose/image counts before logging.
- Select available 3D label coverage; preserve per-camera 2D and its source gaps.
- Preserve raw MANO parameters and subject shape as data, plus object poses and
  textured meshes. Missing confidence is 0.0, never NaN.
- Keep the verified world transform and undistorted projection math.

Golden checks compare projected world joints to shipped 2D, median Euclidean
error ≤1 px per RealSense camera, and right MANO joints to shipped world joints
within 1e-4 m. HO-Cap labels use the official MANO v1.2 `MANO_LEFT.pkl`
through manopth (`hocap_toolkit/layers/mano_layer.py`, `config/mano_models`).
We evaluate simplecv's tracked `MANO_LEFT.pkl` from wilor-nano `mano_clean`.
The right pkls agree to 1.2e-7 m. The left difference is mean 0.22 mm,
max 4.7 mm; the shapedirs sign fix was tested and excluded (15 mm).
The 5 mm band applies to left `hand_mesh` only; shipped keypoints are unaffected.

## Parity with simplecv

Measured 2026-09-25. simplecv ran `tools/batch_raw_to_rrd.py hocap` from `main`
@ 34ee7f4c in its prod env. Its input was the two sequences extracted from local zip copies into its
flat layout: color, labels, poses, meta; no depth, which it reads only with `--log-depths`. dataforge
ran `dataforge-convert hocap` @ 027b71b5 in its prod env on the same zips. simplecv row i is matched
with dataforge `frame_index` i. The full report, with every difference mapped to an audit defect, is
`/tmp/fleet-artifacts/exoego-migration/runs/hocap-parity.md`.

| sequence | coco133_xyz rows sc / df | video_time diff | joints present sc / df | max joint distance | missing-joint confidence sc / df | per-serial 2D (sc reprojected vs df shipped) | HoloLens pose | MANO mesh vertices |
|---|---|---|---|---|---|---|---|---|
| subject_5/20231027_112303 | 702 / 702 | 0 ns | 14,742 / 14,742 | 1.9e-7 m | NaN / 0.0 | median 0.79–0.80 px, max 1.41 px | 0 m, 3e-8 rad | right 1.2e-7 m |
| subject_5/20231027_113202 | 791 / 791 | 0 ns | 33,222 / 33,222 | 1.9e-7 m | NaN / 0.0 | median 0.79–0.80 px, max 1.41 px | 0 m, 3e-8 rad | right 1.2e-7 m, left 1.0e-7 m |

The 3D keypoints agree within float32 precision. The two sides use the same missing pattern and the
same timestamps: simplecv's h264 PTS at 30 fps equals `frame_index / 30` here. Differences, mapped to
the audit defects:
- Missing-joint confidence and `average_confidence`: simplecv writes NaN, the schema says 0.0.
- simplecv logs no `frame_index`.
- simplecv logs reprojected 2D instead of the shipped `hand_joints_2d`. The ≤ √2 px residual is the
  shipped integer truncation. simplecv also puts 2D on the HoloLens, which ships none.
- Rig order: simplecv follows the order of an intrinsics glob; dataforge sorts serials. Per-serial
  extrinsics agree to 1.2e-7 m.
- Only dataforge keeps the MANO parameters and the objects.

**New simplecv defect (not in the audit):** on right-only sequences simplecv also meshes the absent
left hand. It evaluates the all −1 `poses_m` row and draws the mesh about 1.7 m below the table on
every frame. dataforge omits hands that are not in `mano_sides`.
The audit's 230-of-741 truncation does not occur on the original release: every stream has
`num_frames` frames. dataforge writes all 741 rows of `subject_1/20231025_170650` (sample below).

Pixel evidence (dataforge sample files, headless 0.38.1 viewer, default blueprint, all five layers):
`subject_1/20231025_170650` frame 270 (and a 3D zoom), `subject_8/20231024_180111` frame 392 (and an exo zoom).

## Timing

**Whole dataset** (64 sequences, 40.5 min of capture; RTX 5090, 32 threads, raw on local NVMe), 2026-12-06:
`dataforge-convert --processes 7` per subject archive, the next archive downloading meanwhile: 10.4 min of conversion
(11.4 min wall), against 17.2 min with three threads in one process (`--jobs 3`), where the GIL capped the Python work.
`dataforge-register`: under a minute. `dataforge-preview` (NVDEC decode): 47 s for the 64 previews;
in `dataforge` (CPU decode) 2:48.

Read `<output_root>/timing/convert.jsonl` with `dataforge.timing.load_records(path, ConvertRecord)`
and registration times with `load_records(path, RegisterRecord)`. Stages are `fetch` (zip
directory and source-table reads; no filesystem extraction), `transcode`, and `write:<layer>`.
Transcode is nested in base write time; do not sum overlapping stages. Capture length is
selected frames / `FRAME_RATE`.

Earlier runs of this branch measured 30.6 and 27.0 s per capture-minute with one encode at a time
(`1+c3f603cb2209`). Three parallel encodes (the review fixes) brought the rate down to the figures below.

**Baseline vs dataforge**, 2026-09-25, RTX 5090 NVENC, prod envs, one process per
sequence, inputs on local NVMe. simplecv time = its batch timer ("Total time taken"). That covers the
JPEG→h264_nvenc preprocessing of all nine cameras (the first run on the extracted tree, so every
`output.mp4` was encoded) and the conversion. dataforge time = `convert.jsonl` `total_s`, all five
layers. Process start-up is excluded on both sides; wall times including `pixi run` were 15.8/16.1 s
(sc) and 9.0/9.2 s (df).

| sequence | capture | simplecv | simplecv s / capture-min | dataforge fetch | transcode (9 streams, 3 at once) | hand_pose | hand_mesh | object_mesh | dataforge total | dataforge s / capture-min | dataforge bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| subject_5/20231027_112303 | 23.4 s | 13.26 s | 34.0 | 2.21 s | 3.86 s | 0.48 s | 0.04 s | 0.09 s | 6.70 s | 17.2 | 28.5 MB |
| subject_5/20231027_113202 | 26.4 s | 13.67 s | 31.1 | 2.21 s | 3.85 s | 0.59 s | 0.08 s | 0.18 s | 6.95 s | 15.8 | 42.1 MB |

Soft gate: **passed**. dataforge takes about half of simplecv's time per capture-minute. Both
converters are bound by the NVENC encode. simplecv encodes the nine streams one at a time. dataforge
runs three encodes at once, and its transcode overlaps with base writing.

**hocap-sample** (8 sequences), same host and env, one process (`1+027b71b5fa67`). Here the zips
were read **over NFS from the NAS** and the files were written
to local disk. Wall time for all 8 was 91 s, including start-up and the first central-directory reads.

| sequence | capture | fetch | transcode | hand_pose | hand_mesh | object_mesh | total | s / capture-min | bytes |
|---|---|---|---|---|---|---|---|---|---|
| subject_1/20231025_170650 | 24.7 s | 3.32 s | 7.32 s | 0.71 s | 0.04 s | 0.26 s | 11.68 s | 28.4 | 30.7 MB |
| subject_3/20231024_162327 | 29.3 s | 1.35 s | 6.31 s | 0.76 s | 0.04 s | 0.53 s | 9.02 s | 18.5 | 32.5 MB |
| subject_4/20231026_164131 | 39.1 s | 0.51 s | 8.98 s | 1.16 s | 0.12 s | 0.15 s | 10.96 s | 16.8 | 58.1 MB |
| subject_5/20231027_113535 | 28.5 s | 0.48 s | 6.34 s | 0.71 s | 0.08 s | 0.14 s | 7.79 s | 16.4 | 43.6 MB |
| subject_6/20231025_112229 | 38.8 s | 0.97 s | 10.21 s | 1.13 s | 0.12 s | 0.56 s | 13.04 s | 20.1 | 58.0 MB |
| subject_7/20231022_193506 | 37.9 s | 0.66 s | 9.34 s | 1.20 s | 0.06 s | 0.26 s | 11.55 s | 18.3 | 46.2 MB |
| subject_8/20231024_180111 | 38.5 s | 0.39 s | 9.94 s | 1.12 s | 0.11 s | 0.70 s | 12.29 s | 19.1 | 59.8 MB |
| subject_9/20231027_123814 | 44.2 s | 0.74 s | 9.85 s | 1.19 s | 0.13 s | 0.09 s | 12.03 s | 16.3 | 64.8 MB |

The NFS reads added little: 16–20 s per capture-minute, the same as the local copy. The exception
is the first sequence, 28.4, which pays for the first `labels.zip` directory read.
Registration time: pending (added by the orchestrator after `hocap-sample` is registered).
Full-corpus conversion waits for Pablo's approval.

## Known gaps

- Left `hand_mesh` uses simplecv's left MANO pkl (5 mm band above). Re-check with
  the official v1.2 pkl before sign-off.
- HoloLens calibration is rounded and source poses jitter; source misalignment of
  tens of pixels is not corrected.
- The raw depth sensor's calibration (`depth`, `depth2color`) is not ingested: the shipped depth is already registered
  to the colour camera, so nothing reads it (see the raw inventory).
